"""Image display: SAOImage ds9 driven through XPA (replaces IDL ``xatv``/``atv``).

Settled decision (CLAUDE.md): ds9 via the XPA command-line tools (``xpaset``/``xpaget``/
``xpaaccess``) called with :mod:`subprocess` and ``XPA_METHOD=local``; no SAMP, no pyds9.

The layer is an interface, :class:`Display`, with two backends:

* :class:`NullDisplay`: headless/no-op; records what would have been shown (batch runs, tests,
  machines without ds9).
* :class:`XPADisplay`: the real thing. Images are written to temporary FITS files and loaded
  with ``xpaset -p ds9 fits <file>``; the stretch uses ``scale limits``/``scale zscale``/
  ``scale histequ``; overlays (order edges, apertures) are ds9 region text piped to
  ``xpaset ds9 regions`` on stdin; several images go into separate frames with
  ``lock crosshair image`` (the wave/sigma readout of ``xatv``).

The XPA command strings are built by pure functions (:func:`xpa_set_cmd` etc.), unit-tested
without ds9. IDL's ``xatv, /block`` ("press q to continue") becomes a "Continue" prompt in
the GUI (:meth:`Display.wait_continue` is answered by a Qt dialog); the display itself never
blocks.

Axis order: images arrive in numpy order ``img[y, x]`` (y = spectral, IDL's second index).
FITS/ds9 pixel coordinates are 1-based ``(x, y)``: numpy ``img[j, i]`` is ds9 ``(i+1, j+1)``.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)

DS9_TARGET = "ds9"
LOAD_CMD = "fits"          # 'xpaset -p ds9 fits <file>' (older ds9: 'file')
XPA_ENV = {"XPA_METHOD": "local"}


# ----------------------------------------------------------------- command builders (pure)
def xpa_set_cmd(target: str, *args: str, stdin: bool = False) -> list[str]:
    """``xpaset -p <target> args...`` (or ``xpaset <target> args...`` when data comes on stdin)."""
    return ["xpaset"] + ([] if stdin else ["-p"]) + [target] + [str(a) for a in args]


def xpa_get_cmd(target: str, *args: str) -> list[str]:
    return ["xpaget", target] + [str(a) for a in args]


def xpa_access_cmd(target: str) -> list[str]:
    return ["xpaaccess", target]


def scale_args(limits: tuple[float, float] | None = None, mode: str | None = None) -> list[list[str]]:
    """ds9 ``scale`` commands: explicit limits, or a mode (``zscale``, ``minmax``, ``histequ``, ...)."""
    out = []
    if mode == "histequ":
        out.append(["scale", "histequ"])
    elif mode is not None:
        out.append(["scale", "linear"])
        out.append(["scale", "mode", mode])
    if limits is not None:
        lo, hi = limits
        if mode is None:
            out.append(["scale", "linear"])
        out.append(["scale", "limits", f"{float(lo):.6g}", f"{float(hi):.6g}"])
    return out


def order_regions(left: np.ndarray, right: np.ndarray, step: int = 16, color: str = "green") -> str:
    """ds9 region text outlining each order between its left and right edge traces.

    ``left``/``right``: edge x positions (0-based columns) for every detector row, shape
    ``(ny, norders)`` (numpy, as returned by the traceset ``eval``). One closed polygon per
    order: down the left edge, up the right edge, in 1-based image coordinates.
    """
    left = np.atleast_2d(np.asarray(left, dtype=float))
    right = np.atleast_2d(np.asarray(right, dtype=float))
    if left.shape[0] < left.shape[1]:          # accept (norders, ny) too
        left, right = left.T, right.T
    ny = left.shape[0]
    rows = np.unique(np.r_[np.arange(0, ny, step), ny - 1])
    lines = ["# Region file format: DS9 version 4.1", f"global color={color}", "image"]
    for k in range(left.shape[1]):
        pts = [(left[r, k] + 1, r + 1) for r in rows] + [(right[r, k] + 1, r + 1) for r in rows[::-1]]
        lines.append("polygon(" + ",".join(f"{x:.2f},{y:.2f}" for x, y in pts) + f") # text={{{k}}}")
    return "\n".join(lines) + "\n"


def point_regions(x: Sequence[float], y: Sequence[float], color: str = "red", shape: str = "x") -> str:
    """ds9 point regions at 0-based numpy-convention positions ``(x=column, y=row)``."""
    lines = ["# Region file format: DS9 version 4.1", f"global color={color}", "image"]
    lines += [f"point({xi + 1:.2f},{yi + 1:.2f}) # point={shape}" for xi, yi in zip(x, y, strict=True)]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------- interface
@dataclass
class Shown:
    """Record of one display call (used by :class:`NullDisplay` and for tests)."""
    kind: str
    title: str = ""
    shape: tuple = ()
    info: dict = field(default_factory=dict)


class Display:
    """Abstract display. Subclasses implement :meth:`_image` and :meth:`_regions`."""

    name = "abstract"

    def available(self) -> bool:
        return False

    def show_image(self, image: np.ndarray, title: str = "", limits: tuple[float, float] | None = None,
                   mode: str | None = "zscale", frame: int | None = None, new_frame: bool = False) -> None:
        raise NotImplementedError

    def show_file(self, path: str, title: str = "", frame: int | None = None) -> None:
        raise NotImplementedError

    def regions(self, text: str, clear: bool = True) -> None:
        raise NotImplementedError

    def lock_crosshair(self) -> None:
        pass

    # --- convenience adapters for the science callbacks -----------------------
    def show_orders(self, image: np.ndarray, left: np.ndarray, right: np.ndarray, title: str = "order traces"):
        """``fire_findslits, /CHK`` display: image plus edge overlays (``trace.traceorders`` ``chk``)."""
        self.show_image(image, title=title)
        self.regions(order_regions(left, right))

    def flat_chk(self, event: str, payload: dict) -> None:
        """``flat.makeflat`` ``chk(event, payload)`` hook; only ``'display'`` events are images."""
        if event == "display":
            self.show_image(payload["image"], title=payload.get("title", ""),
                            limits=(payload["min"], payload["max"]) if "min" in payload else None, mode=None)


class NullDisplay(Display):
    """Headless backend: nothing is shown; calls are recorded in :attr:`log`."""

    name = "none"

    def __init__(self):
        self.log: list[Shown] = []

    def available(self) -> bool:
        return True

    def show_image(self, image, title="", limits=None, mode="zscale", frame=None, new_frame=False):
        shape = tuple(np.shape(image))
        self.log.append(Shown("image", title, shape, {"limits": limits, "mode": mode, "frame": frame}))
        log.debug("display(none): image %s %s", title, shape)

    def show_file(self, path, title="", frame=None):
        self.log.append(Shown("file", title or path, (), {"path": path, "frame": frame}))

    def regions(self, text, clear=True):
        self.log.append(Shown("regions", "", (), {"text": text, "clear": clear}))


Runner = Callable[..., subprocess.CompletedProcess]


class XPADisplay(Display):
    """ds9 through the XPA command-line tools.

    ``runner`` is ``subprocess.run`` by default; tests pass a fake that records the commands.
    Temporary FITS files live in a private directory removed by :meth:`close`.
    """

    name = "ds9"

    def __init__(self, target: str = DS9_TARGET, runner: Runner | None = None, timeout: float = 20.0,
                 tmpdir: str | None = None, auto_launch: bool = True):
        self.target = target
        self.auto_launch = auto_launch
        self._ready = False
        self.runner = runner or subprocess.run
        self.timeout = timeout
        self._tmpdir = tmpdir
        self._owned_tmp = tmpdir is None
        self._count = 0
        self.env = {**os.environ, **XPA_ENV}

    # ---------------------------------------------------------------- plumbing
    def _run(self, cmd: list[str], data: str | bytes | None = None) -> subprocess.CompletedProcess:
        if isinstance(data, str):
            data = data.encode()
        log.debug("xpa: %s", " ".join(cmd))
        return self.runner(cmd, input=data, capture_output=True, timeout=self.timeout, env=self.env, check=False)

    def set(self, *args: str) -> subprocess.CompletedProcess:
        return self._run(xpa_set_cmd(self.target, *args))

    def set_stdin(self, data: str | bytes, *args: str) -> subprocess.CompletedProcess:
        return self._run(xpa_set_cmd(self.target, *args, stdin=True), data)

    def get(self, *args: str) -> str:
        r = self._run(xpa_get_cmd(self.target, *args))
        out = r.stdout.decode() if isinstance(r.stdout, bytes) else (r.stdout or "")
        return out.strip()

    @staticmethod
    def tools_installed() -> bool:
        return all(shutil.which(t) for t in ("xpaset", "xpaget", "xpaaccess"))

    def available(self) -> bool:
        """``xpaaccess ds9`` answers ``yes`` when a ds9 is listening."""
        try:
            r = self._run(xpa_access_cmd(self.target))
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False
        out = r.stdout.decode() if isinstance(r.stdout, bytes) else (r.stdout or "")
        return out.strip().lower().startswith("yes")

    def launch(self, ds9: str = "ds9", wait: float = 15.0) -> bool:
        """Start ds9 (``ds9 -title <target>``) if none is listening; wait until XPA answers."""
        if self.available():
            return True
        exe = shutil.which(ds9)
        if exe is None:
            return False
        subprocess.Popen([exe, "-title", self.target], env=self.env, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
        t0 = time.monotonic()
        while time.monotonic() - t0 < wait:
            if self.available():
                return True
            time.sleep(0.5)
        return False

    def tmpdir(self) -> str:
        if self._tmpdir is None:
            self._tmpdir = tempfile.mkdtemp(prefix="firehose_ds9_")
        return self._tmpdir

    def close(self) -> None:
        if self._owned_tmp and self._tmpdir and os.path.isdir(self._tmpdir):
            shutil.rmtree(self._tmpdir, ignore_errors=True)
        self._tmpdir = None

    def write_temp(self, image: np.ndarray, title: str = "") -> str:
        from astropy.io import fits
        self._count += 1
        path = os.path.join(self.tmpdir(), f"display_{self._count:04d}.fits")
        hdu = fits.PrimaryHDU(np.asarray(image, dtype=np.float32))
        if title:
            hdu.header["OBJECT"] = title[:68]
        hdu.writeto(path, overwrite=True)
        return path

    # ---------------------------------------------------------------- interface
    def ensure(self) -> bool:
        """Before the first image: start ds9 if none is listening (``auto_launch``)."""
        if not self._ready:
            self._ready = self.available() or (self.auto_launch and self.launch())
            if not self._ready:
                log.warning("ds9 is not running and could not be started; image not shown")
        return self._ready

    def _select_frame(self, frame: int | None, new_frame: bool) -> None:
        if new_frame:
            self.set("frame", "new")
        elif frame is not None:
            self.set("frame", "frameno", str(int(frame)))

    def show_file(self, path, title="", frame=None):
        if not self.ensure():
            return
        self._select_frame(frame, False)
        self.set(LOAD_CMD, os.path.abspath(path))

    def show_image(self, image, title="", limits=None, mode="zscale", frame=None, new_frame=False):
        if not self.ensure():
            return
        path = self.write_temp(image, title)
        self._select_frame(frame, new_frame)
        self.set(LOAD_CMD, path)
        for args in scale_args(limits, mode):
            self.set(*args)
        if title:
            log.info("ds9: %s", title)

    def regions(self, text, clear=True):
        if not self.ensure():
            return
        if clear:
            self.set("regions", "delete", "all")
        self.set_stdin(text, "regions")

    def lock_crosshair(self) -> None:
        self.set("lock", "crosshair", "image")


def make_display(kind: str = "auto", launch: bool = False) -> Display:
    """``'ds9'``: XPA backend; ``'none'``: headless; ``'auto'``: ds9 if the XPA tools are installed."""
    if kind == "none":
        return NullDisplay()
    if kind == "ds9" or (kind == "auto" and XPADisplay.tools_installed()):
        d = XPADisplay()
        if launch:
            d.launch()
        return d
    return NullDisplay()
