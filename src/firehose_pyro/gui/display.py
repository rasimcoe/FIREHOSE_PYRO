"""Image display: SAOImage ds9 driven through XPA (replaces IDL ``xatv``/``atv``).

Settled decision (CLAUDE.md): ds9 via the XPA command-line tools (``xpaset``/``xpaget``/
``xpaaccess``) called with :mod:`subprocess` and ``XPA_METHOD=local``; no SAMP, no pyds9.

The layer is an interface, :class:`Display`, with two backends:

* :class:`NullDisplay`: headless/no-op; records what would have been shown (batch runs, tests,
  machines without ds9).
* :class:`XPADisplay`: the real thing (tested against ds9 8.7 on macOS). Arrays are written to
  temporary FITS files and loaded with ``xpaset -p <target> file <path>``; the stretch uses
  ``scale limits``/``scale mode zscale``/``scale histequ``; overlays are ds9 region text piped
  to ``xpaset <target> regions`` on stdin; user input comes back through ``xpaget <target>
  regions -format ds9 -system image``, ``crosshair image`` and ``imexam key coordinate image``.

Program locations (:func:`find_xpa_tools`, :func:`find_ds9`): the XPA tools come from
``$FIREHOSE_XPA_DIR``, then ``PATH``, then the running Python's environment (``sys.prefix/bin``,
``$CONDA_PREFIX/bin``), then Homebrew/conda fallbacks; ds9 from ``$FIREHOSE_DS9``, then
``PATH``, then the macOS application bundle.

ds9 is started with ``-title firehose``, so its XPA name is ``firehose`` (:data:`DS9_TARGET`):
the pipeline never drives (or exits) a ds9 the user opened for something else.

Loading (the Phase-5 open question): ds9 8.7 accepts both ``fits <path>`` and ``file <path>``
with ``xpaset -p``; ``file`` is the command documented for file names in every ds9 version
(``fits`` is documented for FITS data on stdin), so :data:`LOAD_CMD` is ``'file'``.

Regions: ds9 has no ``polyline``; open curves (order edges, object traces, arc-line tilts) are
``segment(x1,y1,x2,y2,...)`` regions (ds9 >= 7). ``xpaget`` writes these back as
``# segment(...)`` comment lines, which :func:`parse_regions` understands.

Axis order and orientation: images arrive in numpy order ``img[y, x]`` (y = spectral, IDL's
second index). They are written to FITS unchanged, so ds9 shows numpy columns horizontally and
rows upward from the bottom, exactly as ``xatv`` showed IDL ``img[x, y]``: for processed FIRE
frames (``np.rot90`` of the raw frame) the orders run vertically, order 31 at the left, blue
at the bottom. FITS/ds9 pixel coordinates are 1-based ``(x, y)``: numpy ``img[j, i]`` is ds9
``(i+1, j+1)``; every region builder takes 0-based numpy positions and every reader returns
them.

IDL ``xatv, /block`` ("press q to continue") becomes a "Continue" prompt in the GUI; the
display itself never blocks (except :meth:`XPADisplay.imexam`, which waits for a key in ds9).
"""
from __future__ import annotations

import glob
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)

DS9_TARGET = "firehose"
LOAD_CMD = "file"           # see module docstring: 'fits <path>' works too in ds9 8.7
XPA_ENV = {"XPA_METHOD": "local"}
XPA_TOOLS = ("xpaset", "xpaget", "xpaaccess")
XPA_DIR_ENV = "FIREHOSE_XPA_DIR"
DS9_ENV = "FIREHOSE_DS9"
XPA_FALLBACK_DIRS = ("/opt/homebrew/bin", "/usr/local/bin", "/opt/anaconda3/envs/fire_reduce/bin",
                     "~/anaconda3/envs/fire_reduce/bin", "~/miniconda3/envs/fire_reduce/bin",
                     "/opt/anaconda3/bin", "~/anaconda3/bin", "~/miniconda3/bin")
XPA_FALLBACK_GLOBS = ("/opt/anaconda3/envs/*/bin", "~/anaconda3/envs/*/bin", "~/miniconda3/envs/*/bin",
                      "/opt/miniconda3/envs/*/bin")
DS9_FALLBACKS = ("/Applications/SAOImageDS9.app/Contents/MacOS/ds9",
                 "~/Applications/SAOImageDS9.app/Contents/MacOS/ds9")
REGION_HEADER = "# Region file format: DS9 version 4.1"


# ----------------------------------------------------------------- program discovery
def _tools_in(d: str) -> dict[str, str] | None:
    d = os.path.expanduser(d)
    paths = {t: os.path.join(d, t) for t in XPA_TOOLS}
    if all(os.path.isfile(p) and os.access(p, os.X_OK) for p in paths.values()):
        return paths
    return None


def xpa_search_dirs(xpa_dir: str | None = None) -> list[str]:
    """Candidate directories for the XPA tools, in search order (``PATH`` is handled separately)."""
    dirs: list[str] = []
    for d in (xpa_dir, os.environ.get(XPA_DIR_ENV)):
        if d:
            dirs.append(d)
    dirs.append("<PATH>")
    dirs.append(os.path.join(sys.prefix, "bin"))
    if os.environ.get("CONDA_PREFIX"):
        dirs.append(os.path.join(os.environ["CONDA_PREFIX"], "bin"))
    dirs += list(XPA_FALLBACK_DIRS)
    for pat in XPA_FALLBACK_GLOBS:
        dirs += sorted(glob.glob(os.path.expanduser(pat)))
    return dirs


def find_xpa_tools(xpa_dir: str | None = None) -> dict[str, str] | None:
    """Full paths of ``xpaset``/``xpaget``/``xpaaccess`` (all from one place), or None.

    Order: ``xpa_dir`` (config), ``$FIREHOSE_XPA_DIR``, ``PATH``, ``sys.prefix/bin``,
    ``$CONDA_PREFIX/bin``, Homebrew/``/usr/local``, conda base and environments.
    """
    for d in xpa_search_dirs(xpa_dir):
        if d == "<PATH>":
            found = {t: shutil.which(t) for t in XPA_TOOLS}
            if all(found.values()):
                return found          # type: ignore[return-value]
            continue
        tools = _tools_in(d)
        if tools:
            return tools
    return None


def find_ds9(path: str | None = None) -> str | None:
    """The ds9 executable: ``path`` (config), ``$FIREHOSE_DS9``, ``PATH``, the macOS app bundle."""
    for p in (path, os.environ.get(DS9_ENV)):
        if p:
            p = os.path.expanduser(p)
            if os.path.isfile(p) and os.access(p, os.X_OK):
                return p
            w = shutil.which(p)
            if w:
                return w
    w = shutil.which("ds9")
    if w:
        return w
    for p in DS9_FALLBACKS:
        p = os.path.expanduser(p)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


# ----------------------------------------------------------------- command builders (pure)
def xpa_set_cmd(target: str, *args: str, stdin: bool = False) -> list[str]:
    """``xpaset -p <target> args...`` (or ``xpaset <target> args...`` when data comes on stdin)."""
    return ["xpaset"] + ([] if stdin else ["-p"]) + [target] + [str(a) for a in args]


def xpa_get_cmd(target: str, *args: str) -> list[str]:
    return ["xpaget", target] + [str(a) for a in args]


def xpa_access_cmd(target: str) -> list[str]:
    return ["xpaaccess", target]


def ds9_launch_cmd(ds9: str, target: str = DS9_TARGET) -> list[str]:
    """``ds9 -title <target>``: the title is also the XPA access point name."""
    return [ds9, "-title", target]


def scale_args(limits: tuple[float, float] | None = None, mode: str | None = None) -> list[list[str]]:
    """ds9 ``scale`` commands: explicit limits, or a mode (``zscale``, ``minmax``, ``histequ``, ...).

    IDL ``xatv, min=, max=`` -> ``scale linear`` + ``scale limits lo hi``; ``xatv, /histeq`` ->
    ``scale histequ`` (with ``limits`` too if given).
    """
    out = []
    if mode == "histequ":
        out.append(["scale", "histequ"])
        if limits is None:
            out.append(["scale", "mode", "minmax"])   # else ds9 keeps the previous frame's limits
    elif mode is not None:
        out.append(["scale", "linear"])
        out.append(["scale", "mode", mode])
    if limits is not None:
        lo, hi = limits
        if mode is None:
            out.append(["scale", "linear"])
        out.append(["scale", "limits", f"{float(lo):.6g}", f"{float(hi):.6g}"])
    return out


# ----------------------------------------------------------------- region text (pure)
def _xy(x: float, y: float) -> str:
    """0-based numpy (column, row) -> ds9 1-based image coordinates."""
    return f"{float(x) + 1:.2f},{float(y) + 1:.2f}"


def _props(color: str | None = None, text: str | None = None, tag: str | None = None, dash: bool = False,
           width: int | None = None, extra: str = "") -> str:
    p = []
    if extra:
        p.append(extra)
    if color:
        p.append(f"color={color}")
    if width:
        p.append(f"width={int(width)}")
    if dash:
        p.append("dash=1")
    if text is not None:
        p.append(f"text={{{text}}}")
    if tag:
        p.append(f"tag={{{tag}}}")
    return (" # " + " ".join(p)) if p else ""


def region_text(lines: Sequence[str], color: str = "green") -> str:
    """Wrap region lines in a ds9 v4.1 header (image coordinates)."""
    return "\n".join([REGION_HEADER, f"global color={color}", "image", *lines]) + "\n"


def merge_regions(*texts: str) -> str:
    """Concatenate region texts made by the builders here (one header, all shape lines)."""
    lines = []
    for t in texts:
        lines += [ln for ln in t.splitlines()
                  if ln.strip() and not ln.startswith(REGION_HEADER) and not ln.startswith("global")
                  and ln.strip() != "image"]
    return region_text(lines)


def _orders_first(a: np.ndarray) -> np.ndarray:
    """Edges/traces as ``(n, ny)``; ``(ny, n)`` input (more rows than curves) is transposed."""
    a = np.atleast_2d(np.asarray(a, dtype=float))
    return a.T if a.shape[0] > a.shape[1] else a


def _sample_rows(ny: int, step: int) -> np.ndarray:
    return np.unique(np.r_[np.arange(0, ny, max(int(step), 1)), ny - 1])


def segment_line(x: Sequence[float], y: Sequence[float], color: str | None = None, text: str | None = None,
                 tag: str | None = None, dash: bool = False, width: int | None = None) -> str:
    """One open curve through 0-based points (ds9 ``segment``; ds9 has no ``polyline``)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    pts = ",".join(_xy(a, b) for a, b in zip(x[ok], y[ok], strict=True))
    return f"segment({pts})" + _props(color, text, tag, dash, width)


def curve_lines(xs: np.ndarray, step: int = 16, color: str | None = None, tag: str | None = None,
                dash: bool = False, labels: Sequence[str] | None = None, width: int | None = None) -> list[str]:
    """``segment`` lines for curves ``x(row)`` given as ``(n, ny)`` arrays (column vs row)."""
    xs = _orders_first(xs)
    rows = _sample_rows(xs.shape[1], step)
    out = []
    for k in range(xs.shape[0]):
        out.append(segment_line(xs[k, rows], rows, color=color, tag=tag, dash=dash, width=width,
                                text=None if labels is None else labels[k]))
    return out


def order_regions(left: np.ndarray, right: np.ndarray, step: int = 16, color: str = "green") -> str:
    """ds9 region text outlining each order between its left and right edge traces.

    ``left``/``right``: edge x positions (0-based columns) for every detector row, shape
    ``(ny, norders)`` or ``(norders, ny)``. One closed polygon per order: down the left edge,
    up the right edge, in 1-based image coordinates.
    """
    left = _orders_first(left)
    right = _orders_first(right)
    rows = _sample_rows(left.shape[1], step)
    lines = []
    for k in range(left.shape[0]):
        pts = [(left[k, r], r) for r in rows] + [(right[k, r], r) for r in rows[::-1]]
        lines.append("polygon(" + ",".join(_xy(x, y) for x, y in pts) + f") # text={{{k}}}")
    return region_text(lines, color)


def edge_regions(left: np.ndarray, right: np.ndarray, orders: Sequence[int] | None = None, step: int = 16,
                 left_color: str = "green", right_color: str = "red", label_row: float | None = None) -> str:
    """Order edges as curves (``fire_traceorders /CHK``; IDL burned them into the image).

    Left edges green, right edges red (tags ``left``/``right``); with ``orders`` each order is
    labelled with its number above the top of the slit (``label_row``, default the last row).
    """
    left = _orders_first(left)
    right = _orders_first(right)
    ny = left.shape[1]
    lines = curve_lines(left, step, left_color, "left") + curve_lines(right, step, right_color, "right")
    if orders is not None:
        r = ny - 1 if label_row is None else int(label_row)
        r = min(max(r, 0), ny - 1)
        for k, o in enumerate(orders):
            lines.append(f"# text({_xy((left[k, r] + right[k, r]) / 2.0, r + 12)}) text={{{int(o)}}} "
                         f"color=yellow tag={{order}}")
    return region_text(lines)


def trace_regions(traces: np.ndarray, apers: np.ndarray | None = None, labels: Sequence[str] | None = None,
                  step: int = 16, color: str = "cyan", aper_color: str = "yellow") -> str:
    """Object traces (solid) and boxcar aperture limits (dashed) as ds9 curves.

    ``traces``: ``(nobj*norders, ny)`` column of the object centre per row (``objstr.TRACE``);
    ``apers``: ``(n, 2)`` lower/upper aperture radius (``objstr.APER``) or ``(n,)``.
    """
    traces = _orders_first(traces)
    lines = curve_lines(traces, step, color, "trace", labels=None)
    if apers is not None and np.any(np.asarray(apers, dtype=float) != 0):
        ap = np.asarray(apers, dtype=float)
        if ap.ndim == 0:
            ap = np.full((traces.shape[0], 2), float(ap))
        elif ap.ndim == 1:
            ap = np.repeat(ap[:, None], 2, axis=1)
        lines += curve_lines(traces - ap[:, :1], step, aper_color, "aperture", dash=True)
        lines += curve_lines(traces + ap[:, 1:2], step, aper_color, "aperture", dash=True)
    if labels is not None:
        ny = traces.shape[1]
        for k, lab in enumerate(labels):
            lines.append(f"# text({_xy(traces[k, ny // 2], ny // 2)}) text={{{lab}}} color={color} tag={{label}}")
    return region_text(lines, color)


def objstr_regions(objstr, ny: int | None = None, step: int = 16) -> str:
    """:func:`trace_regions` for an ``objstr`` record array (fields TRACE, APER, OBJ_ID, ORDER)."""
    tr = np.asarray(objstr["TRACE"], dtype=float)
    if ny is not None:
        tr = tr[:, :ny]
    ap = np.asarray(objstr["APER"], dtype=float) if "APER" in objstr.dtype.names else None
    labels = None
    if "OBJ_ID" in objstr.dtype.names and "ORDER" in objstr.dtype.names:
        labels = [f"{str(o).strip()}{31 - int(k)}" for o, k in zip(objstr["OBJ_ID"], objstr["ORDER"], strict=True)]
    return trace_regions(tr, ap, labels, step=step)


def tilt_regions(xfit: np.ndarray, xpos: np.ndarray | None = None, color: str = "green",
                 pos_color: str = "red") -> str:
    """Arc-line tilt fits on a rectified order (``fire_wavepix`` "traces" check).

    The rectified image is numpy ``(ns, ny)`` (rows = slit position ``s``, columns = spectral
    pixel), as IDL ``arc_rect[ny, ns]`` was shown by ``xatv``. ``xfit``/``xpos``: ``(ns, nlines)``
    spectral position of each line at each slit position (fit and measured).
    """
    xfit = np.asarray(xfit, dtype=float)
    s = np.arange(xfit.shape[0])
    lines = [segment_line(xfit[:, g], s, color=color, tag="tilt") for g in range(xfit.shape[1])]
    if xpos is not None:
        xpos = np.asarray(xpos, dtype=float)
        for g in range(xpos.shape[1]):
            for j in range(0, xpos.shape[0], max(xpos.shape[0] // 8, 1)):
                lines.append(f"point({_xy(xpos[j, g], j)}) # point=x 5 color={pos_color} tag={{tiltpos}}")
    return region_text(lines, color)


def point_regions(x: Sequence[float], y: Sequence[float], color: str = "red", shape: str = "x",
                  tag: str | None = None) -> str:
    """ds9 point regions at 0-based numpy-convention positions ``(x=column, y=row)``."""
    lines = [f"point({_xy(xi, yi)})" + _props(tag=tag, extra=f"point={shape}")
             for xi, yi in zip(x, y, strict=True)]
    return region_text(lines, color)


def seed_regions(xleft: Sequence[float] | None, xright: Sequence[float] | None, row: float,
                 halfheight: float = 40.0) -> str:
    """Edge seeds of ``fire_traceorders`` at the reference row: ``line`` regions tagged
    ``left`` (green) / ``right`` (red), which the user may move, delete or add in ds9."""
    lines = []
    for xs, color, tag in ((xleft, "green", "left"), (xright, "red", "right")):
        for x in ([] if xs is None else xs):
            lines.append(f"line({_xy(x, row - halfheight)},{_xy(x, row + halfheight)}) # line=0 0 "
                         f"color={color} width=2 tag={{{tag}}}")
    return region_text(lines)


# ----------------------------------------------------------------- region parsing (pure)
@dataclass
class Region:
    """One ds9 region read back with :func:`parse_regions` (image coordinates, 1-based)."""
    shape: str
    coords: list[float]
    props: dict = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)

    @property
    def color(self) -> str:
        return self.props.get("color", self.props.get("_global_color", "green"))

    @property
    def text(self) -> str:
        return self.props.get("text", "")

    def center(self) -> tuple[float, float]:
        """0-based numpy ``(x, y)`` of the region's centre (mean of a line's/polygon's vertices)."""
        c = np.asarray(self.coords, dtype=float)
        if self.shape in ("line", "polygon", "segment", "projection", "ruler") and c.size >= 4:
            n = (c.size // 2) * 2
            xy = c[:n].reshape(-1, 2)
            return float(xy[:, 0].mean() - 1), float(xy[:, 1].mean() - 1)
        return float(c[0] - 1), float(c[1] - 1)

    def vertices(self) -> np.ndarray:
        """0-based ``(n, 2)`` vertices for line/polygon/segment shapes."""
        c = np.asarray(self.coords, dtype=float)
        n = (c.size // 2) * 2
        return c[:n].reshape(-1, 2) - 1.0


_SHAPE_RE = re.compile(r"^\s*(#\s*)?([+-]?)([a-z]+)\s*\(([^)]*)\)\s*(.*)$", re.IGNORECASE)
_PROP_RE = re.compile(r"(\w+)\s*=\s*(\{[^}]*\}|\"[^\"]*\"|'[^']*'|[^\s]+)")
_SKIP_SHAPES = {"global"}


def _num(s: str) -> float | None:
    s = s.strip().rstrip('"').rstrip("'")
    try:
        return float(s)
    except ValueError:
        return None


def parse_regions(text: str) -> list[Region]:
    """Parse ds9 region text (``xpaget <t> regions -format ds9 -system image``).

    Handles the ``# segment(...)``/``# text(...)`` comment form ds9 uses for its own shapes,
    ``key=value``/``key={value}`` properties (``tag`` may repeat) and the ``global`` colour.
    Non-numeric coordinates (sexagesimal) are dropped; ask for ``-system image``.
    """
    out: list[Region] = []
    gcolor = "green"
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("global"):
            m = re.search(r"\bcolor=(\S+)", line)
            if m:
                gcolor = m.group(1)
            continue
        m = _SHAPE_RE.match(line)
        if not m:
            continue
        shape = m.group(3).lower()
        if shape in _SKIP_SHAPES:
            continue
        coords = [v for v in (_num(c) for c in m.group(4).split(",")) if v is not None]
        props: dict = {"_global_color": gcolor}
        tags: list[str] = []
        comment = (m.group(5) or "").lstrip("#")
        for k, v in _PROP_RE.findall(comment):
            v = v[1:-1] if v[:1] in "{\"'" else v
            if k == "tag":
                tags.append(v)
            else:
                props[k] = v
        out.append(Region(shape, coords, props, tags))
    return out


def parse_crosshair(text: str) -> tuple[float, float] | None:
    """``xpaget <t> crosshair image`` -> 0-based numpy ``(x, y)``."""
    vals = [_num(v) for v in text.split()]
    vals = [v for v in vals if v is not None]
    return (vals[0] - 1, vals[1] - 1) if len(vals) >= 2 else None


def parse_imexam(text: str) -> tuple[str, float, float] | None:
    """``xpaget <t> imexam key coordinate image`` (``"k 123 456"``) -> ``(key, x, y)`` 0-based."""
    parts = text.split()
    if len(parts) < 3:
        return None
    x, y = _num(parts[1]), _num(parts[2])
    if x is None or y is None:
        return None
    return parts[0], x - 1, y - 1


# ----------------------------------------------------------------- interface
@dataclass
class Shown:
    """Record of one display call (used by :class:`NullDisplay` and for tests)."""
    kind: str
    title: str = ""
    shape: tuple = ()
    info: dict = field(default_factory=dict)


class Display:
    """Abstract display. Subclasses implement the primitives; the ``*_chk`` adapters below map
    the science-module callbacks (IDL ``xatv`` calls) onto them and work with any backend."""

    name = "abstract"
    interactive = False

    def available(self) -> bool:
        return False

    # --- primitives ------------------------------------------------------------
    def show_image(self, image: np.ndarray, title: str = "", limits: tuple[float, float] | None = None,
                   mode: str | None = "zscale", frame: int | None = None, new_frame: bool = False) -> None:
        raise NotImplementedError

    def show_file(self, path: str, title: str = "", frame: int | None = None,
                  limits: tuple[float, float] | None = None, mode: str | None = None) -> None:
        raise NotImplementedError

    def regions(self, text: str, clear: bool = True) -> None:
        raise NotImplementedError

    def get_regions(self, selected: bool = False) -> list[Region]:
        return []

    def crosshair(self) -> tuple[float, float] | None:
        return None

    def imexam(self, timeout: float | None = None) -> tuple[str, float, float] | None:
        return None

    def set_mode(self, mode: str) -> None:
        pass

    def lock_crosshair(self) -> None:
        pass

    def save_png(self, path: str) -> bool:
        return False

    def zoom(self, x: float | str = "fit", y: float | None = None) -> None:
        """``zoom to fit`` (default) or independent x/y zoom factors."""

    # --- IDL xatv equivalents (science callbacks) ---------------------------------
    def show_orders(self, image: np.ndarray, left: np.ndarray, right: np.ndarray, title: str = "order traces",
                    orders: Sequence[int] | None = None):
        """``fire_traceorders, /CHK`` (``trace.traceorders`` ``chk(image, left, right)``).

        IDL burned the edges into the image (-10000) and showed it with ``xatv, /histeq``; here the
        edges are region curves (left green, right red) and the image is shown with ``zscale``
        (ds9's ``histequ`` over min..max was nearly blank on real frames, whose few large negative
        pixels dominate the range).
        """
        self.show_image(image, title=title, mode="zscale")
        if orders is None:
            n = _orders_first(left).shape[0]
            orders = list(range(31, 31 - n, -1)) if n == 21 else None
        self.regions(edge_regions(left, right, orders=orders))

    def flat_chk(self, event: str, payload: dict) -> None:
        """``flat.makeflat``/``superflat`` ``chk(event, payload)``; only ``'display'`` events are images.

        ``fire_makeflat``: ``xatv, illumflat, min=0.5, max=1.5`` and ``xatv, flat, min=0.9, max=1.1``;
        ``fire_superflat``: ``xatv, thismask*image, min=0.9, max=1.1`` per flat frame.
        """
        if event == "display":
            self.show_image(payload["image"], title=payload.get("title", ""),
                            limits=(payload["min"], payload["max"]) if "min" in payload else None, mode=None)

    def findobj_chk(self, image: np.ndarray, objstr=None, title: str = "fire_findobj: apertures") -> None:
        """``fire_findobj`` CHK: ``xatv, tmp, min=-70, max=70`` (sky-subtracted frame, order mask
        applied, traces and aperture limits burned in at -10000 by the science code); the traces
        and apertures are drawn as regions too."""
        self.show_image(image, title=title, limits=(-70.0, 70.0), mode=None)
        if objstr is not None and len(objstr):
            self.regions(objstr_regions(objstr, ny=np.shape(image)[0]))

    def extract_chk(self, skysub: np.ndarray, resid: np.ndarray, objstr=None,
                    title: str = "fire_echextobj") -> None:
        """``fire_echextobj`` CHK: frame 1 ``(sci-sky)*(omask>0)`` at -50..200, frame 2 the
        residual ``(sci-sky-obj)*sqrt(modelivar)*(omask>0)`` at -6..6 (crosshairs locked)."""
        self.show_image(skysub, title=f"{title}: sky-subtracted image", limits=(-50.0, 200.0), mode=None, frame=1)
        if objstr is not None and len(objstr):
            self.regions(objstr_regions(objstr, ny=np.shape(skysub)[0]))
        self.show_image(resid, title=f"{title}: residual image", limits=(-6.0, 6.0), mode=None, frame=2)
        if objstr is not None and len(objstr):
            self.regions(objstr_regions(objstr, ny=np.shape(resid)[0]))
        self.lock_crosshair()

    def tilts_chk(self, stage: str, **info) -> bool:
        """``fire_wavepix`` check display (``tilts.wavepix`` ``chk(stage, **info)``).

        Only the ``'traces'`` stage is an image in IDL: ``xatv, waveqa, min=-100, max=200``
        (``max=1000`` for the two narrowest orders), the rectified arc of one order with the
        traced lines marked. Here: the rectified order ``rect`` (numpy ``(ns, ny)``, spectral
        along x as in IDL) with the line fits as green curves and measured positions as red x.
        Returns True when something was shown (the caller then prompts to continue).
        """
        if stage != "traces":
            return False
        islit = int(info.get("islit", 0))
        hi = 1000.0 if islit >= 19 else 200.0
        rect = info["rect"]
        self.show_image(rect, title=f"fire_wavepix: order {31 - islit} line tilts", limits=(-100.0, hi), mode=None)
        ns, nspec = np.shape(rect)
        self.zoom(900.0 / nspec, max(min(600.0 / ns, 16.0), 900.0 / nspec))   # stretch the thin order vertically
        self.regions(tilt_regions(info["xfit"], info.get("xpos")))
        return True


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

    def show_file(self, path, title="", frame=None, limits=None, mode=None):
        self.log.append(Shown("file", title or path, (), {"path": path, "frame": frame, "limits": limits}))

    def regions(self, text, clear=True):
        self.log.append(Shown("regions", "", (), {"text": text, "clear": clear}))


Runner = Callable[..., subprocess.CompletedProcess]


class XPAError(RuntimeError):
    """ds9 answered an ``xpaset`` with ``XPA$ERROR``."""


class XPADisplay(Display):
    """ds9 through the XPA command-line tools.

    ``runner`` is ``subprocess.run`` by default; tests pass a fake that records the commands
    (then the tools are called by bare name unless ``tools`` is given). ``tmpdir``: where the
    FITS files of :meth:`show_image` go (default: a private temporary directory removed by
    :meth:`close`). ``ds9``: path of the ds9 executable (default :func:`find_ds9`).
    """

    name = "ds9"
    interactive = True

    def __init__(self, target: str = DS9_TARGET, runner: Runner | None = None, timeout: float = 20.0,
                 tmpdir: str | None = None, auto_launch: bool = True, xpa_dir: str | None = None,
                 ds9: str | None = None, tools: dict[str, str] | None = None):
        self.target = target
        self.auto_launch = auto_launch
        self._ready = False
        self.runner = runner or subprocess.run
        self.timeout = timeout
        self._tmpdir = tmpdir
        self._owned_tmp = tmpdir is None
        self._count = 0
        self.env = {**os.environ, **XPA_ENV}
        if tools is None and runner is None:
            tools = find_xpa_tools(xpa_dir)
        self.tools = tools or {}
        self.ds9_path = ds9
        self.proc: subprocess.Popen | None = None
        self.last_error = ""

    # ---------------------------------------------------------------- plumbing
    def _resolve(self, cmd: list[str]) -> list[str]:
        return [self.tools.get(cmd[0], cmd[0])] + cmd[1:]

    def _run(self, cmd: list[str], data: str | bytes | None = None,
             timeout: float | None | bool = False) -> subprocess.CompletedProcess:
        if isinstance(data, str):
            data = data.encode()
        log.debug("xpa: %s", " ".join(cmd))
        return self.runner(self._resolve(cmd), input=data, capture_output=True,
                           timeout=self.timeout if timeout is False else timeout, env=self.env, check=False)

    @staticmethod
    def _text(b) -> str:
        return b.decode(errors="replace") if isinstance(b, bytes) else (b or "")

    def _check(self, r: subprocess.CompletedProcess, cmd: Sequence[str]) -> subprocess.CompletedProcess:
        err = self._text(r.stderr) + self._text(r.stdout)
        if "XPA$ERROR" in err:
            self.last_error = err.strip()
            log.warning("ds9: %s -> %s", " ".join(map(str, cmd)), self.last_error)
        return r

    def set(self, *args: str) -> subprocess.CompletedProcess:
        cmd = xpa_set_cmd(self.target, *args)
        return self._check(self._run(cmd), cmd)

    def set_stdin(self, data: str | bytes, *args: str) -> subprocess.CompletedProcess:
        cmd = xpa_set_cmd(self.target, *args, stdin=True)
        return self._check(self._run(cmd, data), cmd)

    def get(self, *args: str, timeout: float | None | bool = False) -> str:
        r = self._run(xpa_get_cmd(self.target, *args), timeout=timeout)
        return self._text(r.stdout).strip()

    def tools_installed(self) -> bool:
        if self.tools:
            return all(os.path.isfile(p) for p in self.tools.values())
        return find_xpa_tools() is not None

    def available(self) -> bool:
        """``xpaaccess <target>`` answers ``yes`` when a ds9 with that XPA name is listening."""
        try:
            r = self._run(xpa_access_cmd(self.target), timeout=5.0)
        except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired):
            return False
        return self._text(r.stdout).strip().lower().startswith("yes")

    def launch(self, ds9: str | None = None, wait: float = 30.0) -> bool:
        """Start ds9 (``ds9 -title <target>``, ``XPA_METHOD=local``) unless one is listening, and
        wait until ``xpaaccess`` answers."""
        if self.available():
            return True
        exe = find_ds9(ds9 or self.ds9_path)
        if exe is None:
            log.warning("ds9 not found (set %s, put ds9 on the PATH or install SAOImageDS9.app)", DS9_ENV)
            return False
        if not self.tools and self.runner is subprocess.run:
            log.warning("XPA tools (xpaset/xpaget/xpaaccess) not found; set %s", XPA_DIR_ENV)
            return False
        log.info("starting ds9: %s", " ".join(ds9_launch_cmd(exe, self.target)))
        self.proc = subprocess.Popen(ds9_launch_cmd(exe, self.target), env=self.env, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, start_new_session=True)
        t0 = time.monotonic()
        while time.monotonic() - t0 < wait:
            if self.available():
                self.set("width", "1000")         # room for a whole 2048x2048 frame at zoom to fit
                self.set("height", "900")
                return True
            if self.proc.poll() is not None:
                log.warning("ds9 exited during start-up (status %s)", self.proc.returncode)
                return False
            time.sleep(0.3)
        return False

    def exit(self) -> None:
        """Close the ds9 of this target (``xpaset -p <target> exit``)."""
        if self.available():
            self.set("exit")
        self._ready = False

    def tmpdir(self) -> str:
        if self._tmpdir is None:
            self._tmpdir = tempfile.mkdtemp(prefix="firehose_ds9_")
        os.makedirs(self._tmpdir, exist_ok=True)
        return self._tmpdir

    def close(self) -> None:
        if self._owned_tmp and self._tmpdir and os.path.isdir(self._tmpdir):
            shutil.rmtree(self._tmpdir, ignore_errors=True)
            self._tmpdir = None

    def write_temp(self, image: np.ndarray, title: str = "") -> str:
        """Write ``image`` (numpy ``[y, x]``, unchanged) to a FITS file in :meth:`tmpdir`.

        Files are reused cyclically (8 names), so a long session doesn't fill the disk while the
        frames ds9 still shows keep their files.
        """
        from astropy.io import fits
        self._count += 1
        path = os.path.join(self.tmpdir(), f"display_{self._count % 8:02d}.fits")
        hdu = fits.PrimaryHDU(np.asarray(image, dtype=np.float32))
        if title:
            hdu.header["OBJECT"] = title[:68]
        hdu.writeto(path, overwrite=True)
        return path

    # ---------------------------------------------------------------- interface
    def ensure(self) -> bool:
        """Before the first command: start ds9 if none is listening (``auto_launch``)."""
        if self._ready and not self.available():
            self._ready = False                       # the user closed ds9: start a new one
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

    def _after_load(self, title: str, limits, mode) -> None:
        for args in scale_args(limits, mode):
            self.set(*args)
        self.set("zoom", "to", "fit")
        if title:
            log.info("ds9: %s", title)

    def show_file(self, path, title="", frame=None, limits=None, mode=None):
        if not self.ensure():
            return
        self._select_frame(frame, False)
        self.set(LOAD_CMD, os.path.abspath(path))
        self._after_load(title, limits, mode if (limits or mode) else "zscale")

    def show_image(self, image, title="", limits=None, mode="zscale", frame=None, new_frame=False):
        if not self.ensure():
            return
        path = self.write_temp(image, title)
        self._select_frame(frame, new_frame)
        self.set(LOAD_CMD, path)
        self._after_load(title, limits, mode)

    def regions(self, text, clear=True):
        if not self.ensure():
            return
        if clear:
            self.set("regions", "delete", "all")
        self.set_stdin(text, "regions")

    def get_regions(self, selected: bool = False) -> list[Region]:
        if not self.ensure():
            return []
        args = ["regions", "-format", "ds9", "-system", "image"] + (["selected"] if selected else [])
        return parse_regions(self.get(*args))

    def crosshair(self) -> tuple[float, float] | None:
        if not self.ensure():
            return None
        return parse_crosshair(self.get("crosshair", "image"))

    def imexam(self, timeout: float | None = None) -> tuple[str, float, float] | None:
        """Wait for a key press in ds9 (``xpaget <t> imexam key coordinate image``)."""
        if not self.ensure():
            return None
        try:
            return parse_imexam(self.get("imexam", "key", "coordinate", "image", timeout=timeout))
        except subprocess.TimeoutExpired:
            return None

    def set_mode(self, mode: str) -> None:
        """ds9 edit mode: ``region``, ``crosshair``, ``none``, ..."""
        if self.ensure():
            self.set("mode", mode)

    def lock_crosshair(self) -> None:
        if self.ensure():
            self.set("lock", "crosshair", "image")
            self.set("lock", "frame", "image")

    def zoom(self, x: float | str = "fit", y: float | None = None) -> None:
        if not self.ensure():
            return
        if x == "fit":
            self.set("zoom", "to", "fit")
        else:
            self.set("zoom", "to", f"{float(x):.4g}", f"{float(y if y is not None else x):.4g}")

    def save_png(self, path: str) -> bool:
        """``xpaset -p <t> saveimage png <path>`` (what the ds9 window shows, overlays included)."""
        if not self.ensure():
            return False
        r = self.set("saveimage", "png", os.path.abspath(path))
        return r.returncode == 0 and os.path.isfile(path)


def make_display(kind: str = "auto", launch: bool = False, xpa_dir: str | None = None,
                 ds9: str | None = None) -> Display:
    """``'ds9'``: XPA backend; ``'none'``: headless; ``'auto'``: ds9 if the XPA tools and ds9 are found."""
    if kind == "none":
        return NullDisplay()
    tools = find_xpa_tools(xpa_dir)
    if kind == "ds9" or (kind == "auto" and tools is not None and find_ds9(ds9) is not None):
        d = XPADisplay(tools=tools, ds9=ds9)
        if launch:
            d.launch()
        return d
    return NullDisplay()
