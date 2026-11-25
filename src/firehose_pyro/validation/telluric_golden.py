"""Helpers for the telluric golden tests: locate the IDL products and recover interactive choices.

The 2019 IDL run left these traces of the user's interactive xtellcor choices:

* ``Tel_####_####_tellspec.fits`` header: the Vega velocity shift (HISTORY), the B/V
  magnitudes, the kernel's max/rms deviation, and the per-order pixel shifts chosen for the
  *first* science frame (``SHIFTnn``, index-labelled, see :func:`telluric.io.fire_readspec`);
* the science ``Obj_####.fits``: ``FLUX = FX/EXP * shifted correction``. For frames corrected
  later with ``fire_xtellcor_finish`` the user re-measured shifts in the GUI; those are not
  stored anywhere, but :func:`recover_shifts` solves for them order by order from
  ``FLUX/(FX/EXP)``.

Not recoverable: the kernel step (order, continuum regions and degree, line region), any
edited scale control points or cut regions.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from firehose_pyro.telluric import io as tio
from firehose_pyro.telluric._numerics import interpspec


@dataclass
class TellspecInfo:
    stdfile: str
    stdname: str
    bmag: float
    vmag: float
    vshift: float
    maxdev: float | None
    rmsdev: float | None
    airmass: float
    dairmass: float


def tellspec_info(path) -> TellspecInfo:
    """Parse the HISTORY/keywords of a ``*_tellspec.fits`` written by ``fire_xtellcor_writefile``."""
    tel = tio.fire_readspec(path)
    h = " ".join(str(x) for x in tel.hdr.get("HISTORY", []))
    std = re.search(r"from the spectra (\S+)\.\s", h).group(1)
    name, b, v = re.search(r"magnitudes of (\S+) are ([-\d.]+), and ([-\d.]+)", h).groups()
    vsh = float(re.search(r"Vega is ([-\d.eE+]+) km", h).group(1))
    m = re.search(r"are ([-\d.]+) % and ([-\d.]+) %", h)
    maxdev, rmsdev = (float(m.group(1)) / 100, float(m.group(2)) / 100) if m else (None, None)
    return TellspecInfo(std, name, float(b), float(v), vsh, maxdev, rmsdev, float(tel.hdr["AIRMASS"]),
                        float(tel.hdr["DAIRMASS"]))


def recover_shifts(tellspec_file, obj_file, tol: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Per-order pixel shifts that reproduce ``FLUX`` of an IDL-corrected object structure.

    For each order, minimise ``median |shifted_correction / (FLUX/(FX/EXP)) - 1|`` over the
    shift (grid -20..20 px in 0.05 steps, then a bounded refinement). Returns
    ``(shifts, residual)``; orders without usable FLUX get NaN.
    """
    from firehose_pyro.echelle import objstruct
    tel = tio.fire_readspec(tellspec_file)
    obj = tio.readspec_jjb(obj_file)
    g, _ = objstruct.read(obj_file)
    shifts = np.full(obj.norders, np.nan)
    resid = np.full(obj.norders, np.nan)
    x = np.arange(obj.spec.shape[2], dtype=np.float32)
    for i in range(obj.norders):
        f = obj.spec[i, 1]
        ok = (np.abs(f) > 0) & (g["FLUX"][i] != 0) & np.isfinite(g["FLUX"][i])
        if ok.sum() < 100:
            continue
        gn = g["FLUX"][i][ok] / f[ok]
        nf, _ = interpspec(tel.spec[i, 0], tel.spec[i, 1], obj.spec[i, 0], float32=True)

        def cost(s, nf=nf, ok=ok, gn=gn):
            y, _ = interpspec(x + np.float32(s), nf, x, float32=True)
            return float(np.median(np.abs(y[ok] / gn - 1)))

        grid = np.arange(-20, 20, 0.05)
        c = np.array([cost(s) for s in grid])
        s0 = grid[int(np.argmin(c))]
        r = minimize_scalar(cost, bounds=(s0 - 0.06, s0 + 0.06), method="bounded", options={"xatol": 1e-6})
        shifts[i], resid[i] = r.x, r.fun
        # snap to the header-style exact zero when zero is as good
        if cost(0.0) <= r.fun + 1e-12:
            shifts[i], resid[i] = 0.0, cost(0.0)
    return shifts, resid


def redux_dir() -> Path | None:
    """``<FIREHOSE_GOLDEN>/<bundle>/redux`` holding the telluric products, or None."""
    from firehose_pyro.validation.golden import golden_root
    root = golden_root()
    if root is None:
        return None
    for b in sorted(root.iterdir()):
        p = b / "redux" / "Object" / "Tel_2030_2031_tellspec.fits"
        if p.is_file():
            return b / "redux"
    return None
