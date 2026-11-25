"""Helpers for the flat-field golden tests (Jan 2019 bundle layout)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from firehose_pyro.echelle import flat as F

# The Jan 2019 IDL run used shift 44 for the archived wavelength map in fire_ordermask
# (the 650b720 source has 34): with 44 the Orders_*.fits masks are reproduced exactly.
GOLDEN_ARCHIVE_SHIFT = 44
LEFT_PAD, RIGHT_PAD = 4.0, 2.0   # fire_traceorders defaults applied after OStr is written


def untweak(tweaked: F.TraceSet, ostr_path: str | Path) -> tuple[F.TraceSet, np.ndarray]:
    """Recover the pre-tweak trace set that ``fire_makeflat`` started from.

    IDL overwrote ``Orders_XXXX.fits`` with the tweaked edges. ``OStr_fire_XXXX.fits`` keeps the
    untweaked, unpadded coefficients in float32; we use them only to pick the tweak positions
    on IDL's loop grid, then invert the tweak exactly on the double-precision coefficients.
    Returns (pre-tweak trace set, tweaks[slit, (left, right)]).
    """
    s = fits.getdata(ostr_path, 1)
    L = s["LHC"][:, 0].astype(float) - LEFT_PAD
    R = s["RHC"][:, 0].astype(float) + RIGHT_PAD
    CL, CR = tweaked.coeff[0, :, 0], tweaked.coeff[1, :, 0]
    gl, gr = F._tweak_grid(0.5, 0.0, -0.005), F._tweak_grid(0.5, 1.0, 0.005)
    xl = gl[np.argmin(np.abs(gl[None, :] - ((CL - L) / (R - L))[:, None]), axis=1)]
    xr = gr[np.argmin(np.abs(gr[None, :] - (1 - (R - CR) / (R - L))[:, None]), axis=1)]
    d = (CR - CL) / (xr - xl)
    left = CL - xl * d
    c = tweaked.coeff.copy()
    c[0, :, 0] = left
    c[1, :, 0] = left + d
    return F.TraceSet(coeff=c, xmin=tweaked.xmin, xmax=tweaked.xmax, func=tweaked.func, dims=tweaked.dims), \
        np.stack([xl, xr], axis=1)


def frames_from_header(path: str | Path) -> list[str]:
    """Input frames of an IDL flat product (``FLATS = '1003;1004;...'``) as fire_XXXX.fits names."""
    return [f"fire_{n.strip()}.fits" for n in fits.getheader(path)["FLATS"].split(";")]


def rel_stats(mine: np.ndarray, idl: np.ndarray, ordermask: np.ndarray) -> dict[int, tuple]:
    """Per-order (npix, median, 95th percentile, max) of |mine/idl - 1| inside the order mask."""
    out = {}
    for o in np.unique(ordermask[ordermask > 0]):
        sel = ordermask == o
        r = np.abs(mine[sel].astype(np.float64) / idl[sel] - 1.0)
        out[int(o)] = (int(sel.sum()), float(np.median(r)), float(np.percentile(r, 95)), float(r.max()))
    return out
