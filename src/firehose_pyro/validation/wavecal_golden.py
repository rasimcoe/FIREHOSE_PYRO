"""Helpers to run the wavelength-calibration stage on IDL golden products.

Stage isolation problem: ``fire_arc2`` builds ``piximg`` with
``fire_makescipix`` from the arc itself and never writes it. We recover it
exactly-as-IDL-saw-it (to float32 precision) by inverting the IDL
``ArcImg`` through the IDL per-order fits in ``Arc_sol_####.fits.idl``:
``ArcImg = log10(x_calcfit(piximg, fit[order]) [* gamma])``. The recovered
image carries the float32 quantization of ``log10(lambda)`` (one ulp is
~0.024 pixel), which is the dominant source of the remaining differences
between this port and IDL if used directly.

``fire_makescipix`` builds ``piximg`` per order as a 2D Legendre series in
(row, slit fraction) (xidl ``long_wpix2image`` plus a linear-in-slit-fraction
shift), so :func:`smooth_piximg` refits the recovered image with such a series
and removes the quantization: the residuals of a (4, 2) fit are already at the
quantization level (rms 0.0065 pix = ulp/sqrt(12)) with no structure.
The smoothing makes a difference at knife edges such as arc 3042 order 25,
where the B-spline breakpoint count depends on the 4th decimal of the piximg range.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits

from firehose_pyro.echelle import wavecal as wc
from firehose_pyro.echelle.arcfit import FitStr, _basis

C_KMS = wc.C_KMS


def ohcorr_gamma(ohcorr: float | None) -> float:
    if not ohcorr:
        return 1.0
    return float(np.sqrt((1 + ohcorr / C_KMS) / (1 - ohcorr / C_KMS)))


def _invert(fit: FitStr, lam: np.ndarray, y0: np.ndarray, niter: int = 40) -> np.ndarray:
    n0, n1 = fit.nrm
    c = np.asarray(fit.ffit, dtype=np.float64)
    dc = np.polynomial.chebyshev.chebder(c) if fit.func.upper() == "CHEBY" else None
    p = y0.astype(np.float64).copy()
    for _ in range(niter):
        x = 2 * (p - n0) / n1
        f = _basis(fit.func, x, len(c)) @ c - lam
        if dc is not None:
            d = np.polynomial.chebyshev.chebval(x, dc) * 2 / n1
        else:   # numerical derivative for other functions
            h = 1e-3
            d = (_basis(fit.func, 2 * (p + h - n0) / n1, len(c)) @ c - (f + lam)) / h
        p -= f / np.where(d == 0, 1.0, d)
    return p


def recover_piximg(logwave: np.ndarray, orderimg: np.ndarray, sol: wc.ArcSolution,
                   ohcorr: float | None = None) -> np.ndarray:
    """Invert an IDL ``ArcImg`` to the ``piximg`` that produced it (NaN off the orders)."""
    lam = 10.0 ** logwave.astype(np.float64) / ohcorr_gamma(ohcorr)
    pix = np.full(logwave.shape, np.nan, dtype=np.float64)
    rows = np.broadcast_to(np.arange(logwave.shape[0])[:, None], logwave.shape)
    for i, o in enumerate(sol.guess_ordr):
        m = (orderimg == o) & (logwave != 0)
        if m.any() and sol.fits[i].valid:
            pix[m] = _invert(sol.fits[i], lam[m], rows[m])
    return pix.astype(np.float32)


def slit_fraction(tset: dict) -> np.ndarray:
    """Port of xidl ``long_slits2x``: fractional position across each order (numpy ``[y, x]``)."""
    nx, ny = (int(v) for v in tset["dims"][0])
    xmin, xmax = tset["xmin"][0], tset["xmax"][0]
    xpos = np.arange(ny, dtype=np.float32) + xmin
    xvec = (np.float32(2.0) * (xpos - np.float32(0.5) * (xmin + xmax)) / (xmax - xmin)).astype(np.float32)
    leg = wc._flegendre(xvec.astype(np.float64), tset["coeff"].shape[2])
    xx1 = tset["coeff"][0] @ leg.T
    xx2 = tset["coeff"][1] @ leg.T
    ximg = np.zeros((ny, nx), np.float32)
    for s in range(xx1.shape[0]):
        a = np.clip(np.clip(np.ceil(xx1[s]).astype(int), 0, None), None, nx - 1)
        b = np.clip(np.clip(np.floor(xx2[s]).astype(int), None, nx - 1), 0, None)
        for iy in range(ny):
            if b[iy] >= a[iy]:
                ximg[iy, a[iy]:b[iy] + 1] = ((np.arange(b[iy] - a[iy] + 1, dtype=np.float32) + a[iy]
                                              - np.float32(xx1[s, iy])) / np.float32(xx2[s, iy] - xx1[s, iy]))
    return ximg


DEG_LADDER = ((3, 2), (4, 2), (3, 3), (4, 3), (5, 3), (6, 3), (8, 3), (8, 4), (10, 4))


def smooth_piximg(piximg: np.ndarray, orderimg: np.ndarray, tset: dict, deg: tuple[int, int] | None = None
                  ) -> np.ndarray:
    """Refit a recovered ``piximg`` per order with a 2D Legendre series in (row, slit fraction).

    With ``deg=None`` the lowest degree pair of :data:`DEG_LADDER` whose residual rms is within
    0.3% of the highest one is used (the number of terms in IDL's ``wset`` is not saved; ThAr
    frames need (3, 2), OH frames (4, 3)). Over-fitting matters only at the order corners, where
    the extreme values set the B-spline breakpoints in ``extract_arc_spectra``.
    """
    ximg = slit_fraction(tset)
    out = np.zeros(piximg.shape, dtype=np.float64)
    rows = np.broadcast_to(np.arange(piximg.shape[0])[:, None], piximg.shape)
    ladder = DEG_LADDER if deg is None else (deg,)
    for o in range(31, 10, -1):
        allm = orderimg == o
        m = allm & np.isfinite(piximg) & (piximg != 0)
        if m.sum() < 100:
            continue

        def design(mask, d):
            t = 2.0 * rows[mask] / (piximg.shape[0] - 1) - 1.0
            y = 2.0 * ximg[mask].astype(np.float64) - 1.0
            bt, by = wc._flegendre(t, d[0]), wc._flegendre(y, d[1])
            return (bt[:, :, None] * by[:, None, :]).reshape(t.size, -1)

        b = piximg[m].astype(np.float64)
        fits_ = []
        for d in ladder:
            A = design(m, d)
            good = np.ones(b.size, dtype=bool)
            for _ in range(5):        # reject pixels whose recovery failed (e.g. footprint edge pixels)
                c, *_ = np.linalg.lstsq(A[good], b[good], rcond=None)
                bad = np.abs(b - A @ c) > 0.1
                if np.array_equal(~bad, good):
                    break
                good = ~bad
            fits_.append((d, c, bad, float(np.std((b - A @ c)[~bad]))))
        ref = fits_[-1][3]
        d, c, bad, _ = next(f for f in fits_ if f[3] <= 1.003 * ref)
        out[allm] = design(allm, d) @ c
        # Keep the raw recovered value where the series does not describe it (a handful of
        # order-edge pixels whose slit fraction differs from long_slits2x's); those are still
        # within float32 quantization of the IDL piximg.
        idx = np.nonzero(m.ravel())[0][bad]
        out.ravel()[idx] = b[bad]
    return out


@dataclass
class GoldenArc:
    arcimg: np.ndarray       # IDL Arc####.fits ext 0 (fire_proc output)
    orderimg: np.ndarray     # fire_ordermask(tset_slits)
    piximg: np.ndarray       # recovered (and smoothed) IDL piximg; 0 where unavailable
    idl_sol: wc.ArcSolution
    idl_logwave: np.ndarray  # ArcImg####.fits.gz
    ohcorr: float | None


def load_golden_arc(redux: str | Path, name: str, ordrfil: str = "Flat/Orders_3010.fits",
                    smooth: bool = True) -> GoldenArc:
    redux = Path(redux)
    tset = wc.read_tset_slits(redux / ordrfil)
    orderimg = wc.ordermask_from_tset(tset)
    with fits.open(redux / "Arcs" / f"ArcImg{name}.fits.gz") as h:
        logwave = np.asarray(h[0].data)
        ohcorr = h[0].header.get("OHCORR")
    sol = wc.read_arc_solution(redux / "Arcs" / f"Arc_sol_{name}.fits.idl")
    pix = recover_piximg(logwave, orderimg, sol, ohcorr)
    if smooth:
        pix = smooth_piximg(pix, orderimg, tset)
    arc = fits.getdata(redux / "Arcs" / f"Arc{name}.fits", 0).astype(np.float32)
    return GoldenArc(arc, orderimg, np.nan_to_num(pix), sol, logwave, ohcorr)


def velocity_stats(logwave_a: np.ndarray, logwave_b: np.ndarray, orderimg: np.ndarray) -> dict[int, tuple]:
    """Per order: (median, 95th percentile, max) of |dv| in km/s between two log10 wavelength images."""
    out = {}
    both = (logwave_a != 0) & (logwave_b != 0) & np.isfinite(logwave_a) & np.isfinite(logwave_b)
    for o in range(31, 10, -1):
        m = (orderimg == o) & both
        if not m.any():
            continue
        dv = np.abs(10.0 ** (logwave_a[m].astype(np.float64) - logwave_b[m].astype(np.float64)) - 1.0) * C_KMS
        out[o] = (float(np.median(dv)), float(np.percentile(dv, 95)), float(dv.max()))
    return out
