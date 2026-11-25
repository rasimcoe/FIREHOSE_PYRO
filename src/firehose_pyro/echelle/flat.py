"""Pixel flat and illumination flat (IDL ``Flat/fire_makeflat.pro`` minus the tilt step).

Ports, all from the legacy FIREHOSE repo unless noted:

- ``Flat/fire_makeflat.pro`` (fire_makeflat): orchestration, final masking -> :func:`makeflat`
- ``Flat/fire_superfast_superflat.pro`` -> :func:`superfast_superflat`
- ``Flat/fire_superflat.pro`` -> :func:`superflat` (used when only one pixel-flat frame is given)
- ``Flat/fire_combine_flats.pro`` -> :func:`combine_flats`
- ``Flat/fire_scattlight.pro`` -> :func:`scattlight`
- ``Flat/fire_ordermask.pro`` -> :func:`fire_ordermask`
- xidl ``long_slits2mask``, ``long_slits2x``; idlutils ``traceset2xy``, ``xy2traceset``/``func_fit``,
  ``djs_median`` (1-D, ``boundary='reflect'``), ``djs_avsigclip`` (C ``arravsigmask.c``),
  ``djs_maskinterp``, ``djs_reject``, ``bspline_iterfit``/``bspline_bkpts``; mpfit ``gauss1``/``gauss2``;
  IDL ``convol(/edge_truncate)``.

Axis order: IDL ``img[x, y]`` is numpy ``img[y, x]``. Images here are in the processed
orientation of :func:`firehose_pyro.echelle.proc.proc`: numpy axis 0 is the spectral
direction (IDL y), axis 1 is spatial (IDL x). Trace sets are evaluated at every row
``y = 0..2047`` and give the spatial (x) position of each slit edge.

Inputs follow stage isolation: the order trace set (``Orders_XXXX.fits`` ext 1) and the
pixel image (``piximg_flats_*.fits``) come from earlier stages; small readers for them are
at the end of this module (:func:`read_orders`, :func:`read_piximg`).

Behavior kept from IDL (flagged for the owner, not "fixed"):

- ``fire_superfast_superflat(/TWEAK)`` (used for the illumination flat) moves the slit
  edges inward to where the illumination profile drops below ``tweak_level`` of its peak and, in
  IDL, *overwrites the order file*. The pixel flat is then built from the tweaked edges,
  but the final masks of both products use the *un-tweaked* edges trimmed by one pixel.
  Re-running ``fire_makeflat`` therefore tweaks an already-tweaked file (not idempotent).
  Here the tweaked trace set is returned (:attr:`MakeFlatResult.tset_tweaked`); writing it
  back is left to the caller.
- ``long_slits2x`` leaves ``ximg = 0`` for slit-mask pixels that fall outside
  ``[ceil(left), floor(right)]`` (one pixel at either edge for about half of the rows).
  Those pixels enter the illumination-profile fit at ``x = 0``. Reproduced.
- ``djs_median(boundary='reflect')`` on a 1-D vector reflects the left end but copies the
  right end unreflected. Reproduced.
- ``bspline_iterfit`` is called without ``invvar``: the rejection threshold is
  ``upper/lower`` times the standard deviation of the *data*, so in practice nothing is
  rejected. Reproduced.

- ``fire_scattlight`` fits each row of inter-order pixels with a 5-term Legendre polynomial
  and non-sticky 3-sigma rejection (``xy2traceset``). A single hot pixel between orders can
  make the first fit reject most of a row; the refit to the remaining small cluster is then
  numerically degenerate, and the column refit (rejection at +-3 e-, unit weights) spreads
  the damage over the whole model. This happens on the Jan 2019 night-1 dome flats (row
  1841, x = 1535). The outcome is solver-dependent and IDL's cannot be reproduced. Ported
  as is; flagged for the owner.

Two constants differ between the reference source (650b720) and the IDL code that made the
Jan 2019 products; the golden products are reproduced only with the second value:
``ARCHIVE_SHIFT`` (``fire_ordermask``, 34 vs 44) and ``TWEAK_LEVEL`` (0.9 vs 0.8 of the
profile peak). Both are parameters; defaults follow the source.

Known, accepted differences: IDL ``sort`` is not stable, so the order of tied ``ximg``
values (float32) before the running median is not reproducible (acts on vectors that are
subsequently Gaussian-smoothed over ~w/15 samples). Float32 sums (``moment``) are emulated
with sequential float32 accumulation, and IDL ``median(x, w, /EVEN)`` for even ``w`` is the
mean of the two middle values of ``x[i-w/2 : i+w/2-1]``; with both, the golden pixel flats
are reproduced to ~1e-6 (median per order).
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cache

import numpy as np
from astropy.io import fits
from scipy import ndimage

from firehose_pyro.echelle.proc import gain_and_rnoise, proc
from firehose_pyro.paths import data_path
from firehose_pyro.pypeit_adapter import BSpline

log = logging.getLogger(__name__)

NORDERS = 21
ORDER_VEC = np.arange(31, 10, -1)        # reverse(dindgen(21) + 11): slit k <-> order 31 - k
SATURATION_DN = 6.0e4                    # fitpix: abs(image/gain) LE 6.0d4
Callback = Callable[[str, dict], None]   # optional CHK hook: (event, payload)


# --------------------------------------------------------------------------------------
# Trace sets (idlutils traceset2xy) and the slit-mask helpers (xidl long_slits2*)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TraceSet:
    """Two-sided slit trace set ``tset_slits`` (IDL 2-element struct array).

    ``coeff[side, slit, k]`` is IDL ``tset_slits[side].COEFF[k, slit]`` (side 0 = left edge).
    ``xmin``/``xmax`` are float32 as in the FITS file; ``dims`` is IDL ``DIMS`` = (nx, ny).
    """
    coeff: np.ndarray
    xmin: float = 0.0
    xmax: float = 2047.0
    func: str = "legendre"
    dims: tuple[int, int] = (2048, 2048)

    @property
    def nslit(self) -> int:
        return self.coeff.shape[1]

    def shifted(self, left: float | np.ndarray = 0.0, right: float | np.ndarray = 0.0) -> TraceSet:
        """Copy with ``left``/``right`` added to the constant coefficient of each side."""
        c = self.coeff.copy()
        c[0, :, 0] += left
        c[1, :, 0] += right
        return replace(self, coeff=c)


def _flegendre32(x: np.ndarray, m: int) -> np.ndarray:
    """Legendre basis ``[len(x), m]`` by the standard recurrence, in float32 like IDL ``flegendre``."""
    x = x.astype(np.float32)
    leg = np.empty((x.size, m), dtype=np.float32)
    leg[:, 0] = 1.0
    if m > 1:
        leg[:, 1] = x
    for j in range(2, m):
        leg[:, j] = (np.float32(2 * j - 1) * x * leg[:, j - 1] - np.float32(j - 1) * leg[:, j - 2]) / np.float32(j)
    return leg


def traceset2xy(tset: TraceSet, side: int) -> np.ndarray:
    """idlutils ``traceset2xy`` for one side: x position ``[ny, nslit]`` (float32) at rows 0..ny-1.

    As in IDL, ``xpos``, the normalized coordinate and the Legendre basis are float32 and the
    double-precision result is stored back into a float32 array.
    """
    if tset.func != "legendre":
        raise NotImplementedError(f"trace function {tset.func!r}")
    xmin, xmax = np.float32(tset.xmin), np.float32(tset.xmax)
    ny = int(xmax - xmin + 1)
    xpos = np.arange(ny, dtype=np.float32) + xmin
    xmid = np.float32(0.5) * (xmin + xmax)
    xvec = np.float32(2.0) * (xpos - xmid) / (xmax - xmin)
    leg = _flegendre32(xvec, tset.coeff.shape[2]).astype(np.float64)
    return (leg @ tset.coeff[side].T).astype(np.float32)


def _idl_round(x: np.ndarray) -> np.ndarray:
    """IDL ``round``: half away from zero."""
    return (np.sign(x) * np.floor(np.abs(x) + 0.5)).astype(np.int64)


def slits2mask(tset: TraceSet, xshift: float = 0.0) -> np.ndarray:
    """xidl ``long_slits2mask``: image of slit numbers (1-based, 0 = no slit), int16 ``[ny, nx]``."""
    if xshift:
        tset = tset.shifted(xshift, xshift)
    nx, ny = tset.dims
    xx1, xx2 = traceset2xy(tset, 0), traceset2xy(tset, 1)
    mask = np.zeros((ny, nx), dtype=np.int16)
    cols = np.arange(nx)[None, :]
    for islit in range(tset.nslit):           # later slits overwrite earlier ones, as in IDL
        x1 = np.maximum(_idl_round(xx1[:, islit]), 0)[:, None]
        x2 = np.minimum(_idl_round(xx2[:, islit]), nx - 1)[:, None]
        mask[(cols >= x1) & (cols <= x2)] = islit + 1
    return mask


def slits2x(tset: TraceSet, tol_edg: float | Sequence[float] = 3) -> tuple[np.ndarray, np.ndarray]:
    """xidl ``long_slits2x``: fractional slit position ``ximg`` (float32) and ``edgmask`` (bool).

    ``ximg`` is set only on ``ceil(left) <= x <= floor(right)``; ``edgmask`` flags slit-mask
    pixels closer than ``tol_edg`` pixels to either edge (including the pixels left at
    ``ximg = 0``).
    """
    tol = np.broadcast_to(np.asarray(tol_edg, dtype=float), (2,))
    nx, ny = tset.dims
    xx1, xx2 = traceset2xy(tset, 0), traceset2xy(tset, 1)
    ximg = np.zeros((ny, nx), dtype=np.float32)
    pixleft = np.zeros((ny, nx), dtype=np.float32)
    pixright = np.zeros((ny, nx), dtype=np.float32)
    colf = np.arange(nx, dtype=np.float32)[None, :]
    for islit in range(tset.nslit):
        x1, x2 = xx1[:, islit:islit + 1], xx2[:, islit:islit + 1]
        xsize = x2 - x1
        if np.any(xsize <= 0):
            raise ValueError(f"long_slits2x: slit {islit + 1} has non-positive width")
        ix1 = np.minimum(np.maximum(np.ceil(x1), 0), nx - 1)
        ix2 = np.maximum(np.minimum(np.floor(x2), nx - 1), 0)
        sel = (colf >= ix1) & (colf <= ix2)
        left = np.broadcast_to(colf - x1, sel.shape)
        ximg[sel] = (left / xsize)[sel]
        pixleft[sel] = left[sel]
        pixright[sel] = np.broadcast_to(x2 - colf, sel.shape)[sel]
    slitmask = slits2mask(tset)
    edgmask = (slitmask > 0) & ((pixleft < tol[0]) | (pixright < tol[1]))
    return ximg, edgmask


ARCHIVE_SHIFT = 34   # fire_ordermask.pro @ 650b720; the Jan 2019 golden products need 44 (see module doc)
TWEAK_LEVEL = 0.9    # superflat /TWEAK threshold @ 650b720; the Jan 2019 golden products need 0.8


@cache
def _archive_wave(shift: int = ARCHIVE_SHIFT) -> np.ndarray:
    """``shift(10^fire_wvmap_archive, shift, 0)`` as numpy ``[y, x]`` (shift along IDL x)."""
    arc = fits.getdata(data_path("calib/fire_wvmap_archive.fits.gz")).astype(np.float64)
    out = np.roll(10.0 ** arc, shift, axis=1)
    out.flags.writeable = False
    return out


def fire_ordermask(tset: TraceSet, fsr: bool = True, cryo_factor: float = 0.9875, width: float = 0.8,
                   left_pad: float = 0.0, right_pad: float = 0.0, archive_shift: int = ARCHIVE_SHIFT) -> np.ndarray:
    """Port of ``Flat/fire_ordermask.pro``: order-number image (int16, 0 = no order).

    With ``fsr`` each order is cut to the rows whose archived wavelength along the slit
    center lies within ``width`` free spectral ranges of the (cryo-corrected) blaze
    wavelength. Hard-wired cuts on orders 29 and 30 follow IDL. ``archive_shift`` is the
    x shift (pixels) applied to the archived wavelength map (IDL: 34 in the current source,
    44 in a commented-out line; the Jan 2019 reduction used 44).
    """
    nx, ny = tset.dims
    tmp = tset.shifted(-left_pad, right_pad) if (left_pad or right_pad) else tset
    om = slits2mask(tmp).astype(np.int16)
    om[om > 0] = 32 - om[om > 0]
    yarr = np.broadcast_to(np.arange(ny, dtype=np.float32)[:, None], (ny, nx))
    if fsr:
        arc = _archive_wave(int(archive_shift))
        lpm = np.float32(54.49) / np.float32(1000.0)
        blaze = np.float32(46.0) * np.float32(3.14159) / np.float32(180.0)
        orders = np.arange(11, 32)
        lam0 = (np.float32(2) / lpm * np.sin(blaze)) / orders.astype(np.float32) * np.float32(10000.0)
        lam0 = (lam0 * np.float32(cryo_factor)).astype(np.float32)
        fsr_ = (lam0 / orders.astype(np.float32)).astype(np.float32)
        mid = (traceset2xy(tset, 0) + traceset2xy(tset, 1)) / np.float32(2.0)
        rows = np.arange(ny)
        for ord_ in orders:
            lam_min = np.float32(lam0[ord_ - 11] - np.float32(width) * fsr_[ord_ - 11])
            lam_max = np.float32(lam0[ord_ - 11] + np.float32(width) * fsr_[ord_ - 11])
            xi = np.clip(np.trunc(mid[:, 31 - ord_]).astype(np.int64), 0, nx - 1)  # IDL float subscript
            waves = arc[rows, xi]
            gd = np.nonzero((waves > lam_min) & (waves < lam_max))[0]
            if gd.size == 0:
                raise RuntimeError(f"fire_ordermask: mask error for order {ord_}")
            om[(om == ord_) & ((yarr > gd.max()) | (yarr < gd.min()))] = 0
    else:
        om[(om == 31) & ~(yarr > 660.0)] = 0
    om[(om == 30) & ~(yarr > 317.0)] = 0
    om[(om == 29) & ~(yarr > 49.0)] = 0
    return om


# --------------------------------------------------------------------------------------
# idlutils numerics
# --------------------------------------------------------------------------------------
def djs_median_reflect(arr: np.ndarray, width: int) -> np.ndarray:
    """idlutils ``djs_median(arr, width=width, boundary='reflect')`` for a 1-D vector.

    IDL pads with ``ceil(width/2)`` values: the reversed first values on the left and the
    last values *in their original order* on the right (an idlutils quirk), then runs
    ``median(pad, width, /even)``.
    """
    a = np.asarray(arr)
    n = a.size
    width = int(width)
    if width <= 1 or n == 1:
        return a.copy()
    pad = int(np.ceil(width / 2.0))
    if pad > n:
        raise ValueError("djs_median: width larger than twice the vector length")
    big = np.concatenate([a[:pad][::-1], a, a[n - pad:]])
    if width % 2:
        med = ndimage.median_filter(big, size=width, mode="nearest")
    else:
        # IDL median(x, w, /EVEN) for even w: mean of the two middle values of x[i-w/2 : i+w/2-1]
        # (verified against the golden pixel flats: orders with even widths match to 1e-6 only so).
        h = width // 2
        lo = ndimage.rank_filter(big, h - 1, size=width, mode="nearest")
        hi = ndimage.rank_filter(big, h, size=width, mode="nearest")
        med = ((lo.astype(np.float64) + hi) / 2.0).astype(big.dtype)
    return med[pad:pad + n]


def gauss1_kernel(sigma: int) -> np.ndarray:
    """``gauss1(dindgen(2*nhalf+1)-nhalf, [0, sigma, 1])`` with ``nhalf = 4*sigma`` (area-1 Gaussian)."""
    nhalf = int(sigma) * 4
    x = np.arange(2 * nhalf + 1, dtype=np.float64) - nhalf
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (x / max(abs(float(sigma)), 1e-20)) ** 2
        m = u < 26.0 ** 2
        return (1.0 / (np.sqrt(2.0 * np.pi) * sigma)) * m * np.exp(-0.5 * u * m)


def convol_edge_truncate(arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """IDL ``convol(arr, kernel, /edge_truncate)`` (no normalization; result in ``arr``'s dtype)."""
    out = ndimage.correlate(arr.astype(np.float64), np.asarray(kernel, dtype=np.float64), mode="nearest")
    return out.astype(arr.dtype)


def _smooth_median(values: np.ndarray, width: int) -> np.ndarray:
    """Running median, then Gaussian smoothing with sigma = width/15 (shared by both fits)."""
    med = djs_median_reflect(values, width)
    sig = int(width) // 15
    if sig == 0:
        # IDL: gauss1 with sigma=0 gives an infinite kernel and a non-finite spectrum.
        log.warning("median width %d gives a zero-width smoothing kernel (IDL returns non-finite)", width)
    return convol_edge_truncate(med, gauss1_kernel(sig))


def avsigclip(stack: np.ndarray, sigrej: float, maxiter: int = 10, inmask: np.ndarray | None = None) -> np.ndarray:
    """idlutils ``djs_avsigclip(stack, 1st numpy axis, inmask=, outmask=)`` (C ``arravsigmask.c``).

    ``stack`` is ``[nimg, ...]``; ``inmask`` is True for *bad* values. Each iteration
    restarts from ``inmask`` and rejects values with ``|v - mean| >= sigrej * sdev`` (only if
    sdev > 0). If every value is masked, the plain mean of all values is returned.
    Accumulation is float64 here (float32 in C).
    """
    data = np.asarray(stack, dtype=np.float64)
    nimg = data.shape[0]
    bad_in = np.zeros(data.shape, dtype=bool) if inmask is None else np.asarray(inmask, dtype=bool)

    def mean_disp(bad):
        good = ~bad
        ngood = good.sum(axis=0)
        s = np.where(good, data, 0.0).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(ngood > 0, s / np.maximum(ngood, 1), data.mean(axis=0))
            dev2 = np.where(good, (data - mean) ** 2, 0.0).sum(axis=0)
            disp = np.where(ngood > 1, np.sqrt(dev2 / np.maximum(ngood - 1, 1)), 0.0)
            all_bad = ngood == 0
            if all_bad.any():
                disp_all = np.sqrt(((data - mean) ** 2).sum(axis=0) / max(nimg - 1, 1)) if nimg > 1 else 0.0
                disp = np.where(all_bad, disp_all, disp)
        return mean, disp

    nmask = bad_in.sum(axis=0)
    mval, mdisp = mean_disp(bad_in)
    active = np.ones(mval.shape, dtype=bool)
    for _ in range(maxiter):
        rej = (~bad_in) & (mdisp > 0) & ((data <= mval - sigrej * mdisp) | (data >= mval + sigrej * mdisp))
        bad = bad_in | rej
        nbad = nmask + rej.sum(axis=0)
        newm, newd = mean_disp(bad)
        upd = active & (nbad != nimg)
        mval = np.where(upd, newm, mval)
        mdisp = np.where(upd, newd, mdisp)
        active &= nbad != nimg
    return mval.astype(np.float32)


def _djs_reject(y, model, invvar, inmask, outmask, upper, lower, maxrej=None):
    """idlutils ``djs_reject`` with INVVAR, INMASK, UPPER, LOWER, MAXREJ (no groups, not sticky)."""
    ydiff = y - model
    chi = ydiff * np.sqrt(invvar)
    badness = np.zeros(y.shape)
    if lower:
        q = chi < -lower
        badness += np.maximum(-chi, 0) * q
    if upper:
        q = chi > upper
        badness += np.maximum(chi, 0) * q
    if inmask is not None:
        badness *= inmask
    if maxrej:
        nbad = np.count_nonzero(badness)
        if nbad > maxrej:
            isort = np.argsort(badness, kind="stable")
            badness[isort[:y.size - maxrej]] = 0
    newmask = badness == 0
    if inmask is not None:
        newmask &= inmask.astype(bool)
    qdone = bool(np.all(newmask == outmask))
    return newmask, qdone


def bspline_bkpts(x: np.ndarray, bkspace: float, nord: int = 4) -> np.ndarray:
    """idlutils ``bspline_bkpts(x, nord=, bkspace=)``: full breakpoint vector, float32 like IDL."""
    xmin, xmax = np.min(x), np.max(x)
    rng = xmax - xmin
    nbk = max(int(rng / np.float32(bkspace)) + 1, 2)
    temp = float(rng / np.float32(nbk - 1))
    bkpt = (np.arange(nbk, dtype=np.float32) * temp + xmin).astype(np.float32)
    if xmin < bkpt.min():
        bkpt[np.argmin(bkpt)] = xmin
    if xmax > bkpt.max():
        bkpt[np.argmax(bkpt)] = xmax
    space = bkpt[1] - bkpt[0]
    i = np.arange(1, nord, dtype=np.float32)
    return np.concatenate([(bkpt[0] - space * i)[::-1], bkpt, bkpt[-1] + space * i]).astype(np.float32)


def bspline_iterfit(x: np.ndarray, y: np.ndarray, bkspace: float, nord: int = 4, upper: float = 5,
                    lower: float = 5, maxiter: int = 10, maxrej: int | None = None):
    """idlutils ``bspline_iterfit`` without ``invvar`` (weights ``1/variance(y)``), via PypeIt's ``BSpline``.

    Follows the IDL loop exactly: breakpoints from :func:`bspline_bkpts`; each rejection
    pass uses the previous mask as INMASK (so rejections are permanent) and at most
    ``maxrej`` new points; fits that mask breakpoints are retried and counted.
    Returns ``(bspline, yfit)`` with ``yfit`` in the input order.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    var = np.var(y, ddof=1) if y.size > 1 else 0.0
    invvar = np.full(y.shape, 1.0 / (var if var != 0 else 1.0))
    xsort = np.argsort(x, kind="stable")
    xw, yw, iw = x[xsort], y[xsort], invvar[xsort]
    bspl = BSpline(knots=bspline_bkpts(xw, bkspace, nord).astype(np.float64), nord=nord)
    maskwork = np.ones(y.shape, dtype=bool)
    yfit = np.zeros(y.shape)
    err, qdone, iiter = 0, False, 0
    while (err != 0 or not qdone) and iiter <= maxiter:
        if maskwork.sum() <= 1:
            break
        err, yfit = bspl.fit(xw, yw, ivar=iw * maskwork)
        iiter += 1
        if err == -2:
            log.warning("bspline_iterfit: all break points lost")
            break
        if err == 0:
            maskwork, qdone = _djs_reject(yw, yfit, iw, maskwork, maskwork, upper, lower, maxrej)
    out = np.empty_like(yfit)
    out[xsort] = yfit
    return bspl, out


def bspline_valu(x: np.ndarray, bspl) -> np.ndarray:
    """idlutils ``bspline_valu``: evaluate everywhere (end polynomials extrapolate)."""
    return bspl.value(np.asarray(x, dtype=np.float64))[0]


def _interp_extrap(xg: np.ndarray, yg: np.ndarray, xb: np.ndarray) -> np.ndarray:
    """IDL ``interpol`` (linear, extrapolating from the two end points)."""
    out = np.interp(xb, xg, yg)
    lo, hi = xb < xg[0], xb > xg[-1]
    if lo.any():
        out[lo] = yg[0] + (xb[lo] - xg[0]) * (yg[1] - yg[0]) / (xg[1] - xg[0])
    if hi.any():
        out[hi] = yg[-1] + (xb[hi] - xg[-1]) * (yg[-1] - yg[-2]) / (xg[-1] - xg[-2])
    return out


def maskinterp_rows(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """idlutils ``djs_maskinterp(img, mask, iaxis=0)``: interpolate masked pixels along IDL x (numpy axis 1)."""
    out = img.copy()
    cols = np.arange(img.shape[1], dtype=np.float64)
    for iy in np.nonzero(mask.any(axis=1))[0]:
        bad = mask[iy]
        good = ~bad
        ng = good.sum()
        if ng == 0:
            continue
        if ng == 1:
            out[iy] = img[iy, good][0]
            continue
        out[iy, bad] = _interp_extrap(cols[good], img[iy, good].astype(np.float64), cols[bad])
    return out


def _legendre_fit_rows(x: np.ndarray, y: np.ndarray, w: np.ndarray, ncoeff: int, xmin: float, xmax: float,
                       upper: float, lower: float, maxiter: int = 10, float32: bool = False):
    """idlutils ``xy2traceset`` (legendre, ``djs_reject`` upper/lower) for many traces at once.

    ``x``: abscissa ``[n]`` shared by all traces; ``y``, ``w``: ``[ntrace, n]`` values and
    inverse variances. Returns ``(coeff [ntrace, ncoeff], yfit [ntrace, n])``. Iterating a
    converged trace again reproduces the same fit, so all traces run ``maxiter+1`` passes.
    """
    dt = np.float32 if float32 else np.float64
    xmid = dt(0.5) * (dt(xmin) + dt(xmax))
    xnorm = (dt(2.0) * (x.astype(dt) - xmid) / (dt(xmax) - dt(xmin))).astype(dt)
    leg = _flegendre32(xnorm, ncoeff).astype(np.float64) if float32 else _leg64(xnorm, ncoeff)
    mask = w > 0
    coeff = np.zeros((y.shape[0], ncoeff))
    yfit = np.zeros(y.shape)
    for _ in range(maxiter + 1):
        ww = w * mask
        ngood = (ww > 0).sum(axis=1)
        alpha = np.einsum("ti,ij,ik->tjk", ww, leg, leg)
        beta = np.einsum("ti,ti,ij->tj", ww, y, leg)
        full = ngood >= ncoeff
        coeff[:] = 0.0
        if full.any():
            coeff[full] = np.linalg.solve(alpha[full], beta[full][..., None])[..., 0]
        for t in np.nonzero(~full)[0]:           # func_fit edge cases: ncfit = ngood < ncoeff
            g = ngood[t]
            if g == 1:
                coeff[t, 0] = y[t, ww[t] > 0][0]
            elif g > 1:
                coeff[t, :g] = np.linalg.solve(alpha[t, :g, :g], beta[t, :g])
        if float32:
            coeff = coeff.astype(np.float32).astype(np.float64)
        yfit = coeff @ leg.T
        for t in np.nonzero(ngood == 1)[0]:
            yfit[t] = coeff[t, 0]
        chi = (y - yfit) * np.sqrt(w)
        newmask = ~((chi < -lower) | (chi > upper))
        if np.array_equal(newmask, mask):
            break
        mask = newmask
    return coeff, yfit


def _leg64(x: np.ndarray, m: int) -> np.ndarray:
    leg = np.empty((x.size, m))
    leg[:, 0] = 1.0
    if m > 1:
        leg[:, 1] = x
    for j in range(2, m):
        leg[:, j] = ((2 * j - 1) * x * leg[:, j - 1] - (j - 1) * leg[:, j - 2]) / j
    return leg


def _scatt_regions(tset: TraceSet, scatt_shift: int, left_floor: int) -> np.ndarray:
    """Inter-order mask used for scattered light (shared by fire_scattlight and the superflats).

    ``left_floor`` is 0 in ``fire_scattlight`` and 1 in the superflat routines (IDL ``>0`` / ``>1``).
    """
    s = abs(int(scatt_shift))
    scattmask = (slits2mask(tset, -s) == 0) & (slits2mask(tset, s) == 0) & (slits2mask(tset) == 0)
    xx, xx2 = traceset2xy(tset, 0), traceset2xy(tset, 1)
    nx = tset.dims[0]
    hi_left = np.trunc(np.maximum(xx[:, 0] - np.float32(25), np.float32(left_floor))).astype(int)
    lo_right = np.trunc(np.minimum(xx2[:, -1] + np.float32(55), np.float32(nx - 1))).astype(int)
    cols = np.arange(nx)[None, :]
    scattmask &= ~((cols <= hi_left[:, None]) | (cols >= lo_right[:, None]))
    return scattmask


def scattlight(image: np.ndarray, tset: TraceSet, scatt_shift: int = 10, sig_res: int = 5) -> np.ndarray:
    """Port of ``Flat/fire_scattlight.pro``: smooth 2-D scattered-light model (float32 ``[ny, nx]``).

    Inter-order pixels are fit row by row with a 5-term Legendre polynomial in x (3-sigma
    rejection, weights ``1/(3*median)``), the row fits are refit column by column with a
    5-term Legendre polynomial in y (rejection at +-3 e- absolute, unit weights, float32 as in
    IDL), the column coefficients are smoothed across x with a sigma=4 Gaussian, and the
    resulting image is convolved with a 21x21, sigma=``sig_res`` Gaussian.
    """
    ny, nx = image.shape
    scattmask = _scatt_regions(tset, scatt_shift, left_floor=0)
    img = image.astype(np.float32)
    for _ in range(2):
        img = maskinterp_rows(img, ((img < 1.0) | (img > 2e4)) & scattmask)
    xarr = np.broadcast_to(np.arange(nx)[None, :], (ny, nx))
    mask = (img > 1.0) & (img < 2e4) & (xarr > 0) & (xarr < nx - 1)
    sel = img[scattmask & mask]
    med_val = np.sort(sel)[sel.size // 2]                     # IDL median (no /EVEN)
    w = (scattmask & mask).astype(np.float64) / 3.0 / float(med_val)
    _, slitfit = _legendre_fit_rows(np.arange(nx, dtype=np.float32), img.astype(np.float64), w, 5,
                                    0.0, float(nx - 1), 3, 3)
    slitfit = slitfit.astype(np.float32)
    ycoeff, _ = _legendre_fit_rows(np.arange(ny, dtype=np.float32), slitfit.T.astype(np.float64),
                                   np.ones((nx, ny)), 5, 0.0, float(ny - 1), 3, 3, float32=True)
    kern1 = _gauss1(np.arange(41, dtype=np.float64) - 20, 4.0)        # gauss1(xkern, [0, 4.0, 1])
    smooth = ndimage.correlate1d(ycoeff, kern1, axis=0, mode="nearest")     # across x, per coeff
    ts = TraceSet(coeff=smooth[None], xmin=0.0, xmax=float(ny - 1), dims=(nx, ny))
    scattsmooth = traceset2xy(ts, 0)                         # [ny, nx] already numpy [y, x]
    r = np.arange(4 * sig_res + 1, dtype=np.float32) - (4 * sig_res + 1) // 2
    u = (r[:, None] / np.float32(sig_res)) ** 2 + (r[None, :] / np.float32(sig_res)) ** 2
    m = u < 100
    g = m * np.exp(-0.5 * u.astype(np.float64) * m)
    return convol_edge_truncate(scattsmooth, g / g.sum())


def _gauss1(x: np.ndarray, sigma: float) -> np.ndarray:
    u = (x / sigma) ** 2
    m = u < 26.0 ** 2
    return (1.0 / (np.sqrt(2.0 * np.pi) * sigma)) * m * np.exp(-0.5 * u * m)


# --------------------------------------------------------------------------------------
# Flat combination and normalization
# --------------------------------------------------------------------------------------
def _sigrej(nflat: int) -> float:
    return {1: 1.0, 2: 1.0, 3: 1.1, 4: 1.3, 5: 1.6, 6: 1.9}.get(nflat, 2.0)


def combine_flats(filenames: Sequence[str], ordermask: np.ndarray | None = None, edgmask: np.ndarray | None = None,
                  frames: Sequence[np.ndarray] | None = None, gain: float | None = None):
    """Port of ``Flat/fire_combine_flats.pro``: ``fire_proc`` each flat, ``djs_avsigclip`` them.

    Pixels outside ``ordermask`` or on ``edgmask`` are masked for every frame (so they get the
    plain mean). Returns ``(image float32, header of first file, gain of first file)``.
    ``frames``/``gain`` allow passing already-processed images (tests).
    """
    hdr = None
    if frames is None:
        procs = [proc(f) for f in filenames]
        frames = [p.flux for p in procs]
        hdr = procs[0].hdr
        gain = gain_and_rnoise(hdr)[0]
    stack = np.asarray(frames, dtype=np.float32)
    if stack.shape[0] == 1:
        return stack[0].copy(), hdr, gain
    good = np.ones(stack.shape[1:], dtype=bool)
    if ordermask is not None:
        good &= ordermask > 0
    if edgmask is not None:
        good &= ~edgmask
    inmask = np.broadcast_to(~good, stack.shape)
    return avsigclip(stack, _sigrej(stack.shape[0]), 10, inmask), hdr, gain


@dataclass
class OrderGeometry:
    """Everything the superflat routines derive from the trace set."""
    tset: TraceSet
    ordermask: np.ndarray
    ximg: np.ndarray
    edgmask: np.ndarray
    scattmask: np.ndarray

    @classmethod
    def build(cls, tset: TraceSet, tol_edg: float = 3, scatt_shift: int = 5,
              archive_shift: int = ARCHIVE_SHIFT) -> OrderGeometry:
        ximg, edgmask = slits2x(tset, tol_edg)
        return cls(tset, fire_ordermask(tset, fsr=True, archive_shift=archive_shift), ximg, edgmask,
                   _scatt_regions(tset, scatt_shift, left_floor=1))


def _scatt_amp(image: np.ndarray, model: np.ndarray, scattmask: np.ndarray) -> float:
    nx = image.shape[1]
    xarr = np.arange(nx)[None, :]
    sel = scattmask & (image > 1.0) & (image < 5e4) & (xarr > 0) & (xarr < nx - 1)
    a, m = image[sel].astype(np.float64), model[sel].astype(np.float64)
    return float(np.sum(a * m) / np.sum(m * m))


@dataclass
class OrderFit:
    """Per-order normalization products (for QA / the CHK callback)."""
    order: int
    sset_spec: object
    sset_spat: object
    xspat: np.ndarray          # sorted ximg of the spatial-fit pixels
    nrm_flat: np.ndarray       # data / mean, same order
    yfit_spat: np.ndarray
    xleft_tweak: float = -1.0
    xright_tweak: float = -1.0
    spat_raw: np.ndarray | None = None   # smoothed median profile before dividing by its mean
    spat_stat: np.ndarray | None = None  # mask of spat_raw used for the mean (0.1 < x < 0.9)


def _tweak_grid(start: float, stop: float, step: float) -> np.ndarray:
    """IDL ``FOR x = start, stop, step`` with a double loop variable and a float32 step."""
    inc = float(np.float32(step))
    vals, v = [], float(start)
    while (v >= stop) if inc < 0 else (v <= stop):
        vals.append(v)
        v += inc
    return np.array(vals)


def _normalize_orders(image: np.ndarray, geom: OrderGeometry, piximg: np.ndarray, specsamp: float, gain: float,
                      use_gain: bool, tweak: bool, chk: Callback | None, tweak_level: float = 0.9):
    """Shared per-order loop of fire_superfast_superflat / fire_superflat.

    Divides ``image`` (in place) by the spectral B-spline (vs ``piximg``) and the clipped
    spatial illumination B-spline (vs ``ximg``). Returns ``(illum_flat, tweaks, fits)``
    where ``tweaks[k] = (xleft, xright)`` (-1 when not found / not requested).
    """
    ny = image.shape[0]
    spatsamp = 0.1
    om, ximg, edg = geom.ordermask, geom.ximg, geom.edgmask
    illum = np.zeros(image.shape, dtype=np.float32)
    tweaks = np.full((NORDERS, 2), -1.0)
    fits_ = []
    sat = np.abs(image / np.float32(gain)) if use_gain else np.abs(image)
    for iorder, order in enumerate(ORDER_VEC):
        log.info("Generating flat field for order %d", order)
        inorder = om == order
        fitpix = inorder & np.isfinite(image) & (sat <= SATURATION_DN) & ~edg
        fy, fx = np.nonzero(fitpix)                       # IDL where(): row-major over [y, x]
        if fy.size < 2:                                   # IDL would crash here; skip the order
            log.warning("order %d has no usable flat pixels; skipped", order)
            fits_.append(None)
            continue
        pv = piximg[fy, fx]
        psort = np.argsort(pv, kind="stable")
        nfit = fy.size
        wspec = int(np.floor(nfit * float(specsamp) / ny + 0.5))
        normspec = _smooth_median(image[fy, fx][psort], wspec)
        sset_spec, _ = bspline_iterfit(pv[psort], normspec, bkspace=0.5, upper=5, lower=5, maxiter=20, maxrej=10)
        iy, ix = np.nonzero(inorder)
        image[iy, ix] = (image[iy, ix] / bspline_valu(piximg[iy, ix], sset_spec)).astype(np.float32)

        sat2 = np.abs(image / np.float32(gain)) if use_gain else np.abs(image)
        fitpix2 = inorder & np.isfinite(image) & (sat2 <= SATURATION_DN)
        gy, gx = np.nonzero(fitpix2)
        xv = ximg[gy, gx]
        psort2 = np.argsort(xv, kind="stable")
        xs = xv[psort2]
        wspat = int(np.floor(gy.size * spatsamp + 0.5))
        normspat = _smooth_median(image[gy, gx][psort2], wspat)
        stat = (xs > 0.1) & (xs < 0.9)
        mean = np.cumsum(normspat[stat], dtype=np.float32)[-1] / np.float32(stat.sum())  # IDL float TOTAL
        spat_raw = normspat
        normspat = (normspat / mean).astype(np.float32)
        nrm_orig = image[gy, gx][psort2] / mean
        sset_spat, yfit2 = bspline_iterfit(xs, normspat, bkspace=spatsamp / 50.0, upper=3, lower=3,
                                           maxiter=20, maxrej=10)
        normbsp = np.clip(bspline_valu(ximg[iy, ix], sset_spat), 0.5, 2.0).astype(np.float32)
        image[iy, ix] = image[iy, ix] / normbsp
        illum[iy, ix] = normbsp

        of = OrderFit(int(order), sset_spec, sset_spat, xs, nrm_orig, yfit2, spat_raw=spat_raw, spat_stat=stat)
        if tweak:
            inorm = (xs >= 0.2) & (xs <= 0.8)
            maxnorm = yfit2[inorm].max()
            for grid, col in ((_tweak_grid(0.5, 0.0, -0.005), 0), (_tweak_grid(0.5, 1.0, 0.005), 1)):
                vals = bspline_valu(grid, sset_spat)
                hit = np.nonzero(vals <= tweak_level * maxnorm)[0]
                if hit.size:
                    tweaks[iorder, col] = grid[hit[0]]
            of.xleft_tweak, of.xright_tweak = tweaks[iorder]
        fits_.append(of)
        if chk is not None:
            chk("illum_fit", {"order": int(order), "iorder": iorder, "fit": of})
    return illum, tweaks, fits_


def _apply_tweaks(tset: TraceSet, tweaks: np.ndarray) -> TraceSet:
    """Move slit edges to the tweak positions (IDL: ``COEFF[0] += xleft*dslit``, ``-= (1-xright)*dslit``)."""
    dslit = tset.coeff[1, :, 0] - tset.coeff[0, :, 0]
    c = tset.coeff.copy()
    for k in range(tset.nslit):
        xl, xr = tweaks[k]
        if xl != -1.0:
            c[0, k, 0] += xl * dslit[k]
        if xr != -1.0:
            c[1, k, 0] -= (1.0 - xr) * dslit[k]
    return replace(tset, coeff=c)


@dataclass
class SuperflatResult:
    image: np.ndarray            # normalized flat (pixel flat before fire_makeflat masking)
    illum: np.ndarray            # illumination function (0 outside the orders)
    tset_tweaked: TraceSet | None
    tweaks: np.ndarray
    fits: list


def superfast_superflat(filenames: Sequence[str], tset: TraceSet, piximg: np.ndarray, skyflat: bool = False,
                        noscat: bool = False, tweak: bool = False, tol_edg: float = 3,
                        chk: Callback | None = None, frames: Sequence[np.ndarray] | None = None,
                        gain: float | None = None, archive_shift: int = ARCHIVE_SHIFT,
                        tweak_level: float = TWEAK_LEVEL) -> SuperflatResult:
    """Port of ``Flat/fire_superfast_superflat.pro``: combine flats first, then normalize once.

    1. ``fire_combine_flats`` (sigma-clipped mean of the processed frames);
    2. scattered light: ``fire_scattlight`` template scaled to the inter-order pixels, subtracted;
    3. per order: divide by a B-spline (``bkspace=0.5`` pix) of the running-median spectrum
       vs ``piximg``, then by the clipped [0.5, 2] B-spline of the median spatial profile vs
       ``ximg`` (``bkspace = 0.002``), which is also the illumination function;
    4. ``tweak``: find where the profile drops below 90% of its peak and return the moved edges.

    ``skyflat`` selects the spectral median width (1.5 vs 5 pixels per row of the order).
    """
    scatt_shift = 5
    geom = OrderGeometry.build(tset, tol_edg, scatt_shift, archive_shift)
    specsamp = 1.5 if skyflat else 5.0
    image, _, gain = combine_flats(filenames, geom.ordermask, geom.edgmask, frames=frames, gain=gain)
    image = image.astype(np.float32)
    if not noscat:
        log.info("Fitting 2D scattered light model for flat...")
        model = scattlight(image, tset, scatt_shift=scatt_shift)
        amp = _scatt_amp(image, model, geom.scattmask)
        image = (image - np.float32(amp) * model).astype(np.float32)
    illum, tweaks, fits_ = _normalize_orders(image, geom, piximg, specsamp, gain, True, tweak, chk, tweak_level)
    tw = _apply_tweaks(tset, tweaks) if tweak else None
    return SuperflatResult(image, illum, tw, tweaks, fits_)


def superflat(filenames: Sequence[str], tset: TraceSet, piximg: np.ndarray, skyflat: bool = False,
              noscat: bool = False, tweak: bool = False, tol_edg: float = 3, chk: Callback | None = None,
              frames: Sequence[np.ndarray] | None = None, archive_shift: int = ARCHIVE_SHIFT,
              tweak_level: float = TWEAK_LEVEL) -> SuperflatResult:
    """Port of ``Flat/fire_superflat.pro``: normalize each flat separately, then combine.

    The scattered-light template comes from the first frame (amplitude refit per frame); the
    saturation cut is ``abs(image) <= 6e4`` in electrons (no gain, unlike the superfast
    version); the tweak is computed on the first frame only; normalized images and
    illumination functions are combined with ``djs_avsigclip`` when there are several frames.
    """
    scatt_shift = 5
    geom = OrderGeometry.build(tset, tol_edg, scatt_shift, archive_shift)
    specsamp = 1.5 if skyflat else 5.0
    nflat = len(frames) if frames is not None else len(filenames)
    sigrej = _sigrej(nflat)
    imgs, illums = [], []
    model = None
    tweaks0, fits0 = np.full((NORDERS, 2), -1.0), []
    for ifile in range(nflat):
        image = (frames[ifile] if frames is not None else proc(filenames[ifile]).flux).astype(np.float32).copy()
        if not noscat:
            if ifile == 0:
                model = scattlight(image, tset, scatt_shift=scatt_shift)
            image = (image - np.float32(_scatt_amp(image, model, geom.scattmask)) * model).astype(np.float32)
        illum, tweaks, fits_ = _normalize_orders(image, geom, piximg, specsamp, 1.0, False,
                                                 tweak and ifile == 0, chk, tweak_level)
        if ifile == 0:
            tweaks0, fits0 = tweaks, fits_
        imgs.append(image)
        illums.append(illum)
    if nflat > 1:
        bad = ~((geom.ordermask > 0) & ~geom.edgmask)
        image = avsigclip(np.asarray(imgs), sigrej, 10, np.broadcast_to(bad, (nflat,) + bad.shape))
        illum = avsigclip(np.asarray(illums), sigrej, 10, None)
    else:
        image, illum = imgs[0], illums[0]
    tw = _apply_tweaks(tset, tweaks0) if tweak else None
    return SuperflatResult(image, illum, tw, tweaks0, fits0)


# --------------------------------------------------------------------------------------
# fire_makeflat
# --------------------------------------------------------------------------------------
EDG_TRIM = (1, 1)


@dataclass
class MakeFlatResult:
    pixflat: np.ndarray | None
    illumflat: np.ndarray | None
    tset_tweaked: TraceSet | None
    ordermask: np.ndarray
    illum_result: SuperflatResult | None = None
    pix_result: SuperflatResult | None = None


def makeflat(flatfiles: Sequence[str] | None, illumfiles: Sequence[str] | None, tset: TraceSet,
             piximg: np.ndarray, chk: Callback | None = None, archive_shift: int = ARCHIVE_SHIFT,
             tweak_level: float = TWEAK_LEVEL,
             frames_illum: Sequence[np.ndarray] | None = None,
             frames_pix: Sequence[np.ndarray] | None = None) -> MakeFlatResult:
    """Port of ``Flat/fire_makeflat.pro`` (illumination and pixel flats; the tilt step is not here).

    ``tset`` is the order trace set as read from the order file *before* this step. As in IDL:

    - the final mask uses ``fire_ordermask`` of ``tset`` with one pixel trimmed from each edge;
    - the illumination flat comes from ``fire_superfast_superflat(/skyflat, /tweak)`` and is
      set to 1 where it is > 3, <= 0.2 or outside that mask;
    - the pixel flat is built with the *tweaked* trace set, with ``fire_superfast_superflat``
      for several frames or ``fire_superflat`` for one, and set to 1 where > 3, <= 0 or
      outside the mask.

    Either product is skipped when its file list is None (then the pixel flat uses ``tset``).
    """
    ordermask = fire_ordermask(tset.shifted(EDG_TRIM[0], -EDG_TRIM[1]), fsr=True, archive_shift=archive_shift)
    kw = {"chk": chk, "archive_shift": archive_shift}
    illumflat, tset_pix, ires, pres = None, tset, None, None
    if illumfiles:
        log.info("fire_makeflat: Generating illumination function")
        ires = superfast_superflat(illumfiles, tset, piximg, skyflat=True, tweak=True, frames=frames_illum,
                                   tweak_level=tweak_level, **kw)
        illumflat = ires.illum.copy()
        illumflat[(illumflat > 3.0) | (illumflat <= 0.2) | (ordermask == 0)] = 1.0
        tset_pix = ires.tset_tweaked
        if chk is not None:
            chk("display", {"image": illumflat, "min": 0.5, "max": 1.5, "title": "illumination flat"})
    pixflat = None
    if flatfiles:
        log.info("fire_makeflat: Generating pixel flat")
        if len(flatfiles) > 1:
            pres = superfast_superflat(flatfiles, tset_pix, piximg, frames=frames_pix, **kw)
        else:
            pres = superflat(flatfiles, tset_pix, piximg, frames=frames_pix, **kw)
        pixflat = pres.image.astype(np.float32).copy()
        pixflat[(pixflat > 3.0) | (pixflat <= 0.0) | (ordermask == 0)] = 1.0
        if chk is not None:
            chk("display", {"image": pixflat, "min": 0.9, "max": 1.1, "title": "pixel flat"})
    return MakeFlatResult(pixflat, illumflat, ires.tset_tweaked if ires else None, ordermask, ires, pres)


# --------------------------------------------------------------------------------------
# Private readers/writers for this stage (stage isolation; to be merged with io/ later)
# --------------------------------------------------------------------------------------
def read_tset(hdu) -> TraceSet:
    """Trace set from an ``Orders_XXXX.fits`` ext-1 table (IDL ``tset_slits``)."""
    d = hdu.data
    coeff = np.stack([np.asarray(d["COEFF"][i], dtype=np.float64) for i in range(2)])
    dims = tuple(int(v) for v in d["DIMS"][0]) if "DIMS" in d.columns.names else (2048, 2048)
    return TraceSet(coeff=coeff, xmin=float(np.float32(d["XMIN"][0])), xmax=float(np.float32(d["XMAX"][0])),
                    func=str(d["FUNC"][0]).strip(), dims=dims)


def read_orders(path) -> tuple[np.ndarray, TraceSet]:
    """``Orders_XXXX.fits``: (order mask int16 ``[y, x]``, trace set)."""
    with fits.open(path, memmap=False) as h:
        return np.asarray(h[0].data), read_tset(h[1])


def read_piximg(path) -> np.ndarray:
    """``piximg_flats_*.fits`` ext 0 (float64 ``[y, x]``)."""
    return np.asarray(fits.getdata(path, 0), dtype=np.float64)


def flats_header_list(frames: Sequence[str]) -> str:
    """IDL ``names_to_list``: '1003;1004;...' from file names like ``fire_1003.fits``."""
    out = []
    for f in frames:
        base = str(f).rsplit("/", 1)[-1]
        digits = "".join(ch for ch in base if ch.isdigit())
        out.append(digits[-4:] if len(digits) >= 4 else base)
    return ";".join(out)


def write_flat(path, image: np.ndarray, frames: Sequence[str], overwrite: bool = False) -> None:
    """Write a flat as IDL does (float32 primary, ``FLATS``/``NFLATS`` cards)."""
    hdu = fits.PrimaryHDU(np.asarray(image, dtype=np.float32))
    hdu.header["FLATS"] = flats_header_list(frames)
    hdu.header["NFLATS"] = len(frames)
    hdu.writeto(path, overwrite=overwrite)
