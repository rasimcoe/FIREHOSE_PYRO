"""Pixel flat and illumination flat (IDL ``Flat/fire_makeflat.pro`` minus the tilt step).

Ports, all from the legacy FIREHOSE repo unless noted:

- ``Flat/fire_makeflat.pro`` (fire_makeflat): orchestration, final masking -> :func:`makeflat`
- ``Flat/fire_superfast_superflat.pro`` -> :func:`superfast_superflat`
- ``Flat/fire_superflat.pro`` -> :func:`superflat` (used when only one pixel-flat frame is given)
- ``Flat/fire_combine_flats.pro`` -> :func:`combine_flats`
- ``Flat/fire_scattlight.pro`` -> :func:`scattlight`
- ``Flat/fire_ordermask.pro`` -> :func:`fire_ordermask` (wrapper of :func:`firehose_pyro.echelle.ordermask.ordermask`)
- shared ports used here: xidl ``long_slits2mask``/``long_slits2x`` (:mod:`~firehose_pyro.echelle.ordermask`);
  idlutils ``traceset2xy`` (:mod:`~firehose_pyro.echelle.traceset`); ``djs_median`` (1-D,
  ``boundary='reflect'``), ``djs_avsigclip`` (C ``arravsigmask.c``), ``djs_maskinterp``,
  ``bspline_iterfit``/``bspline_bkpts``, IDL ``convol(/edge_truncate)`` (:mod:`~firehose_pyro.echelle._idl_numerics`).
  Local: ``xy2traceset``/``func_fit`` with upper/lower rejection for many rows at once
  (:func:`_legendre_fit_rows`), mpfit ``gauss1``/``gauss2``.

Axis order: IDL ``img[x, y]`` is numpy ``img[y, x]``. Images here are in the processed
orientation of :func:`firehose_pyro.echelle.proc.proc`: numpy axis 0 is the spectral
direction (IDL y), axis 1 is spatial (IDL x). Trace sets are evaluated at every row
``y = 0..2047`` and give the spatial (x) position of each slit edge.

Inputs follow stage isolation: the order trace set (``Orders_XXXX.fits`` ext 1) and the
pixel image (``piximg_flats_*.fits``) come from earlier stages (:func:`read_orders`, :func:`read_piximg`).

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
profile peak). Both are parameters. Owner decision 2026-11-27 (PUNCHLIST 14): ``TWEAK_LEVEL``
defaults to 0.8 (the 2019 value; the source comment also says 80%); the low-level
``archive_shift`` defaults here stay at the source's 34, while ``calibrate_night`` and the
pipeline/GUI default to ``'auto'`` (PUNCHLIST 5).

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

import numpy as np
from astropy.io import fits
from scipy import ndimage

from firehose_pyro.echelle import _idl_numerics as idl
from firehose_pyro.echelle import ordermask as _om
from firehose_pyro.echelle import traceset as _ts
from firehose_pyro.echelle.proc import gain_and_rnoise, proc
from firehose_pyro.echelle.traceset import SlitSet
from firehose_pyro.echelle.traceset import TraceSet as _TS

log = logging.getLogger(__name__)

NORDERS = 21
ORDER_VEC = np.arange(31, 10, -1)        # reverse(dindgen(21) + 11): slit k <-> order 31 - k
SATURATION_DN = 6.0e4                    # fitpix: abs(image/gain) LE 6.0d4
Callback = Callable[[str, dict], None]   # optional CHK hook: (event, payload)


# --------------------------------------------------------------------------------------
# Trace sets and slit geometry: shared implementations (traceset, ordermask, _idl_numerics)
# --------------------------------------------------------------------------------------
TraceSet = SlitSet   # two-sided ``tset_slits``: coeff[side, slit, k] (kept name for this stage's callers)
slits2mask = _om.slits2mask
slits2x = _om.slits2x


def traceset2xy(tset: SlitSet, side: int) -> np.ndarray:
    """idlutils ``traceset2xy`` for one side: x position ``[ny, nslit]`` (float32) at rows 0..ny-1."""
    return tset.side(side).eval().T


ARCHIVE_SHIFT = _om.ARCHIVE_SHIFT   # fire_ordermask.pro @ 650b720 (34); the Jan 2019 golden products need 44
TWEAK_LEVEL = 0.8    # superflat /TWEAK threshold: 2019 value and default (owner 2026-11-27); 650b720 has 0.9


def fire_ordermask(tset: SlitSet, fsr: bool = True, cryo_factor: float = 0.9875, width: float = 0.8,
                   left_pad: float = 0.0, right_pad: float = 0.0, archive_shift: int | str = ARCHIVE_SHIFT
                   ) -> np.ndarray:
    """``Flat/fire_ordermask.pro`` with ``/FSR`` by default (:func:`firehose_pyro.echelle.ordermask.ordermask`)."""
    return _om.ordermask(tset, fsr=fsr, cryo_factor=cryo_factor, width=width, left_pad=left_pad,
                         right_pad=right_pad, archive_shift=archive_shift)


# --------------------------------------------------------------------------------------
# idlutils numerics (shared implementations in _idl_numerics)
# --------------------------------------------------------------------------------------
djs_median_reflect = idl.djs_median
convol_edge_truncate = idl.convol


def gauss1_kernel(sigma: int) -> np.ndarray:
    """``gauss1(dindgen(2*nhalf+1)-nhalf, [0, sigma, 1])`` with ``nhalf = 4*sigma`` (area-1 Gaussian)."""
    nhalf = int(sigma) * 4
    x = np.arange(2 * nhalf + 1, dtype=np.float64) - nhalf
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (x / max(abs(float(sigma)), 1e-20)) ** 2
        m = u < 26.0 ** 2
        return (1.0 / (np.sqrt(2.0 * np.pi) * sigma)) * m * np.exp(-0.5 * u * m)


def _smooth_median(values: np.ndarray, width: int) -> np.ndarray:
    """Running median, then Gaussian smoothing with sigma = width/15 (shared by both fits)."""
    med = djs_median_reflect(values, width)
    sig = int(width) // 15
    if sig == 0:
        # IDL: gauss1 with sigma=0 gives an infinite kernel and a non-finite spectrum.
        log.warning("median width %d gives a zero-width smoothing kernel (IDL returns non-finite)", width)
    return convol_edge_truncate(med, gauss1_kernel(sig))


def avsigclip(stack: np.ndarray, sigrej: float, maxiter: int = 10, inmask: np.ndarray | None = None) -> np.ndarray:
    """idlutils ``djs_avsigclip(stack, 1st numpy axis, inmask=, outmask=)`` (C ``arravsigclip_mask``).

    ``inmask`` is True for *bad* values; see :func:`firehose_pyro.echelle._idl_numerics.djs_avsigclip`.
    """
    return idl.djs_avsigclip(stack, 0, sigrej=sigrej, maxiter=maxiter, inmask=inmask, outmask=True)


def bspline_bkpts(x: np.ndarray, bkspace: float, nord: int = 4) -> np.ndarray:
    """idlutils ``bspline_bkpts(x, nord=, bkspace=)``: full breakpoint vector, float32 like IDL."""
    return idl.bspline_bkpts(x, nord=nord, bkspace=bkspace)


def bspline_iterfit(x: np.ndarray, y: np.ndarray, bkspace: float, nord: int = 4, upper: float = 5,
                    lower: float = 5, maxiter: int = 10, maxrej: int | None = None):
    """idlutils ``bspline_iterfit`` without ``invvar`` (weights ``1/variance(y)``): returns ``(sset, yfit)``."""
    sset, yfit, _ = idl.bspline_iterfit(x, y, nord=nord, bkspace=bkspace, upper=upper, lower=lower,
                                        maxiter=maxiter, maxrej=maxrej)
    return sset, yfit


def bspline_valu(x: np.ndarray, bspl) -> np.ndarray:
    """idlutils ``bspline_valu``: evaluate everywhere (end polynomials extrapolate)."""
    return idl.bspline_valu(np.asarray(x, dtype=np.float64), bspl)


def maskinterp_rows(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """idlutils ``djs_maskinterp(img, mask, iaxis=0)``: interpolate masked pixels along IDL x (numpy axis 1)."""
    return idl.djs_maskinterp(img, mask, axis=1)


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
    leg = idl.flegendre(xnorm, ncoeff, dtype=dt).astype(np.float64)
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
    scattsmooth = _TS(smooth, 0.0, float(ny - 1), dims=(nx, ny)).eval().T     # one trace per column -> [y, x]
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
                      use_gain: bool, tweak: bool, chk: Callback | None, tweak_level: float = TWEAK_LEVEL):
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
            xl, xr = tweaks[iorder]
            # Deviation from IDL (PUNCHLIST 57): if the profile is already below the threshold
            # at the slit centre, IDL collapses both edges to 0.5 (zero width) and crashes or writes
            # garbage further on. Keep the untweaked edges for that order instead.
            if (xl != -1.0 and xr != -1.0 and (xr - xl) < 0.5) or xl == 0.5 or xr == 0.5:
                log.warning("fire_superfast_superflat: order %d tweak rejected (xleft=%.3f, xright=%.3f; "
                            "illumination profile < %.2f of peak near slit centre); keeping untweaked edges",
                            int(order), xl, xr, tweak_level)
                tweaks[iorder] = -1.0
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
        if chk is not None:     # IDL: xatv, thismask*image, min=0.9, max=1.1 (in-order, unmasked pixels)
            thismask = (geom.ordermask > 0) & ~geom.edgmask
            chk("display", {"image": (thismask * image).astype(np.float32), "min": 0.9, "max": 1.1,
                            "title": f"fire_superflat: normalized flat {ifile + 1} of {nflat}"})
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
# Readers/writers for this stage
# --------------------------------------------------------------------------------------
def read_tset(hdu) -> SlitSet:
    """Trace set from an ``Orders_XXXX.fits`` ext-1 table (IDL ``tset_slits``)."""
    return SlitSet.from_table(hdu.data)


def read_orders(path) -> tuple[np.ndarray, SlitSet]:
    """``Orders_XXXX.fits``: (order mask int16 ``[y, x]``, trace set)."""
    return _ts.read_orders(path)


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
