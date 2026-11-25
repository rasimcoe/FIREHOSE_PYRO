"""Object finding for FIRE echelle frames.

Ports of

* ``Extract/fire_findobj.pro`` (``fire_findobj``): driver; builds the FIRE object
  structure (:mod:`firehose_pyro.echelle.objstruct`) from the finder output.
* ``Extract/fire_echjoefind.pro`` (``fire_echjoefind``): smooths the slit edges about
  a guide trace, runs ``long_objfind`` on all orders, rejects low-S/N detections,
  groups detections across orders (``spheregroup`` friends-of-friends on the offset
  from the guide trace) and extrapolates every object into the orders where it was
  not detected.
* xidl ``Spec/Longslit/pro/Extract/long_objfind.pro`` (``long_objfind``, full version:
  smashing, peak finding, FWHM estimate, ``trace_fweight``/``trace_gweight``
  iterations, hand apertures, ``STDTRACE``, sky/object masks) and its callees
  ``long_find_nminima``/``long_zfitmin`` (``General/long_find_nminima.pro``),
  ``long_slits2x`` (``Slits/long_slits2x.pro``), ``extract_asymbox2``
  (``Spec/Extraction/extract_asymbox2.pro``), idlutils ``spheregroup`` (1-D case)
  and ``mpfitpeak`` (Gaussian + constant, via MINPACK ``lmdif`` = ``scipy.optimize.leastsq``,
  the algorithm mpfit re-implements).

Axis order: images are numpy ``(ny, nx)`` = (spectral row, spatial column), i.e. IDL
``img[x, y]`` is ``img[y, x]``. Per-order vectors (slit edges, traces) are
``(norders, ny)`` (IDL ``[ny, norders]``). Slit/order index ``i`` (0..20) is physical
order ``31 - i``; ``long_objfind``'s ``SLITID`` is ``i + 1``.

How FIRE calls this (``Utils/fire_pipe.pro``): science frames ``nfind=1`` (so
``long_objfind`` keeps exactly one peak per order and no significance threshold is
applied; orders are then culled by the S/N test in ``fire_echjoefind``), tellurics
``/STD`` (aperture 20 instead of 10). ``filstd`` is never set in ``fire_pipe``, so the
guide trace is the slit centre.

Deviations / notes (behaviour kept as IDL unless stated):

* ``fire_echjoefind`` calls ``sort(uni_frac)`` on an undefined variable (result unused);
  that line would stop IDL, so the IDL that reduced the data cannot have had it. Omitted.
* ``long_objfind``: the ``/CRUDE`` and ``CLIP_SLIT`` options (unused by FIRE; ESI/LRIS)
  raise ``NotImplementedError``. The internal ``oksky`` sky-pixel selection is skipped:
  its result is overwritten before return in IDL.
* IDL's out-of-range clipping of the ``where() = -1`` subscript when no S/N pixels survive
  is reproduced (element 0 is used), see :func:`_sn_of_box`.
* Interactive modes (``/INTER`` = ``xatv_xy``; ``PROF_TABINPUT``; ``CHK`` display) are
  optional callbacks, see :func:`fire_findobj`.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import leastsq

from firehose_pyro.echelle import objstruct as OS
from firehose_pyro.echelle._idl_numerics import djs_avsigclip, djs_iterstat, trace_fweight, trace_gweight
from firehose_pyro.echelle.ordermask import ordermask as fire_ordermask
from firehose_pyro.echelle.ordermask import slits2mask
from firehose_pyro.echelle.traceset import TraceSet, xy2traceset

log = logging.getLogger(__name__)
F32 = np.float32
NORDERS = 21
ALPHABET = ["a", "b", "c", "d", "e", "f", "g", "h", "i"]


# ---------------------------------------------------------------------------
# IDL / idlutils helpers
# ---------------------------------------------------------------------------
def _idl_round(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x >= 0, np.floor(x + 0.5), np.ceil(x - 0.5)).astype(np.int64)


def _median_even(a) -> float:
    """IDL ``median(a, /even)`` (= ``djs_median(a)``): mean of the two middle values for even counts."""
    return float(np.median(np.asarray(a, dtype=np.float64)))


def _median_filter_even(a: np.ndarray, width: float) -> np.ndarray:
    """IDL ``median(a, width, /even)`` 1-D filter (``djs_median(a, width=w)`` with boundary 'none').

    ``width`` is truncated to an integer and limited to ``a.size``. Points within ``w//2`` of
    either end are unchanged. For even ``w`` the window of point ``i`` is ``i-w/2 .. i+w/2-1`` and
    the value is the mean of its two middle elements (convention verified in ``flat.py``).
    """
    a = np.asarray(a)
    n = a.size
    w = min(int(width), n)
    if n == 1 or w <= 1:
        return a.copy()
    h = w // 2
    out = a.copy()
    if w % 2:
        win = np.lib.stride_tricks.sliding_window_view(a, w)          # start i-h
        out[h:n - h] = np.sort(win, axis=1)[:, h]
    else:
        win = np.lib.stride_tricks.sliding_window_view(a, w)          # window j..j+w-1 -> centre j+h
        srt = np.sort(win, axis=1).astype(np.float64)
        med = 0.5 * (srt[:, h - 1] + srt[:, h])
        out[h:n - h] = med[:n - 2 * h].astype(a.dtype)
    return out


def _djs_median_reflect(a: np.ndarray, width: int) -> np.ndarray:
    """idlutils ``djs_median(a, width=w, boundary='reflect')`` (1-D; right pad is *not* reversed)."""
    a = np.asarray(a)
    n = a.size
    pad = int(np.ceil(width / 2.0))
    big = np.concatenate([a[:pad][::-1], a, a[n - pad:]])
    if width > 1:
        big = _median_filter_even(big, width)
    return big[pad:pad + n]


def _convol_center_truncate(a: np.ndarray, kern: np.ndarray) -> np.ndarray:
    """IDL ``convol(a, kern, /center, /edge_truncate)`` (no normalisation, no kernel flip), float32."""
    a = np.asarray(a, dtype=F32)
    k = np.asarray(kern, dtype=F32)
    h = k.size // 2
    pad = np.concatenate([np.repeat(a[:1], h), a, np.repeat(a[-1:], k.size - 1 - h)])
    out = np.zeros(a.size, dtype=F32)
    for j in range(k.size):
        out += pad[j:j + a.size] * k[j]
    return out


def _interp2(v0, v1, x0, x1, u):
    """IDL ``interpol([v0, v1], [x0, x1], u)``: the straight line through two points."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return v0 + (u - x0) * (v1 - v0) / (x1 - x0)


def extract_asymbox2(image: np.ndarray, left, right, ycen=None) -> np.ndarray:
    """Port of xidl ``extract_asymbox2`` (no weight image / model): boxcar sum between ``left`` and ``right``.

    ``image`` is numpy ``(ny, nx)``; ``left``/``right`` (and ``ycen``) have shape ``(..., npix)``
    with ``ycen`` defaulting to the index along the last axis (the detector row). Fractional
    edge pixels get partial weight exactly as in IDL. Returns an array shaped like ``left``.
    """
    img = np.asarray(image)
    ny, nx = img.shape
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if ycen is None:
        ycen = np.broadcast_to(np.arange(left.shape[-1], dtype=np.float64), left.shape)
    ycen = np.asarray(ycen, dtype=np.float64)
    maxwindow = float(np.max(right - left))
    if maxwindow <= 0:
        return left * 0.0
    tempx = int(maxwindow + 3)
    lf, rt, yc = left.ravel(), right.ravel(), ycen.ravel()
    iy = np.clip(yc, 0, ny - 1).astype(np.int64)
    yok = (yc >= 0) & (yc <= ny - 1)
    out = np.zeros(lf.size, dtype=np.float64)
    for j in range(tempx):
        spot = j + lf - 1.0
        full = np.clip(_idl_round(spot + 1) - 1, 0, nx - 1)
        fl = np.clip(full - lf, -0.5, 0.5)
        fr = np.clip(rt - full, -0.5, 0.5)
        wt = np.clip(fl + fr, 0, 1) * ((spot >= -0.5) & (spot < nx - 0.5)) * yok
        out += wt * img[iy, full]
    return out.reshape(left.shape)


def long_slits2x(tset_slits: tuple[TraceSet, TraceSet], slitid: int | None = None) -> np.ndarray:
    """Port of xidl ``long_slits2x``: fractional slit position image (0 at left edge, 1 at right), ``(ny, nx)``.

    Pixels ``ceil(left) .. floor(right)`` of each row get ``(x - left) / (right - left)``; only
    ``slitid`` (1-based) if given. Other pixels are 0.
    """
    nx, ny = tset_slits[0].dims
    xx1, xx2 = tset_slits[0].eval(), tset_slits[1].eval()
    ximg = np.zeros((ny, nx), dtype=F32)
    cols = np.arange(nx)
    doslits = [slitid] if slitid else range(1, xx1.shape[0] + 1)
    for s in doslits:
        lft, r = xx1[s - 1], xx2[s - 1]
        xsize = r - lft
        ix1 = np.minimum(np.maximum(np.ceil(lft), 0), nx - 1).astype(np.int64)
        ix2 = np.maximum(np.minimum(np.floor(r), nx - 1), 0).astype(np.int64)
        inside = (cols[None, :] >= ix1[:, None]) & (cols[None, :] <= ix2[:, None])
        val = ((cols[None, :] - lft[:, None]) / xsize[:, None]).astype(F32)
        ximg[inside] = val[inside]
    return ximg


def spheregroup_1d(x: np.ndarray, linklength: float) -> np.ndarray:
    """idlutils ``spheregroup(ra, 0*ra, link)`` for points on the equator: 1-D friends-of-friends.

    Returns group ids 0..ngroup-1, numbered by first appearance.
    """
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="stable")
    comp = np.zeros(x.size, dtype=np.int64)
    if x.size:
        comp[order] = np.concatenate([[0], np.cumsum(np.diff(x[order]) > linklength)])
    _, first = np.unique(comp, return_index=True)
    remap = {c: i for i, c in enumerate(comp[np.sort(first)])}
    return np.array([remap[c] for c in comp], dtype=np.int64)


# ---------------------------------------------------------------------------
# long_find_nminima / long_zfitmin / mpfitpeak
# ---------------------------------------------------------------------------
def _mpfitpeak_gauss_neg(x: np.ndarray, y: np.ndarray, nterms: int = 4):
    """``mpfitpeak(x, y, a, nterms=4, /gaussian, /negative)`` with mpfitpeak's own starting estimates.

    Returns ``(coeff, ok)``; ``coeff = [peak, centre, sigma, const]``.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    nx = x.size
    s = np.argsort(x, kind="stable")
    xs, ys = x[s], y[s]
    maxx, minx = xs.max(), xs.min()
    miny = ys.min()
    dx = 0.5 * np.concatenate([[xs[1] - xs[0]], xs[2:] - xs[:-2], [xs[nx - 1] - xs[nx - 2]]])
    totarea = np.sum(dx * ys)
    av = totarea / (maxx - minx)
    cent = x[np.nonzero(y == miny)[0][0]]
    peak = miny - av
    peakarea = totarea - np.sum(dx * np.minimum(ys, av))
    if peak == 0:
        peak = 0.5 * peakarea
    width = peakarea / (2 * abs(peak)) if peak != 0 else 0.0
    if width == 0 or not np.isfinite(width):
        width = np.median(dx)
    p0 = np.array([peak, cent, width, av][:nterms], dtype=np.float64)

    def model(p):
        u = ((x - p[1]) / p[2]) ** 2 if p[2] != 0 else np.full_like(x, np.inf)
        m = u < 26.0 ** 2
        f = p[3] if p.size >= 4 else 0.0
        return f + p[0] * m * np.exp(-0.5 * np.where(m, u, 0.0))

    with np.errstate(all="ignore"):
        p, _, _, _, ier = leastsq(lambda p: y - model(p), p0, ftol=1e-10, xtol=1e-10, maxfev=200 * (nterms + 1),
                                  full_output=True)
    p = np.asarray(p, dtype=np.float64)
    p[2] = abs(p[2])
    return p, ier in (1, 2, 3, 4) and np.all(np.isfinite(p))


def _long_zfitmin(yarr: np.ndarray, xguess: float, width: float) -> float:
    """Port of ``long_zfitmin`` (xvec = index, dofarr = 1): centroid of the minimum near ``xguess``."""
    yarr = np.asarray(yarr, dtype=np.float64)
    xarr = np.arange(yarr.size, dtype=np.float64)
    errcode = 0
    if not (np.any(xarr < xguess) and np.any(xarr > xguess)):
        errcode = -1
    if yarr.min() == yarr.max():
        errcode = -7
    xleft, xright = (xguess - width, xguess + width) if width else (xarr.min(), xarr.max())
    indx = np.nonzero((xarr >= xleft) & (xarr <= xright))[0]
    nthis = indx.size
    if nthis < 3 and errcode == 0:
        errcode = -2
    thisx, thisy = xarr[indx], yarr[indx]
    xbest = None
    if nthis > 3 and errcode == 0:
        coeff, ok = _mpfitpeak_gauss_neg(thisx - xguess, thisy)
        if not ok:
            errcode = -8
        xbest = coeff[1] + xguess
        if coeff[0] > 0:
            errcode = -4
    elif nthis == 3 and errcode == 0:
        m = np.stack([np.ones(3), thisx - xguess, (thisx - xguess) ** 2], axis=1)
        c = np.linalg.solve(m, thisy)
        xbest = -c[1] / (2 * c[2]) + xguess
        if c[2] < 0:
            errcode = -3
    if xbest and errcode == 0 and (xbest < xleft or xbest > xright):
        errcode = -6
    return float(xbest) if (errcode == 0 and xbest is not None) else float(xguess)


def long_find_nminima(yflux: np.ndarray, nfind: int = 1, minsep: float = 0.0, width: float = 0.0) -> np.ndarray:
    """Port of xidl ``long_find_nminima`` (index x-axis, no DOF array): up to ``nfind`` local minima.

    Peaks are centroided by :func:`_long_zfitmin`; a peak closer than ``minsep`` to one already
    found is discarded; after each peak the region within ``minsep`` (extended until the function
    rises again) is excluded from further searches.
    """
    y = np.asarray(yflux, dtype=np.float64)
    n = y.size
    if n == 1:
        return np.array([0.0])
    xvec = np.arange(n, dtype=np.float64)
    ycopy = y.copy()
    yderiv = np.concatenate([ycopy[1:] - ycopy[:-1], [0.0]])
    ydone = ycopy.max()
    xpeak: list[float] = []
    npeak = 0
    while npeak < nfind:
        imin = int(np.argmin(ycopy))
        xp = _long_zfitmin(y, xvec[imin], width)
        if not xpeak or np.min(np.abs(np.array(xpeak) - xp)) > minsep:
            xpeak.append(xp)
        npeak = len(xpeak)
        cand = np.nonzero((xvec < xvec[imin] - minsep) & (np.roll(yderiv, 1) > 0))[0]
        ix1 = cand[-1] if cand.size else 0
        cand = np.nonzero((xvec > xvec[imin] + minsep) & (yderiv < 0))[0]
        ix2 = cand[0] if cand.size else n - 1
        ycopy[ix1:ix2 + 1] = ydone
        if not np.any(ycopy < ydone):
            npeak = nfind
    return np.array(xpeak, dtype=np.float64)


# ---------------------------------------------------------------------------
# long_objfind
# ---------------------------------------------------------------------------
@dataclass
class LongObjfindResult:
    objstruct: np.ndarray | None           # long_obj_create rows (None if no objects)
    skymask: np.ndarray | None = None      # IDL skymask= output: slit pixels away from objects (ny, nx)
    objmask: np.ndarray | None = None      # IDL objmask= output (ny, nx)


def long_objfind(image: np.ndarray, tset_slits: tuple[TraceSet, TraceSet], invvar: np.ndarray | None = None,
                 fwhm: float = 3.0, nperslit: int = 10, ncoeff: int = 5, peakthresh: float = 0.0,
                 absthresh: float = 0.0, sig_thresh: float = 5.0, objthresh: float = 0.5, peak_smth: float = 5.0,
                 sky_fwhm: float | None = None, simple_sub: bool = False, stdtrace: np.ndarray | None = None,
                 islit: int | None = None, hand_x=None, hand_y=None, hand_fwhm=None, hand_minx=None,
                 hand_maxx=None, hand_sub=None, crude: bool = False, clip_slit=None, verbose: bool = False,
                 masks: bool = False) -> LongObjfindResult:
    """Port of xidl ``long_objfind``: find and trace objects in every slit.

    ``image``/``invvar`` are numpy ``(ny, nx)``. Keyword defaults follow IDL (where IDL tests
    ``keyword_set``, a 0 here means "unset"). Returns the ``long_obj_create`` structure array
    (one row per object, ``XPOS``/``YPOS`` per detector row) and, with ``masks=True``, the
    ``skymask``/``objmask`` images.
    """
    if crude or clip_slit is not None:
        raise NotImplementedError("long_objfind: /CRUDE and CLIP_SLIT are not ported (unused by FIRE)")
    image = np.asarray(image, dtype=F32)
    ny, nx = image.shape
    if invvar is None:
        invvar = 1.0 / (np.abs(image) + 100.0)
    fwhm = fwhm or 3.0
    nperslit = nperslit or 10
    ncoeff = ncoeff or 5
    sig_thresh = sig_thresh or 5.0
    objthresh = objthresh or 0.5
    peak_smth = peak_smth or 5.0
    ymid = ny // 2

    xx1, xx2 = tset_slits[0].eval(), tset_slits[1].eval()          # (nslit, ny) float32
    slitmask = slits2mask(tset_slits)
    nslit = xx1.shape[0]
    objmask = np.zeros((ny, nx), dtype=F32) if masks else None

    have_hand = hand_x is not None and np.size(hand_x) > 0
    if have_hand:
        hand_x = np.atleast_1d(np.asarray(hand_x, dtype=np.float64))
        hand_y = np.atleast_1d(np.asarray(hand_y, dtype=np.float64))
        if hand_x.size != hand_y.size:
            raise ValueError("HAND_X and HAND_Y must be set")
        nh = hand_x.size

        def _expand(v, dtype):
            if v is None or not np.any(v):
                return np.zeros(nh, dtype=dtype)
            v = np.atleast_1d(np.asarray(v, dtype=dtype))
            if v.size == 1:
                return np.repeat(v, nh)
            if v.size != nh:
                raise ValueError("invalid number of elements for a HAND_* keyword")
            return v
        hand_fwhm, hand_sub = _expand(hand_fwhm, np.float64), _expand(hand_sub, np.int64)
        hand_minx, hand_maxx = _expand(hand_minx, np.float64), _expand(hand_maxx, np.float64)
        handslits = slitmask[hand_y.astype(np.int64), hand_x.astype(np.int64)]

    ngpix = min(2 * int(np.ceil(1.5 * fwhm)) + 1, nx - 1)
    width = 3
    xg = np.arange(ngpix, dtype=F32) - F32((ngpix - 1) // 2)
    gkern = np.exp(-0.5 * (xg / F32(fwhm / 2.305)) ** 2).astype(F32)
    gkern = (gkern / np.add.reduce(gkern, dtype=F32)).astype(F32)

    slit_vec = [islit] if islit else list(range(1, nslit + 1))
    mask = (np.asarray(invvar) > 0)
    imgmask = (image * mask).astype(F32)
    pieces = []
    for slitid in slit_vec:
        thisimg = np.where(slitmask == slitid, imgmask, F32(0))
        xsize = (xx2[slitid - 1] - xx1[slitid - 1]).astype(F32)
        nsamp = int(np.ceil(_median_even(xsize)))
        step = (xsize / F32(nsamp)).astype(F32)
        left_asym = (xx1[slitid - 1][None, :] + step[None, :] * np.arange(nsamp, dtype=F32)[:, None]).astype(F32)
        right_asym = (left_asym + step[None, :]).astype(F32)
        flux_spec = extract_asymbox2(thisimg, left_asym, right_asym).astype(F32)     # (nsamp, ny)
        fluxvec = djs_avsigclip(flux_spec, 1, sigrej=4)
        if nsamp < 9.0 * fwhm or simple_sub:
            fluxsub = fluxvec - np.sort(fluxvec)[fluxvec.size // 2]
        else:
            fluxsub = fluxvec - _median_filter_even(fluxvec, peak_smth * fwhm)
            if np.count_nonzero(fluxsub == 0.0) / float(nsamp) > 0.9:
                fluxsub = fluxvec - np.sort(fluxvec)[fluxvec.size // 2]
        fluxsub = fluxsub.astype(F32)
        fluxconv = _convol_center_truncate(fluxsub, gkern)
        xcen = long_find_nminima(-fluxconv.astype(np.float64), nfind=nperslit, width=width,
                                 minsep=max(fwhm, width))
        npeak = xcen.size
        ypeak = np.interp(xcen, np.arange(nsamp), fluxconv.astype(np.float64))
        xvec = np.arange(nsamp, dtype=F32)
        imask = np.ones(nsamp, dtype=bool)
        for zz in range(npeak):
            imask[np.abs(xvec - xcen[zz]) <= fwhm] = False
        igd = np.nonzero(imask & (xvec > 3) & (xvec <= nsamp - 3))[0]
        if igd.size == 0:
            igd = np.arange(nsamp)
        _, _, skythresh = djs_iterstat(fluxconv[igd], sigrej=1.5)
        _, _, sigma = djs_iterstat(fluxconv[igd], sigrej=2.5)
        if skythresh == 0.0:
            skythresh = sigma
        if skythresh == 0.0:
            good = fluxconv > 0
            if not good.any():
                raise RuntimeError("long_objfind: This should not happen")
            _, _, skythresh = djs_iterstat(fluxconv[good], sigrej=1.5)

        keep = (xcen > nsamp * 0.03) & (xcen < nsamp * 0.97)
        npeak = int(keep.sum())
        if npeak > 0:
            xcen, ypeak = xcen[keep], ypeak[keep]
        if npeak > 1:
            threshold = sig_thresh * sigma
            if peakthresh:
                threshold = max(threshold, peakthresh * ypeak.max())
            if absthresh:
                threshold = max(threshold, absthresh)
            if verbose:
                log.info("Slitid: %d Using a threshold of %g %g", slitid, threshold, ypeak.max())
            ik = ypeak > threshold
            npeak = int(ik.sum())
            if npeak > 0:
                xcen, ypeak = xcen[ik], ypeak[ik]
        xcen, ypeak = (xcen, ypeak) if npeak > 0 else (np.zeros(0), np.zeros(0))
        handaps = np.zeros(npeak, dtype=np.int64)
        h_x, h_y, h_f, h_s, h_mn, h_mx = (np.zeros(npeak) for _ in range(6))
        if have_hand:
            ind = np.nonzero(handslits == slitid)[0]
            if ind.size:
                ximg = long_slits2x(tset_slits, slitid=slitid)
                # bilinear(ximg, hand_x, hand_y): IDL bilinear interpolation at the hand positions
                xh = np.array([_bilinear(ximg, hand_x[i], hand_y[i]) for i in ind]) * nsamp
                xcen = np.concatenate([xcen, xh])
                ypeak = np.concatenate([ypeak, np.interp(xh, np.arange(nsamp), fluxconv)])
                handaps = np.concatenate([handaps, np.ones(ind.size, dtype=np.int64)])
                h_x = np.concatenate([h_x, hand_x[ind]])
                h_y = np.concatenate([h_y, hand_y[ind]])
                h_f = np.concatenate([h_f, hand_fwhm[ind]])
                h_s = np.concatenate([h_s, hand_sub[ind]])
                h_mn = np.concatenate([h_mn, hand_minx[ind]])
                h_mx = np.concatenate([h_mx, hand_maxx[ind]])
                npeak = xcen.size
        if npeak == 0:
            continue
        o1 = OS.long_obj_create(npeak, slitid=slitid, ny=ny)
        o1["HAND_AP"], o1["HAND_X"], o1["HAND_Y"] = handaps, h_x, h_y
        o1["HAND_FWHM"], o1["HAND_SUB"], o1["HAND_MINX"], o1["HAND_MAXX"] = h_f, h_s, h_mn, h_mx
        l1, l2 = xx1[slitid - 1].astype(np.float64), xx2[slitid - 1].astype(np.float64)
        for ip in range(npeak):
            if stdtrace is not None:
                x_trace = np.interp(ymid, np.arange(stdtrace.size), stdtrace)
                shift = l1 + (xcen[ip] / nsamp) * xsize[ymid] - x_trace
                o1["XPOS"][ip] = stdtrace + shift
            else:
                rms1 = np.sqrt(np.sum((l1 - np.sum(l1) / ny) ** 2) / ny)
                rms2 = np.sqrt(np.sum((l2 - np.sum(l2) / ny) ** 2) / ny)
                if rms1 > rms2:
                    o1["XPOS"][ip] = xx1[slitid - 1] + F32(xcen[ip] / nsamp) * xsize
                else:
                    o1["XPOS"][ip] = xx2[slitid - 1] - (F32(1.0) - F32(xcen[ip] / nsamp)) * xsize
            o1["XFRACPOS"][ip] = xcen[ip] / nsamp
            o1["PEAKFLUX"][ip] = ypeak[ip]
            o1["FWHM"][ip] = _measure_fwhm(fluxconv, xcen[ip], ypeak[ip], fwhm)
        o1 = o1[np.argsort(o1["XFRACPOS"], kind="stable")]
        xtmp = (np.arange(nsamp, dtype=F32) + F32(0.5)) / F32(nsamp)
        qobj = np.zeros(nsamp, dtype=np.float64)
        for k in range(len(o1)):
            if skythresh > 0:
                o1["MASKWIDTH"][k] = 3.0 * o1["FWHM"][k] * (1.0 + 0.5 * np.log10(max(o1["PEAKFLUX"][k] / skythresh, 1)))
            else:
                o1["MASKWIDTH"][k] = 3.0 * o1["FWHM"][k]
            sep = np.abs(xtmp - o1["XFRACPOS"][k])
            close = sep <= o1["MASKWIDTH"][k] / nsamp
            qobj[close] += o1["PEAKFLUX"][k] * np.exp(np.maximum(-2.77 * (sep[close] * nsamp) ** 2
                                                                  / o1["FWHM"][k] ** 2, -9.0))
        if masks:
            ximg = long_slits2x(tset_slits, slitid=slitid)
            this = slitmask == slitid
            objmask[this] += np.interp(ximg[this], xtmp, qobj) > objthresh
        pieces.append(o1)

    if not pieces:
        log.info("long_objfind: Number of objects = 0")
        return LongObjfindResult(None, slitmask > 0 if masks else None, objmask)
    obj = np.concatenate(pieces)

    # tweak traces: flux-weighted then Gaussian-weighted centroiding, each followed by a Legendre fit
    ypos = obj["YPOS"].astype(F32)
    niter = 12
    xfit1 = obj["XPOS"].astype(np.float64)
    for i in range(1, niter + 1):
        fwhm_now = 1.3 * fwhm if i < niter // 3 else (1.1 * fwhm if i < 2 * niter // 3 else fwhm)
        xpos1, _ = trace_fweight(imgmask, xfit1.astype(F32), ypos, radius=fwhm_now)
        xpos1 = np.clip(xpos1, -0.2 * nx, 1.2 * nx)
        _, xfit1, _ = xy2traceset(ypos, xpos1, ncoeff=ncoeff, maxdev=5.0)
    xfit2 = xfit1
    for _ in range(niter):
        xpos2, _ = trace_gweight(imgmask, xfit2.astype(F32), ypos, sigma=fwhm / 2.3548)
        xpos2 = np.clip(xpos2, -0.2 * nx, 1.2 * nx)
        _, xfit2, _ = xy2traceset(ypos, xpos2, ncoeff=ncoeff, maxdev=5.0)
    _, xfit, _ = xy2traceset(ypos, xpos2, ncoeff=ncoeff, maxdev=5.0)
    obj["XPOS"] = xfit.astype(F32)

    obj = obj[obj["XPOS"].max(axis=1) > 1e-4]
    obj["OBJID"] = np.arange(len(obj)) + 1

    if have_hand:
        obj = _assign_hand_traces(obj, slitmask, xx1, xx2, stdtrace, ny)

    skymask = None
    if masks:
        skymask = slitmask > 0
        median_fwhm = _median_even(obj["FWHM"])
        cols = np.arange(nx)
        for k in range(len(obj)):
            xmin = np.minimum(np.maximum(np.floor(obj["XPOS"][k] - median_fwhm / 2.0), 0), nx - 2).astype(np.int64)
            xmax = np.maximum(np.minimum(np.ceil(obj["XPOS"][k] + median_fwhm / 2.0), nx - 1), 0).astype(np.int64)
            skymask[(cols[None, :] >= xmin[:, None]) & (cols[None, :] <= xmax[:, None])] = False
    obj["OBJID"] = np.arange(len(obj)) + 1
    log.info("long_objfind: Number of objects = %d", len(obj))
    return LongObjfindResult(obj, skymask, objmask)


def _bilinear(img, x, y):
    """IDL ``bilinear(img, x, y)`` at one point (numpy ``img[y, x]``)."""
    ny, nx = img.shape
    x0, y0 = int(np.clip(np.floor(x), 0, nx - 2)), int(np.clip(np.floor(y), 0, ny - 2))
    fx, fy = x - x0, y - y0
    return ((1 - fx) * (1 - fy) * img[y0, x0] + fx * (1 - fy) * img[y0, x0 + 1]
            + (1 - fx) * fy * img[y0 + 1, x0] + fx * fy * img[y0 + 1, x0 + 1])


def _measure_fwhm(fluxconv: np.ndarray, xc: float, yp: float, fwhm: float) -> float:
    """``long_objfind``: FWHM of a peak from the half-maximum crossings of ``fluxconv``, de-convolved."""
    fc = np.asarray(fluxconv, dtype=np.float64)
    nsamp = fc.size
    yhalf = 0.5 * yp
    x0 = int(_idl_round(xc))
    xright = 0.0
    if x0 < nsamp - 1:
        below = np.nonzero(fc[x0:] < yhalf)[0]
        if below.size:
            i2 = int(below[0])
            j0 = x0 + i2 - 1
            xright = _interp2(j0, j0 + 1, fc[j0], fc[j0 + 1], yhalf)
    xleft = 0.0
    if x0 > 0:
        below = np.nonzero(fc[:x0 + 1] < yhalf)[0]
        if below.size:
            i1 = int(below[-1])
            xleft = float(nsamp - 1) if i1 == nsamp - 1 else _interp2(i1, i1 + 1, fc[i1], fc[i1 + 1], yhalf)
    meas = 0.0
    if xleft != 0 and xright != 0:
        meas = xright - xleft
    elif xleft != 0:
        meas = 2 * (xc - xleft)
    elif xright != 0:
        meas = 2 * (xright - xc)
    return float(np.sqrt(max(meas ** 2 - fwhm ** 2, 4.0))) if meas != 0 else float(fwhm)


def _assign_hand_traces(obj, slitmask, xx1, xx2, stdtrace, ny):
    """``long_objfind``: give hand apertures the trace of the brightest object on their slit (or the slit/STDTRACE
    shape), drop regular objects within 0.6 FWHM of a hand aperture, and set hand FWHM/MASKWIDTH."""
    for slitid in range(1, int(slitmask.max()) + 1):
        hand = np.nonzero((obj["HAND_AP"] == 1) & (obj["SLITID"] == slitid))[0]
        reg = np.nonzero((obj["HAND_AP"] == 0) & (obj["SLITID"] == slitid))[0]
        if hand.size == 0:
            continue
        if reg.size:
            ib = reg[int(np.argmax(obj["PEAKFLUX"][reg]))]
            x_0 = np.interp(obj["HAND_Y"][hand], obj["YPOS"][ib], obj["XPOS"][ib])
            shift = obj["HAND_X"][hand] - x_0
            obj["XPOS"][hand] = obj["XPOS"][ib][None, :] + shift[:, None]
        else:
            if stdtrace is not None:
                x_0 = np.interp(obj["HAND_Y"][hand], np.arange(stdtrace.size), stdtrace)
                obj["XPOS"][hand] = stdtrace[None, :] + (obj["HAND_X"][hand] - x_0)[:, None]
            else:
                l1, l2 = xx1[slitid - 1].astype(np.float64), xx2[slitid - 1].astype(np.float64)
                xsize = l2 - l1
                rms1 = np.sqrt(np.sum((l1 - l1.sum() / ny) ** 2) / ny)
                rms2 = np.sqrt(np.sum((l2 - l2.sum() / ny) ** 2) / ny)
                fr = obj["XFRACPOS"][hand].astype(np.float64)
                obj["XPOS"][hand] = (l1[None, :] + fr[:, None] * xsize[None, :]) if rms1 > rms2 else \
                    (l2[None, :] - (1.0 - fr[:, None]) * xsize[None, :])
        if reg.size:
            keep = np.ones(len(obj), dtype=bool)
            reg_fwhm = obj["FWHM"][reg][0] if reg.size == 1 else np.sort(obj["FWHM"][reg])[reg.size // 2]
            reg_xpos = np.median(obj["XPOS"][reg], axis=1)
            han_xpos = np.median(obj["XPOS"][hand], axis=1)
            for ii in range(reg.size):
                if np.any(np.abs(reg_xpos[ii] - han_xpos) <= 0.6 * reg_fwhm):
                    keep[reg[ii]] = False
            obj = obj[keep]
            obj["OBJID"] = np.arange(len(obj)) + 1
    for k in range(len(obj)):
        if obj["HAND_AP"][k] == 1:
            if obj["HAND_MINX"][k] > 0 or obj["HAND_MAXX"][k] > 0:
                obj["MASKWIDTH"][k] = 1.5 * max(obj["HAND_MINX"][k], obj["HAND_MAXX"][k])
                obj["FWHM"][k] = obj["HAND_FWHM"][k]
            elif obj["HAND_FWHM"][k] != 0.0:
                obj["FWHM"][k] = obj["HAND_FWHM"][k]
                obj["MASKWIDTH"][k] = 3.0 * obj["HAND_FWHM"][k]
    return obj


# ---------------------------------------------------------------------------
# fire_echjoefind
# ---------------------------------------------------------------------------
@dataclass
class EchJoeFindInfo:
    """Diagnostics of :func:`fire_echjoefind` (not in IDL's return value)."""
    detections: np.ndarray = field(default_factory=lambda: np.zeros(0))   # long_objfind output before culling
    sn: np.ndarray = field(default_factory=lambda: np.zeros(0))           # sn_arr per detection
    culled: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))  # msk per detection
    extrapolated: list[tuple[int, int]] = field(default_factory=list)     # (group index, slitid) filled in
    tset_smooth: tuple[TraceSet, TraceSet] | None = None


def _sn_of_box(img, var, snmask, left, right):
    """Boxcar flux and inverse variance between ``left`` and ``right`` (``fire_echjoefind``)."""
    fx = extract_asymbox2(img * snmask, left, right)
    fvar = extract_asymbox2(var * snmask, left, right)
    pixtot = extract_asymbox2(np.ones_like(var, dtype=F32), left, right)
    mask_box = extract_asymbox2((~snmask).astype(F32), left, right) != pixtot
    fi = mask_box / (fvar + (fvar == 0))
    return fx, fi


def fire_echjoefind(img: np.ndarray, sciivar: np.ndarray, waveimg: np.ndarray, gdtrc: np.ndarray,
                    slit_edg: tuple[np.ndarray, np.ndarray], fwhm: float | None = None, peakthresh: float | None = None,
                    nfind: int | None = None, absthresh: float | None = None, min_sn: float | None = None,
                    archive_shift: tuple[int, int] = (44, 0)):
    """Port of ``Extract/fire_echjoefind.pro``.

    ``img``, ``sciivar``, ``waveimg``: ``(ny, nx)``; ``gdtrc``: guide trace ``(norders, ny)``;
    ``slit_edg``: ``(left, right)`` order edges, each ``(norders, ny)``. ``archive_shift``:
    ``(columns, rows)`` for ``fire_ordermask(/FSR)``. Returns ``(objout, nfind_out, info)``
    where ``objout`` is the ``long_obj_create`` array grouped by object and sorted by slit,
    or ``(None, ...)`` if every detection was culled (IDL returns -1).
    """
    norders = gdtrc.shape[0]
    peakthresh = peakthresh or 0
    stdsep = 1.0
    min_sn = min_sn or 0.5
    fwhm = fwhm or 2.5
    cbin = 1.0
    lslite = rslite = int(_idl_round(3.0 / cbin))
    box_rad = 10.0 / cbin
    sn_box_rad = box_rad / 2.0
    obj_shift = box_rad * 0.8
    ny, nx = img.shape
    info = EchJoeFindInfo()

    x_std = np.asarray(gdtrc, dtype=np.float64)[:, :ny]
    y_std = np.broadcast_to(np.arange(ny, dtype=np.float64), x_std.shape)
    trcmask = (x_std != 0.0).astype(np.float64)
    ncoeff = 6
    stdset, fitstd, _ = xy2traceset(y_std, x_std, ncoeff=ncoeff, invvar=trcmask, dims=(nx, ny))
    left_e, right_e = (np.asarray(e, dtype=np.float64) for e in slit_edg)
    c0, c1 = stdset.coeff.copy(), stdset.coeff.copy()
    for iord in range(norders):
        _, left_med, _ = djs_iterstat(fitstd[iord] - left_e[iord], sigrej=2.0)
        _, right_med, _ = djs_iterstat(right_e[iord] - fitstd[iord], sigrej=2.0)
        c0[iord, 0] -= left_med
        c1[iord, 0] += right_med
    tset = (TraceSet(c0, stdset.xmin, stdset.xmax, "legendre", (nx, ny)),
            TraceSet(c1, stdset.xmin, stdset.xmax, "legendre", (nx, ny)))
    info.tset_smooth = tset

    res = long_objfind(img, tset, invvar=sciivar, ncoeff=ncoeff, peakthresh=peakthresh, fwhm=fwhm,
                       nperslit=nfind or 0, absthresh=absthresh or 0)
    obj = res.objstruct
    if obj is None:
        log.warning("fire_echjoefind: no objects found by long_objfind")
        return None, nfind, info
    info.detections = obj.copy()
    ledg, redg = tset[0].eval().astype(np.float64), tset[1].eval().astype(np.float64)

    nobj_str = len(obj)
    msk = np.zeros(nobj_str, dtype=bool)
    for i in range(nobj_str):
        qq = obj["SLITID"][i] - 1
        bad = ((obj["XPOS"][i] < slit_edg[0][qq]) | (obj["XPOS"][i] > slit_edg[1][qq])) & (trcmask[qq] == 1)
        if bad.any():
            log.info("fire_echjoefind: Bad trace in slit %d", qq + 1)
            msk[i] = True
    rnd_l, rnd_r = _idl_round(slit_edg[0]), _idl_round(slit_edg[1])
    sciivar = np.asarray(sciivar)
    var = ((sciivar > 0) / (sciivar + (sciivar == 0))).astype(F32)
    omask = fire_ordermask(tset, fsr=True, archive_shift=archive_shift[0], archive_row_shift=archive_shift[1])
    img = np.asarray(img, dtype=F32)
    waveimg = np.asarray(waveimg)
    sn_arr = np.zeros(nobj_str, dtype=np.float64)
    for i in range(nobj_str):
        qq = obj["SLITID"][i] - 1
        xp = obj["XPOS"][i].astype(np.float64)
        lo_lim, hi_lim = rnd_l[qq] + lslite, rnd_r[qq] - rslite
        le = np.maximum(xp - sn_box_rad / cbin, lo_lim)
        re = np.minimum(xp + sn_box_rad / cbin, hi_lim)
        ls = np.maximum(xp + obj_shift - sn_box_rad / cbin, lo_lim)
        rs = np.minimum(xp + obj_shift + sn_box_rad / cbin, hi_lim)
        snmask = (omask == 31 - qq) & (sciivar > 0.0) & (waveimg > 0.0)
        fx, fi = _sn_of_box(img, var, snmask, le, re)
        box_denom = extract_asymbox2((waveimg > 0.0).astype(F32), le, re)
        wave = extract_asymbox2(waveimg, le, re) / (box_denom + (box_denom == 0))
        fx_s, fi_s = _sn_of_box(img, var, snmask, ls, rs)
        med_sn = _sn_median(fx, fi, wave, allow_empty=True)
        med_sn_s = _sn_median(fx_s, fi_s, wave, allow_empty=False)
        sn_arr[i] = 0.0 if med_sn_s is None else med_sn - med_sn_s
    info.sn = sn_arr
    bad = sn_arr < min_sn
    if bad.any():
        msk[bad] = True
        log.info("fire_echjoefind: S/N ratio too low in orders: %s", " ".join(str(31 - (s - 1))
                                                                         for s in obj["SLITID"][bad]))
    info.culled = msk.copy()
    if not np.any(~msk):
        log.error("fire_echjoefind: SNR too low in all orders")
        return None, nfind, info
    obj = obj[~msk]
    nobj_str = len(obj)

    std_dist = np.array([_median_even((obj["XPOS"][i].astype(np.float64) - x_std[obj["SLITID"][i] - 1])
                                      [trcmask[obj["SLITID"][i] - 1] == 1]) * 0.3 for i in range(nobj_str)])
    group = spheregroup_1d(std_dist / 1000.0, stdsep / 1000.0)
    obj["OBJID"] = np.arange(nobj_str) + 1
    uni_group = np.unique(group)
    nobj = uni_group.size
    gdist = np.zeros(nobj_str)
    for g in uni_group:
        gdist[group == g] = _median_even(std_dist[group == g])
    uni_dist = np.array([gdist[group == g][0] for g in uni_group])

    group = list(group)
    gdist = list(gdist)
    first = obj[0].copy()
    extra = []
    allobj = obj
    for kk in range(norders, 0, -1):
        for ss in range(nobj):
            have = any(g == uni_group[ss] and s == kk for g, s in zip(group, allobj["SLITID"], strict=True))
            if have:
                continue
            log.info("fire_echjoefind: Extrapolating object %s in order %d", ALPHABET[ss], 32 - (kk - 1))
            newpos = x_std[kk - 1] + uni_dist[ss] / 0.3
            tmp = first.copy()
            tmp["OBJID"] = len(allobj) + 1
            tmp["SLITID"] = kk
            tmp["XFRACPOS"] = _median_even((newpos - ledg[kk - 1]) / (redg[kk - 1] - ledg[kk - 1]))
            tmp["XPOS"] = newpos
            this_group = np.nonzero(np.array(group) == uni_group[ss])[0]
            imn = int(np.argmin(np.abs(allobj["SLITID"][this_group] - kk)))
            fwhm_now = allobj["FWHM"][this_group[imn]]
            tmp["FWHM"] = fwhm_now
            tmp["MASKWIDTH"] = 3.0 * fwhm_now
            allobj = np.concatenate([allobj, tmp[None]])
            group.append(uni_group[ss])
            gdist.append(uni_dist[ss])
            extra.append((ss, kk))
    info.extrapolated = extra
    gdist = np.array(gdist)
    out = []
    for k in range(nobj):
        this = allobj[gdist == uni_dist[k]]
        out.append(this[np.argsort(this["SLITID"], kind="stable")])
    objout = np.concatenate(out)
    if nfind and nobj < nfind:
        log.warning("fire_echjoefind: Found fewer objects than you desired. %d %d", nfind, nobj)
        nfind = nobj
    return objout, nfind, info


def _sn_median(fx, fi, wave, allow_empty: bool):
    flux_sm = _djs_median_reflect(fx, 5)
    fivar_sm = _djs_median_reflect(fi, 5) * (fi > 0.0)
    with np.errstate(invalid="ignore"):
        ind = np.nonzero((wave > 800.0) & (wave < 3.0e4) & np.isfinite(flux_sm) & (flux_sm < 5.0e5)
                         & (flux_sm > -1000.0) & (fivar_sm > 0.0))[0]
    if ind.size == 0:
        if not allow_empty:
            return None
        ind = np.array([0])        # IDL: flux_sm[where(...) = -1] clips the subscript to element 0
    sn = flux_sm[ind] * np.sqrt(np.maximum(fivar_sm[ind], 0))
    _, med, _ = djs_iterstat(sn)
    return med


# ---------------------------------------------------------------------------
# fire_findobj
# ---------------------------------------------------------------------------
@dataclass
class FindObjResult:
    objstr: np.ndarray                       # objstruct.OBJ_DTYPE rows (nobj * norders)
    nobj: int
    prof_img: np.ndarray | None = None
    box_rad: float | np.ndarray | None = None
    info: EchJoeFindInfo | None = None


def fire_findobj(img_minsky: np.ndarray, sciivar: np.ndarray, waveimg: np.ndarray,
                 tset_slits: tuple[TraceSet, TraceSet], filstd: str | None = None, std: bool = False,
                 nfind: int = 1, aperv: float = 10.0, apers: float = 20.0, fwhm: float | None = None,
                 peakthresh: float | None = None, absthresh: float | None = None, min_sn: float | None = None,
                 box_rad=None, archive_shift: str | tuple[int, int] = "auto",
                 last_order_xfrac_offset: float | None = None,
                 inter: Callable | None = None, chk: Callable | None = None, title: str = "") -> FindObjResult | None:
    """Port of ``Extract/fire_findobj.pro`` (``fire_findobj``).

    Inputs (numpy ``(ny, nx)``): ``img_minsky`` = sciimg - sky, ``sciivar``, ``waveimg`` (linear
    Angstrom, i.e. ``10**ArcImg``), and ``tset_slits`` = the two ``Orders_*.fits`` trace sets.
    ``filstd``: object file whose ``TRACE`` is the guide trace (default: slit centres).

    Interactive modes (IDL ``/INTER`` or ``PROF_TABINPUT``) are replaced by ``inter``: a callable
    ``inter(img_minsky, waveimg, tset_slits, box_rad, title)`` returning a dict with either
    ``{'xx': (norders, ny), 'yy': (ny,), 'box_rad': ...}`` (boxcar apertures picked by hand) or
    ``{'prof_fit': f}`` where ``f(xfrac) -> profile`` is the user-fitted slit profile (IDL
    ``prof_fitstr`` evaluated by ``x_calcfit``). ``inter`` may return None ("use the automated
    finder"; not in IDL, where quitting ``xatv_xy`` without marks left ``xx`` undefined and
    crashed). ``chk`` (IDL ``CHK`` display) is called as
    ``chk(image_with_traces_marked, objstr)``. ``archive_shift``: ``'auto'`` or
    ``(columns, rows)`` for the ``fire_ordermask(/FSR)`` archive map (44, 0 for Jan 2019).

    ``last_order_xfrac_offset``: not in the IDL source. Every IDL object file of the Jan 2019
    run has, for the last order (index 20, order 11), ``XFRACPOS = XFRACPOS[order 12] + 0.05`` and
    ``TRACE = XPOS = left + XFRACPOS * (right - left)`` on the ``Orders`` edges, bit-exact, i.e. the
    IDL that ran overwrote the order-11 trace after finding (a local tweak). Pass 0.05 to
    reproduce it (golden tests do); the default (None) follows the source.

    Returns ``None`` where IDL returns a non-structure (failure).
    """
    from firehose_pyro.echelle.drift import auto_archive_shift

    norders = NORDERS
    img_minsky = np.asarray(img_minsky, dtype=F32)
    sciivar = np.asarray(sciivar, dtype=F32)
    ny, nx = img_minsky.shape
    if archive_shift == "auto":
        cs, rs, _ = auto_archive_shift(tset_slits, kind="orders")
        archive_shift = (cs, rs)
    left_edge, right_edge = tset_slits[0].eval(), tset_slits[1].eval()     # (norders, ny) float32
    omask = fire_ordermask(tset_slits, fsr=True, archive_shift=archive_shift[0], archive_row_shift=archive_shift[1])
    if filstd:
        std_obj, _ = OS.read(filstd)
        gdtrc = std_obj["TRACE"][:, :ny].astype(np.float64)
    else:
        gdtrc = (left_edge.astype(np.float64) + right_edge.astype(np.float64)) / 2.0

    profimg = None
    fwhm_prof = None
    info = None
    ans = inter(img_minsky, waveimg, tset_slits, box_rad, title) if inter is not None else None
    if ans is not None:
        objstruct = OS.long_obj_create(norders, slitid=1, ny=ny, hand_sub=False)
        objstruct["OBJID"] = 21 - np.arange(21)
        objstruct["SLITID"] = 1 + np.arange(21)
        if ans.get("prof_fit") is not None:
            prof_fit = ans["prof_fit"]
            ximg = long_slits2x(tset_slits)
            profimg = np.zeros_like(ximg)
            inord = ximg != 0
            profimg[inord] = prof_fit(ximg[inord])
            for iord in range(norders):
                width = int(_median_even(right_edge[iord] - left_edge[iord]))
                xtmp = np.arange(width, dtype=F32)
                prof1d = prof_fit(xtmp / width)
                offset = int(np.nonzero(prof1d == prof1d.max())[0][0])
                objstruct["XPOS"][iord] = np.maximum(left_edge[iord] + xtmp[offset], 0)
                objstruct["YPOS"][iord] = np.arange(ny)
                ihigh = offset
                while ihigh < width - 1 and prof1d[ihigh] > 0.5 * prof1d.max():
                    ihigh += 1
                ilow = offset
                while ilow > 1 and prof1d[ilow] > 0.5 * prof1d.max():
                    ilow -= 1
                fwhm_prof = xtmp[ihigh] - xtmp[ilow]
                objstruct["FWHM"][iord] = fwhm_prof
                objstruct["FWHMFIT"][iord] = fwhm_prof
        else:
            box_rad = ans.get("box_rad", box_rad)
            for iord in range(norders):
                objstruct["YPOS"][iord] = ans["yy"]
                objstruct["XPOS"][iord] = ans["xx"][iord]
        nobj = 1
    else:
        objstruct, nfind_out, info = fire_echjoefind(img_minsky, sciivar * (omask > 0), waveimg, gdtrc,
                                                     (left_edge, right_edge), fwhm=fwhm, peakthresh=peakthresh,
                                                     nfind=nfind, absthresh=absthresh, min_sn=min_sn,
                                                     archive_shift=archive_shift)
        if objstruct is None:
            log.error("fire_findobj: ERROR! Output from fire_echjoefind is not of the correct type!")
            return None
        nfind = nfind_out
        nobj = len(objstruct) // norders
        if nfind:
            peakflux = np.array([objstruct["PEAKFLUX"][k * norders:(k + 1) * norders].astype(F32).sum(dtype=F32)
                                 / norders for k in range(nobj)])
            peakind = np.argsort(peakflux, kind="stable")[::-1]
            keep = np.concatenate([peakind[j] * norders + np.arange(norders) for j in range(min(nfind, nobj))])
            objstruct = objstruct[keep]
            nobj = min(nfind, nobj)
        fracpos = np.array([objstruct["XFRACPOS"][k * norders:(k + 1) * norders].astype(F32).sum(dtype=F32)
                            / norders for k in range(nobj)])
        fracind = np.argsort(fracpos, kind="stable")
        objstruct = objstruct[np.concatenate([fracind[j] * norders + np.arange(norders) for j in range(nobj)])]
        if last_order_xfrac_offset is not None:
            for k in range(nobj):
                r = k * norders + norders - 1
                xf = F32(objstruct["XFRACPOS"][r - 1] + F32(last_order_xfrac_offset))
                objstruct["XFRACPOS"][r] = xf
                objstruct["XPOS"][r] = left_edge[norders - 1] + xf * (right_edge[norders - 1] - left_edge[norders - 1])

    objstr = OS.empty(nobj * norders)
    if box_rad is not None and np.any(np.asarray(box_rad) != 0):
        if fwhm_prof is not None:
            box_rad = fwhm_prof / 2.35 * 2.0
        br = np.atleast_1d(np.asarray(box_rad, dtype=np.float64))
        if br[0] > 0:
            if br.size == 1:
                objstr["APER"] = br[0]
                objstr["FWHM"] = float(br[0]) / 2.0 * 2.35
            else:
                objstr["APER"] = np.repeat(br[:, None], 2, axis=1)[:len(objstr)]
                objstr["FWHM"] = br[:len(objstr)] / 2.0 * 2.35
    else:
        objstr["APER"] = apers if std else aperv

    medj = ny // 2
    copy_tags = [n for n in objstruct.dtype.names if n in objstr.dtype.names and n != "FWHM"]
    for k in range(nobj):
        i1 = k * norders
        objstr["OBJ_ID"][i1:i1 + norders] = ALPHABET[k]
        objstr["ORDER"][i1:i1 + norders] = np.arange(norders)
        for jj in range(norders):
            r = i1 + jj
            objstr["XCEN"][r] = medj
            objstr["YCEN"][r] = objstruct["XPOS"][r][medj]
            objstr["TRACE"][r, :ny] = objstruct["XPOS"][r]
            for t in copy_tags:
                objstr[t][r] = objstruct[t][r]

    if chk is not None:
        tmp = img_minsky * (omask > 0)
        rows = np.arange(ny)
        for r in range(len(objstr)):
            trc = objstr["TRACE"][r, :ny]
            for off in (0.0, -objstr["APER"][r, 0], objstr["APER"][r, 1]):
                cols = np.clip((trc + off).astype(np.int64), 0, nx - 1)
                tmp[rows, cols] = -10000
        chk(tmp, objstr)
    log.info("fire_findobj: All done!")
    return FindObjResult(objstr=objstr, nobj=nobj, prof_img=profimg, box_rad=box_rad, info=info)
