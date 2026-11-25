"""Global 2D sky model for FIRE echelle frames.

Ports
-----
* ``Extract/fire_skymodel.pro`` (``fire_skymodel``) -> :func:`fire_skymodel`
* ``Extract/fire_skyshift.pro`` (``fire_skyshift``) and xidl
  ``Spec/Longslit/pro/Extract/long_skysub.pro`` (``long_skysub``) -> :func:`skysub`
  (the two IDL routines are identical except that ``fire_skyshift`` evaluates the
  b-spline at ``piximg + shiftpix``; ``shiftpix=0`` is ``long_skysub``).
* xidl ``Flat/bspline_longslit.pro`` with a single (unit) profile basis -> :func:`bspline_longslit`
* idlutils ``djs_reject`` incl. ``/groupbadpix`` and ``maxrej`` -> :func:`djs_reject`
* xidl ``Slits/long_slits2x.pro`` incl. ``EDGMASK``/``TOL_EDG`` -> :func:`slits2x`
* xidl ``Extract/long_objfind.pro``: only the part that produces the ``SKYMASK``
  output used by ``fire_skymodel`` -> :func:`objfind_skymask` (private-minimal;
  see below)
* ``Utils/fire_pipe.pro`` separate-sky-frame branch (``sep_sky_exp``, ~l.448-500):
  flexure cross-correlation -> :func:`flexure_shiftpix`; whole branch ->
  :func:`separate_sky_model`, with the (disabled, ``ohcorrect = 0``) OH-line ratio
  rescaling behind ``ohcorrect=False`` -> :func:`oh_ratio_correct`.

Where the sky model is called in ``fire_pipe``
------------------------------------------------
Science (l.452), telluric (l.954) and the reference-star branch (l.544) all call
``fire_skymodel(sciimg=, sciivar=, piximage=, tset_slits=)`` the same way (the
reference-star call also passes the science frame's ``shiftpix``, which is
undefined unless the separate-sky branch ran). There is no telluric-specific
difference in how the sky model is built.

What the IDL ``Final/f####.fits`` extension 2 contains
-----------------------------------------------------
``fire_echextobj`` writes ``float(skyimage)`` (l.887) *after* extraction.
For optimal extraction (science frames and the GD50 flux standard) it calls
``fire_localskysub``, which overwrites ``skyimage`` in place (IDL passes by
reference) for every pixel of every order it processes
(``skyimage[isub[ithispix]] = sky_bmodel``, ``ithispix = where(thismask[isub])``),
so ext 2 is the *local* sky (``long_skyoptimal`` with object profiles and an
``npoly`` spatial term), not ``fire_skymodel``'s output. Tellurics are extracted
with ``/STD`` -> ``BOXCAR = 1`` -> no local sky, so for them ext 2 *is* exactly
``fire_skymodel``'s output.

``long_objfind`` (minimal, private)
-----------------------------------
``fire_skymodel`` only uses the ``SKYMASK`` output of ``long_objfind``. In the xidl
version used here that output (``skymask_new``) is rebuilt at the very end as
"inside a slit and not within +-median(FWHM)/2 of a traced object", so it depends on
(a) the single peak per order found on the collapsed, median-filtered, Gaussian-
smoothed slit profile (``nperslit = 1``: no significance threshold is applied
because the threshold only runs when ``npeak > 1``), (b) its measured FWHM and (c)
the trace refined by 12 ``trace_fweight`` + 12 ``trace_gweight`` passes with
5-coefficient Legendre fits. The intermediate ``skymask``/``objmask``/``maskwidth``
machinery of ``long_objfind`` does not reach the output and is not ported, nor are
the HAND_*, STDTRACE, CRUDE, CLIP_SLIT and ISLIT options. :func:`fire_skymodel`
takes an ``objfind`` callable so the full port (findobj stage) can replace it.
``long_zfitmin``'s ``mpfitpeak`` Gaussian fit is done with MINPACK-LM through
``scipy.optimize.least_squares(method='lm')`` (same algorithm family as ``mpfit``).

Orientation: numpy ``[y, x]`` with y = spectral (IDL second index), x = spatial.
Slit/order ids are 1-based as in IDL (``slitmask`` value 1 = order 31).

IDL behaviour kept on purpose
-----------------------------
* ``fire_skymodel`` calls ``long_slits2x(..., TOL_EDG=0)`` for the "aggressive edge
  masking because of order flexure"; with a tolerance of 0 the edge mask is
  (essentially) empty, so no edge pixels are actually excluded.
* ``bsp = 1.0`` (fire_skymodel), not the ``long_skysub`` default of 0.6.
* The log-sky pre-fit uses ``invvar = 0.1`` and 3-sigma rejection (i.e. ~9.5 in
  ln(sky)): it effectively never rejects; only the following
  ``-4 < (sky - exp(fit))*sqrt(ivar) < 5`` cut removes pixels.
* The separate-sky flexure search ``stop``-s in IDL if ``|shiftpix| > 2``; here it
  warns and uses 0 (the value IDL sets just before the ``stop``).
"""
from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from firehose_pyro.echelle._idl_numerics import (
    BsplineSet,
    bspline_bkpts,
    bspline_fit,
    bspline_valu,
    djs_avsigclip,
    interpol_linear,
    poly_fit,
    trace_fweight,
    trace_gweight,
)
from firehose_pyro.echelle.ordermask import slits2mask
from firehose_pyro.echelle.traceset import TraceSet, xy2traceset

F32 = np.float32

__all__ = [
    "fire_skymodel", "skysub", "bspline_longslit", "djs_reject", "slits2x", "objfind_skymask",
    "ObjFindResult", "flexure_shiftpix", "oh_ratio_correct", "separate_sky_model",
]


def _idl_round(x):
    """IDL ``round``: half away from zero."""
    x = np.asarray(x)
    return np.where(x >= 0, np.floor(x + 0.5), np.ceil(x - 0.5)).astype(np.int64)


def _median_even(a) -> float:
    """IDL ``median(a, /EVEN)`` (``djs_median`` without width)."""
    a = np.sort(np.ravel(np.asarray(a, dtype=np.float64)))
    n = a.size
    return float(a[n // 2]) if n % 2 else 0.5 * float(a[n // 2 - 1] + a[n // 2])


# --------------------------------------------------------------------------------------
# slit geometry
# --------------------------------------------------------------------------------------
@dataclass
class SlitCoords:
    """Output of :func:`slits2x` (all numpy ``[ny, nx]``)."""
    ximg: np.ndarray
    pixleft: np.ndarray
    pixright: np.ndarray
    edgmask: np.ndarray


def slits2x(tset_slits: tuple[TraceSet, TraceSet], slitid=None, tol_edg=3) -> SlitCoords:
    """Port of xidl ``long_slits2x`` (``Slits/long_slits2x.pro``) incl. ``PIXLEFT/PIXRIGHT/EDGMASK``.

    For each row, columns ``ceil(left) .. floor(right)`` (clipped) get
    ``ximg = (x - left)/(right - left)``; later slits overwrite earlier ones.
    ``edgmask = slitmask > 0 and (pixleft < tol_edg[0] or pixright < tol_edg[1])``.
    ``slitid`` (1-based, scalar or list) restricts the slits filled.
    """
    tol = np.broadcast_to(np.asarray(tol_edg, dtype=np.float64), (2,))
    left, right = tset_slits
    nx, ny = left.dims
    xx1, xx2 = left.eval(), right.eval()          # float32 (nslit, ny)
    nslit = xx1.shape[0]
    doslits = np.arange(1, nslit + 1) if slitid is None else np.atleast_1d(slitid)
    ximg = np.zeros((ny, nx), dtype=F32)
    pixleft = np.zeros((ny, nx), dtype=F32)
    pixright = np.zeros((ny, nx), dtype=F32)
    cols = np.arange(nx)
    for s in doslits:
        x1, x2 = xx1[s - 1].copy(), xx2[s - 1].copy()
        xsize = (x2 - x1).astype(F32)
        if np.any(xsize <= 0):                    # IDL stops here; continuing uses the median width
            warnings.warn(f"long_slits2x: non-positive width in slit {s}; using the median width", stacklevel=2)
            x2 = (x1 + F32(np.median(xsize))).astype(F32)
            xsize = (x2 - x1).astype(F32)
        ix1 = np.minimum(np.maximum(np.ceil(x1).astype(np.int64), 0), nx - 1)
        ix2 = np.maximum(np.minimum(np.floor(x2).astype(np.int64), nx - 1), 0)
        inside = (cols[None, :] >= ix1[:, None]) & (cols[None, :] <= ix2[:, None])
        c32 = cols.astype(F32)[None, :]
        pl = (c32 - x1[:, None]).astype(F32)
        xi = (pl / xsize[:, None]).astype(F32)
        pr = ((x2 - ix2.astype(F32))[:, None] + (ix2[:, None] - cols[None, :]).astype(F32)).astype(F32)
        ximg = np.where(inside, xi, ximg)
        pixleft = np.where(inside, pl, pixleft)
        pixright = np.where(inside, pr, pixright)
    slitmask = slits2mask(tset_slits)
    edgmask = (slitmask > 0) & ((pixleft < tol[0]) | (pixright < tol[1]))
    return SlitCoords(ximg, pixleft, pixright, edgmask)


# --------------------------------------------------------------------------------------
# minimal long_objfind (SKYMASK output only)
# --------------------------------------------------------------------------------------
def _extract_asymbox2(image: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Port of xidl ``extract_asymbox2`` (no weights/model); ``left/right`` are ``(ny, ntrace)``, ycen = row."""
    image = np.asarray(image, dtype=F32)
    ny_img, nx = image.shape
    left = np.asarray(left, dtype=F32)
    right = np.asarray(right, dtype=F32)
    maxwindow = float(np.max(right - left))
    if maxwindow <= 0:
        return np.zeros_like(left)
    tempx = int(maxwindow + 3)
    npix = left.shape[0]
    rows = np.arange(npix)[:, None]
    out = np.zeros(left.shape, dtype=F32)
    for j in range(tempx):
        spot = j + left.astype(np.float64) - 1.0
        fullspot = np.clip(_idl_round(spot + 1) - 1, 0, nx - 1)
        fracleft = np.clip(fullspot.astype(F32) - left, F32(-0.5), F32(0.5))
        fracright = np.clip(right - fullspot.astype(F32), F32(-0.5), F32(0.5))
        weight = np.clip(fracleft + fracright, F32(0), F32(1)) * ((spot >= -0.5) & (spot < nx - 0.5))
        out = (out + (weight * image[np.minimum(rows, ny_img - 1), fullspot]).astype(F32)).astype(F32)
    return out


def _idl_median_filter_even_ok(a: np.ndarray, width: float) -> np.ndarray:
    """IDL ``median(a, width, /EVEN)`` 1D filter (``djs_median(a, width=)`` with boundary 'none').

    ``width`` is truncated to an integer. Odd ``w``: centred window. Even ``w``:
    window ``i - w/2 .. i + w/2 - 1`` and the mean of the two middle values
    (convention verified in the flat stage). The outer ``w//2`` points are unchanged.
    """
    a = np.asarray(a, dtype=np.float64)
    n = a.size
    w = min(int(width), n)
    if n == 1 or w <= 1:
        return a.copy()
    h = w // 2
    out = a.copy()
    for i in range(h, n - h):
        win = a[i - h:i - h + w]
        out[i] = np.median(win)
    return out


def _gauss_kernel(fwhm: float, nx: int) -> np.ndarray:
    """``gaussian(findgen(ngpix) - (ngpix-1)/2, [1, 0, fwhm/2.305])`` normalised to unit sum (float32)."""
    ngpix = min(2 * int(np.ceil(1.5 * fwhm)) + 1, nx - 1)
    x = (np.arange(ngpix) - (ngpix - 1) // 2).astype(F32)
    sig = F32(fwhm / 2.305)
    k = np.exp(F32(-0.5) * (x / sig) ** 2).astype(F32)
    return (k / k.sum(dtype=F32)).astype(F32)


def _convol_center_edge_truncate(a: np.ndarray, kern: np.ndarray) -> np.ndarray:
    """IDL ``convol(a, kern, /center, /edge_truncate)`` in 1D (correlation, no normalisation)."""
    a = np.asarray(a, dtype=F32)
    n, nk = a.size, kern.size
    h = nk // 2
    idx = np.clip(np.arange(n)[:, None] + np.arange(nk)[None, :] - h, 0, n - 1)
    return np.add.reduce(a[idx] * kern[None, :], axis=1, dtype=F32)


def _mpfitpeak_gauss_neg(x: np.ndarray, y: np.ndarray, nterms: int = 4):
    """idlutils ``mpfitpeak(x, y, /gaussian, /negative, nterms=4)``: returns ``(coeff, status)``."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    nx = x.size
    isrt = np.argsort(x, kind="stable")
    xs, ys = x[isrt], y[isrt]
    maxx, minx = xs.max(), xs.min()
    miny = ys.min()
    dx = 0.5 * np.concatenate(([xs[1] - xs[0]], xs[2:] - xs[:-2], [xs[nx - 1] - xs[nx - 2]]))
    totarea = np.sum(dx * ys)
    av = totarea / (maxx - minx)
    cent = x[np.flatnonzero(y == miny)[0]]
    peak = miny - av
    peakarea = totarea - np.sum(dx * np.minimum(ys, av))
    if peak == 0:
        peak = 0.5 * peakarea
    width = peakarea / (2 * abs(peak))
    if width == 0 or not np.isfinite(width):
        width = np.median(dx)
    p0 = np.array([peak, cent, width, av][:nterms], dtype=np.float64)

    def model(p):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            u = ((x - p[1]) / p[2]) ** 2
            f = p[0] * np.exp(-0.5 * u)
        if nterms > 3:
            f = f + p[3]
        if nterms > 4:
            f = f + p[4] * x
        return f

    try:
        res = least_squares(lambda p: y - model(p), p0, method="lm", xtol=1e-10, ftol=1e-10, gtol=1e-10,
                            max_nfev=200 * (nterms + 1))
        coeff, status = res.x.copy(), int(res.status > 0 and np.all(np.isfinite(res.x)))
    except (ValueError, np.linalg.LinAlgError):
        coeff, status = p0, 0
    if status:
        coeff[2] = abs(coeff[2])
    return coeff, status


def _long_zfitmin(yarr: np.ndarray, xarr: np.ndarray, xguess: float, width: float) -> float:
    """Port of xidl ``long_zfitmin`` (in ``long_find_nminima.pro``), unit ``dofarr``: returns ``xbest``."""
    ydof = np.asarray(yarr, dtype=np.float64)
    xarr = np.asarray(xarr, dtype=np.float64)
    errcode = 0
    if not (np.any(xarr < xguess) and np.any(xarr > xguess)):
        errcode = -1
    if ydof.min() == ydof.max():
        errcode = -7
    if width:
        xleft, xright = xguess - width, xguess + width
    else:
        xleft, xright = xarr.min(), xarr.max()
    indx = np.flatnonzero((xarr >= xleft) & (xarr <= xright))
    nthis = indx.size
    if nthis < 3 and errcode == 0:
        errcode = -2
    indx = indx[np.argsort(xarr[indx], kind="stable")]
    thisx = xarr[indx]
    thisy = ydof[indx]
    xbest = None
    if nthis > 3 and errcode == 0:
        coeff, status = _mpfitpeak_gauss_neg(thisx - xguess, thisy, nterms=4)
        if status <= 0:
            errcode = -8
        xbest = coeff[1] + xguess
        if coeff[0] > 0:
            errcode = -4
    elif nthis == 3 and errcode == 0:
        m = np.vstack([np.ones(3), thisx - xguess, (thisx - xguess) ** 2]).T
        coeff = np.linalg.solve(m, thisy)
        xbest = -coeff[1] / (2.0 * coeff[2]) + xguess
        if coeff[2] < 0:
            errcode = -3
    if xbest is not None and xbest != 0 and errcode == 0:   # IDL: keyword_set(xbest)
        if xbest < xleft or xbest > xright:
            errcode = -6
    if errcode != 0 or xbest is None:
        xbest = xguess
    return float(xbest)


def _long_find_nminima(yflux: np.ndarray, nfind: int = 1, minsep: float = 0.0, width: float = 0.0) -> np.ndarray:
    """Port of xidl ``long_find_nminima`` (xvec = index, unit ``dofarr``). Returns the minima positions."""
    yflux = np.asarray(yflux, dtype=np.float64)
    ndata = yflux.size
    if ndata == 1:
        return np.zeros(1)
    xvec = np.arange(ndata, dtype=np.float64)
    ycopy = yflux.copy()
    yderiv = np.concatenate((ycopy[1:] - ycopy[:-1], [0.0]))
    ydone = ycopy.max()
    xpeak: list[float] = []
    npeak = 0
    while npeak < nfind:
        imin = int(np.argmin(ycopy))
        xp1 = _long_zfitmin(yflux, xvec, xvec[imin], width)
        if npeak == 0 or np.min(np.abs(np.array(xpeak) - xp1)) > minsep:
            xpeak.append(xp1)
        npeak = len(xpeak)
        cand = np.flatnonzero((xvec < xvec[imin] - minsep) & (np.roll(yderiv, 1) > 0))
        ix1 = cand[-1] if cand.size else 0
        cand = np.flatnonzero((xvec > xvec[imin] + minsep) & (yderiv < 0))
        ix2 = cand[0] if cand.size else ndata - 1
        ycopy[ix1:ix2 + 1] = ydone
        if not np.any(ycopy < ydone):
            npeak = nfind
    return np.array(xpeak, dtype=np.float64)


@dataclass
class ObjFindResult:
    """Minimal ``long_objfind`` output: the sky mask plus the per-object quantities it is built from."""
    skymask: np.ndarray | None      # bool [ny, nx]; None when no object was found (IDL leaves it undefined)
    slitid: np.ndarray              # (nobj,) 1-based
    xpos: np.ndarray                # (nobj, ny) float32 traced column positions
    fwhm: np.ndarray                # (nobj,) float32
    xfracpos: np.ndarray            # (nobj,)
    peakflux: np.ndarray            # (nobj,)


def objfind_skymask(image: np.ndarray, tset_slits: tuple[TraceSet, TraceSet], invvar: np.ndarray | None = None,
                    fwhm: float = 3.0, nperslit: int = 10, peakthresh: float = 0.0, sig_thresh: float = 5.0,
                    absthresh: float = 0.0, peak_smth: float = 5.0, ncoeff: int = 5) -> ObjFindResult:
    """Minimal port of xidl ``long_objfind`` (``Extract/long_objfind.pro``) for its ``SKYMASK`` output.

    Ported: per-slit collapsed profile (``extract_asymbox2`` in ``nsamp`` sub-slits,
    ``djs_avsigclip``), median-filter background subtraction, Gaussian smoothing,
    ``long_find_nminima`` peak finding, edge cut, the significance threshold (only
    applied when more than one peak was found), FWHM measurement, the
    fweight/gweight trace refinement and the final ``skymask_new``. Not ported:
    HAND_*, STDTRACE, CRUDE, CLIP_SLIT, ISLIT, OBJMASK and the intermediate
    ``skymask``/``maskwidth`` (they do not reach ``skymask_new``).
    """
    image = np.asarray(image, dtype=F32)
    ny, nx = image.shape
    if invvar is None:
        invvar = 1.0 / (np.abs(image) + 100.0)
    left, right = tset_slits
    xx1, xx2 = left.eval(), right.eval()
    slitmask = slits2mask(tset_slits)
    nslit = xx1.shape[0]
    mask = invvar > 0.0
    width = 3
    gkern = _gauss_kernel(fwhm, nx)
    rows = np.arange(ny)

    obj_slit, obj_xcen, obj_nsamp, obj_ypeak, obj_fwhm = [], [], [], [], []
    for slitid in range(1, nslit + 1):
        thisimg = (image * (slitmask == slitid) * mask).astype(F32)
        x1, x2 = xx1[slitid - 1], xx2[slitid - 1]
        xsize = (x2 - x1).astype(F32)
        nsamp = int(np.ceil(_median_even(xsize)))
        step = (xsize / F32(nsamp)).astype(F32)
        left_asym = (x1[:, None] + step[:, None] * np.arange(nsamp, dtype=F32)[None, :]).astype(F32)
        right_asym = (left_asym + step[:, None]).astype(F32)
        flux_spec = _extract_asymbox2(thisimg, left_asym, right_asym)          # (ny, nsamp)
        fluxvec = djs_avsigclip(flux_spec, 0, sigrej=4.0).astype(np.float64)  # IDL dimension 1 = rows
        if nsamp < 9.0 * fwhm:
            fluxsub = fluxvec - float(np.sort(fluxvec)[nsamp // 2])           # IDL median (no /EVEN)
        else:
            fluxsub = fluxvec - _idl_median_filter_even_ok(fluxvec, peak_smth * fwhm)
            if np.count_nonzero(fluxsub == 0.0) / nsamp > 0.9:
                fluxsub = fluxvec - float(np.sort(fluxvec)[nsamp // 2])
        fluxsub = fluxsub.astype(F32)
        fluxconv = _convol_center_edge_truncate(fluxsub, gkern).astype(np.float64)
        xcen = _long_find_nminima(-fluxconv, nfind=nperslit, width=width, minsep=max(fwhm, width))
        ypeak = np.interp(xcen, np.arange(nsamp), fluxconv)
        keep = (xcen > nsamp * 0.03) & (xcen < nsamp * 0.97)
        npeak = int(keep.sum())
        if npeak > 0:
            xcen, ypeak = xcen[keep], ypeak[keep]
        if npeak > 1:
            # threshold (sigma from djs_iterstat of the off-peak profile) -- only reached for nperslit > 1
            from firehose_pyro.echelle._idl_numerics import djs_iterstat
            xv = np.arange(nsamp)
            imask = np.ones(nsamp, dtype=bool)
            for xc in xcen:
                imask &= ~(np.abs(xv - xc) <= fwhm)
            igd = np.flatnonzero(imask & (xv > 3) & (xv <= nsamp - 3))
            if igd.size == 0:
                igd = np.arange(nsamp)
            sigma = djs_iterstat(fluxconv[igd], sigrej=2.5)[2]
            threshold = sig_thresh * sigma
            if peakthresh:
                threshold = max(threshold, peakthresh * ypeak.max())
            if absthresh:
                threshold = max(threshold, absthresh)
            ik = ypeak > threshold
            npeak = int(ik.sum())
            if npeak > 0:
                xcen, ypeak = xcen[ik], ypeak[ik]
        if npeak == 0:
            continue
        for ip in range(npeak):
            yhalf = 0.5 * ypeak[ip]
            x0 = int(_idl_round(xcen[ip]))
            xright = 0.0
            if x0 < nsamp - 1:
                w = np.flatnonzero(fluxconv[x0:] < yhalf)
                if w.size:
                    i2 = w[0]
                    xright = interpol_linear([x0 + i2 - 1, x0 + i2], fluxconv[x0 + i2 - 1:x0 + i2 + 1], yhalf)
            xleft = 0.0
            if x0 > 0:
                w = np.flatnonzero(fluxconv[:x0 + 1] < yhalf)
                if w.size:
                    i1 = w[-1]
                    xleft = float(nsamp - 1) if i1 == nsamp - 1 else \
                        interpol_linear([i1, i1 + 1], fluxconv[i1:i1 + 2], yhalf)
            xleft, xright = float(xleft), float(xright)
            fwhmmeas = 0.0
            if xleft != 0 and xright != 0:
                fwhmmeas = xright - xleft
            elif xleft != 0:
                fwhmmeas = 2 * (xcen[ip] - xleft)
            elif xright != 0:
                fwhmmeas = 2 * (xright - xcen[ip])
            ofwhm = np.sqrt(max(fwhmmeas ** 2 - fwhm ** 2, 4.0)) if fwhmmeas != 0 else fwhm
            obj_slit.append(slitid)
            obj_xcen.append(xcen[ip])
            obj_nsamp.append(nsamp)
            obj_ypeak.append(ypeak[ip])
            obj_fwhm.append(ofwhm)

    if not obj_slit:
        return ObjFindResult(None, np.zeros(0, int), np.zeros((0, ny), F32), np.zeros(0, F32), np.zeros(0),
                             np.zeros(0))
    slit_arr = np.array(obj_slit)
    nobj = slit_arr.size
    xfrac = np.array(obj_xcen) / np.array(obj_nsamp)
    xpos = np.zeros((nobj, ny), dtype=F32)
    for k in range(nobj):
        s = slit_arr[k] - 1
        xsize = (xx2[s] - xx1[s]).astype(F32)
        r1 = np.sqrt(np.sum((xx1[s] - np.sum(xx1[s], dtype=np.float64) / ny) ** 2) / ny)
        r2 = np.sqrt(np.sum((xx2[s] - np.sum(xx2[s], dtype=np.float64) / ny) ** 2) / ny)
        if r1 > r2:
            xpos[k] = xx1[s] + xfrac[k] * xsize
        else:
            xpos[k] = xx2[s] - (1.0 - xfrac[k]) * xsize
    # objects are already in increasing xfracpos within a slit when nperslit=1; sort generally
    order = np.lexsort((xfrac, slit_arr))
    slit_arr, xfrac, xpos = slit_arr[order], xfrac[order], xpos[order]
    fwhm_arr = np.array(obj_fwhm, dtype=F32)[order]
    peak_arr = np.array(obj_ypeak)[order]

    # trace refinement (12 x trace_fweight, 12 x trace_gweight, 5-term Legendre)
    img = (image * mask).astype(F32)
    ypos = np.broadcast_to(rows.astype(F32), (nobj, ny))
    niter = 12
    xfit1 = xpos.copy()
    for i in range(1, niter + 1):
        fwhm_now = 1.3 * fwhm if i < niter // 3 else (1.1 * fwhm if i < 2 * niter // 3 else fwhm)
        xpos1 = trace_fweight(img, xfit1, ypos, radius=fwhm_now)[0]
        xpos1 = np.clip(xpos1, -0.2 * nx, 1.2 * nx)
        xfit1 = xy2traceset(ypos, xpos1, ncoeff=ncoeff, maxdev=5.0)[1].astype(F32)
    xfit2 = xfit1
    for _ in range(niter):
        xpos2 = trace_gweight(img, xfit2, ypos, sigma=fwhm / 2.3548)[0]
        xpos2 = np.clip(xpos2, -0.2 * nx, 1.2 * nx)
        xfit2 = xy2traceset(ypos, xpos2, ncoeff=ncoeff, maxdev=5.0)[1].astype(F32)
    xfit = xy2traceset(ypos, xpos2, ncoeff=ncoeff, maxdev=5.0)[1].astype(F32)

    good = xfit.max(axis=1) > 1e-4             # "Parse out bad objects -- JXP March 2009"
    slit_arr, xfrac, xfit, fwhm_arr, peak_arr = (a[good] for a in (slit_arr, xfrac, xfit, fwhm_arr, peak_arr))

    median_fwhm = _median_even(fwhm_arr)
    skymask = slitmask > 0
    lo = np.clip(np.floor(xfit.astype(np.float64) - median_fwhm / 2.0).astype(np.int64), 0, nx - 2)
    hi = np.clip(np.ceil(xfit.astype(np.float64) + median_fwhm / 2.0).astype(np.int64), 0, nx - 1)
    cols = np.arange(nx)
    for k in range(xfit.shape[0]):
        skymask &= ~((cols[None, :] >= lo[k][:, None]) & (cols[None, :] <= hi[k][:, None]))
    return ObjFindResult(skymask, slit_arr, xfit, fwhm_arr, xfrac, peak_arr)


# --------------------------------------------------------------------------------------
# djs_reject / bspline_longslit
# --------------------------------------------------------------------------------------
def djs_reject(ydata, ymodel, invvar, outmask, inmask=None, upper=None, lower=None, maxrej=None,
               groupbadpix: bool = False, sticky: bool = False) -> tuple[bool, np.ndarray]:
    """Port of idlutils ``djs_reject`` (``invvar`` form, single group dimension). Returns ``(qdone, newmask)``.

    ``maxrej`` limits the rejections per group: the whole vector, or (``groupbadpix``)
    each run of consecutive bad points; within a group only the ``maxrej`` worst
    points are rejected.
    """
    ydata = np.asarray(ydata, dtype=np.float64)
    ydiff = ydata - np.asarray(ymodel, dtype=np.float64)
    sq = np.sqrt(np.asarray(invvar, dtype=np.float64))
    outmask = np.asarray(outmask, dtype=bool)
    badness = np.zeros(ydata.size)
    if lower:
        qbad = ydiff * sq < -lower
        badness += np.maximum(-ydiff * sq, 0) * qbad
    if upper:
        qbad = ydiff * sq > upper
        badness += np.maximum(ydiff * sq, 0) * qbad
    if inmask is not None:
        badness *= inmask
    if sticky:
        badness *= outmask
    if maxrej:
        n = badness.size
        if groupbadpix:
            good = badness == 0
            prev = np.concatenate(([True], good[:-1]))
            nxt = np.concatenate((good[1:], [True]))
            starts = np.flatnonzero(prev & ~good)
            ends = np.flatnonzero(nxt & ~good)
        else:
            starts, ends = np.array([0]), np.array([n - 1])
        for i1, i2 in zip(starts, ends, strict=True):
            nii = i2 - i1 + 1
            seg = badness[i1:i2 + 1]
            if np.count_nonzero(seg) > maxrej:
                isort = np.argsort(seg, kind="stable")
                seg[isort[:nii - maxrej]] = 0
    newmask = badness == 0
    if inmask is not None:
        newmask &= np.asarray(inmask, dtype=bool)
    if sticky:
        newmask &= outmask
    return bool(np.all(newmask == outmask)), newmask


def bspline_longslit(xdata, ydata, invvar, fullbkpt, nord: int = 4, upper: float = 5.0, lower: float = 5.0,
                     maxiter: int = 25, maxrej=None, groupbadpix: bool = False):
    """Port of xidl ``bspline_longslit`` with a unit profile basis (as ``long_skysub`` calls it).

    ``xdata`` must be sorted. Returns ``(sset, yfit, outmask)``. Rejection follows the
    IDL loop: the first ``djs_reject`` call has no ``inmask``, later calls use the
    previous output mask as ``inmask`` (so rejections are cumulative).
    """
    x = np.asarray(xdata, dtype=np.float64)
    y = np.asarray(ydata, dtype=np.float64)
    iv = np.asarray(invvar, dtype=np.float64)
    sset = BsplineSet(fullbkpt, nord)
    maskwork = iv > 0
    yfit = np.zeros(y.size)
    if maskwork.sum() < nord:
        return sset, yfit, maskwork
    iiter, error, qdone, tempin = 0, -1, False, None
    while (error != 0 or not qdone) and iiter <= maxiter:
        ngood = maskwork.sum()
        if ngood <= 1 or not sset.bkmask.any():
            sset.coeff[:] = 0
            iiter = maxiter + 1
        else:
            error, yfit = bspline_fit(x, y, iv * maskwork, sset)
        iiter += 1
        if error == -2:
            return sset, yfit, maskwork
        if error == 0:
            qdone, maskwork = djs_reject(y, yfit, iv, maskwork, inmask=tempin, upper=upper, lower=lower,
                                         maxrej=maxrej, groupbadpix=groupbadpix)
            tempin = maskwork
    return sset, yfit, maskwork


# --------------------------------------------------------------------------------------
# long_skysub / fire_skyshift
# --------------------------------------------------------------------------------------
def skysub(sciimg: np.ndarray, sciivar: np.ndarray, piximg: np.ndarray, slitmask: np.ndarray,
           skymask: np.ndarray | None = None, edgmask: np.ndarray | None = None, bsp: float = 0.6,
           shiftpix: float = 0.0, islit: int | None = None, sigrej: float = 3.0,
           check: Callable | None = None, bkspace_creep: bool = True) -> np.ndarray:
    """Port of xidl ``long_skysub`` and ``Extract/fire_skyshift.pro`` (``shiftpix`` != 0).

    Per slit: sort the sky pixels (``slitmask``, ``skymask``, ``sciivar > 0``, not
    ``edgmask``) by ``piximg``; if more than ``ny`` have sky > 1, fit ln(sky) with a
    b-spline and drop pixels with ``(sky - exp(fit))*sqrt(ivar)`` outside (-4, 5);
    then fit the sky with ``bspline_longslit`` (``bkspace = bsp``, 3-sigma,
    ``maxrej = 10`` per run of bad pixels) and evaluate it at ``piximg + shiftpix``
    for every pixel of the slit. Returns a float32 ``[ny, nx]`` sky image.
    ``check(slitid, wsky, sky, yfit)`` replaces the IDL ``/CHK`` plot.

    ``bkspace_creep`` (default True, IDL parity): idlutils ``bspline_bkpts`` writes the
    realised breakpoint spacing ``range/(nbkpts-1)`` (>= the request) back into its
    ``bkspace`` keyword, which IDL passes by reference, so ``bsp`` grows a little at
    every call (two per slit) and later orders get coarser breakpoints (about +1% by
    the last order). ``False`` uses the requested ``bsp`` for every fit.
    """
    sciimg = np.asarray(sciimg, dtype=F32)
    sciivar = np.asarray(sciivar, dtype=F32)
    piximg = np.asarray(piximg, dtype=F32)
    ny = sciimg.shape[0]
    nslit = int(slitmask.max())
    sky_image = np.zeros_like(sciimg)
    if skymask is None:
        skymask = np.ones(slitmask.shape, dtype=bool)
    if edgmask is None:
        edgmask = np.zeros(slitmask.shape, dtype=bool)
    sky_slitmask = slitmask * ((np.asarray(skymask) != 0) & (sciivar > 0) & (np.asarray(edgmask) == 0))
    if islit:
        if islit > nslit:
            raise ValueError("islit cannot be larger than nslit")
        slit_vec = [islit]
    else:
        slit_vec = range(1, nslit + 1)
    flat_pix, flat_sci, flat_ivar = piximg.ravel(), sciimg.ravel(), sciivar.ravel()
    flat_sky = sky_slitmask.ravel()
    for slitid in slit_vec:
        isky = np.flatnonzero(flat_sky == slitid)
        if isky.size < 10:
            warnings.warn(f"Not enough sky pixels found in slit {slitid} ({isky.size})", stacklevel=2)
            continue
        isky = isky[np.argsort(flat_pix[isky], kind="stable")]
        wsky = flat_pix[isky].astype(np.float64)
        sky = flat_sci[isky]
        sky_ivar = flat_ivar[isky].copy()
        pos = np.flatnonzero((sky > 1.0) & (sky_ivar > 0.0))
        if pos.size > ny:
            lsky = np.log(sky[pos]).astype(F32)
            lsky_ivar = np.full(pos.size, 0.1)
            skybkpt = bspline_bkpts(wsky[pos].astype(F32), nord=4, bkspace=bsp)
            if bkspace_creep:
                bsp = float(skybkpt[4] - skybkpt[3])
            _, lsky_fit, _ = bspline_longslit(wsky[pos], lsky, lsky_ivar, skybkpt, upper=sigrej, lower=sigrej,
                                              groupbadpix=True)
            res = (sky[pos] - np.exp(lsky_fit)) * np.sqrt(sky_ivar[pos].astype(np.float64))
            lmask = (res < 5.0) & (res > -4.0)
            sky_ivar[pos] = sky_ivar[pos] * lmask
        fullbkpt = bspline_bkpts(wsky.astype(F32), nord=4, bkspace=bsp)
        if bkspace_creep:
            bsp = float(fullbkpt[4] - fullbkpt[3])     # bspline_bkpts: bkspace = bkpt[1] - bkpt[0]
        skyset, yfit, _ = bspline_longslit(wsky, sky, sky_ivar, fullbkpt, groupbadpix=True, maxrej=10,
                                           upper=sigrej, lower=sigrej)
        allp = slitmask == slitid
        xeval = (piximg[allp] + F32(shiftpix)).astype(F32)
        sky_image[allp] = bspline_valu(xeval, skyset).astype(F32)
        if check is not None:
            check(slitid, wsky, sky, yfit)
    return sky_image


# --------------------------------------------------------------------------------------
# fire_skymodel
# --------------------------------------------------------------------------------------
def fire_skymodel(sciimg: np.ndarray, sciivar: np.ndarray, piximg: np.ndarray,
                  tset_slits: tuple[TraceSet, TraceSet], shiftpix: float = 0.0,
                  skymask: np.ndarray | None = None, objfind: Callable | None = None,
                  bsp: float = 1.0, fwhm: float = 2.5, check: Callable | None = None) -> np.ndarray:
    """Port of ``Extract/fire_skymodel.pro`` (``fire_skymodel``): global b-spline sky model, float32 ``[ny, nx]``.

    Object pixels are masked with ``long_objfind(nperslit=1, fwhm=2.5)``'s sky mask
    (``objfind`` overrides the finder: ``objfind(sciimg, tset_slits, invvar=, nperslit=,
    fwhm=)`` must return an object with a ``skymask`` attribute; or pass ``skymask``
    directly). ``shiftpix`` != 0 selects the ``fire_skyshift`` evaluation. The
    ``tweak_skymask`` hack (hard-wired off) and the ``DATA=`` file-reading interface are
    not ported. ``check(slitid, wsky, sky, yfit)`` replaces ``/CHK``.
    """
    if skymask is None:
        finder = objfind if objfind is not None else objfind_skymask
        found = finder(sciimg, tset_slits, invvar=sciivar, nperslit=1, fwhm=fwhm)
        skymask = getattr(found, "skymask", found)
    slitmask = slits2mask(tset_slits)
    edgmask = slits2x(tset_slits, tol_edg=0).edgmask      # "aggressive edge masking" (TOL_EDG = 0)
    return skysub(sciimg, sciivar, piximg, slitmask, skymask, edgmask, bsp=bsp,
                  shiftpix=shiftpix if shiftpix else 0.0, check=check)


# --------------------------------------------------------------------------------------
# fire_pipe separate-sky-frame branch
# --------------------------------------------------------------------------------------
def flexure_shiftpix(skyimg: np.ndarray, sciimg: np.ndarray, maxlag: int = 5, maxshift: float = 2.0) -> float:
    """Spectral flexure between a blank-sky frame and the science frame (``fire_pipe.pro`` ~l.465-481).

    IDL: ``ccorr = convol_fft(skyimg, sciimg, /correlate)`` (zero-padded, so a linear
    correlation), ``ycc = ccorr[1023, 1023-5:1023+5]`` = zero spatial lag, spectral lags
    -5..5, ``c(d) = sum skyimg[y+d, x] * sciimg[y, x]``. Those 11 values are computed
    here directly (identical up to the FFT's rounding and an overall scale). A 4th-order
    polynomial is fit to them and its maximum on the grid ``-5 + 0.01*i`` (i < 1100) is
    the shift. ``|shift| > maxshift`` -> warning and 0 (IDL sets 0 and ``stop``-s).
    """
    sky = np.asarray(skyimg, dtype=np.float64)
    sci = np.asarray(sciimg, dtype=np.float64)
    ny = sky.shape[0]
    lags = np.arange(-maxlag, maxlag + 1)
    ycc = np.empty(lags.size)
    for k, d in enumerate(lags):
        if d >= 0:
            ycc[k] = np.sum(sky[d:ny] * sci[0:ny - d])
        else:
            ycc[k] = np.sum(sky[0:ny + d] * sci[-d:ny])
    xcc = lags.astype(np.float64)
    coeffs = poly_fit(xcc, ycc / np.max(np.abs(ycc)), 4)
    xfine = (F32(-maxlag) + F32(0.01) * np.arange(1100 * maxlag // 5, dtype=F32)).astype(np.float64)
    yfine = np.polynomial.polynomial.polyval(xfine, coeffs)
    shiftpix = float(F32(xfine[int(np.argmax(yfine))]))
    if abs(shiftpix) > maxshift:
        warnings.warn(f"anomalously high flexure shift {shiftpix:.2f} pix; setting it to zero", stacklevel=2)
        shiftpix = 0.0
    return shiftpix


def oh_ratio_correct(skyimage: np.ndarray, sciimg: np.ndarray, waveimg: np.ndarray, ohcorrect: bool = False,
                     ohlist: tuple[np.ndarray, np.ndarray] | None = None, min_strength: float = 1.0,
                     dv_kms: float = 50.0) -> tuple[np.ndarray, np.ndarray]:
    """OH-line ratio block of the separate-sky branch (``fire_pipe.pro`` ~l.485-497).

    For each line of ``Arcs/FIRE_OH_R6000.lst`` with strength > 1, pixels with
    ``|waveimg - lambda|/lambda < 50/299793`` are scaled by ``median(sci/sky)`` there,
    sequentially (overlapping lines are scaled more than once, as in IDL). IDL has this
    disabled (``ohcorrect = 0``), which is the default here: the sky is returned
    unchanged. ``waveimg`` is linear wavelength (IDL ``10^ArcImg``). Returns
    ``(skyimage, ohmask)``.
    """
    sky = np.array(skyimage, dtype=F32, copy=True)
    ohmask = np.zeros(sky.shape, dtype=F32)
    if not ohcorrect:
        return sky, ohmask
    if ohlist is None:
        from firehose_pyro.paths import data_path
        tab = np.loadtxt(data_path("arcs/FIRE_OH_R6000.lst"), usecols=(0, 1))
        ohlist = (tab[:, 0], tab[:, 1])
    ohwv, ohstr = (np.asarray(a, dtype=np.float64) for a in ohlist)
    sci = np.asarray(sciimg, dtype=F32)
    wave = np.asarray(waveimg, dtype=np.float64)
    for lam, strength in zip(ohwv[ohstr > min_strength], ohstr[ohstr > min_strength], strict=True):
        flag = np.abs(wave - lam) / lam < dv_kms / 299793.0
        if flag.any():
            ratio = np.sort((sci[flag] / sky[flag]).ravel())
            ratio = ratio[ratio.size // 2]                   # IDL median (no /EVEN)
            sky[flag] = sky[flag] * F32(ratio)
            ohmask[flag] = strength
    return sky, ohmask


def separate_sky_model(skyimg: np.ndarray, skyivar: np.ndarray, sky_piximg: np.ndarray, sciimg: np.ndarray,
                       tset_slits: tuple[TraceSet, TraceSet], shiftpix: float | None = None,
                       waveimg: np.ndarray | None = None, ohcorrect: bool = False,
                       **kw) -> tuple[np.ndarray, float]:
    """``fire_pipe.pro`` separate-sky-frame branch (``SEP_SKY_EXP``, ~l.448-500).

    ``sky_piximg`` is ``fire_makescipix(skyimg, tset_slits, arc2=arcimg)`` (tilts stage).
    The flexure ``shiftpix`` (measured with :func:`flexure_shiftpix` unless given) is
    applied by evaluating the sky frame's b-spline at ``sky_piximg + shiftpix``.
    The OH ratio rescaling runs only with ``ohcorrect=True`` (IDL: disabled) and then
    needs ``waveimg`` (linear wavelength). Returns ``(skyimage, shiftpix)``.
    """
    if shiftpix is None:
        shiftpix = flexure_shiftpix(skyimg, sciimg)
    skyimage = fire_skymodel(skyimg, skyivar, sky_piximg, tset_slits, shiftpix=shiftpix, **kw)
    if ohcorrect:
        if waveimg is None:
            raise ValueError("ohcorrect needs waveimg")
        skyimage, _ = oh_ratio_correct(skyimage, sciimg, waveimg, ohcorrect=True)
    return skyimage, shiftpix
