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
* object masking through :func:`firehose_pyro.echelle.findobj.long_objfind` (``SKYMASK``)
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

Object masking
--------------
``fire_skymodel`` only uses the ``SKYMASK`` output of ``long_objfind(nperslit=1,
fwhm=2.5)``, i.e. slit pixels not within +-median(FWHM)/2 of a traced object. The full
port lives in :func:`firehose_pyro.echelle.findobj.long_objfind`; :func:`fire_skymodel`
takes an ``objfind`` callable or a precomputed ``skymask`` to override it.

Orientation: numpy ``[y, x]`` with y = spectral (IDL second index), x = spatial.
Slit/order ids are 1-based as in IDL (``slitmask`` value 1 = order 31).

IDL behaviour kept on purpose
-----------------------------
* ``fire_skymodel`` calls ``long_slits2x(..., TOL_EDG=0)`` for the "aggressive edge
  masking because of order flexure"; with a tolerance of 0 the edge mask is
  (essentially) empty, so no edge pixels are actually excluded.
* ``bsp = 1.0`` (fire_skymodel), not the ``long_skysub`` default of 0.6.
* **bkspace creep (IDL side effect; fixed by default, owner decision 2026-11-27, PUNCHLIST 24;
  flag ``bkspace_creep``):** idlutils ``bspline_bkpts`` overwrites its ``bkspace`` keyword with
  the realised spacing ``range/(nbkpts-1)``; IDL passes ``bsp`` by reference through
  ``long_skysub``, so it grows at every call (two per order) and the last orders are fit with
  ~1% coarser breakpoints than requested. ``bkspace_creep=False`` (default) uses the requested
  spacing for every order; ``True`` (``--idl2019``, golden tests) reproduces IDL. Without the
  creep, orders 29-11 of every frame differ from IDL by ~0.03 sigma.
* Because of the creep, ``long(range/bkspace)`` is often within float32 rounding of an
  integer. IDL evaluated it from its float64 ``piximg`` (only a float32 copy survives in
  ``Final`` ext 3), so in 0-4 orders per frame the IDL breakpoint count differs by one from
  ours, and the difference propagates to later orders through ``bsp``. This cannot be
  reproduced from the saved products; ``skysub(nbkpts_hook=)`` lets tests show that it is
  the only difference (all 24 Jan 2019 tellurics then match at ~1e-5 sigma).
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

from firehose_pyro.echelle._idl_numerics import (
    BsplineSet,
    bspline_bkpts,
    bspline_fit,
    bspline_valu,
    poly_fit,
)
from firehose_pyro.echelle.findobj import long_objfind
from firehose_pyro.echelle.ordermask import slits2mask
from firehose_pyro.echelle.traceset import TraceSet

F32 = np.float32

__all__ = [
    "fire_skymodel", "skysub", "bspline_longslit", "djs_reject", "slits2x",
    "flexure_shiftpix", "oh_ratio_correct", "separate_sky_model",
]


def _idl_round(x):
    """IDL ``round``: half away from zero."""
    x = np.asarray(x)
    return np.where(x >= 0, np.floor(x + 0.5), np.ceil(x - 0.5)).astype(np.int64)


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
           check: Callable | None = None, bkspace_creep: bool = False,
           nbkpts_hook: Callable | None = None, state: dict | None = None,
           ximg: np.ndarray | None = None, spatial_npoly: int = 0) -> np.ndarray:
    """Port of xidl ``long_skysub`` and ``Extract/fire_skyshift.pro`` (``shiftpix`` != 0).

    Per slit: sort the sky pixels (``slitmask``, ``skymask``, ``sciivar > 0``, not
    ``edgmask``) by ``piximg``; if more than ``ny`` have sky > 1, fit ln(sky) with a
    b-spline and drop pixels with ``(sky - exp(fit))*sqrt(ivar)`` outside (-4, 5);
    then fit the sky with ``bspline_longslit`` (``bkspace = bsp``, 3-sigma,
    ``maxrej = 10`` per run of bad pixels) and evaluate it at ``piximg + shiftpix``
    for every pixel of the slit. Returns a float32 ``[ny, nx]`` sky image.
    ``check(slitid, wsky, sky, yfit)`` replaces the IDL ``/CHK`` plot.

    ``bkspace_creep`` (default False; True = IDL parity): idlutils ``bspline_bkpts`` writes the
    realised breakpoint spacing ``range/(nbkpts-1)`` (>= the request) back into its
    ``bkspace`` keyword, which IDL passes by reference, so ``bsp`` grows a little at
    every call (two per slit) and later orders get coarser breakpoints (about +1% by
    the last order). ``False`` uses the requested ``bsp`` for every fit.

    Because of the creep, the breakpoint count ``long(range/bsp) + 1`` of a fit can sit
    within float32 rounding of an integer; IDL evaluated it with its float64 ``piximg``,
    of which only a float32 copy survives (``Final`` ext 3), so such knife-edge cases can
    resolve differently. Diagnostics/tests: ``nbkpts_hook(slitid, which, nb)`` (``which`` is
    ``'lsky'`` or ``'sky'``) may return another breakpoint count, and ``state`` (a dict)
    receives the final ``bsp`` under ``'bsp'``.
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
            skybkpt = _bkpts(wsky[pos], bsp, nbkpts_hook, slitid, "lsky")
            if bkspace_creep:
                bsp = float(skybkpt[4] - skybkpt[3])
            _, lsky_fit, _ = bspline_longslit(wsky[pos], lsky, lsky_ivar, skybkpt, upper=sigrej, lower=sigrej,
                                              groupbadpix=True)
            res = (sky[pos] - np.exp(lsky_fit)) * np.sqrt(sky_ivar[pos].astype(np.float64))
            lmask = (res < 5.0) & (res > -4.0)
            sky_ivar[pos] = sky_ivar[pos] * lmask
        fullbkpt = _bkpts(wsky, bsp, nbkpts_hook, slitid, "sky")
        if bkspace_creep:
            bsp = float(fullbkpt[4] - fullbkpt[3])     # bspline_bkpts: bkspace = bkpt[1] - bkpt[0]
        allp = slitmask == slitid
        xeval = (piximg[allp] + F32(shiftpix)).astype(F32)
        if spatial_npoly > 0 and ximg is not None:
            # Experimental (PUNCHLIST 59): B-spline in wavelength x Legendre(slit position), so the sky's
            # illumination gradient along the slit is modelled (object pixels already excluded by skymask).
            from firehose_pyro.echelle import _extract_numerics as XN
            xs = np.asarray(ximg, dtype=np.float64).ravel()[isky]
            basis = XN.flegendre(2.0 * xs - 1.0, spatial_npoly)
            r = XN.bspline_longslit(wsky, sky.astype(np.float64), sky_ivar.astype(np.float64), basis,
                                    fullbkpt=fullbkpt, upper=sigrej, lower=sigrej, groupbadpix=True, maxrej=10)
            if r.sset is not None:
                sset2 = XN.Bspline(r.sset.fullbkpt, r.sset.nord, npoly=spatial_npoly)
                sset2.coeff = r.sset.coeff.copy()
                sset2.bkmask = r.sset.bkmask.copy()
                sset2.xmin, sset2.xmax = 0.0, 1.0
                sky_image[allp] = XN.bspline_valu(xeval.astype(np.float64), sset2,
                                                  x2=np.asarray(ximg, dtype=np.float64)[allp]).astype(F32)
                if check is not None:
                    check(slitid, wsky, sky, r.yfit)
                continue
        skyset, yfit, _ = bspline_longslit(wsky, sky, sky_ivar, fullbkpt, groupbadpix=True, maxrej=10,
                                           upper=sigrej, lower=sigrej)
        sky_image[allp] = bspline_valu(xeval, skyset).astype(F32)
        if check is not None:
            check(slitid, wsky, sky, yfit)
    if state is not None:
        state["bsp"] = bsp
    return sky_image


def _bkpts(x, bsp, hook, slitid, which):
    """``bspline_bkpts(x, nord=4, bkspace=bsp)``, optionally with the breakpoint count overridden."""
    x = np.asarray(x, dtype=F32)
    fb = bspline_bkpts(x, nord=4, bkspace=bsp)
    if hook is not None:
        nb = fb.size - 6
        nb_new = hook(slitid, which, nb)
        if nb_new != nb:
            fb = bspline_bkpts(x, nord=4, nbkpts=nb_new)
    return fb


# --------------------------------------------------------------------------------------
# fire_skymodel
# --------------------------------------------------------------------------------------
def fire_skymodel(sciimg: np.ndarray, sciivar: np.ndarray, piximg: np.ndarray,
                  tset_slits: tuple[TraceSet, TraceSet], shiftpix: float = 0.0,
                  skymask: np.ndarray | None = None, objfind: Callable | None = None,
                  bsp: float = 1.0, fwhm: float = 2.5, check: Callable | None = None,
                  bkspace_creep: bool = False, spatial_npoly: int = 0) -> np.ndarray:
    """Port of ``Extract/fire_skymodel.pro`` (``fire_skymodel``): global b-spline sky model, float32 ``[ny, nx]``.

    Object pixels are masked with ``findobj.long_objfind(nperslit=1, fwhm=2.5)``'s sky mask
    (``objfind(sciimg, tset_slits, invvar=, nperslit=, fwhm=)`` overrides the finder and must
    return an object with a ``skymask`` attribute, or pass ``skymask`` directly).
    ``shiftpix`` != 0 selects the ``fire_skyshift`` evaluation. The ``tweak_skymask`` hack
    (hard-wired off) and the ``DATA=`` file-reading interface are not ported.
    ``check(slitid, wsky, sky, yfit)`` replaces ``/CHK``. ``bkspace_creep=True`` reproduces IDL's
    breakpoint-spacing creep (module docstring; default False).
    """
    if skymask is None:
        if objfind is None:
            found = long_objfind(sciimg, tset_slits, invvar=sciivar, nperslit=1, fwhm=fwhm, masks=True)
        else:
            found = objfind(sciimg, tset_slits, invvar=sciivar, nperslit=1, fwhm=fwhm)
        skymask = getattr(found, "skymask", found)   # None (no object found): IDL leaves skymask undefined
    slitmask = slits2mask(tset_slits)
    sc = slits2x(tset_slits, tol_edg=0)
    edgmask = sc.edgmask                                   # "aggressive edge masking" (TOL_EDG = 0)
    return skysub(sciimg, sciivar, piximg, slitmask, skymask, edgmask, bsp=bsp,
                  shiftpix=shiftpix if shiftpix else 0.0, check=check, bkspace_creep=bkspace_creep,
                  ximg=sc.ximg if spatial_npoly else None, spatial_npoly=spatial_npoly)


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
