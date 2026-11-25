"""Slit tilts and the pixel image (``piximg``) for FIRE echelle frames.

Port of ``Flat/fire_makescipix.pro`` (``fire_makescipix``) and
``Flat/fire_wavepix.pro`` (``fire_wavepix``), with the xidl helpers they use:
``long_wpix2image``, ``long_slits2mask``, ``long_slits2x``,
``long_surf_trace2d`` (``Spec/Longslit/pro``) and ``Flat/fire_ordermask.pro``.

The pixel image gives, at every detector pixel inside an order, the spectral
pixel coordinate (numpy row) of the iso-wavelength line through that pixel,
measured at the slit centre. It is built by tracing bright arc/sky lines across
the slit, fitting a 2D Legendre surface per order (lines from the order and its
two neighbours), and finally nudging the tilt per order by a chi-square
search on the brightest line.

Orientation: inputs are processed frames (``proc``), numpy ``[y, x]`` with
y = spectral (IDL second index) and x = spatial. Order index ``islit`` 0 is
echelle order 31 (``order = 31 - islit``).

Legacy paths not ported: ``Flat/fire_makepix.pro`` (no callers; uses
``long_wavepix``) and ``fire_find_skylines`` (call commented out in
``fire_wavepix``). The ``PIXIMG_IN`` and ``/THAR`` continuum-subtraction
branches of ``fire_wavepix`` are not reachable from FIREHOSE's calls and are
not ported (``/THAR`` raises ``NotImplementedError``).

IDL behaviour reproduced on purpose (flagged for the owner)
------------------------------------------------------------
* ``long_wpix2image`` derives the number of t (spectral) and y (spatial)
  Legendre terms with the two ``total(abs(coeff), dim)`` calls swapped. With
  FIRE's 4 t x 3 y fit it therefore evaluates t-orders 0..2 and y-orders 0..3:
  the cubic spectral terms of every order's surface are silently dropped
  (and the absent y^3 terms are zero). The IDL piximg, the tweak step and all
  downstream sky models depend on this, so we keep it; ``fix_wpix2image_bug``
  evaluates the full surface instead.
* In the ``arc2`` branch (every FIREHOSE call), ``fire_makescipix`` re-runs
  ``fire_wavepix`` on ``arc2`` for "bad" slits; every caller passes
  ``arc2 = arcimg``, so the second pass is identical to the first and is a
  no-op. We skip it when ``arc2 is arcimg`` (or equal).
* ``fire_wavepix`` passes ``funcname='poly'`` to ``xy2traceset``, which only
  knows ``func=``; the fits are Legendre. For 2 coefficients that is the
  same straight line.
* The global (multi-order) fit uses the ``ncoeff`` left over from the last
  slit processed in the per-slit loop (the narrowest order).

Interactive ``/CHK`` displays become an optional ``chk`` callback.

Numerics
--------
The idlutils/xidl/astrolib primitives (bspline_iterfit, trace_crude/fweight/
gweight, xy2traceset, x_fndpeaks, robust_poly_fit, djs_avsigclip, IDL
INTERPOL/INTERPOLATE) are re-implemented in the private module
:mod:`firehose_pyro.echelle._idl_numerics` rather than taken from PypeIt; the
PypeIt 3.0 equivalents differ in knot placement/precision, rejection and
centroid-window conventions, which matter at the 0.01-pixel level here.
Flagged for the owner: this departs from "PypeIt as the numerical library".

Validation (Jan 2019 golden data, ``tests/test_golden_tilts.py``)
-----------------------------------------------------------------
The golden ``Flat/piximg_flats_*.fits`` were made by ``fire_makeflat`` from
the second ThAr of each night (fire_1002/2002/3002) and from the padded,
pre-illumination-tweak slit edges (``SlitEdges.from_ostr``), not from the
``Orders_*.fits`` on disk, which ``fire_superfast_superflat(/TWEAK)``
overwrote afterwards. With those inputs the port matches IDL to a per-order
median of <= 0.003 pix and p95 <= 0.035 pix in orders 31-12, except order 29
on night 1 (p95 0.10; the tweak chi^2 has two nearly equal minima). Order 11
(only 3 ThAr lines; surface mostly extrapolated; nearly flat tweak chi^2)
differs by p95 0.23-0.46 pix: bilinear in (row, slit position), i.e. in the
low-order surface terms and the tweak, both ill-conditioned for that order.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache

import numpy as np
from astropy.io import fits

from firehose_pyro.echelle import _idl_numerics as idl
from firehose_pyro.echelle._tilts_slits import SlitEdges
from firehose_pyro.echelle.proc import badpixfix
from firehose_pyro.paths import data_path

log = logging.getLogger(__name__)

F32 = np.float32
NORDERS = 21


# ---------------------------------------------------------------------------
# slit geometry (xidl Longslit/Slits, Flat/fire_ordermask.pro)
# ---------------------------------------------------------------------------
def _idl_round(x):
    """IDL ``ROUND``: half away from zero."""
    return np.where(x >= 0, np.floor(x + 0.5), -np.floor(-x + 0.5)).astype(np.int64)


def slits2mask(slits: SlitEdges) -> np.ndarray:
    """Port of xidl ``long_slits2mask``: numpy ``[y, x]`` int image, slit number (1-based) or 0."""
    nx, ny = slits.dims
    left, right = slits.edges()
    cols = np.arange(nx)[None, :]
    mask = np.zeros((ny, nx), dtype=np.int16)
    for islit in range(slits.nslit):
        x1 = np.maximum(_idl_round(left[:, islit]), 0)[:, None]
        x2 = np.minimum(_idl_round(right[:, islit]), nx - 1)[:, None]
        mask[(cols >= x1) & (cols <= x2)] = islit + 1
    return mask


def slits2x(slits: SlitEdges) -> np.ndarray:
    """Port of xidl ``long_slits2x``: fractional slit position (0 at left edge, 1 at right), float32."""
    nx, ny = slits.dims
    left, right = slits.edges()
    cols = np.arange(nx)[None, :]
    ximg = np.zeros((ny, nx), dtype=F32)
    for islit in range(slits.nslit):
        xx1, xx2 = left[:, islit], right[:, islit]
        xsize = xx2 - xx1
        if np.any(xsize <= 0):
            raise ValueError(f"long_slits2x: slit {islit + 1} has non-positive width")
        ix1 = np.minimum(np.maximum(np.ceil(xx1), 0), nx - 1)[:, None]
        ix2 = np.maximum(np.minimum(np.floor(xx2), nx - 1), 0)[:, None]
        sel = (cols >= ix1) & (cols <= ix2)
        val = (cols - xx1[:, None]) / xsize[:, None]
        ximg[sel] = val[sel]
    return ximg


@cache
def _wvmap_archive() -> np.ndarray:
    with fits.open(data_path("calib/fire_wvmap_archive.fits.gz"), memmap=False) as h:
        return np.asarray(h[0].data, dtype=np.float64)


def ordermask(slits: SlitEdges, fsr: bool = False, cryo_factor: float = 0.9875, width: float = 0.8,
              archive_shift: int = 34) -> np.ndarray:
    """Port of ``Flat/fire_ordermask.pro``: echelle order number per pixel (numpy ``[y, x]``), 0 outside.

    ``fsr=True`` also trims each order to +/- ``width`` free spectral ranges
    around its blaze wavelength, using the packaged archive wavelength map
    shifted by ``archive_shift`` columns. The reference source uses 34; the
    order-tracing stage found that the Jan 2019 products need 44 (the
    commented-out value). The FSR mask is only used on the single-frame path
    of :func:`makescipix`, which no FIREHOSE caller takes.
    """
    nx, ny = slits.dims
    om = slits2mask(slits).astype(np.int32)
    om[om > 0] = 32 - om[om > 0]
    yarr = np.arange(ny)[:, None]
    if fsr:
        arch = np.roll(10.0 ** _wvmap_archive(), archive_shift, axis=1)   # IDL shift(..., 34, 0): along x
        lines_per_micron = 54.49 / 1000.0
        blaze = 46.0 * 3.14159 / 180.0
        orders = 11 + np.arange(21)
        lam0 = (2 / lines_per_micron * np.sin(blaze)) / orders.astype(F32) * 10000.0 * cryo_factor
        fsrs = lam0 / orders
        left, right = slits.edges()
        mid = (left + right) / 2.0
        for o in orders:
            lo = lam0[o - 11] - width * fsrs[o - 11]
            hi = lam0[o - 11] + width * fsrs[o - 11]
            xs = np.clip(np.trunc(mid[:, 31 - o]).astype(np.int64), 0, nx - 1)
            waves = arch[np.arange(ny), xs]
            gd = np.flatnonzero((waves > lo) & (waves < hi))
            if gd.size == 0:
                raise RuntimeError("fire_ordermask: mask error")
            om[(om == o) & ((yarr > gd.max()) | (yarr < gd.min()))] = 0
    if not fsr:
        om = om * ((om != 31) | ((yarr > 660.0) & (om == 31)))
    om = om * ((om != 30) | ((yarr > 317.0) & (om == 30)))
    om = om * ((om != 29) | ((yarr > 49.0) & (om == 29)))
    return om


# ---------------------------------------------------------------------------
# 2D surface (xidl long_surf_trace2d, long_wpix2image)
# ---------------------------------------------------------------------------
def surf_trace2d(t, y, xcen, xerr, nycoeff: int, ntcoeff: int, sigrej: float = 4.0, adderr: float = 0.03):
    """Port of xidl ``long_surf_trace2d``: 2D Legendre fit of ``xcen(t, y)`` with 3 rejection passes.

    Returns ``res`` ordered ``res[j * ntcoeff + i]`` (i = t order, j = y order), as in IDL.
    """
    t, y, xcen = (np.ravel(np.asarray(a, dtype=np.float64)) for a in (t, y, xcen))
    xerr = np.ravel(np.asarray(xerr, dtype=F32))
    invvar = (1.0 / (np.abs(xerr.astype(np.float64)) + adderr) ** 2) * ((xerr < 90.0) & (xerr > 0))
    worky = idl.flegendre(y, nycoeff)
    workt = idl.flegendre(t, ntcoeff)
    work2d = np.empty((t.size, nycoeff * ntcoeff))
    for i in range(ntcoeff):
        for j in range(nycoeff):
            work2d[:, j * ntcoeff + i] = worky[:, j] * workt[:, i]
    mask = invvar > 0
    res = np.zeros(nycoeff * ntcoeff)
    for _ in range(3):
        sw = np.sqrt(invvar * mask)
        res, *_ = np.linalg.lstsq(work2d * sw[:, None], xcen * sw, rcond=None)
        surffit = work2d @ res
        resid = (xcen - surffit) * sw
        out = resid**2 > sigrej**2
        if not out.any():
            break
        mask[out] = False
    return res


@dataclass
class TiltSet:
    """``tset2d`` from ``fire_wavepix``: per-slit 2D Legendre coefficients ``coeff2d[islit, i_t, j_y]`` (float32)."""

    coeff2d: np.ndarray
    xmin: float = 0.0
    xmax: float = 2047.0
    ymin: float = 0.0
    ymax: float = 1.0
    dims: tuple[int, int] = (2048, 2048)
    bad_slits: list[int] = field(default_factory=list)
    nlines: np.ndarray | None = None     # good lines kept per slit


def wpix2image(tset2d: TiltSet, slits: SlitEdges, fix_wpix2image_bug: bool = False) -> np.ndarray:
    """Port of xidl ``long_wpix2image``: evaluate the per-slit surfaces into a float64 pixel image.

    See the module docstring for the swapped coefficient-count bug kept by default.
    """
    nx, ny = tset2d.dims
    maskim = slits2mask(slits)
    slitpos = slits2x(slits)
    pix = np.zeros((ny, nx))
    rows = np.broadcast_to(np.arange(ny)[:, None], (ny, nx))
    for jslit in range(slits.nslit):
        sel = maskim == jslit + 1
        if not sel.any():
            log.warning("long_wpix2image: slit %d has no pixels mapped", jslit)
            continue
        coeff = tset2d.coeff2d[jslit].astype(np.float64)          # [i_t, j_y]
        nz_t = np.flatnonzero(np.abs(coeff).sum(axis=1) > 0)
        nz_y = np.flatnonzero(np.abs(coeff).sum(axis=0) > 0)
        if fix_wpix2image_bug:
            nt = nz_t.max() + 1 if nz_t.size else 0
            nyc = nz_y.max() + 1 if nz_y.size else 0
        else:   # IDL: nxcoeff from total(...,1) (indexed by y), nycoeff from total(...,2) (indexed by t)
            nt = nz_y.max() + 1 if nz_y.size else 0
            nyc = nz_t.max() + 1 if nz_t.size else 0
        if nt == 0 or nyc == 0:
            raise RuntimeError(f"long_wpix2image: coefficient numbers make no sense for slit {jslit + 1}")
        t = 2.0 * (rows[sel].astype(np.float64) - tset2d.xmin) / (tset2d.xmax - tset2d.xmin) - 1.0
        y = 2.0 * (slitpos[sel].astype(np.float64) - tset2d.ymin) / (tset2d.ymax - tset2d.ymin) - 1.0
        tb = idl.flegendre(t, nt)
        yb = idl.flegendre(y, nyc)
        val = np.zeros(t.size)
        for ix in range(nt):
            for iy in range(nyc):
                c = coeff[ix, iy] if (ix < coeff.shape[0] and iy < coeff.shape[1]) else 0.0
                val += tb[:, ix] * yb[:, iy] * c
        pix[sel] = val
    return pix


# ---------------------------------------------------------------------------
# fire_wavepix
# ---------------------------------------------------------------------------
def _fndpeaks(spec, **kw) -> np.ndarray:
    """``x_fndpeaks`` returning IDL's scalar -1 (as ``[-1.]``) when nothing is found."""
    c = idl.x_fndpeaks(spec, **kw)
    return c if c.size else np.array([-1.0])


def _nelem(peaks) -> int:
    return int(np.size(peaks))


def _sub(arr1d: np.ndarray, idx) -> np.ndarray:
    """IDL subscripting with a float array: truncate, clip to bounds."""
    i = np.trunc(np.asarray(idx, dtype=np.float64)).astype(np.int64)
    return arr1d[np.clip(i, 0, arr1d.size - 1)]


def _iterstat_median_cols(sub: np.ndarray) -> np.ndarray:
    """``djs_iterstat(sigrej=2).median`` of each column of ``sub`` (rows = samples)."""
    return np.array([idl.djs_iterstat(sub[:, j], sigrej=2.0)[1] for j in range(sub.shape[1])], dtype=F32)


def wavepix(arcimg: np.ndarray, slits: SlitEdges, nsig: float = 7.0, med_err: float = 0.3,
            box_radius: float = 5.0, fwhm: float = 5.0, only_slits=None, thar: bool = False,
            chk: Callable | None = None, mask_badpix: bool = True) -> TiltSet:
    """Port of ``Flat/fire_wavepix.pro`` (``fire_wavepix``): trace arc/sky lines and fit tilt surfaces.

    ``arcimg``: processed frame, numpy ``[y, x]``. Defaults are those in effect
    for FIREHOSE's calls (none of ``pkwdth``, ``toler``, ``sig_thresh`` is
    passed, so ``x_fndpeaks`` uses its own defaults). ``only_slits`` is 1-based.
    ``chk(stage, **info)`` is called with diagnostics in place of IDL's plots.
    """
    if thar:
        raise NotImplementedError("fire_wavepix /THAR continuum subtraction is not ported")
    del nsig, box_radius  # nsig only used in the PIXIMG_IN branch; box_radius fixed below
    box_radius = 5.0
    arc = np.asarray(arcimg, dtype=F32)
    if mask_badpix:
        arc = badpixfix(arc)
    ny_img = arc.shape[0]
    left, right = slits.edges()                      # (ny, nslit)
    edge_sep = right - left
    nslit = slits.nslit
    med_width = np.median(edge_sep, axis=0)
    slit_order = np.argsort(med_width, kind="stable")[::-1]
    only = np.arange(nslit) + 1 if only_slits is None else np.asarray(only_slits)
    fwhm_arr = np.full(nslit, fwhm, dtype=F32)
    pkwdth, toler, fordr, thin, slit_margin = 3, 1.0, 9, True, -1
    nave, maxshift0, maxshifte = 5, 3.0, 3.0
    me = F32(med_err)

    coeff2d = np.zeros((nslit, 5, 5), dtype=F32)
    tarr = np.zeros((nslit, 500, 200), dtype=F32)
    yarr = np.full((nslit, 500, 200), -2.0, dtype=F32)
    err_arr = np.zeros((nslit, 500, 200), dtype=F32)
    pk_arr = np.zeros((nslit, 500, 200), dtype=F32)
    bad_slits: list[int] = []
    nlines = np.zeros(nslit, dtype=int)
    medtilt = None
    ncoeff = 3

    for ii in range(nslit):
        islit = int(slit_order[ii])
        if (islit + 1) not in only:
            continue
        nr = 2 * (int(np.ceil(med_width[islit])) // 2)
        ns = max(nr + 2 * slit_margin + 1, 1)
        ss = ((np.arange(ns, dtype=F32) - F32(slit_margin)) / F32(nr)).astype(F32)
        xpos = left[:, islit, None] + ss[None, :].astype(np.float64) * edge_sep[:, islit, None]
        rect = idl.interpolate_cubic_rows(arc, xpos).T.astype(F32)     # (ns, ny): IDL arc_rect[ny, ns]
        if islit == 0:
            rect[:, :676] = 0
        if islit == 1:
            rect[:, :313] = 0
        mid = ns // 2
        lo, hi = int(np.floor(mid - box_radius)), int(np.ceil(mid + box_radius))
        arc1d = _iterstat_median_cols(rect[lo:hi + 1, :].astype(np.float64))

        # ---------------- first pass: crude peaks ----------------
        fp = dict(pkwdth=pkwdth, toler=toler, thin=thin, nordb=fordr, fweight=True)
        if ii < nslit - 2:
            peak_pos0 = _fndpeaks(arc1d, nsig=30.0, **fp)
            sigvec = [25.0, 20.0, 15.0, 10.0, 5.0]
            isig = 0
            while (peak_pos0[0] == -1 or _nelem(peak_pos0) <= 5) and isig < 5:
                peak_pos0 = _fndpeaks(idl.idl_smooth(arc1d, 3), nsig=sigvec[isig], **fp)
                isig += 1
            keep = np.ones(peak_pos0.size, dtype=bool)
            for ipk in range(peak_pos0.size):
                if _sub(arc1d, peak_pos0[ipk]) > 10000:
                    keep[(np.abs(peak_pos0 - peak_pos0[ipk]) < 10) & (peak_pos0 != peak_pos0[ipk])] = False
            if not keep.any():
                continue
            peak_pos0 = peak_pos0[keep]
            if ii == 0:
                nm = peak_pos0 > 700
                if nm.any():
                    peak_pos0 = peak_pos0[nm]
        else:
            for s in [50.0, 25.0, 20.0, 15.0, 10.0, 7.0]:
                peak_pos0 = _fndpeaks(arc1d, nsig=s, **fp)
                if _nelem(peak_pos0) >= 3:
                    break
        if chk is not None:
            chk("first_peaks", islit=islit, arc1d=arc1d, peaks=peak_pos0)
        npeaks = peak_pos0.size

        tc = dict(radius=float(fwhm_arr[islit]), nave=nave, maxshift0=maxshift0, maxshift=maxshifte)
        peaks, yset = idl.trace_crude(rect, peak_pos0, mid, **tc)
        ys = np.arange(ns, dtype=np.float64)
        tilts = np.zeros(npeaks)
        for n in range(npeaks):
            out, _ = idl.robust_poly_fit(ys, peaks[:, n].astype(np.float64), 2, numit=3)
            tilts[n] = out[1]
            peaks[:, n] = np.polynomial.polynomial.polyval(ys, out).astype(F32)

        medtilt_last = medtilt if ii > 0 else None
        gdtilt = np.abs(tilts - (-0.22)) < 0.1
        if not gdtilt.any():
            log.warning("fire_wavepix: no good tilts for slit %d; skipping", islit)
            continue
        medtilt = float(idl.idl_median(tilts[gdtilt]))
        if medtilt == 0:
            if ii != 0 and medtilt_last is not None:
                medtilt = medtilt_last
            else:
                continue

        piximg_rect = (np.arange(ny_img, dtype=F32)[None, :]
                       - F32(medtilt) * (np.arange(ns, dtype=F32)[:, None] - F32(ns / 2.0))).astype(F32)
        sset, _, _ = idl.bspline_iterfit(piximg_rect, rect, bkspace=0.75, upper=2.0, lower=2.0)
        newarc = idl.bspline_valu(np.arange(ny_img, dtype=F32), sset).astype(F32)
        if ii >= nslit - 2:
            sig_array, nreq = [60.0, 25.0, 20.0, 15.0], (3 if ii == nslit - 1 else 5)
        else:
            sig_array, nreq = [25.0, 20.0, 15.0, 10.0], 15
        for s in sig_array:
            peak_pos2 = _fndpeaks(newarc, nsig=s, pkwdth=pkwdth, toler=toler, thin=True, nordb=fordr,
                                  fweight=True)
            if _nelem(peak_pos2) >= nreq:
                break
        # "Stupid cosmic ray rejection in the spatial dimension"
        gdpk = np.ones(peak_pos2.size, dtype=bool)
        iys = np.arange(ns)
        for ipk in range(peak_pos2.size):
            xi = np.clip(np.trunc(peak_pos2[ipk] + medtilt * (ys - ns / 2.0)).astype(np.int64), 0, ny_img - 1)
            tracevec = rect[iys, xi]
            if tracevec.max() > 5 * idl.idl_median(tracevec):
                gdpk[ipk] = False
        if gdpk.any():
            peak_pos0 = peak_pos2[gdpk]
            if chk is not None:
                chk("model_peaks", islit=islit, newarc=newarc, peaks=peak_pos0)
            peaks, yset = idl.trace_crude(rect, peak_pos0, mid, **tc)

        # refine with flux-weighted tracing
        peakfit = peaks
        for _ in range(5):
            peaks_recenter, _ = idl.trace_fweight(rect, peakfit, yset, radius=float(fwhm_arr[islit]))
            peakfit = idl.xy2traceset_line(yset, peaks_recenter, maxdev=me)
        dev = np.abs(peaks_recenter - peakfit)
        mad = np.median(dev, axis=0).astype(F32)
        good = (mad < me) & (dev[ns // 2] < me)
        if good.sum() <= 1:
            if ii < nslit - 1:
                good = (mad < 3 * me) & (dev[ns // 2] < 3 * me)
            else:
                good = mad < 3 * me
        ng = int(good.sum())
        if ng <= 1:
            log.warning("fire_wavepix: not enough lines for slit %d; skipping", islit)
            bad_slits.append(islit)
            continue
        elif ng < 3:
            good = (mad < 2 * me) & (dev[ns // 2] < 2 * me)
            ng = int(good.sum())
        if ng == 0:
            continue
        peak_temp = peaks_recenter[:, good].astype(np.float64) - peak_pos0[good][None, :]
        peak_avg = idl.djs_avsigclip(peak_temp, 1, sigrej=2.0) if ng > 1 else peak_temp[:, 0]
        tracefit = idl.xy2traceset_line(yset[:, 0], peak_avg)
        xfit1 = (tracefit[:, None].astype(np.float64) + peak_pos0[None, :]).astype(F32)

        # second pass, with the average trace as crutch
        for _ in range(12):
            xpos1, _ = idl.trace_fweight(rect, xfit1, yset, radius=float(fwhm_arr[islit]))
            xfit1 = idl.xy2traceset_line(yset, xpos1, maxdev=me)
        xfit2 = xfit1
        for _ in range(12):
            xpos2, _ = idl.trace_gweight(rect, xfit2, yset, sigma=float(F32(fwhm_arr[islit] / F32(2.3548))))
            xfit2 = idl.xy2traceset_line(yset, xpos2, maxdev=me)
        dev = np.abs(xpos2 - xfit2)
        mad = np.median(dev, axis=0).astype(F32)
        good = (mad < me) & (dev[ns // 2] < me) & (xpos2[ns // 2] > 0)
        ng = int(good.sum())
        if ng == 0:
            log.warning("fire_wavepix: no good peaks for slit %d", islit)
            continue
        peak_temp = xfit2[:, good].astype(np.float64) - peak_pos0[good][None, :]
        if ng > 1:
            peak_avg = idl.djs_avsigclip(peak_temp, 1, sigrej=2.0)
        else:
            log.warning("fire_wavepix: only one good peak in order %d", 31 - islit)
            peak_avg = peak_temp[:, 0]
        tracefit2 = idl.xy2traceset_line(yset[:, 0], peak_avg)
        peak_pos1 = peak_pos0

        # final fit
        xfit1 = (tracefit2[:, None].astype(np.float64) + peak_pos1[None, :]).astype(F32)
        yset = np.repeat(np.arange(ns, dtype=F32)[:, None], peak_pos1.size, axis=1)
        for _ in range(12):
            xpos1, _ = idl.trace_fweight(rect, xfit1, yset, radius=float(fwhm_arr[islit]))
            xfit1 = idl.xy2traceset_line(yset, xpos1, maxdev=me)
        xfit2 = xfit1
        for _ in range(12):
            xpos2, _ = idl.trace_gweight(rect, xfit2, yset, sigma=float(F32(fwhm_arr[islit] / F32(2.3548))))
            xfit2 = idl.xy2traceset_line(yset, xpos2, maxdev=me)
        peaks_recenter, peakfit = xpos2, xfit2
        dev = np.abs(peaks_recenter - peakfit)
        mad = np.median(dev, axis=0).astype(F32)
        good = (mad < me) & (dev[ns // 2] < me) & (_sub(arc1d, peaks_recenter[ns // 2]) != 0)
        ng = int(good.sum())
        ncoeff = 2 if nr < 20 else 3
        if nr < 10:
            ncoeff = 1
        wcoeff = ncoeff + 1
        if ng < wcoeff:
            good = (mad < 3 * me) & (dev[ns // 2] < 3 * me) & (_sub(arc1d, peak_pos1) != 0)
            ng = int(good.sum())
            ncoeff -= 1
            wcoeff = ncoeff + 1
            if ng < wcoeff:
                log.warning("fire_wavepix: still not enough lines (%d), skipping order %d", ng, 31 - islit)
                continue
        nlines[islit] = ng
        t = (F32(2.0) * (peaks_recenter[:, good] - F32(0.0)) / F32(ny_img - 1.0) - F32(1.0)).astype(F32)
        y = (F32(2.0) * np.repeat(ss[:, None], ng, axis=1) - F32(1.0)).astype(F32)
        tarr[islit, :ng, :ns] = t.T
        yarr[islit, :ng, :ns] = y.T
        err_arr[islit, :ng, :ns] = mad[good][:, None]
        pk_arr[islit, :ng, :ns] = peakfit[ns // 2, good][:, None]
        if chk is not None:
            chk("traces", islit=islit, rect=rect, xpos=peaks_recenter[:, good], xfit=peakfit[:, good])

    # ------------- global fit using lines from +/- 1 order -------------
    npks = np.count_nonzero(tarr[:, :, 0], axis=1)
    nyy = np.count_nonzero(tarr[:, 0, :], axis=1)
    pk_mdpt1, pk_slit1, pk_col1 = [], [], []
    for islit in range(nslit):
        n, nn = int(npks[islit]), int(nyy[islit])
        if n > 0 and nn > 0:
            if islit == 2 and not pk_mdpt1:
                log.error("fire_wavepix: no lines found in the first 2 orders")
                continue
            pk_mdpt1.append(pk_arr[islit, :n, int(nn / 2.0)])
            pk_slit1.append(np.full(n, islit))
            pk_col1.append(np.arange(n))
    if not pk_mdpt1:
        raise RuntimeError("fire_wavepix: complete failure, no lines traced")
    pk_mdpt1 = np.concatenate(pk_mdpt1)
    pk_slit1 = np.concatenate(pk_slit1)
    pk_col1 = np.concatenate(pk_col1)

    for islit in range(nslit):
        lo_s, hi_s = max(islit - 1, 0), min(islit + 1, nslit - 1)
        insl = (pk_slit1 >= lo_s) & (pk_slit1 <= hi_s)
        if islit == 0:
            keep = (pk_mdpt1 > 640) & (pk_mdpt1 < 2000) & insl
        elif islit == 1:
            keep = (pk_mdpt1 > 300) & insl
        else:
            keep = (pk_mdpt1 > 40) & (pk_mdpt1 < 2000) & insl
        tdim = int(keep.sum())
        if tdim == 0:
            log.warning("fire_wavepix: all lines filtered out for slit %d", islit)
            continue
        pk_mdpt, pk_slit, pk_col = pk_mdpt1[keep], pk_slit1[keep], pk_col1[keep]
        ydim = int(nyy[lo_s:hi_s + 1].max())
        if ydim == 0:
            continue
        y1d = None
        for jj in range(lo_s, hi_s + 1):
            if nyy[jj] == ydim:
                y1d = yarr[jj, 0, :]
                y1d = y1d[y1d != -2]
                break
        tbig = np.zeros((tdim, ydim), dtype=F32)
        pkbig = np.zeros((tdim, ydim), dtype=F32)
        errbig = np.zeros((tdim, ydim), dtype=F32)
        ybig = np.broadcast_to(y1d[None, :], (tdim, ydim)).astype(F32)
        pks_sort = np.sort(pk_mdpt, kind="stable")
        for it in range(tdim):
            pick = np.flatnonzero(pk_mdpt == pks_sort[it])
            if pick.size > 1:
                log.debug("fire_wavepix: duplicate line centre %.3f (slit %d)", pks_sort[it], islit)
            p = pick[0]
            ypick = yarr[pk_slit[p], pk_col[p]]
            use = ypick != -2
            if not use.any():
                continue
            yp = ypick[use]
            tbig[it] = idl.interpol_spline(tarr[pk_slit[p], pk_col[p]][use], yp, ybig[it])
            pkbig[it] = idl.interpol_linear(pk_arr[pk_slit[p], pk_col[p]][use], yp, ybig[it])
            errbig[it] = idl.interpol_linear(err_arr[pk_slit[p], pk_col[p]][use], yp, ybig[it])
        wcoeff = ncoeff + 1
        res = surf_trace2d(tbig.T, ybig.T, pkbig.T, errbig.T, nycoeff=ncoeff, ntcoeff=wcoeff)
        coeff2d[islit, :wcoeff, :ncoeff] = res.reshape(ncoeff, wcoeff).T.astype(F32)

    return TiltSet(coeff2d=coeff2d, xmin=0.0, xmax=float(ny_img - 1), dims=(arc.shape[1], arc.shape[0]),
                   bad_slits=bad_slits, nlines=nlines)


# ---------------------------------------------------------------------------
# fire_makescipix
# ---------------------------------------------------------------------------
@dataclass
class PixImage:
    piximg: np.ndarray            # float64 [y, x]
    tset2d: TiltSet
    tweak: np.ndarray             # per order (islit index), shift amplitude applied end to end


def makescipix(arcimg: np.ndarray, slits: SlitEdges, arc2: np.ndarray | None = None, thar: bool = False,
               chk: Callable | None = None, fix_wpix2image_bug: bool = False, tweak: bool = True) -> PixImage:
    """Port of ``Flat/fire_makescipix.pro`` (``fire_makescipix``): pixel image from an arc or sky frame.

    ``arcimg`` (and ``arc2``) are processed frames, numpy ``[y, x]``. Every
    FIREHOSE call passes ``arc2``; ``fire_makeflat`` and ``fire_pipe`` pass
    ``arc2 = arcimg`` (see module docstring). ``tweak=False`` skips the final
    per-order tilt adjustment (for diagnostics; IDL always applies it).
    """
    arcimg = np.asarray(arcimg, dtype=F32)
    om = ordermask(slits)
    if arc2 is None:
        omask_trim = ordermask(slits, fsr=True)
        imask = (arcimg > -20.0) & (arcimg < 1e5) & (omask_trim > 0)
        tset2d = wavepix(imask * arcimg, slits, thar=thar, chk=chk)
    else:
        imask = (arcimg > -20.0) & (arcimg < 1e5)
        tset2d = wavepix(imask * arcimg, slits, thar=thar, chk=chk, only_slits=np.arange(1, 22))
        if len(tset2d.bad_slits) > 1 and not thar and not (arc2 is arcimg or np.array_equal(arc2, arcimg)):
            arc2 = np.asarray(arc2, dtype=F32)
            im2 = (arc2 > -20.0) & (arc2 < 1e5)
            t2 = wavepix(im2 * arc2, slits, thar=thar, chk=chk)
            for b in tset2d.bad_slits:
                tset2d.coeff2d[b] = t2.coeff2d[b]

    piximg = wpix2image(tset2d, slits, fix_wpix2image_bug=fix_wpix2image_bug)
    tweaks = np.zeros(NORDERS)
    if not tweak:
        return PixImage(piximg, tset2d, tweaks)
    ximg = slits2x(slits)
    finalshift_total = np.zeros_like(piximg)
    for iord in range(NORDERS):
        inord = (om == 31 - iord) & imask
        px = piximg[inord]
        ay = arcimg[inord].astype(np.float64)
        xi = ximg[inord]
        sset, _, _ = idl.bspline_iterfit(px, ay, bkspace=0.8)
        nmod = int(np.float32(px.max() - px.min()))
        xmod = px.min() + np.arange(nmod, dtype=F32)
        modelprof = idl.bspline_valu(xmod, sset)
        pks = _fndpeaks(modelprof, nsig=20.0, pkwdth=5, toler=2.0, thin=True)
        pkv = _sub(modelprof, pks)
        maxpk = int(np.flatnonzero(pkv == pkv.max())[0])
        xcen = float(_sub(xmod, pks[maxpk:maxpk + 1])[0])
        tweak_grid = (F32(-0.5) + np.arange(20, dtype=F32) * F32(0.05)).astype(F32)
        line = (px > xcen - 10) & (px < xcen + 10)
        chisq = np.zeros(tweak_grid.size, dtype=F32)
        base = (F32(-1.0) + xi[line] * F32(2.0)).astype(F32)
        ytw = ay[line]
        for k, tw in enumerate(tweak_grid):
            xtw = px[line] + (base * tw).astype(F32)
            _, model, fitmask = idl.bspline_iterfit(xtw, ytw, bkspace=1.0)
            if fitmask.sum() > 5:
                chisq[k] = np.sum((ytw[fitmask] - model[fitmask]) ** 2)
        xint = (F32(-0.5) + np.arange(2000, dtype=F32) * F32(0.0005)).astype(F32)
        chiint = idl.interpol_spline(chisq, tweak_grid, xint)
        xmin = float(xint[np.flatnonzero(chiint == chiint.min())[0]])
        tweaks[iord] = xmin
        if chk is not None:
            chk("tweak", iord=iord, tweak=tweak_grid, chisq=chisq, xmin=xmin)
        sel = om == 31 - iord
        finalshift_total[sel] = F32(xmin) * (F32(-1.0) + ximg[sel] * F32(2.0))
        piximg = piximg + np.where(sel, finalshift_total, 0.0)
    return PixImage(piximg, tset2d, tweaks)
