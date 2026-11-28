"""Local sky subtraction and object-profile fitting, one echelle order at a time.

Ports of:

* ``Extract/fire_localskysub.pro`` (``fire_localskysub``),
* xidl ``Spec/Longslit/pro/Extract/long_skyoptimal.pro`` (``long_skyoptimal``),
* xidl ``Spec/Longslit/pro/Extract/long_skybkpts.pro`` (``long_skybkpts``),
* xidl ``Spec/Longslit/pro/Extract/long_extract_optimal.pro`` (optimal part only;
  the boxcar half of its output is never used by FIREHOSE),
* xidl ``Spec/Longslit/pro/Bias/long_rdnoiseimg.pro`` (FIRE branch: 18/sqrt(2) e-).

For each order the sky (B-spline in the tilted pixel coordinate ``piximg``,
times a Legendre polynomial in slit position) and the object (its profile times
a B-spline in ``piximg``) are fitted together; the profile is re-measured with
:func:`firehose_pyro.echelle.profile.fire_gprofile` on every iteration.

The routine updates, in place and only on the pixels of this order, the
``skyimage``, ``objimage``, ``modelivar`` and ``outmask`` images, and the
object record (``XPOS``, ``FWHMFIT``, ``FWHM``). Images are numpy ``[y, x]``.

Only one object per order is supported (the IDL code stops otherwise).

Deviation: IDL bug fixed by default (owner decision 2026-11-27, PUNCHLIST 28d):

* ``bspline_longslit`` multiplies its data mask by ``inmask[isub]`` although the
  data passed are only the good pixels sorted by wavelength; IDL truncates the
  product to the shorter array, so the "object" mask lands on unrelated pixels.
  ``fix_inmask=True`` (default) applies no object mask in this joint sky + object fit;
  ``False`` (``--idl2019``, golden tests) reproduces IDL. (A first "fix" that aligned the
  mask removed the object pixels from the fit meant to measure the object and emptied whole
  orders in the owner's 2026-11-27 run; IDL's misaligned mask is equivalent to no mask:
  same valid pixels, fluxes within 0.1% on 2046.)

IDL quirks reproduced (all flagged in the stage report):

* ``inmask`` (object aperture) is built from ``objstr.APER`` truncated to integer
  columns, using the trace of the last object processed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from firehose_pyro.echelle._extract_numerics import (
    Bspline,
    bspline_bkpts,
    bspline_longslit,
    bspline_valu,
    djs_median_reflect,
    extract_boxcar,
    flegendre,
    gaussint,
    idl_interpolate_bilinear,
    idl_median,
    idl_round,
    idl_smooth,
)
from firehose_pyro.echelle.profile import fire_gprofile

F32 = np.float32
FIRE_READNOISE = F32(18.0) / np.sqrt(F32(2.0))


def long_rdnoiseimg(nx: int, ny: int) -> np.ndarray:
    """Port of xidl ``long_rdnoiseimg`` for INSTRUME='FIRE' (FIREHOSE-modified xidl): constant 18/sqrt(2)."""
    return np.full((ny, nx), FIRE_READNOISE, dtype=F32)


def long_skybkpts(piximg: np.ndarray, bsp_min: float, goodpix: np.ndarray) -> np.ndarray:
    """Port of xidl ``long_skybkpts``: sky break points from the local sampling of ``piximg``.

    ``goodpix`` are flat indices into the numpy ``[y, x]`` image.
    """
    ny, nx = piximg.shape
    pv = piximg.ravel()[goodpix]
    srt = np.argsort(pv, kind="stable")
    sky_pix = pv[srt]
    ypix = (goodpix[srt] // nx).astype(F32)
    yr = idl_round(ypix)
    ymin, ymax = yr.min(), yr.max()
    nrow = ymax - ymin + 1
    rows = (ypix - ymin).astype(np.int64)
    present = np.bincount(rows, minlength=nrow) > 0
    smin = np.full(nrow, np.inf)
    smax = np.full(nrow, -np.inf)
    np.minimum.at(smin, rows, sky_pix)
    np.maximum.at(smax, rows, sky_pix)
    samplmin = smin[present].astype(F32)
    samplmax = smax[present].astype(F32)
    nbkpt = samplmax.size
    dsamp = np.roll(samplmin, -1) - samplmax
    dsamp[nbkpt - 1] = dsamp[nbkpt - 2]
    dsamp = djs_median_reflect(dsamp, 15)
    dsamp = idl_smooth(dsamp, 5)
    nle = int(np.count_nonzero(dsamp <= bsp_min))
    if nle >= 0.8 * nbkpt:
        return bspline_bkpts(sky_pix, nord=4, bkspace=bsp_min)[0]
    orig = np.sort((samplmax + dsamp / F32(2.0)).astype(F32))
    d2 = orig - np.roll(orig, 1)
    d2[0] = d2[1]
    igd = d2 >= bsp_min
    if igd.any():
        orig = orig[igd]
    d2 = orig - np.roll(orig, 1)
    d2[0] = d2[1]
    sky = list(orig.astype(np.float64))
    for kk in range(1, orig.size):
        dbkpt = float(orig[kk]) - float(orig[kk - 1])
        dsamp_eff = max(float(d2[kk]), bsp_min)
        if dbkpt > 2.0 * dsamp_eff:
            nsmp = int(np.floor(dbkpt / dsamp_eff))
            new = float(orig[kk - 1]) + (np.arange(nsmp - 1) + 1) * dbkpt / float(nsmp)
            ib = sky.index(float(orig[kk - 1]))
            sky = sky[:ib + 1] + list(new) + sky[ib + 1:]
    return np.asarray(sky, dtype=np.float64)


@dataclass
class SkyOptimalResult:
    sky_bmodel: np.ndarray
    obj_bmodel: np.ndarray
    outmask: np.ndarray
    ok: bool


#: ``localsky_mode='skyfirst'``: pixels where the object profile exceeds this fraction of its peak are excluded
#: from the sky fit (covers the profile wings, not only the extraction aperture).
SKYFIRST_PROFILE_FRAC = 0.02


def _skyfirst(wave, data, ivar, oprof, good, relative, basis, nobj, npoly, spatial, fullbkpt, xmin, xmax,
              sigrej, maxiter, ignoreobj) -> SkyOptimalResult | None:
    """Experimental (PUNCHLIST 59): fit the sky (B-spline in wavelength x Legendre in slit position) on pixels
    away from the object only, then the object profile amplitude on data - sky. The joint fit can trade a
    sloping sky under the object against object flux, which matters where the sky is >> the object (K band)."""
    n = data.size
    prof = oprof.sum(axis=1)
    objpix = prof > SKYFIRST_PROFILE_FRAC * float(prof.max() or 1.0)
    ivs = ivar[good] * ~objpix[good]
    if np.count_nonzero(ivs > 0) < max(50, 0.1 * good.size):
        return None                                     # too little sky beside the object: caller uses the joint fit
    rs = bspline_longslit(wave[good], data[good], ivs, basis[good][:, nobj:], fullbkpt=fullbkpt, maxiter=maxiter,
                          upper=sigrej, lower=sigrej, groupbadpix=True, maxrej=5)
    if rs.sset is None:
        return None
    skyset = Bspline(rs.sset.fullbkpt, rs.sset.nord, npoly=npoly)
    skyset.coeff = rs.sset.coeff.copy()
    skyset.bkmask = rs.sset.bkmask.copy()
    skyset.xmin, skyset.xmax = xmin, xmax
    sky_bmodel = bspline_valu(wave, skyset, x2=spatial if spatial is not None else np.zeros(n)).astype(F32)
    resid = (data - sky_bmodel).astype(np.float64)
    ro = bspline_longslit(wave[good], resid[good], ivar[good], oprof[good], fullbkpt=fullbkpt, maxiter=maxiter,
                          upper=sigrej, lower=sigrej, relative=relative, groupbadpix=True, maxrej=1)
    if ro.sset is None:
        return None
    obj_bmodel = np.zeros(n, dtype=F32)
    objset = Bspline(ro.sset.fullbkpt, ro.sset.nord)
    objset.bkmask = ro.sset.bkmask.copy()
    for i in range(nobj):
        if ignoreobj is not None and ignoreobj[i] == 1:
            continue
        objset.coeff = ro.sset.coeff[:, i:i + 1].copy()
        obj_bmodel = (obj_bmodel + (bspline_valu(wave, objset) * oprof[:, i]).astype(F32)).astype(F32)
    outmask = np.zeros(n, dtype=np.int32)
    if ro.outmask is not None:
        outmask[good] = ro.outmask
    return SkyOptimalResult(sky_bmodel, obj_bmodel, outmask, True)


def long_skyoptimal(wave, data, ivar, oprof, sortpix, sigrej, npoly, spatial, fullbkpt, inmask=None,
                    maxiter: int = 25, ignoreobj=None, fix_inmask: bool = True,
                    mode: str = "joint") -> SkyOptimalResult:
    """Port of xidl ``long_skyoptimal`` (one object, no pixel-flat mode).

    ``oprof`` is ``(n, nobj)``. Returns the sky and object models on all ``n``
    input pixels (float32) and the rejection mask (1 = used). ``fix_inmask=False``
    reproduces IDL's misaligned ``inmask`` (module docstring).
    """
    n = data.size
    oprof = np.asarray(oprof, dtype=F32).reshape(n, -1)
    nobj = oprof.shape[1]
    xmin, xmax = 0.0, 1.0
    if npoly == 1 or spatial is None:
        basis = np.concatenate([oprof, np.ones((n, 1), dtype=F32)], axis=1)
    else:
        xmin, xmax = float(spatial.min()), float(spatial.max())
        x2 = (F32(2.0) * (spatial - F32(xmin)) / F32(xmax - xmin) - F32(1)).astype(F32)
        basis = np.concatenate([oprof, flegendre(x2, npoly)], axis=1)
    relative_mask = oprof[:, 0] > 0 if nobj == 1 else oprof.sum(axis=1) > 0
    good = sortpix[ivar[sortpix] > 0]
    good = good[np.argsort(wave[good], kind="stable")]
    ngood = good.size
    relative = np.flatnonzero(relative_mask[good])
    if mode == "skyfirst":
        res = _skyfirst(wave, data, ivar, oprof, good, relative, basis, nobj, npoly, spatial, fullbkpt, xmin, xmax,
                        sigrej, maxiter, ignoreobj)
        if res is not None:
            return res
    elif mode != "joint":
        raise ValueError(f"localsky mode must be 'joint' or 'skyfirst', not {mode!r}")
    if fix_inmask:
        # The object-aperture mask must not enter this joint sky + object fit: aligned correctly it
        # removes the object pixels, leaves the object terms unconstrained and the rejection then
        # empties whole orders (2026-11-27). IDL's misaligned mask hit unrelated pixels, which is
        # equivalent to no mask (2046 orders 21/13/12: same valid pixels, fluxes within 0.1%).
        inmask = None

    r1 = bspline_longslit(wave[good], data[good], ivar[good], basis[good], fullbkpt=fullbkpt, maxiter=maxiter,
                          upper=sigrej, lower=sigrej, inmask=inmask, relative=relative, groupbadpix=True, maxrej=5)
    chi2 = (data[good] - r1.yfit) ** 2 * ivar[good]
    chi2_srt = np.sort(chi2)
    gauss_prob = 1.0 - 2.0 * gaussint(-1.2 * float(sigrej))
    sigind = min(int(idl_round(gauss_prob * ngood)), ngood - 1)
    mask1 = chi2 < chi2_srt[sigind]
    r2 = bspline_longslit(wave[good], data[good], ivar[good] * mask1, basis[good], fullbkpt=fullbkpt,
                          maxiter=maxiter, upper=sigrej, lower=sigrej, inmask=inmask, relative=relative,
                          groupbadpix=True, maxrej=1)
    if r2.sset is None:
        return SkyOptimalResult(np.zeros(n, F32), np.zeros(n, F32), np.zeros(n, np.int32), False)
    sset = r2.sset
    ns = npoly
    skyset = Bspline(sset.fullbkpt, sset.nord, npoly=ns)
    skyset.coeff = sset.coeff[:, nobj:].copy()
    skyset.bkmask = sset.bkmask.copy()
    skyset.xmin, skyset.xmax = xmin, xmax
    sky_bmodel = bspline_valu(wave, skyset, x2=spatial if spatial is not None else np.zeros(n)).astype(F32)
    obj_bmodel = np.zeros(n, dtype=F32)
    objset = Bspline(sset.fullbkpt, sset.nord)
    objset.bkmask = sset.bkmask.copy()
    for i in range(nobj):
        if ignoreobj is not None and ignoreobj[i] == 1:
            continue
        objset.coeff = sset.coeff[:, i:i + 1].copy()
        obj_bmodel = (obj_bmodel + (bspline_valu(wave, objset) * basis[:, i]).astype(F32)).astype(F32)
    outmask = np.zeros(n, dtype=np.int32)
    if r2.outmask is not None:
        outmask[good] = r2.outmask
    return SkyOptimalResult(sky_bmodel, obj_bmodel, outmask, True)


@dataclass
class OptimalResult:
    wave_opt: np.ndarray
    flux_opt: np.ndarray
    ivar_opt: np.ndarray
    mincol: int
    maxcol: int


def long_extract_optimal(wave, imgminsky, ivar, oprof, mask, trace, modelivar=None) -> OptimalResult:
    """Optimal-extraction half of xidl ``long_extract_optimal`` (wavelength, flux, model inverse variance).

    All images numpy ``[y, x]``. Includes IDL's indexing slip when patching bad
    wavelengths (``wave_opt`` is compared without the ``badwvs`` subscript).
    """
    ny, nx = imgminsky.shape
    if modelivar is None:
        modelivar = ivar
    cols = np.flatnonzero(np.any(oprof > 0, axis=0))
    if cols.size == 0:
        return OptimalResult(np.full(ny, -1.0), np.zeros(ny, F32), np.zeros(ny, F32), -1, -1)
    mincol, maxcol = int(cols.min()), int(cols.max())
    sl = slice(mincol, maxcol + 1)
    mask_sub = mask[:, sl].astype(np.float64)
    wave_sub = wave[:, sl].astype(np.float64)
    img_sub = imgminsky[:, sl].astype(np.float64)
    mivar_sub = np.maximum(modelivar[:, sl], 0.0).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = np.nansum(oprof[:, sl].astype(np.float64), axis=1)[:, None]
        oprof_sub = np.maximum(np.nan_to_num(oprof[:, sl] / norm, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    ivar_denom = np.sum(mask_sub * oprof_sub, axis=1)
    mivar_num = np.sum(mask_sub * oprof_sub**2 * mivar_sub, axis=1)
    mivar_opt = mivar_num / (ivar_denom + (ivar_denom == 0))
    flux_opt = np.sum(mask_sub * oprof_sub * mivar_sub * img_sub, axis=1) / (mivar_num + (mivar_num == 0))
    tot_weight = np.sum(mask_sub * oprof_sub * mivar_sub, axis=1)
    mask_opt = (tot_weight > 0.0) & (mivar_num > 0.0) & (ivar_denom > 0.0)
    wave_opt = np.sum(mask_sub * oprof_sub**2 * mivar_sub * wave_sub, axis=1) / (mivar_num + (mivar_num == 0))
    badwvs = np.flatnonzero((mivar_num <= 0) | ~np.isfinite(wave_opt) | (wave_opt <= 0.0))
    if badwvs.size:
        ob = oprof_sub[badwvs]
        oo = np.flatnonzero(ob.sum(axis=1) > 0.0)
        if oo.size:
            o2 = ob[oo] ** 2
            wave_opt[badwvs[oo]] = np.sum(o2 * wave_sub[badwvs[oo]], axis=1) / np.sum(o2, axis=1)
        nb = badwvs.size
        w_trunc = wave_opt[:nb]                       # IDL: wave_opt not subscripted by badwvs here
        bb = np.flatnonzero((np.sum(ob**2, axis=1) <= 0.0) | ~np.isfinite(ob.sum(axis=1))
                            | (w_trunc <= 0.0) | ~np.isfinite(w_trunc))
        if bb.size:
            rows = badwvs[bb]
            wave_opt[rows] = idl_interpolate_bilinear(wave, np.asarray(trace)[rows], rows)
    return OptimalResult(wave_opt, (flux_opt * mask_opt).astype(F32), (mivar_opt * mask_opt).astype(F32),
                         mincol, maxcol)


@dataclass
class ProfileStruct:
    """IDL ``profile_struct`` element: columns used, median (S/N)^2 and the full-image profile (float32)."""
    mincol: int
    maxcol: int
    med_sn2: float
    profile: np.ndarray


def fire_localskysub(sciimg, sciivar, skyimage, piximg, waveimg, ximg, obj, thismask, xx1, xx2, edgmask,
                     objimage, modelivar, outmask, bsp: float = 0.7, box_rad: float = 14, niter: int = 4,
                     sigrej: float = 10.0, sn_gauss: float = 3.5, skysample: bool = True,
                     profile_input=None, fix_inmask: bool = True, localsky_mode: str = "joint",
                     sky_npoly: int | None = None, var_sky=None, cut_img=None, lowredux: bool = False,
                     rn: float | None = None) -> ProfileStruct:
    """Port of ``Extract/fire_localskysub.pro`` for one object on one order.

    ``obj`` is a dict-like record with ``XPOS``, ``YPOS``, ``FWHM``, ``FWHMFIT``,
    ``MASKWIDTH``, ``APER``, ``HAND_AP`` (updated in place). ``skyimage``,
    ``objimage``, ``modelivar``, ``outmask`` are modified in place. ``xx1``/``xx2``
    are the order edges (one value per row). Returns the profile structure.
    ``fix_inmask=False`` reproduces IDL's misaligned object mask (module docstring).
    ``sky_npoly`` (not in IDL): Legendre order of the sky in slit position (IDL: 2 if the order
    spans more than 100 columns, else 1); the pipeline passes 1 for nod-subtracted orders
    (:mod:`firehose_pyro.echelle.nod`), where the partner's trace is masked and a slope would be
    extrapolated over it.
    ``var_sky`` (not in IDL; nod orders): image of the sky + extra read-noise variance; the
    variance model is then ``|var_sky + object| + rn**2`` instead of ``|sky + object - sqrt(2) rn|
    + rn**2`` from the fitted sky (which in a nod order is only the residual of ``A - B``).
    ``cut_img`` (not in IDL; nod orders): image the data-range cuts (``-1000 < img < 5e5``) are
    applied to instead of ``sciimg`` (``A - B`` is legitimately negative on the partner's trace).
    ``lowredux=True`` (the prism mode, ``LowDispersion/fire_localskysub_ld.pro`` = xidl
    ``long_localskysub``): sky polynomial order 3/2/1 for > 100 / > 40 / fewer columns,
    ``long_gprofile`` (``fire_gprofile(lowredux=True)``), and after each profile fit
    ``MASKWIDTH = 3 median(FWHMFIT) (1 + 0.5 log10(max(sqrt(med_sn2), 1)))``. ``rn``: read noise
    (e-) of the variance model (prism: ``fire_rdnoiseimg`` = header ``ENOISE``; default the echelle
    value ``18/sqrt(2)``).
    """
    ny, nx = sciimg.shape
    thisind = thismask.astype(bool)
    outmask[thisind] = (thisind & (sciivar > 0))[thisind]
    varnoobj = (1.0 / (modelivar + (modelivar == 0))).astype(F32)
    xarr = np.broadcast_to(np.arange(nx, dtype=F32)[None, :], (ny, nx))
    xsize = (xx2 - xx1).astype(F32)
    spatial = (ximg * xsize[:, None]).astype(F32)

    scope = np.sum(thismask == 1, axis=0)
    sc = np.flatnonzero(scope)
    mincol = max(int(np.floor(np.min(xx1))), int(sc.min()))
    maxcol = min(int(np.ceil(np.max(xx2))), int(sc.max()))
    cimg = sciimg if cut_img is None else cut_img
    with np.errstate(invalid="ignore"):
        mask = thisind & (sciivar > 0) & np.isfinite(sciimg) & (cimg < 5.0e5) & (cimg > -1000.0)
    skymask = mask & ~edgmask.astype(bool)
    nc = maxcol - mincol + 1
    if sky_npoly is not None:
        npoly = int(sky_npoly)
    elif lowredux:
        npoly = 3 if nc > 100 else (2 if nc > 40 else 1)
    else:
        npoly = 2 if nc > 100 else 1
    obj_profile = np.zeros((ny, nx), dtype=F32)
    ignoreobj = [1 if int(obj["HAND_AP"]) == 1 else 0]
    sigrej_eff = sigrej
    med_sn2 = 0.0
    pstruct = None
    rn = FIRE_READNOISE if rn is None else F32(rn)
    maskf = mask.astype(F32)
    box = {}

    for iiter in range(1, niter + 1):
        img_minsky = (sciimg - skyimage).astype(F32)
        xpos = np.asarray(obj["XPOS"], dtype=F32)
        ypos = np.asarray(obj["YPOS"], dtype=F32)
        if iiter == 1:
            flux = extract_boxcar(img_minsky * maskf, xpos, ypos, box_rad)
            mvarimg = (1.0 / (modelivar + (modelivar == 0))).astype(F32)
            mvar_box = extract_boxcar(mvarimg * maskf, xpos, ypos, box_rad)
            pixtot = extract_boxcar(np.ones((ny, nx), F32), xpos, ypos, box_rad)
            mask_box = extract_boxcar((~mask).astype(F32), xpos, ypos, box_rad) != pixtot
            box_denom = extract_boxcar((waveimg > 0.0).astype(F32), xpos, ypos, box_rad)
            wave = extract_boxcar(waveimg, xpos, ypos, box_rad) / (box_denom + (box_denom == 0))
            fluxivar = mask_box / (mvar_box + (mvar_box == 0))
            box = dict(mask_box=mask_box, mvar_box=mvar_box, box_denom=box_denom)
        else:
            objmask = (xarr >= xpos[:, None] - 2.0 * box_rad) & (xarr <= xpos[:, None] + 2.0 * box_rad)
            tmp = long_extract_optimal(thismask * waveimg, img_minsky, sciivar * thismask, obj_profile,
                                       outmask * objmask, xpos, modelivar=modelivar * thismask)
            if tmp.wave_opt[0] > 0.0:
                flux, fluxivar, wave = tmp.flux_opt, tmp.ivar_opt, tmp.wave_opt
            else:
                flux = extract_boxcar(img_minsky * maskf, xpos, ypos, box_rad)
                wave = extract_boxcar(waveimg, xpos, ypos, box_rad) / (box["box_denom"] + (box["box_denom"] == 0))
                fluxivar = box["mask_box"] / (box["mvar_box"] + (box["mvar_box"] == 0))
        if np.sum(wave) <= 0:
            raise RuntimeError("fire_localskysub: no wavelengths along the object trace")
        if profile_input is not None:
            obj_profile[:] = profile_input
            xnew = xpos - mincol
            fwhmfit = np.full(ny, obj["FWHM"], dtype=F32)
            med_sn2 = float(idl_median(flux * flux * fluxivar))
        else:
            sl = slice(mincol, maxcol + 1)
            res = fire_gprofile(img_minsky[:, sl], (modelivar * mask)[:, sl], waveimg[:, sl], xpos - F32(mincol),
                                wave, flux, fluxivar, hwidth=obj["MASKWIDTH"], thisfwhm=obj["FWHM"],
                                sn_gauss=sn_gauss, lowredux=lowredux)
            obj_profile[:] = 0
            obj_profile[:, sl] = res.profile
            xnew, fwhmfit, med_sn2 = res.xnew, res.fwhmfit, res.med_sn2
            if lowredux:                       # long_localskysub: mask width follows the measured FWHM and S/N
                mask_fact = 1.0 + 0.5 * np.log10(max(np.sqrt(max(med_sn2, 0.0)), 1.0))
                obj["MASKWIDTH"] = 3.0 * float(idl_median(np.asarray(fwhmfit, dtype=F32))) * mask_fact
        obj["XPOS"][:] = (np.asarray(xnew, dtype=np.float64) + mincol).astype(F32)
        obj["FWHMFIT"][:] = np.asarray(fwhmfit, dtype=F32)
        obj["FWHM"] = F32(idl_median(np.asarray(fwhmfit, dtype=F32)))
        if iiter == niter:
            pstruct = ProfileStruct(mincol, maxcol, med_sn2, obj_profile.copy())

        # ---- joint sky + object fit
        rows_t, cols_t = np.nonzero(thisind)
        xmin_t, xmax_t, ymin_t, ymax_t = cols_t.min(), cols_t.max(), rows_t.min(), rows_t.max()
        x0, x1 = max(xmin_t, mincol), min(xmax_t, maxcol)
        bys, bxs = np.mgrid[ymin_t:ymax_t + 1, x0:x1 + 1]
        isub = (bys * nx + bxs).ravel()
        tm_sub = thismask.ravel()[isub].astype(F32)
        pix_sub = piximg.ravel()[isub] * tm_sub
        sortpix = np.argsort(pix_sub, kind="stable")
        ithis = np.flatnonzero(tm_sub)
        pix_this = piximg.ravel()[isub[ithis]]
        inmask = np.ones((ny, nx), dtype=bool)
        tt = np.arange(ny)
        xp = np.asarray(obj["XPOS"], dtype=F32)
        aper = np.zeros(2, F32) if lowredux else np.asarray(obj["APER"], dtype=F32)   # long_localskysub: no inmask
        delt = -float(aper[0])
        while delt <= float(aper[1]) and not lowredux:
            cc = np.clip(np.trunc(xp + F32(delt)).astype(np.int64), 0, nx - 1)
            inmask[tt, cc] = False
            delt += 1.0
        sky = None
        iterbsp = 0
        while (sky is None or np.sum(sky.sky_bmodel) == 0.0) and iterbsp <= 5:
            bsp_now = (1.2**iterbsp) * bsp
            if skysample:
                sampmask = (waveimg > 0.0) & thisind
                fullbkpt = long_skybkpts(piximg, bsp_now, np.flatnonzero(sampmask))
            else:
                pv = np.sort(piximg[skymask])
                fullbkpt = bspline_bkpts(pv, nord=4, bkspace=bsp_now)[0]
            fullbkpt = fullbkpt[(fullbkpt >= pix_this.min()) & (fullbkpt <= pix_this.max())]
            sky = long_skyoptimal(pix_sub, sciimg.ravel()[isub], (modelivar * skymask).ravel()[isub],
                                  obj_profile.ravel()[isub][:, None], sortpix, sigrej_eff, npoly,
                                  spatial.ravel()[isub], fullbkpt, inmask=inmask.ravel()[isub], maxiter=25,
                                  ignoreobj=ignoreobj, fix_inmask=fix_inmask, mode=localsky_mode)
            iterbsp += 1
        isub_t = isub[ithis]
        flat = lambda a: a.reshape(-1)  # noqa: E731  (views onto the in-place images)
        img_minsky_f = img_minsky.ravel()
        if np.count_nonzero(sky.sky_bmodel) > 0:
            sb, ob = sky.sky_bmodel[ithis], sky.obj_bmodel[ithis]
            flat(skyimage)[isub_t] = sb
            flat(objimage)[isub_t] = ob
            img_minsky_f[isub_t] = (sciimg.ravel()[isub_t] - sb).astype(F32)
            if var_sky is None:
                var = (np.abs(sb + ob - np.sqrt(F32(2.0)) * rn) + rn**2).astype(F32)
                varnoobj.ravel()[isub_t] = (np.abs(sb - np.sqrt(F32(2.0)) * rn) + rn**2).astype(F32)
            else:
                vs = np.asarray(var_sky, dtype=F32).ravel()[isub_t]
                var = (np.abs(vs + ob) + rn**2).astype(F32)
                varnoobj.ravel()[isub_t] = (np.abs(vs) + rn**2).astype(F32)
            flat(modelivar)[isub_t] = ((var > 0.0) / (var + 3 * (var <= 0.0))).astype(F32)
            ig1 = skymask.ravel()[isub_t]
            flat(outmask)[isub_t[ig1]] = sky.outmask[ithis[ig1]]
            obj_b = ob
        else:
            obj_profile[:] = 0
            obj_b = np.zeros(ithis.size, F32)
        chi2 = (img_minsky_f[isub_t] - obj_b) ** 2 * modelivar.ravel()[isub_t]
        sk = skymask.ravel()[isub_t]
        igood = sk & (chi2 <= 36.0 * 5.0)
        ngd = int(igood.sum())
        if ngd > 0:
            chi2_srt = np.sort(chi2[igood])
            gauss_prob = 1.0 - 2.0 * gaussint(-float(sigrej))
            sigind = min(int(idl_round(gauss_prob * ngd)), ngd - 1)
            chi2_sigrej = chi2_srt[sigind]
            sigrej_eff = min(max(np.sqrt(chi2_sigrej), sigrej), 10.0)
            if iiter > 1:
                ig2 = isub_t[sk]
                flat(outmask)[ig2] = (flat(outmask)[ig2].astype(bool) & (chi2[sk] < chi2_sigrej)
                                      & (sciivar.ravel()[ig2] > 0.0))
    return pstruct
