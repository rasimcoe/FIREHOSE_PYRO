"""Object spatial profile for optimal extraction.

Port of ``Extract/fire_gprofile.pro`` (``fire_gprofile``, derived from xidl
``long_gprofile``) and xidl ``Spec/Longslit/pro/Extract/long_findfwhm.pro``.

The profile is a non-parametric B-spline in ``sigma_x = (x - trace)/sigma``,
iteratively re-centred and stretched, unless the median (S/N)^2 of the object is
below ``SN_GAUSS^2`` (or fewer than 10 usable pixels), in which case a Gaussian
of FWHM ``thisfwhm`` is returned. Profiles are normalised to unit sum along
each detector row.

Axis convention: inputs are numpy ``[row, col]`` sub-images (IDL ``[col, row]``;
rows are the spectral direction). The flat C-order index of a ``[row, col]``
array equals IDL's linear subscript, which matters because the IDL code sorts
and indexes flattened arrays.

The 2-D B-spline section after the ``return`` in the IDL source is dead code
and is not ported; QA plotting (``qa_longslit_profile``) is dropped.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from firehose_pyro.echelle._extract_numerics import (
    Bspline,
    bspline_bkpts,
    bspline_iterfit,
    bspline_longslit,
    bspline_valu,
    dierfc,
    djs_iterstat,
    djs_maskinterp1,
    djs_median_reflect,
    idl_median,
    interpol_linear,
    median_even,
)

F32 = np.float32
MAX_TRACE_CORR = 2.0


@dataclass
class ProfileResult:
    """``profile`` (float32, same shape as the input image), ``xnew`` (new trace), ``fwhmfit``, ``med_sn2``."""
    profile: np.ndarray
    xnew: np.ndarray
    fwhmfit: np.ndarray
    med_sn2: float
    gaussian: bool


def long_findfwhm(model, x):
    """Port of xidl ``long_findfwhm``: ``(peak, peak_x, lwhm, rwhm)``."""
    model = np.asarray(model, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    tmp = model * (np.abs(x) < 1.0)
    pl = int(np.argmax(tmp))
    peak = tmp[pl]
    peak_x = x[pl]
    rl = ((x < peak_x) & (model < 0.5 * peak))[::-1]
    lh = np.flatnonzero(rl)
    rh = np.flatnonzero((x > peak_x) & (model < 0.5 * peak))
    lwhm = x[::-1][lh[0]] if lh.size else -0.5 * 2.3548
    rwhm = x[rh[0]] if rh.size else 0.5 * 2.3548
    return peak, peak_x, lwhm, rwhm


def _normalize_rows(profile_model: np.ndarray) -> np.ndarray:
    """IDL: NaN -> 0, then divide by the per-row (double) sum, result stored float32."""
    profile_model = np.where(np.isfinite(profile_model), profile_model, 0.0)
    norm = profile_model.sum(axis=1, dtype=np.float64)[:, None]
    if norm.sum() > 0:
        with np.errstate(invalid="ignore", divide="ignore"):
            profile_model = profile_model / norm
    return profile_model.astype(F32)


def fire_gprofile(image, ivar, waveimg, trace_in, wave, flux, fluxivar, hwidth=None, thisfwhm=4.0,
                  sn_gauss: float = 3.0, nccd: int = 1, lowredux: bool = False) -> ProfileResult:
    """Port of ``Extract/fire_gprofile.pro`` (no ``PROF_NSIGMA``, no ``/GAUSS``).

    ``image``/``ivar``/``waveimg``: sky-subtracted sub-image, its inverse variance
    and wavelengths, numpy ``(nrow, ncol)``. ``trace_in``: object column in the
    sub-image for each row. ``wave``/``flux``/``fluxivar``: 1-D extraction of
    the object (one value per row) used to normalise the image.

    ``lowredux=True``: xidl ``long_gprofile`` instead (the prism mode, :mod:`firehose_pyro.longslit`):
    FWHM at least 1 px, a Gaussian profile instead of an error when <= 10 points of the 1-D
    extraction are usable, the normalised image masked where the spline is 0, and "good" profile
    pixels need ``(S/N)^2 > sn_gauss^2`` (``fire_gprofile``: > 3). The Gaussian-branch normalisation
    differs too, but rows are normalised to unit sum afterwards in both.
    """
    if lowredux:
        thisfwhm = max(float(thisfwhm), 1.0)
    image = np.asarray(image, dtype=F32)
    ivar = np.asarray(ivar, dtype=F32)
    trace_in = np.asarray(trace_in, dtype=F32)
    wave = np.asarray(wave, dtype=np.float64)
    flux = np.asarray(flux)
    fluxivar = np.asarray(fluxivar)
    thisfwhm = F32(thisfwhm)
    if hwidth is None or hwidth == 0:
        hwidth = int(3.0 * thisfwhm + 1)
    nrow, ncol = image.shape

    colgood = np.flatnonzero(np.sum(ivar == 0, axis=0) < nrow)
    top = colgood.max()
    bot = max(colgood.min(), 0)
    min_column = max(int(np.trunc(np.min(trace_in - F32(hwidth)))), bot)
    max_column = min(int(np.trunc(np.max(trace_in + F32(hwidth)))), top)

    sub_obj = image[:, min_column:max_column + 1]
    sub_ivar = ivar[:, min_column:max_column + 1]
    sub_wave = np.asarray(waveimg)[:, min_column:max_column + 1].astype(np.float64)
    sub_trace = trace_in - F32(min_column)
    n_sub = sub_obj.shape[1]
    sn2_sub = np.zeros((nrow, n_sub), dtype=F32)
    spline_sub = np.zeros((nrow, n_sub), dtype=F32)

    flux_sm = djs_median_reflect(flux, 5)
    fluxivar_sm = djs_median_reflect(fluxivar, 5) * (fluxivar > 0)
    indsp = np.flatnonzero((wave > 2900.0) & (wave < 3.0e4) & np.isfinite(flux_sm) & (flux_sm < 5.0e5)
                           & (flux_sm > -1000.0) & (fluxivar_sm > 0.0))
    if lowredux and indsp.size <= 10:          # long_gprofile: all pixels bad -> med_sn2 = 0 -> Gaussian profile
        sigma0 = F32(thisfwhm / 2.3548)
        sx = (np.arange(n_sub, dtype=np.float64)[None, :] - sub_trace.astype(np.float64)[:, None]) / float(sigma0)
        prof = np.zeros(image.shape)
        prof[:, min_column:max_column + 1] = np.exp(-0.5 * sx**2) / np.sqrt(2 * np.pi) * (sx**2 < 25.0)
        return ProfileResult(_normalize_rows(prof.astype(F32)), trace_in.copy(),
                             np.full(nrow, sigma0 * F32(2.3548), dtype=F32), 0.0, True)
    if indsp.size == 0:
        raise RuntimeError("fire_gprofile: no valid points in the 1-D extraction")
    wsp = wave[indsp]
    kw = dict(everyn=1.5, upper=5, lower=5, groupbadpix=True, maxrej=1)
    _, spline_flux, bmask, _ = bspline_iterfit(wsp, flux_sm[indsp], invvar=fluxivar_sm[indsp], **kw)
    b_answer, spline_flux, bmask2, _ = bspline_iterfit(wsp, flux_sm[indsp], invvar=fluxivar_sm[indsp] * bmask, **kw)
    c_answer, cont_flux, cmask, _ = bspline_iterfit(wsp, flux_sm[indsp], invvar=fluxivar_sm[indsp] * bmask2,
                                                    everyn=30, upper=5, lower=5, groupbadpix=True, maxrej=1)
    sn2 = (np.maximum(spline_flux * np.sqrt(np.maximum(fluxivar_sm[indsp], 0)) * bmask2, 0) ** 2).astype(F32)
    nz = sn2 > 0
    med_sn2 = F32(djs_iterstat(sn2[nz])[1]) if nz.any() else F32(0.0)
    sn2_med = djs_median_reflect(sn2, 10)
    igood = sub_ivar > 0
    if igood.any():
        isrt = np.argsort(wsp, kind="stable")
        sn2_sub[igood] = interpol_linear(sn2_med[isrt], wsp[isrt], sub_wave[igood])

    min_wave, max_wave = wsp.min(), wsp.max()
    spline_flux1 = np.zeros(nrow, dtype=F32)
    cont_flux1 = np.zeros(nrow, dtype=F32)
    sn2_1 = np.zeros(nrow, dtype=F32)
    ispline = np.flatnonzero((wave >= min_wave) & (wave <= max_wave))
    spline_flux1[ispline] = bspline_valu(wave[ispline], b_answer)
    cont_flux1[ispline] = bspline_valu(wave[ispline], c_answer)
    sn2_1[ispline] = interpol_linear(sn2, wsp, wave[ispline])
    bm = np.ones(nrow, dtype=np.int64)
    bm[indsp] = bmask2
    spline_flux1 = djs_maskinterp1(spline_flux1, bm == 0)
    cm = np.ones(nrow, dtype=np.int64)
    cm[indsp] = cmask
    cont_flux1 = djs_maskinterp1(cont_flux1, cm == 0)

    if med_sn2 <= 2.0:
        sigma1 = djs_iterstat(flux[indsp])[2]
        spline_sub[igood] = max(sigma1, 1.0)
    else:
        if 2.0 < med_sn2 <= 5.0:
            spline_flux1 = cont_flux1.copy()
        badpix = (spline_flux1 <= 0.5) | (bm == 0)
        indgd = np.flatnonzero(~badpix)
        indbad1 = badpix & (cont_flux1 > 0.0) & (cont_flux1 < 5.0e5)
        spline_flux1[indbad1] = cont_flux1[indbad1]
        indbad2 = (badpix & (cont_flux1 <= 0.0)) | (cont_flux1 > 5.0e5)
        if indbad2.any() and indgd.size > 0:
            spline_flux1[indbad2] = median_even(spline_flux1[indgd])
        spline_flux1 = djs_median_reflect(spline_flux1, 5)
        if igood.any():
            isrt = np.argsort(wave, kind="stable")
            spline_sub[igood] = interpol_linear(spline_flux1[isrt], wave[isrt], sub_wave[igood])

    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        norm_obj = (sub_obj / (spline_sub + (spline_sub == 0.0))).astype(F32)
        if lowredux:
            norm_obj = (norm_obj * (spline_sub != 0.0)).astype(F32)
        norm_ivar = (sub_ivar * spline_sub**2).astype(F32)
    ivar_mask = ((norm_obj > -0.2) & (norm_obj < 0.7) & (sub_ivar > 0.0) & np.isfinite(norm_obj)
                 & np.isfinite(norm_ivar))
    norm_ivar = norm_ivar * ivar_mask
    norm_obj_f = norm_obj.ravel()
    norm_ivar_f = norm_ivar.ravel()
    good = np.flatnonzero(norm_ivar_f > 0)

    xtemp = np.cumsum(np.broadcast_to((4.0 + np.sqrt(np.maximum(sn2_1, 0.0).astype(np.float64)))[:, None],
                                      (nrow, n_sub)).ravel())
    xtemp = xtemp / xtemp.max()
    xtemp2d = xtemp.reshape(nrow, n_sub)
    norm_x = (np.arange(n_sub, dtype=np.float64)[None, :] - sub_trace.astype(np.float64)[:, None]).ravel()

    sigma = np.full(nrow, thisfwhm / F32(2.3548), dtype=F32)
    fwhmfit = (sigma * F32(2.3548)).astype(F32)
    trace_corr = np.zeros(nrow)
    rows_f = np.repeat(np.arange(nrow), n_sub)          # row of every flattened sub pixel
    full_shape = image.shape

    def _place(vals_flat):
        pm = np.zeros(full_shape)
        pm[:, min_column:max_column + 1] = vals_flat.reshape(nrow, n_sub)
        return pm

    sigma_x = norm_x / sigma.astype(np.float64)[rows_f] - trace_corr[rows_f]
    if good.size < 10 or med_sn2 < sn_gauss**2:
        prof = np.exp(-0.5 * sigma_x**2) / (np.sqrt(2.0 * np.pi) * float(idl_median(sigma))) * (sigma_x**2 < 25.0)
        return ProfileResult(_normalize_rows(_place(prof.astype(F32))), trace_in.copy(), fwhmfit, float(med_sn2), True)

    area = 1.0
    mask = np.zeros(nrow * n_sub, dtype=bool)

    limit = float(dierfc(F32(0.1) / np.sqrt(med_sn2))[0]) * np.sqrt(2.0)
    sinh_space = F32(0.25) * np.log10(np.maximum(F32(1000.0) / np.sqrt(med_sn2), F32(10.0)))
    abs_sigma = min(np.max(np.abs(sigma_x[good])), 2.0 * limit)
    min_sigma = max(np.min(sigma_x[good]), -abs_sigma)
    max_sigma = min(np.max(sigma_x[good]), abs_sigma)
    nb = int(np.arcsinh(abs_sigma) / sinh_space) + 1
    rb = np.sinh((np.arange(nb, dtype=F32) + F32(0.5)) * F32(sinh_space)).astype(F32)
    bkpt = np.concatenate((-rb[::-1], rb))
    bkpt = bkpt[(bkpt >= min_sigma) & (bkpt <= max_sigma)]

    good_pix = (sn2_sub.ravel() > (sn_gauss**2 if lowredux else 3.0)) & (norm_ivar_f > 0)
    in_pix = (sigma_x >= min_sigma) & (sigma_x <= max_sigma) & (norm_ivar_f > 0)
    inside = np.flatnonzero(good_pix & in_pix) if good_pix.sum() >= 0.2 * in_pix.sum() else np.flatnonzero(in_pix)
    si = inside[np.argsort(sigma_x[inside], kind="stable")]
    sr = si[::-1]
    bset, mode_fit, _, bkpt = bspline_iterfit(sigma_x[si], norm_obj_f[si], invvar=norm_ivar_f[si], nord=4, bkpt=bkpt,
                                              maxiter=15, upper=1, lower=1)

    median_fit = float(idl_median(norm_obj_f[norm_ivar_f > 0]))
    if abs(median_fit) <= 0.01:
        median_fit = 0.0

    peak, peak_x, lwhm, rwhm = long_findfwhm(mode_fit - median_fit, sigma_x[si])
    trace_corr = np.full(nrow, peak_x)
    min_level = peak * np.exp(-0.5 * limit**2)
    sigma = sigma.astype(np.float64) * (rwhm - lwhm) / 2.3548
    rev_fit = mode_fit[::-1]
    limit = limit * (rwhm - lwhm) / 2.3548
    lp = np.flatnonzero(((rev_fit < min_level + median_fit) & (sigma_x[sr] < peak_x)) | (sigma_x[sr] < peak_x - limit))
    l_limit = sigma_x[sr[lp[0]]] if lp.size else min_sigma
    rp = np.flatnonzero(((mode_fit < min_level + median_fit) & (sigma_x[si] > peak_x)) | (sigma_x[si] > peak_x + limit))
    r_limit = sigma_x[si[rp[0]]] if rp.size else max_sigma

    mask[si] = (norm_ivar_f[si] > 0) & (np.abs(norm_obj_f[si] - mode_fit) < 0.1)
    ins = np.flatnonzero((sigma_x[si] > l_limit) & (sigma_x[si] < r_limit) & mask[si])
    if ins.size < 10:
        prof = np.exp(-0.5 * sigma_x**2) / np.sqrt(2 * np.pi) * (sigma_x**2 < 25.0)
        return ProfileResult(_normalize_rows(_place(prof.astype(F32))), trace_in.copy(), fwhmfit, float(med_sn2), False)

    inside = si[ins[np.argsort(xtemp[si[ins]], kind="stable")]]
    pb = np.ones(inside.size)
    xx = xtemp2d.sum(axis=1) / n_sub
    sigma_iter = 3
    for iiter in range(1, sigma_iter + 1):
        sxi = sigma_x[inside]
        mode_zero = bspline_valu(sxi, bset) * pb
        mode_shift = (bspline_valu(sxi - 0.5, bset) - bspline_valu(sxi + 0.5, bset)) * pb * \
            ((sxi > l_limit + 0.5) & (sxi < r_limit - 0.5))
        mode_stretch = bspline_valu(sxi / 1.3, bset) * pb / 1.3 - mode_zero
        nbkpt = int(np.log10(max(float(med_sn2), 11.0))) if nccd == 1 else 1
        fullbkpt0, _ = bspline_bkpts(xtemp[inside], nord=4, nbkpts=nbkpt)
        fullbkpt = fullbkpt0

        res = bspline_longslit(xtemp[inside], norm_obj_f[inside], norm_ivar_f[inside],
                               np.stack([mode_zero, mode_shift], axis=1), fullbkpt=fullbkpt, maxiter=1)
        h0, h1 = _two_term(res.sset, xx)
        ratio_10 = h1 / (h0 + (h0 == 0.0))
        trace_corr = trace_corr + ratio_10 / (1.0 + np.abs(ratio_10) / 0.1)

        res = bspline_longslit(xtemp[inside], norm_obj_f[inside], norm_ivar_f[inside],
                               np.stack([mode_zero, mode_stretch], axis=1), fullbkpt=fullbkpt0, maxiter=1)
        h0, h2 = _two_term(res.sset, xx)
        h0 = np.maximum(h0 + h2 * np.sum(mode_stretch) / np.sum(mode_zero), 0.1)
        ratio_20 = h2 / (h0 + (h0 == 0.0))
        sigma_factor = 0.3 * ratio_20 / (1.0 + np.abs(ratio_20))
        sigma = sigma * (1 + sigma_factor)
        area = area * h0 / (1 + sigma_factor)
        sigma_x = norm_x / sigma[rows_f] - trace_corr[rows_f]

        if iiter < sigma_iter - 1:
            sxi = sigma_x[inside]
            ss = np.argsort(sxi, kind="stable")
            pb = np.asarray(area)[rows_f[inside]]
            keep = (bkpt >= sxi.min()) & (bkpt <= sxi.max())
            if not keep.any():
                keep[:] = True
            res = bspline_longslit(sxi[ss], norm_obj_f[inside[ss]], norm_ivar_f[inside[ss]], pb[ss], nord=4,
                                   bkpt=bkpt[keep], maxiter=2)
            bset = _first_term(res.sset)

    if abs(median_even(trace_corr * sigma)) < MAX_TRACE_CORR:
        xnew = trace_corr * sigma + trace_in
    else:
        xnew = trace_in.astype(np.float64)
    fwhmfit = (sigma * 2.3548).astype(F32)

    ss = np.argsort(sigma_x, kind="stable")
    sxs = sigma_x[ss]
    ins = np.flatnonzero((sxs >= min_sigma) & (sxs < max_sigma) & mask[ss] & np.isfinite(norm_obj_f[ss])
                         & np.isfinite(norm_ivar_f[ss]))
    pb2d = np.asarray(area)[rows_f] if np.ndim(area) else np.full(sigma_x.size, area)
    sel = ss[ins]
    res = bspline_longslit(sigma_x[sel], norm_obj_f[sel], norm_ivar_f[sel], pb2d[sel], nord=4, bkpt=bkpt,
                           upper=10, lower=10)
    bset = _first_term(res.sset)

    skymask0 = (sigma_x > min_sigma) & (sigma_x < max_sigma)
    full_bsp = bspline_valu(sigma_x, bset) * skymask0
    peak, peak_x, lwhm, rwhm = long_findfwhm(full_bsp[ss] - median_fit, sxs)
    cond_l = ((full_bsp[ss] < min_level + median_fit) & (sxs < peak_x)) | (sxs < peak_x - limit)
    lp = np.flatnonzero(cond_l[::-1])
    lp = max(lp[0] if lp.size else -1, 0)
    cond_r = ((full_bsp[ss] < min_level + median_fit) & (sxs > peak_x)) | (sxs > peak_x + limit)
    rp = np.flatnonzero(cond_r)
    rp = max(rp[0] if rp.size else -1, 0)
    l_limit = sxs[::-1][lp] - 0.1
    r_limit = sxs[rp] + 0.1

    with np.errstate(invalid="ignore", divide="ignore"):
        while True:
            l_limit += 0.1
            l_fit = bspline_valu(np.array([l_limit]), bset)[0]
            l2 = bspline_valu(np.array([l_limit * 0.9]), bset)[0]
            l_deriv = (np.log(l2) - np.log(l_fit)) / (0.1 * l_limit)
            if l_deriv < -1.0 or l_limit >= -1.0:
                break
        while True:
            r_limit -= 0.1
            r_fit = bspline_valu(np.array([r_limit]), bset)[0]
            r2 = bspline_valu(np.array([r_limit * 0.9]), bset)[0]
            r_deriv = (np.log(r2) - np.log(r_fit)) / (0.1 * r_limit)
            if r_deriv > 1.0 or r_limit <= 1.0:
                break
    if l_deriv < 0 and r_deriv > 0:
        left = sigma_x < l_limit
        full_bsp[left] = np.exp(-(sigma_x[left] - l_limit) * l_deriv) * l_fit
        right = sigma_x > r_limit
        full_bsp[right] = np.exp(-(sigma_x[right] - r_limit) * r_deriv) * r_fit
    prof = (full_bsp * pb2d).astype(F32)

    xnew = np.asarray(xnew)
    if not np.all(np.isfinite(xnew)):
        xnew = trace_in.astype(np.float64)
    return ProfileResult(_normalize_rows(_place(prof)), xnew, fwhmfit, float(med_sn2), False)


def _two_term(sset, xx):
    """Evaluate the two coefficient rows of a 2-term ``bspline_longslit`` set on fresh 1-D sets (IDL temp_set)."""
    out = []
    for p in range(2):
        t = Bspline(sset.fullbkpt, sset.nord)
        t.coeff[:, 0] = sset.coeff[:, p]
        out.append(bspline_valu(xx, t))
    return out


def _first_term(sset):
    """A 1-term ``bspline_longslit`` set used as an ordinary B-spline (IDL evaluates it without ``x2``)."""
    t = Bspline(sset.fullbkpt, sset.nord)
    t.bkmask = sset.bkmask.copy()
    t.coeff[:, 0] = sset.coeff[:, 0]
    return t
