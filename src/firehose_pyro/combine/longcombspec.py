"""Combine several exposures of one echelle order: port of ``Flux/fire_long_combspec.pro``.

``fire_long_combspec`` is FIREHOSE's copy of xidl ``long_combspec`` (JFH). Only the
branches that the echelle combine reaches are ported; ``fire_esi_echcombspec`` always
calls it with

* a 1-D ``loglam`` (every exposure is assumed to share the reference exposure's
  wavelength grid; no interpolation), so the ``dims_lam > 1`` resampling branch is dead;
* ``IREF=1``: the reference spectrum is exposure 1 (the *second* one), taken as is;
  ``iref=0`` would select the ``djs_avsigclip`` reference (not ported, raises);
* ``/MEDSCALE``: each exposure is scaled by one number, ``med_ref / med_j`` (capped at
  10), so the ``solve_poly_ratio`` polynomial scaling and the cross-correlation shift
  (``NOSHIFT`` is forced to 1) are dead;
* no ``SIGREJ`` (3), no ``MASKLAM``, no ``/NOREJ``, no ``/NOSHARP``.

Steps (as in IDL): per-exposure "sharp" cosmic mask (residual from a 3-pixel median,
10 sigma, grown by 1); ``(S/N)^2`` weight vectors from a ~10000 km/s running median
smoothed by a Gaussian (or one constant weight per exposure when the mean S/N <= 4);
median scaling to the reference; 5 iterations of chi^2 rejection with an effective
threshold ``3 * one_sigma`` measured from the chi^2 distribution; ``(S/N)^2``-weighted
mean and propagated variance.

Arrays are numpy ``[nimgs, nspec]`` (IDL ``[nspec, nimgs]``). Computation is float64
(IDL's arrays here are double too, except the float32 input flux).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from firehose_pyro.combine._numerics import djs_iterstat, gauss1, idl_round, idl_subscript, long_grow_mask
from firehose_pyro.echelle._extract_numerics import djs_maskinterp1, gaussint
from firehose_pyro.echelle._idl_numerics import convol, djs_median, interpol_linear


@dataclass
class CombResult:
    """Outputs of :func:`fire_long_combspec` (IDL ``newflux=``, ``newivar=``, ... ``snr_out=``)."""

    newloglam: np.ndarray
    newflux: np.ndarray
    newivar: np.ndarray
    newmask: np.ndarray
    newnivar: np.ndarray
    newsky: np.ndarray
    snr_out: np.ndarray | None = None
    outmask: np.ndarray | None = None      # [nimgs, nspec], 1 = rejected
    ymult: np.ndarray | None = None        # per-exposure scale factors
    sn2_weights: np.ndarray | None = None  # [nimgs, nspec]


def _inv(x):
    """IDL ``double(x NE 0)/(x + (x EQ 0))``."""
    return (x != 0) / (x + (x == 0))


def _sharpmask(flux, ivar, mask, use_max_mean: bool, ngrow: int):
    """The ``NOT /NOSHARP`` block: mask pixels > 10 sigma above a 3-pixel running median."""
    sharpchi = (flux - djs_median(flux, 3)) * np.sqrt(np.maximum(ivar, 0.0))
    spix = idl_subscript(mask)
    mean, median, sigma = djs_iterstat(sharpchi[spix])
    spix = idl_subscript(mask & (np.abs(sharpchi) > max(0.2 * sigma, 0.1)))
    mean, median, sigma = djs_iterstat(sharpchi[spix])
    thr = (max(median, mean) if use_max_mean else median) + 10.0 * sigma
    return long_grow_mask(sharpchi < thr, ngrow).astype(bool)


def _resample(influx, inivar, insky, innivar, loglam, newloglam):
    """``dims_lam GT 1`` branch of xidl ``long_combspec``: per exposure, the good-pixel mask (finite,
    ``|f| <= 1e6``, ``0 < ivar < 1e8``, sharpness filter with the *median* threshold) and linear
    interpolation of flux/ivar/sky/nivar (bad pixels interpolated over first) onto ``newloglam``;
    pixels outside an exposure's range, or whose interpolated mask is > 0.5 bad, are masked."""
    nimgs, nspec = influx.shape
    sclflux, sclivar, sclsky, sclnivar = (np.zeros((nimgs, nspec)) for _ in range(4))
    sclmask = np.ones((nimgs, nspec))
    for j in range(nimgs):
        lam = loglam[j]
        gdp = lam > 0
        in_lam = (newloglam >= lam[gdp].min()) & (newloglam <= lam.max())
        f, iv = influx[j].astype(np.float64), inivar[j]
        with np.errstate(invalid="ignore"):
            mask1 = (iv > 0) & (np.abs(f) <= 1e6) & np.isfinite(f) & np.isfinite(iv) & (iv < 1e8)
        if not mask1.any():
            raise RuntimeError("long_combspec: error with mask")
        mask = mask1 & _sharpmask(f, iv, mask1, use_max_mean=False, ngrow=1)
        x = lam[gdp]
        o = np.argsort(x, kind="stable")
        nl = newloglam[in_lam]
        m_int = np.interp(nl, x[o], mask[gdp][o].astype(float))
        sm = m_int <= 0.5
        sclmask[j, in_lam] = sm
        xs, bad = x[o], ~mask

        def interp(v, xs=xs, bad=bad, gdp=gdp, o=o, nl=nl):
            return np.interp(nl, xs, djs_maskinterp1(v, bad)[gdp][o])
        sclivar[j, in_lam] = np.abs(interp(iv) * (~sm))
        sclmask[j, in_lam] = sm | (sclivar[j, in_lam] == 0.0)
        good = sclmask[j, in_lam] == 0
        sclflux[j, in_lam] = interp(f) * good
        sclsky[j, in_lam] = interp(np.asarray(insky[j], dtype=np.float64)) * good
        sclnivar[j, in_lam] = interp(np.asarray(innivar[j], dtype=np.float64)) * good
    return sclflux, sclivar, sclmask, sclsky, sclnivar


def fire_long_combspec(influx, inivar, loglam, insky=None, innivar=None, iref: int | None = 1, sigrej: float = 3.0,
                       medscale: bool = True, user_weights=None) -> CombResult:
    """Port of ``Flux/fire_long_combspec.pro`` (``FIRE_LONG_COMBSPEC``), live echelle path.

    ``influx``, ``inivar``, ``insky``, ``innivar``: ``[nimgs, nspec]``; ``loglam``: ``[nspec]``
    (log10 wavelength shared by all exposures). ``iref`` must be >= 1 (IDL ``keyword_set(IREF)``).

    Prism mode (xidl ``long_combspec`` as ``fire_coadd_ld`` calls it, :mod:`firehose_pyro.longslit`):
    ``loglam`` may be ``[nimgs, nspec]`` (every exposure on its own wavelengths; resampled onto
    exposure ``iref``'s, or exposure 0's when ``iref`` is None), and ``iref=None`` uses the
    ``djs_avsigclip`` mean of all exposures as the scaling reference (its rejection mask, which
    IDL's C routine returns, is rebuilt here from the final mean and dispersion). Not ported: the
    polynomial flux-ratio scaling (no ``/MEDSCALE``) and the cross-correlation shift; the prism
    combine uses ``/MEDSCALE``-style median scaling and no shift (all frames share one arc).
    """
    influx = np.atleast_2d(np.asarray(influx))
    inivar = np.atleast_2d(np.asarray(inivar, dtype=np.float64))
    nimgs, nspec = influx.shape
    insky = np.zeros(influx.shape) if insky is None else np.atleast_2d(np.asarray(insky))
    innivar = np.zeros(influx.shape) if innivar is None else np.atleast_2d(np.asarray(innivar, dtype=np.float64))
    loglam = np.asarray(loglam, dtype=np.float64)
    two_d = loglam.ndim == 2
    jref = 0 if iref is None else int(iref)
    if nimgs == 1:
        lam0 = loglam[0] if two_d else loglam
        return CombResult(lam0.copy(), influx[0].astype(np.float64), inivar[0].copy(), inivar[0] > 0,
                          innivar[0].astype(np.float64), insky[0].astype(np.float64))
    if iref is not None and not iref:
        raise NotImplementedError("fire_long_combspec: iref=0 means 'unset' in IDL; pass iref=None")
    newloglam = loglam[jref].copy() if two_d else loglam
    masklam = np.ones(nspec, dtype=bool)

    if two_d:                                                  # xidl dims_lam > 1: resample
        sclflux, sclivar, sclmask, sclsky, sclnivar = _resample(influx, inivar, insky, innivar, loglam, newloglam)
    else:
        # ---- per-exposure masks (dims_lam EQ 1 branch)
        sclflux = influx.astype(np.float64)
        sclivar = inivar.copy()
        sclmask = np.zeros((nimgs, nspec))
        for j in range(nimgs):
            f, iv = influx[j], inivar[j]
            with np.errstate(invalid="ignore"):
                mask1 = (iv > 0) & (np.abs(f) <= 1e6) & np.isfinite(f) & np.isfinite(iv) & (iv < 1e8)
            if not mask1.any():
                raise RuntimeError("fire_long_combspec: error with mask")
            mask = mask1 & _sharpmask(f, iv, mask1, use_max_mean=True, ngrow=1)
            sclmask[j] = ~mask
        sclsky = insky.astype(np.float64)
        sclnivar = innivar.copy()

    # ---- (S/N)^2 weights
    bkspace = (10000.0 / 3.0e5) / np.log(10.0)
    sn2_weights = np.zeros((nimgs, nspec))
    mean_sn2 = np.zeros(nimgs)
    if user_weights is None:
        for j in range(nimgs):
            lj = loglam[j][loglam[j] > 0] if two_d else loglam
            in_lam = np.flatnonzero((newloglam >= lj.min()) & (newloglam <= lj.max()))
            nin = in_lam.size
            sn2 = np.maximum(sclflux[j, in_lam] ** 2 * sclivar[j, in_lam], 0.0)
            nz = (sclivar[j, in_lam] > 0) & (sn2 > 0)
            mean_sn2[j] = djs_iterstat(sn2[nz], sigrej=3.0)[0] if nz.any() else 0.0
            bsp = (sclmask[j, in_lam] == 0) & (sclivar[j, in_lam] > 0) & (sn2 > 0) & (sclflux[j, in_lam] > 0)
            if not bsp.any():
                raise RuntimeError(f"Image {j + 1} of {nimgs} has no bsp_mask")
            nl = newloglam[in_lam]
            med_width = int(idl_round(nin / ((nl.max() - nl.min()) / bkspace)))
            med_width = min(med_width, int(bsp.sum()))
            sn2_med1 = djs_median(sn2[bsp], med_width)
            sn2_med2 = interpol_linear(sn2_med1, nl[bsp], nl)
            sig_res = med_width // 15
            nhalf = sig_res * 4
            kernel = gauss1(np.arange(2 * nhalf + 1, dtype=np.float64) - nhalf, [0.0, sig_res, 1.0])
            sn2_med = convol(sn2_med2, kernel)
            sn2_weights[j, in_lam] = np.maximum(sn2_med, 1.0)
        avg_sn = np.sqrt(mean_sn2.sum() / nimgs)
        if avg_sn <= 4.0:
            sn2_weights = np.repeat(mean_sn2[:, None], nspec, axis=1)
        snr_out = np.sqrt(mean_sn2)
    else:
        user_weights = np.asarray(user_weights, dtype=np.float64)
        avg_sn = np.sqrt(user_weights.sum() / nimgs)
        snr_out = np.sqrt(mean_sn2)
        sn2_weights = np.repeat(user_weights[:, None], nspec, axis=1)

    # ---- reference
    if iref is not None:                                       # IREF set
        refflux = sclflux[iref].copy()
        refivar = sclivar[iref].copy()
        refmask = refivar > 0
    else:                                                      # xidl: djs_avsigclip of all exposures
        from firehose_pyro.echelle._idl_numerics import djs_avsigclip
        bad_in = sclmask.astype(bool)
        refflux = np.asarray(djs_avsigclip(sclflux, 0, sigrej=3.0, inmask=bad_in), dtype=np.float64)
        good = ~bad_in
        ng = np.maximum(good.sum(axis=0), 1)
        disp = np.sqrt(np.where(good, (sclflux - refflux) ** 2, 0.0).sum(axis=0) / np.maximum(ng - 1, 1))
        out1 = bad_in | ((disp > 0) & (np.abs(sclflux - refflux) >= 3.0 * disp))
        refmask = out1.sum(axis=0) != nimgs
        sig2 = 1.0 / (sclivar + (sclivar <= 0.0))
        nused = (~out1).sum(axis=0)
        newsig2 = (sig2 * (~out1)).sum(axis=0) / (nused ** 2 + (nused == 0))
        refivar = refmask / (newsig2 + (newsig2 <= 0.0))
    refmask = refmask & _sharpmask(refflux, refivar, refmask, use_max_mean=False, ngrow=3)
    refivar = refivar * refmask
    with np.errstate(invalid="ignore"):
        base = (refivar > 0) & np.isfinite(refflux) & np.isfinite(refivar) & refmask & (refivar < 1e8)
    g = idl_subscript(base)
    med_ref = djs_iterstat(refflux[g], invvar=refivar[g], sigrej=3.0)[1]
    g = idl_subscript(base & (refflux > 0.5 * abs(med_ref)))
    # FIRE's copy takes the median again; xidl long_combspec (prism) takes the mean
    med_ref = djs_iterstat(refflux[g], invvar=refivar[g], sigrej=3.0)[0 if iref is None else 1]

    # ---- scaling
    arrflux = np.zeros((nimgs, nspec))
    arrivar = np.zeros((nimgs, nspec))
    arrsky = np.zeros((nimgs, nspec))
    arrnivar = np.zeros((nimgs, nspec))
    arrmask = sclmask.copy()
    ymult = np.ones(nimgs)
    for j in range(nimgs):
        if avg_sn <= 0.5:
            arrflux[j], arrivar[j], arrsky[j], arrnivar[j] = sclflux[j], sclivar[j], sclsky[j], sclnivar[j]
            continue
        if not (avg_sn <= 2.0 or medscale):
            raise NotImplementedError("fire_long_combspec: polynomial scaling (no /MEDSCALE) is not on the live path")
        good = (sclmask[j] == 0) & masklam
        g = np.flatnonzero(good) if good.any() else np.arange(nspec)
        med_j = djs_iterstat(sclflux[j, g], invvar=np.maximum(sclivar[j, g], 0.0), sigrej=3.0)[1]
        good = (sclmask[j] == 0) & masklam & (sclflux[j] > 0.5 * abs(med_j))
        g = np.flatnonzero(good) if good.any() else np.arange(nspec)
        med_j = djs_iterstat(sclflux[j, g], invvar=np.maximum(sclivar[j, g], 0.0), sigrej=3.0)[1]
        ym = min(med_ref / med_j, 10.0)
        ymult[j] = ym
        arrflux[j] = ym * sclflux[j]
        arrivar[j] = sclivar[j] / ym ** 2
        arrsky[j] = ym * sclsky[j]
        arrnivar[j] = sclnivar[j] / ym ** 2

    # ---- iterative rejection
    outmask = idl_round(arrmask)
    gauss_prob = 1.0 - 2.0 * gaussint(-1.0)
    var = _inv(arrivar)
    with np.errstate(divide="ignore", invalid="ignore"):
        for _ in range(5):
            imweights = sn2_weights * (outmask == 0)
            newmask_now = outmask.sum(axis=0) != nimgs
            wght_sum = imweights.sum(axis=0)
            newflux_now = (imweights * arrflux).sum(axis=0) / (wght_sum + (wght_sum == 0))
            newvar = (imweights ** 2 * var).sum(axis=0) / (wght_sum + (wght_sum == 0)) ** 2
            newflux_now = djs_maskinterp1(newflux_now, ~newmask_now)
            newvar = djs_maskinterp1(newvar, ~newmask_now)
            for j in range(nimgs):
                var_tot = newvar + (arrivar[j] > 0) / (arrivar[j] + (arrivar[j] == 0))
                ivar_real = (var_tot > 0) / (var_tot + (var_tot == 0))
                var_final = np.maximum(djs_median(var_tot, 4), djs_median(var_tot, 100))
                ivar_final = (var_final > 0) / (var_final + (var_final == 0))
                ivar_cap = np.minimum(ivar_final, (20.0 / newflux_now + (newflux_now <= 0)) ** 2)
                resid = arrflux[j] - newflux_now
                chi2 = resid ** 2 * ivar_real
                good = (outmask[j] == 0) & (ivar_real > 0) & (chi2 <= 36.0) & masklam
                g = np.flatnonzero(good) if good.any() else np.arange(nspec)
                offset = djs_iterstat(resid[g], invvar=ivar_real[g])[1]
                chi2 = (resid - offset) ** 2 * ivar_real
                good = (outmask[j] == 0) & (ivar_real > 0) & (chi2 <= 36.0) & masklam
                ngd = int(good.sum())
                g = np.flatnonzero(good) if ngd else np.arange(nspec)
                chi2_srt = np.sort(chi2[g])
                sigind = int(idl_round(gauss_prob * ngd))
                one_sigma = min(max(np.sqrt(chi2_srt[sigind]), 1.0), 5.0)
                sigrej_eff = sigrej * one_sigma
                chi2_cap = (resid - offset) ** 2 * ivar_cap
                outmask[j] = ((arrmask[j] == 1) | (chi2_cap > sigrej_eff ** 2)).astype(np.int64)

        newmask = outmask.sum(axis=0) != nimgs
        imweights = sn2_weights * (outmask == 0)
        wght_sum = imweights.sum(axis=0)
        newflux = (imweights * arrflux).sum(axis=0) / (wght_sum + (wght_sum == 0))
        newsky = (imweights * arrsky).sum(axis=0) / (wght_sum + (wght_sum == 0))
        newvar = (imweights ** 2 * var).sum(axis=0) / (wght_sum + (wght_sum == 0)) ** 2
        newivar = 1.0 / (newvar + (newvar == 0))
        badf = ~np.isfinite(newflux) | (np.abs(newflux) > 1e20)
        newmask[badf] = False
        newflux[badf] = 0.0
        badi = ~np.isfinite(newivar) | (np.abs(newivar) > 1e20)
        newmask[badi] = False
        newivar[badi] = 0.0
        newflux = newflux * newmask
        newivar = newivar * newmask
        newnovar = (imweights ** 2 * _inv(arrnivar)).sum(axis=0) / (wght_sum + (wght_sum == 0)) ** 2
        newnivar = 1.0 / (newnovar + (newnovar == 0)) * newmask
    return CombResult(newloglam.copy(), newflux, newivar, newmask, newnivar, newsky, snr_out=snr_out,
                      outmask=outmask, ymult=ymult, sn2_weights=sn2_weights)
