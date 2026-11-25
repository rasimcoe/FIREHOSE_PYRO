"""Telluric correction spectrum of one order from an A0 V standard.

Port of ``Spextool/pro/telluric.pro`` (``telluric``): the Vega model is (1) scaled in
line strength by ``scales``, (2) convolved with the kernel, (3) Doppler shifted by
``vshift``, (4) resampled onto the standard's wavelengths, (5) reddened by the star's
``E(B-V) = (B-V)`` and scaled to its V magnitude. The correction is
``model / observed`` (units: model flux per DN/s).
"""
from __future__ import annotations

import numpy as np

from firehose_pyro.telluric._numerics import convol, interpspec, linterp, redden
from firehose_pyro.telluric.vega import VegaModel

C_KMS = 2.99792458e5


def idl_round(x: float) -> int:
    """IDL ``ROUND``: half away from zero."""
    return int(np.sign(x) * np.floor(abs(x) + 0.5))


def telluric(std_wave, std_flux, std_error, std_mag: float, std_bminv: float, kernel, scales,
             vega: VegaModel, vshift: float):
    """Port of ``telluric.pro``. Returns ``(tellcor, tellcor_error, scvega)``.

    ``std_wave`` in microns; ``scales`` is the line-scale curve sampled on ``std_wave``;
    ``kernel`` is on the Vega pixel grid. ``scvega`` is the reddened, scaled, convolved
    Vega model on ``std_wave``. IDL quirks kept: the convolution uses IDL ``CONVOL``
    (edge points zero), ``zv`` selects the *unshifted* Vega grid, and pixels with
    non-positive standard flux get the correction interpolated from their neighbours.
    """
    std_wave = np.asarray(std_wave, dtype=np.float64)
    std_flux = np.asarray(std_flux, dtype=np.float64)
    std_error = np.asarray(std_error, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    kernel = kernel / kernel.sum()
    wvega = vega.wvega.astype(np.float64)
    wmin, wmax = np.nanmin(std_wave), np.nanmax(std_wave)
    zv = np.flatnonzero((wvega > wmin) & (wvega < wmax))
    nkern = kernel.size
    nadd = idl_round(nkern / 2.0)
    idx = np.arange(zv.size + 2 * nadd) + (zv[0] - nadd)
    rscales = linterp(std_wave, scales, wvega[idx])
    fv, fc, fc2 = (a.astype(np.float64)[idx] for a in (vega.fvega, vega.fcvega, vega.fc2vega))
    nfvconv = convol((fv / fc - 1.0) * rscales, kernel) + 1.0
    cfvconv = (convol((fc / fc2 - 1.0) * rscales, kernel) + 1.0) * fc2
    fvconv = nfvconv * cfvconv
    swvega = wvega * (1.0 + vshift / C_KMS)
    rfvconv = linterp(swvega[idx], fvconv, std_wave)
    vegamag, vegabmv = 0.03, 0.00
    magscale = 10.0 ** (-0.4 * (std_mag - vegamag))
    ebmv = max(std_bminv - vegabmv, 0.0)
    avred = 3.10 * ebmv
    fvred = redden(std_wave, rfvconv, ebmv) * (magscale * 10.0 ** (0.4 * avred))
    scvega = fvred
    z = np.isfinite(std_flux)
    wa, fa, ea, fvz = std_wave[z], std_flux[z], std_error[z], fvred[z]
    z = fa > 0.0
    wa, fa, ea, fvz = wa[z], fa[z], ea[z], fvz[z]
    t = fvz / fa
    te = np.sqrt((fvz / fa ** 2) ** 2 * ea ** 2)
    tellcor, tellcor_error = interpspec(wa, t, std_wave, yaerror=te)
    return tellcor, tellcor_error, scvega
