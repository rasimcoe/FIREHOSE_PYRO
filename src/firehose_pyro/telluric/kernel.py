"""Convolution kernel that turns the Vega model into the A0 V star's observed line profile.

Ports of the numerical parts of:

* ``Spextool/pro/xconkern.pro`` (``xconkern_normspec``, ``xconkern_conkernel``): normalise the
  A0 V order with a robust polynomial through user-chosen continuum regions, then build the
  kernel from one H I line inside a user-chosen line region;
* ``Spextool/pro/vegacorr.pro`` (``vegacorr``): Vega-to-star velocity shift by cross-correlation
  on a log-wavelength grid;
* ``Spextool/pro/vegaconv.pro`` (``vegaconv``): FFT deconvolution of the star's line by the
  (EW-scaled) Vega line, with a Butterworth-like low-pass window;
* ``Spextool/pro/fire_xtellcor.pro`` (``fire_xtellcor_conkernel``): rescale the one kernel to
  every order's dispersion (Deconvolution method), or build the IP kernels (IP method).

The widget GUI choices are explicit arguments here: the kernel order (IDL default: the
6th order of the list, order 26), the continuum regions and fit degree (IDL droplist default 6),
and the line region. IDL recorded none of them; the port writes them to the tellspec header
(``KC*`` keywords, :data:`firehose_pyro.telluric.xtellcor.CHOICE_KEYWORDS`).

IDL quirks reproduced (flagged ``# IDL:``):

* ``xconkern_initcommon`` stores ``fc2vega: fcvega``: ``vegacorr`` and the normalised Vega
  line of ``vegaconv`` therefore use ``fvega/fcvega`` (the intended ``fc2vega`` is never used).
* ``vegaconv`` re-centres ``wmin/wmax`` on the fitted line but keeps the original pixel
  selection (the recentred range is only used for plots).
* For an odd number of model pixels ``vegaconv`` drops the first FFT element (the zero
  frequency) and builds a frequency vector whose last element is 0.
* ``fire_xtellcor_conkernel``: the IP branch has no case for the FIRE slit (0.6"), so IDL
  only ever ran the Deconvolution branch for FIRE.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from firehose_pyro.echelle._idl_numerics import c_correlate, gaussfit
from firehose_pyro.telluric._numerics import (
    convol,
    interpol,
    interpolv,
    linterp,
    moments,
    mpfitpeak,
    poly,
    robustpoly1d,
    tabinv,
)
from firehose_pyro.telluric.vega import VDISP, VegaModel

C_KMS = 2.99792458e5


def idl_round(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


# ---------------------------------------------------------------------------
# xconkern_normspec
# ---------------------------------------------------------------------------
def normalize_spectrum(wave, flux, normreg, degree: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Port of ``xconkern_normspec``: divide by a robust polynomial through the continuum regions.

    ``normreg``: list of ``(w0, w1)`` continuum regions (microns). ``degree``: polynomial
    degree (``Fit Degree`` droplist, IDL default 6). Fit: ``robustpoly1d(..., 3 sigma, eps 0.01)``.
    Returns ``(nflux, coeffs)``.
    """
    wave = np.asarray(wave, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)
    goodbad = np.zeros(wave.size, dtype=np.int64)
    for reg in normreg:
        idx = np.sort(tabinv(wave, np.asarray(reg, dtype=np.float64)))
        i0, i1 = int(idl_round(idx[0])), int(idl_round(idx[1]))
        goodbad[i0:i1 + 1] = 1
    if not goodbad.any():
        raise ValueError("normalize_spectrum: no continuum points selected")
    coeffs, _ = robustpoly1d(wave, flux, degree, 3.0, 0.01, igoodbad=goodbad)
    return flux / poly(wave, coeffs), coeffs


# ---------------------------------------------------------------------------
# vegacorr
# ---------------------------------------------------------------------------
def vegacorr(wave, flux, wvin, fvin, fcvin, wmin=None, wmax=None) -> tuple[float, float]:
    """Port of ``vegacorr.pro``: velocity shift (km/s) of the normalised star line vs Vega.

    Returns ``(vshift, z)`` with ``z = vshift/c``.
    """
    wave = np.asarray(wave, dtype=np.float64)
    fdata = np.asarray(flux, dtype=np.float64) - 1.0
    wvega = np.asarray(wvin, dtype=np.float64)
    fnvega = np.asarray(fvin, dtype=np.float64) / np.asarray(fcvin, dtype=np.float64) - 1.0
    wmin = max(wmin, wvega.min(), wave.min()) if wmin else max(wvega.min(), wave.min())
    wmax = min(wmax, wvega.max(), wave.max()) if wmax else min(wvega.max(), wave.max())
    ndata = int(np.sum((wave >= wmin) & (wave <= wmax)))
    nvega = int(np.sum((wvega >= wmin) & (wvega <= wmax)))
    num = max(ndata, nvega)
    acoef = float(np.float32(num - 1)) / (np.log(wmax) - np.log(wmin))
    bcoef = float(num) - acoef * np.log(wmax)
    xpon = np.arange(num, dtype=np.float64) + 1.0
    wx = np.exp((xpon - bcoef) / acoef)
    fxdata = interpol(fdata, wave, wx)
    fxvega = interpol(fnvega, wvega, wx)
    lag = np.arange(num) - num // 2
    result = c_correlate(fxvega, fxdata, lag)
    pcoefs, _ = mpfitpeak(lag.astype(np.float64), result, nterms=3, kind="gaussian")
    lshift = pcoefs[1]
    vshift = C_KMS * lshift / acoef
    return float(vshift), float(vshift / C_KMS)


# ---------------------------------------------------------------------------
# vegaconv
# ---------------------------------------------------------------------------
@dataclass
class VegaconvResult:
    wline: float
    kernel: np.ndarray
    scale: float
    maxdev: float
    rmsdev: float
    #: arrays of vegaconv's final plot (``WID=``): ``wldata, fldata`` (star line - 1),
    #: ``rvega`` (shifted Vega line - 1), ``rcvega`` (convolved, scaled Vega - 1), ``ratio``,
    #: and the line region ``wmin, wmax``. Used by the Qt xconkern panel only.
    plot: dict | None = field(default=None, repr=False)


def _idl_fft(a):
    """IDL forward FFT (normalised by 1/N)."""
    return np.fft.fft(a) / a.size


def _idl_ifft(a):
    """IDL inverse FFT (no normalisation)."""
    return np.fft.ifft(a) * a.size


def vegaconv(wave, flux, wvega, fcvega, fnvega, wmin: float, wmax: float, twf: float = 10.0) -> VegaconvResult:
    """Port of ``vegaconv.pro``: deconvolution kernel from one line (normalised star ``flux``).

    ``fnvega`` is the normalised Vega model on ``wvega`` (already Doppler shifted by the caller);
    ``twf`` is the window width in units of the narrower power-spectrum FWHM.
    """
    wave = np.asarray(wave, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)
    wvega = np.asarray(wvega, dtype=np.float64)
    fnvega = np.asarray(fnvega, dtype=np.float64)
    wabsmin = max(wave.min(), wvega.min())
    wabsmax = min(wave.max(), wvega.max())
    zdata = np.flatnonzero((wave >= wmin) & (wave <= wmax))
    zmodl = np.flatnonzero((wvega >= wmin) & (wvega <= wmax))
    ndata, nmodl = zdata.size, zmodl.size
    fcoeffs, _ = mpfitpeak(wvega[zmodl], fnvega[zmodl], nterms=4, kind="gaussian")
    wline = float(fcoeffs[1])
    dstep = (wave[zdata].max() - wave[zdata].min()) / float(ndata - 1)
    mstep = (wvega[zmodl].max() - wvega[zmodl].min()) / float(nmodl - 1)
    ewstar = dstep * np.sum(1.0 - flux[zdata])
    ewvega = mstep * np.sum(1.0 - fnvega[zmodl])
    scale = ewstar / ewvega
    # IDL: wmin/wmax are re-centred on wline here but only used for plotting.
    wldata = wave[zdata]
    fldata = flux[zdata] - 1.0
    wlmodl = wvega[zmodl]
    flmodl = fnvega[zmodl] - 1.0
    sflmodl = flmodl * scale
    rfldata = interpol(fldata, wldata, wlmodl)
    fftdata = _idl_fft(rfldata)
    fftmodl = _idl_fft(sflmodl)
    fftkern = fftdata / fftmodl
    if fftdata.size % 2 == 1:
        # IDL: remove, 0, fftdata, fftmodl, fftkern  (drops the zero frequency)
        fftdata, fftmodl, fftkern = fftdata[1:], fftmodl[1:], fftkern[1:]
    dwmodl = (wlmodl.max() - wlmodl.min()) / float(nmodl - 1)
    half = nmodl // 2
    freq = np.arange(half, dtype=np.float64) / (float(nmodl) * dwmodl)
    freq = np.concatenate([freq, -1.0 * freq[1:half][::-1], [0.0]])
    datcoef, _ = mpfitpeak(freq, (fftdata * fftdata).real, nterms=4, kind="gaussian")
    modcoef, _ = mpfitpeak(freq, (fftmodl * fftmodl).real, nterms=4, kind="gaussian")
    sfft = min(modcoef[2], datcoef[2])
    fwhm = 2.0 * sfft * np.sqrt(2.0 * np.log(2.0))
    fmax = twf * fwhm
    wind = 1.0 / (1.0 + np.abs(freq / fmax) ** 10)
    fftkern = fftkern * wind
    kernel = _idl_ifft(fftkern).real
    nk = kernel.size
    kernel = np.roll(kernel, nk // 2)
    kernel = kernel / kernel.sum()
    zvega = np.flatnonzero((wvega >= wabsmin) & (wvega <= wabsmax))
    cvega = convol((fnvega[zvega] - 1.0) * scale, kernel, kernel.sum())
    rcvega = interpolv(cvega, wvega[zvega], wldata)
    ratio = (fldata + 1.0) / (rcvega + 1.0)
    maxdev = float(np.max(np.abs(ratio - 1.0)))
    _, _, rmsdev = moments(ratio)
    plot = {"wldata": wldata, "fldata": fldata, "rvega": interpolv(fnvega - 1.0, wvega, wldata), "rcvega": rcvega,
            "ratio": ratio, "wmin": float(wmin), "wmax": float(wmax)}
    return VegaconvResult(wline, kernel, float(scale), maxdev, float(rmsdev), plot)


# ---------------------------------------------------------------------------
# xconkern_conkernel
# ---------------------------------------------------------------------------
@dataclass
class KernelResult:
    """Output of :func:`xconkern` (``wline, kernel, scale, vshift, maxdev, rmsdev``)."""

    wline: float
    kernel: np.ndarray
    scale: float
    vshift: float
    maxdev: float
    rmsdev: float
    nflux: np.ndarray = field(repr=False, default=None)
    plot: dict | None = field(repr=False, default=None)     # VegaconvResult.plot (xconkern panel)


def xconkern(std_wave, std_flux, vega: VegaModel, normreg, linereg, degree: int = 6, twf: float = 10.0,
             nflux=None) -> KernelResult:
    """Headless ``xconkern``: normalise, then build the kernel from the line in ``linereg``.

    Port of ``xconkern_normspec`` + ``xconkern_conkernel`` (``Spextool/pro/xconkern.pro``).
    ``normreg``/``degree`` are ignored if a normalised spectrum ``nflux`` is passed.
    """
    std_wave = np.asarray(std_wave, dtype=np.float64)
    std_flux = np.asarray(std_flux, dtype=np.float64)
    if nflux is None:
        nflux, _ = normalize_spectrum(std_wave, std_flux, normreg, degree)
    l0, l1 = sorted(float(v) for v in linereg)
    z = (std_wave > l0) & (std_wave < l1)
    wv = vega.wvega.astype(np.float64)
    fv = vega.fvega.astype(np.float64)
    fc = vega.fcvega.astype(np.float64)
    fc2 = fc   # IDL: xconkern_initcommon stores ``fc2vega: fcvega``
    vshift, redshift = vegacorr(std_wave[z], nflux[z], wv, fv, fc2)
    wvega = wv * (1.0 + redshift)
    fnvega = fv / fc2
    r = vegaconv(std_wave, nflux, wvega, fc, fnvega, l0, l1, twf=twf)
    return KernelResult(r.wline, r.kernel, r.scale, vshift, r.maxdev, r.rmsdev, nflux, r.plot)


def order_kernels(kernel, stddisp, kernel_order_index: int, vdisp: float = VDISP) -> list[np.ndarray]:
    """Deconvolution branch of ``fire_xtellcor_conkernel``: rescale the kernel to every order.

    The kernel (on the Vega grid, measured in the order ``kernel_order_index``) is converted
    to detector pixels with that order's dispersion, re-centred on its Gaussian centre, then
    resampled onto the Vega grid at each order's dispersion ``stddisp[i]`` (microns/pixel).
    Returns one normalised kernel per order (same order as ``stddisp``).
    """
    kernel = np.asarray(kernel, dtype=np.float64)
    stddisp = np.asarray(stddisp, dtype=np.float64)
    ndat = kernel.size
    kx_vegapix = np.arange(ndat, dtype=np.float64)
    a = gaussfit(kx_vegapix, kernel)
    kx_spexpix = (kx_vegapix - a[1]) * vdisp / stddisp[kernel_order_index]
    out = []
    for disp in stddisp:
        kx_spexwave = kx_spexpix * disp
        dl = kx_spexwave.max() - kx_spexwave.min()
        npix = dl / vdisp
        # IDL: ``if not npix mod 2 then npix = npix + 1`` on a float: true only for an exact even value.
        if npix % 2 == 0:
            npix = npix + 1
        n = int(npix)
        kx_vegawave = (np.arange(n, dtype=np.float64) - npix / 2.0) * vdisp
        nkern = linterp(kx_spexwave, kernel, kx_vegawave)
        out.append(nkern / nkern.sum())
    return out


#: ``fire_xtellcor_conkernel`` IP parameters per slit width (arcsec): ``instrprof`` [x0, half-width, sigma].
IP_PARMS = {0.3: [0.0, 0.969822, 0.768373], 0.5: [0.0, 1.60602, 0.714163], 0.8: [0.0, 2.59172, 0.751883],
            1.6: [0.0, 5.16330, 0.782718], 3.0: [0.0, 9.63019, 0.834605]}


def instrprof(x, parms) -> np.ndarray:
    """Port of ``Spextool/pro/instrprof.pro``: box convolved with a Gaussian (erf difference), normalised."""
    from scipy.special import erf
    x = np.asarray(x, dtype=np.float64)
    ip = erf((x + parms[1] - parms[0]) / parms[2]) - erf((x - parms[1] - parms[0]) / parms[2])
    return ip / ip.sum()


def ip_kernels(stdfwhm, stddisp, slitw_arc: float, vdisp: float = VDISP) -> list[np.ndarray]:
    """IP branch of ``fire_xtellcor_conkernel`` (SpeX instrument profiles; no FIRE slit entry).

    Raises ``KeyError`` for slit widths without parameters (IDL errors out, e.g. FIRE's 0.6").
    """
    parms = IP_PARMS[float(slitw_arc)]
    out = []
    for fwhm, disp in zip(stdfwhm, stddisp, strict=True):
        vkernw_pix = fwhm / vdisp
        nkernel = int(idl_round(10.0 * vkernw_pix))
        if nkernel % 2 == 0:
            nkernel += 1
        kernel_vx = (np.arange(nkernel) - nkernel // 2) * vdisp
        out.append(instrprof(kernel_vx / disp, parms))
    return out
