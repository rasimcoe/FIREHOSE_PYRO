"""Telluric correction of prism spectra: port of ``Spextool/pro/fire_xtellcor_ld.pro`` (A. Burgasser's
2011 FIRE-LD version of Spextool's xtellcor; M. Cushing, W. Vacca), headless.

Steps (IDL buttons):

1. *Load Spectra*: standard and object spectra (wavelength in microns, flux, error), the standard's B and V
   magnitudes, the resolution FWHM (microns; default 0.012) and the A0 V star's ``v sin i`` (default 0);
   the Kurucz Vega model, rotationally broadened if ``v sin i > 0`` (``add_rotation``). The kernel is
   built at once (``fire_xtellcor_ld_conkernel``): a normalised Gaussian of FWHM ``fwhm / vdisp`` Vega-model
   pixels (``vdisp = 1.49774e-5`` um), ``vshift = 0``, ``scale = 1`` (no deconvolution of an H I line,
   unlike the echelle ``fire_xtellcor``);
2. *Scale Lines* (``xscalelines``, one "order"; headless default: unit scales, no cuts);
3. *Construct Telluric Spectra* (``telluric``; cut regions interpolated linearly);
4. *Get Shift* (``fire_xfindshift``; headless: the ``shift`` argument, default 0);
5. *Write*: the corrected spectrum, and optionally the telluric correction (``_tellcor``) and the
   convolved Vega model (``_vega``), in the one-order Spextool layout (rows wavelength, flux, error).

Deviation (fixed by default; ``per_second=False`` reproduces IDL): (i) IDL reads both spectra with
``fire_readspec``, which does not divide by the exposure time, so a 126.8 s science frame corrected
with a 1 s standard comes out 126.8 times too bright. Fixed: both are divided by ``EXPTIME`` (as the
echelle ``readspec_jjb`` does).

Port additions: the standard's B and V can be looked up in the packaged telluric catalog
(:func:`catalog_mags`); IDL asked for them.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from astropy.io import fits

from firehose_pyro.paths import data_path
from firehose_pyro.telluric._numerics import interpspec
from firehose_pyro.telluric.scalelines import ScaleLines, apply_cutreg, xscalelines
from firehose_pyro.telluric.tellspec import telluric
from firehose_pyro.telluric.vega import VegaModel, load_hlines, load_vega

F32 = np.float32
VDISP = 1.49774e-5          # um per Vega-model pixel (fire_xtellcor_ld_loadspec)
DEFAULT_FWHM = 0.012        # um (GUI default)


@dataclass
class LDSpectrum:
    """One prism spectrum: wavelength (um), flux, error, airmass, exposure time, header."""
    wave: np.ndarray
    flux: np.ndarray
    error: np.ndarray
    airmass: float
    exptime: float
    header: fits.Header


def spectrum_from_arrays(wave_a, flux, sigma, header: fits.Header, per_second: bool = True) -> LDSpectrum:
    """Build an :class:`LDSpectrum` from wavelength (A), flux and sigma (e.g. a coadd or an extraction)."""
    exptime = float(header.get("EXPTAVG", header.get("EXPTIME", 1.0))) or 1.0
    div = exptime if per_second else 1.0
    w = np.asarray(wave_a, dtype=np.float64) / 1e4
    s = np.where(np.asarray(sigma) > 0, np.asarray(sigma, dtype=np.float64), 0.0)
    o = np.argsort(w)
    return LDSpectrum(w[o], np.asarray(flux, np.float64)[o] / div, s[o] / div, float(header.get("AIRMASS", 0.0)),
                      exptime, header)


def read_spex(path, per_second: bool = True) -> LDSpectrum:
    """A SpeX-format ``Object/Spec_####.fits`` (rows wavelength um, flux, sigma)."""
    with fits.open(path, memmap=False) as h:
        d = np.asarray(h[0].data, dtype=np.float64)
        return spectrum_from_arrays(d[0] * 1e4, d[1], d[2], h[0].header.copy(), per_second)


def catalog_mags(name: str) -> tuple[float, float] | None:
    """``(B, V)`` of a telluric standard from the packaged ``FIRE_tellurics.cat`` (None if absent)."""
    key = name.replace(" ", "").upper()
    for line in data_path("catalog/FIRE_tellurics.cat").read_text().splitlines():
        parts = line.split()
        if len(parts) > 1 and parts[1].upper() == key:
            tags = dict(t.split("=", 1) for t in line.split("\t")[-1].split(";") if "=" in t)
            try:
                return float(tags["B"]), float(tags["V"])
            except (KeyError, ValueError):
                return None
    return None


def add_rotation(ww, ss, vsini: float) -> np.ndarray:
    """Port of Spextool ``add_rotation.pro``: rotational broadening (limb darkening 0.6). Identity for
    ``vsini <= 0`` (the GUI default). IDL's 1e-8 random padding values are replaced by zeros."""
    ww = np.asarray(ww, dtype=np.float64)
    ss = np.asarray(ss, dtype=np.float64)
    if vsini <= 0:
        return ss.copy()
    eps, c = 0.6, 2.998e5
    n_res = int(max(10, vsini))
    n = ww.size
    dlam = ww[n // 2] * vsini / c
    dc = n_res / dlam
    span = ww[-1] - ww[0]
    n_proper = int(span * dc)
    if n_proper <= n:
        w, s = ww, ss
    else:
        w = ww[0] + np.arange(n_proper) / dc
        s = np.interp(w, ww, ss)
    nw = n_res + 2
    s = np.concatenate([np.full(nw, s[0]), s, np.full(nw, s[-1])])
    dl = np.arange(nw) / dc
    dls = np.maximum(1.0 - (dl / dlam) ** 2, 1e-10)
    pr = 2 * (1 - eps) / (np.pi * dlam * (1 - eps / 3)) * np.sqrt(dls) + eps / (2 * (1 - eps / 3) * dlam) * dls
    pr /= 2 * pr.sum() - pr[0]
    prof = np.concatenate([pr[1:][::-1], pr[:1], pr[1:]])
    sm = np.convolve(s, prof, mode="same")[nw:-nw]
    from scipy.interpolate import CubicSpline
    return CubicSpline(w[: sm.size], sm)(ww)


def ld_kernel(fwhm_um: float = DEFAULT_FWHM) -> np.ndarray:
    """``fire_xtellcor_ld_conkernel``: ``psf_gaussian(NDIMEN=1, NPIX=nkernel, FWHM=fwhm/vdisp, /NORMALIZE)``."""
    vk = fwhm_um / VDISP
    nk = int(np.floor(10.0 * vk + 0.5))
    if nk % 2 == 0:
        nk += 1
    x = np.arange(nk) - (nk - 1) / 2.0
    k = np.exp(-0.5 * (x / (vk / 2.35482)) ** 2)
    return k / k.sum()


@dataclass
class LDTellResult:
    tellspec: np.ndarray        # (3, npix): wavelength um, correction, error (on the standard's wavelengths)
    vegaspec: np.ndarray        # (3, npix): wavelength, convolved Vega, 1
    corspec: np.ndarray         # (3, npix): object wavelength, corrected flux, error
    shift: float
    scalelines: ScaleLines
    dairmass: float
    fwhm: float = DEFAULT_FWHM


def fire_xtellcor_ld(std: LDSpectrum, obj: LDSpectrum, bmag: float, vmag: float, fwhm: float = DEFAULT_FWHM,
                     vrot: float = 0.0, shift: float = 0.0, scale_edit=None, vega: VegaModel | None = None
                     ) -> LDTellResult:
    """Headless ``fire_xtellcor_ld`` (steps 1-5 of the module docstring)."""
    vega = vega or load_vega()
    if vrot > 0:
        vega = VegaModel(vega.wvega, add_rotation(vega.wvega, vega.fvega, vrot).astype(F32),
                         add_rotation(vega.wvega, vega.fcvega, vrot).astype(F32),
                         add_rotation(vega.wvega, vega.fc2vega, vrot).astype(F32))
    kernel = ld_kernel(fwhm)
    hlines, _ = load_hlines()
    sl = xscalelines([std.wave], hlines, 1.0, 0.0, edit=scale_edit)
    scales = sl.scales([std.wave])
    tc, te, sv = telluric(std.wave, std.flux.astype(F32), std.error.astype(F32), vmag, bmag - vmag, kernel,
                          scales[0], vega, sl.vshift)
    if sl.cutreg and sl.cutreg[0]:
        tc, te = apply_cutreg(std.wave, tc, sl.cutreg[0], te)
    tellspec = np.array([std.wave, tc, te], dtype=np.float64)
    vegaspec = np.array([std.wave, sv, np.ones_like(std.wave)], dtype=np.float64)
    nflux, nerror = interpspec(std.wave, tc, obj.wave, yaerror=te)
    x = np.arange(obj.wave.size, dtype=np.float64)
    nnflux, nnerror = interpspec(x + shift, nflux, x, yaerror=nerror)
    corerr = np.sqrt(nnflux ** 2 * obj.error ** 2 + obj.flux ** 2 * nnerror ** 2)
    corspec = np.array([obj.wave, nnflux * obj.flux, corerr])
    return LDTellResult(tellspec, vegaspec, corspec, float(shift), sl, std.airmass - obj.airmass, float(fwhm))


def write_ld_products(path_base: str | os.PathLike, res: LDTellResult, obj: LDSpectrum, std: LDSpectrum,
                      telluric_out: bool = True, vega_out: bool = False, units: str = "ergs s-1 cm-2 A-1") -> list[str]:
    """``fire_xtellcor_ld_writefile`` (FITS): ``<base>.fits`` (corrected) and optional ``_tellcor``/``_vega``."""
    base = str(path_base)
    out = []
    common = dict(NAPS=1, NORDERS=1, ORDERS="1",
                  GRAT=(str(std.header.get("GRAT", "LDPrism")), "FIRE Low dispersion mode"),
                  XUNITS=("Microns", "Units of the X axis"))
    if telluric_out:
        h = fits.Header()
        for k, v in common.items():
            h[k] = v
        h["OBJECT"] = "Telluric Correction Spectrum"
        h["AIRMASS"] = (std.airmass, "Average airmass")
        h["DAIRMASS"] = (res.dairmass, "Average airmass difference between std/obj.")
        h["YUNITS"] = (units.replace(" ", "") + "/DNs-1", "Units of the Y axis")
        h["STDNAME"] = str(std.header.get("OBJECT", ""))
        fits.PrimaryHDU(res.tellspec.astype(F32), header=h).writeto(base + "_tellcor.fits", overwrite=True)
        out.append(base + "_tellcor.fits")
    if vega_out:
        h = fits.Header()
        for k, v in common.items():
            h[k] = v
        h["OBJECT"] = "Convolved Vega Spectrum"
        h["YUNITS"] = (units.replace(" ", ""), "Units of the Y axis")
        fits.PrimaryHDU(res.vegaspec.astype(F32), header=h).writeto(base + "_vega.fits", overwrite=True)
        out.append(base + "_vega.fits")
    h = obj.header.copy()
    for k in ("SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "EXTEND", "BZERO", "BSCALE"):
        h.remove(k, ignore_missing=True, remove_all=True)
    h["YUNITS"] = (units.replace(" ", ""), "Units of the Y axis")
    h["DAIRMASS"] = (res.dairmass, "Average airmass difference between std and obj")
    h["NAPS"], h["NORDERS"], h["ORDERS"] = 1, 1, "1"
    h["TELLSTD"] = (str(std.header.get("OBJECT", "")), "telluric standard")
    h["TELLFWHM"] = (res.fwhm, "kernel FWHM (um)")
    h["TELLSHFT"] = (res.shift, "telluric shift (pixels)")
    fits.PrimaryHDU(res.corspec.astype(F32), header=h).writeto(base + ".fits", overwrite=True)
    out.append(base + ".fits")
    return out
