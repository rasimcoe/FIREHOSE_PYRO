"""Prism telluric correction (fire_xtellcor_ld) and combine (fire_coadd_ld / long_combspec resampling)."""
import numpy as np
from astropy.io import fits

from firehose_pyro.combine.longcombspec import fire_long_combspec
from firehose_pyro.longslit.telluric import (
    VDISP,
    LDSpectrum,
    add_rotation,
    catalog_mags,
    fire_xtellcor_ld,
    ld_kernel,
    spectrum_from_arrays,
)


def test_ld_kernel_is_normalised_gaussian_of_the_requested_fwhm():
    k = ld_kernel(0.012)
    assert k.size % 2 == 1 and abs(k.sum() - 1.0) < 1e-12
    half = k >= 0.5 * k.max()
    assert abs(half.sum() * VDISP - 0.012) < 2 * VDISP


def test_catalog_and_rotation_helpers():
    assert catalog_mags("HD16636") == (10.18, 10.13)
    assert catalog_mags("NOT_A_STAR") is None
    w = np.linspace(1.0, 2.0, 500)
    s = 1 + np.exp(-0.5 * ((w - 1.5) / 0.002) ** 2)
    assert np.array_equal(add_rotation(w, s, 0.0), s)
    broad = add_rotation(w, s, 200.0)
    area = np.trapezoid(s - 1, w)
    assert broad.max() < s.max() and abs(np.trapezoid(broad - 1, w) - area) < 0.2 * area


def test_exposure_time_normalisation_fix():
    h = fits.Header()
    h["EXPTIME"] = 100.0
    s = spectrum_from_arrays(np.linspace(9000, 24000, 50), np.full(50, 500.0), np.full(50, 5.0), h)
    assert np.allclose(s.flux, 5.0) and np.allclose(s.error, 0.05)
    w = np.linspace(9000, 24000, 50)
    s_idl = spectrum_from_arrays(w, np.full(50, 500.0), np.full(50, 5.0), h, per_second=False)
    assert np.allclose(s_idl.flux, 500.0)


def test_xtellcor_ld_corrects_a_star_divided_by_itself():
    w = np.linspace(0.9, 2.4, 1500)
    std_flux = 1e4 * (w / 1.2) ** -4 * (1 - 0.5 * np.exp(-0.5 * ((w - 1.4) / 0.02) ** 2))   # star x telluric band
    std = LDSpectrum(w, std_flux, np.sqrt(std_flux), 1.2, 1.0, fits.Header())
    obj = LDSpectrum(w, 2.0 * std_flux, np.sqrt(std_flux), 1.2, 1.0, fits.Header())
    res = fire_xtellcor_ld(std, obj, bmag=10.18, vmag=10.13)
    corr = res.corspec[1]
    core = (w > 1.0) & (w < 2.3)
    # the object is twice the standard -> corrected = 2 x (A0V model in flux units): smooth across the band
    ratio = corr[core] / np.interp(w[core], res.vegaspec[0], res.vegaspec[1])
    assert np.std(ratio / np.median(ratio)) < 0.05
    assert res.tellspec.shape == (3, w.size)


def test_long_combspec_resamples_two_d_wavelengths():
    rng = np.random.default_rng(4)
    n = 800
    lam0 = np.log10(np.linspace(9000, 24000, n))
    lam = np.array([lam0, lam0 + 1e-5, lam0 - 1e-5])
    flux = np.array([1000.0 + 50 * np.sin(np.arange(n) / 40.0) for _ in range(3)])
    flux = flux * np.array([[1.0], [1.1], [0.9]]) + rng.normal(0, 10, (3, n))
    ivar = np.full((3, n), 1 / 100.0)
    res = fire_long_combspec(flux, ivar, lam, iref=None)
    assert np.allclose(res.newloglam, lam0)
    assert np.all(np.abs(res.ymult - np.array([1.0, 1 / 1.1, 1 / 0.9]) / 1.0) < 0.05 * 1.5)
    assert np.median(np.abs(res.newflux[20:-20] / (1000.0 + 50 * np.sin(np.arange(n) / 40.0))[20:-20] - 1)) < 0.03
