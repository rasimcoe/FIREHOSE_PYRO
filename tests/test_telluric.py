"""Unit tests (synthetic data) for the xtellcor port (firehose_pyro.telluric)."""
from __future__ import annotations

import numpy as np
import pytest

from firehose_pyro.telluric import _numerics as nm
from firehose_pyro.telluric.fire_telluric import telluric_filenames
from firehose_pyro.telluric.kernel import order_kernels, vegaconv, vegacorr
from firehose_pyro.telluric.scalelines import apply_cutreg, initial_control_points, make_scale
from firehose_pyro.telluric.shift import autofind, shift_spec
from firehose_pyro.telluric.tellspec import telluric
from firehose_pyro.telluric.vega import VegaModel, load_hlines, load_vega
from firehose_pyro.telluric.xtellcor import correct_spectrum


def test_convol_zero_edges_and_correlation():
    a = np.arange(10, dtype=float)
    k = np.array([1.0, 2.0, 0.0])        # asymmetric: IDL CONVOL is a correlation
    r = nm.convol(a, k)
    assert r[0] == 0 and r[-1] == 0
    assert r[1] == pytest.approx(a[0] * 1 + a[1] * 2)
    assert r[5] == pytest.approx(a[4] + 2 * a[5])


def test_interpspec_outside_is_zero_and_nan_error():
    xa = np.array([1.0, 2.0, 3.0])
    ya = np.array([10.0, 20.0, 30.0])
    y, e = nm.interpspec(xa, ya, np.array([0.5, 1.5, 3.0, 3.5]), yaerror=np.ones(3))
    assert y.tolist() == [0.0, 15.0, 30.0, 0.0]
    assert np.isnan(e[0]) and np.isnan(e[3])
    # Spextool error rule: var = min(vb + m1(vb+vt), vt + m2(vb+vt)), m1 = m2 = 0.25 at the midpoint
    assert e[1] == pytest.approx(np.sqrt(1 + 0.25 * 2))


def test_tabinv_findidx_linterp():
    x = np.array([0.0, 1.0, 3.0])
    assert nm.tabinv(x, [2.0])[0] == pytest.approx(1.5)
    assert nm.tabinv(x, [-1.0])[0] == 0 and nm.tabinv(x, [5.0])[0] == 2
    assert np.isnan(nm.findidx(x, [5.0])[0])
    assert nm.linterp(x, [0.0, 1.0, 2.0], [10.0])[0] == 2.0     # clamps, no extrapolation


def test_idl_spline_interpolates_and_constant():
    x = np.linspace(0, 1, 6)
    y = np.sin(3 * x)
    assert np.allclose(nm.idl_spline(x, y, x[1:], 10.0), y[1:], atol=1e-10)
    assert np.allclose(nm.idl_spline(x, np.full(6, 0.7), np.linspace(0, 1, 50), 10.0), 0.7)


def test_mpfitpeak_gaussian():
    x = np.linspace(-10, 10, 201)
    y = 3.0 * np.exp(-0.5 * ((x - 1.3) / 2.0) ** 2) + 0.5
    a, _ = nm.mpfitpeak(x, y, nterms=4)
    assert a == pytest.approx([3.0, 1.3, 2.0, 0.5], rel=1e-6)


def test_ccm_redden_reddens_blue_more():
    w = np.array([0.55, 1.0, 2.2])
    f = nm.redden(w, np.ones(3), 0.1)
    assert f[0] < f[1] < f[2] < 1.0
    assert -2.5 * np.log10(f[0]) == pytest.approx(0.31, rel=0.02)   # A_V = 3.1 E(B-V) at V


def _toy_vega(n=40000, w0=0.98, dw=1.5e-6, lines=(1.005,), depth=0.6, sig=2e-4):
    w = w0 + dw * np.arange(n)
    fc = np.ones(n) * 1e-12 * (w / 1.0) ** -4
    prof = np.ones(n)
    for lw in lines:
        prof *= 1 - depth * np.exp(-0.5 * ((w - lw) / sig) ** 2)
    return VegaModel(w.astype(np.float32), (fc * prof).astype(np.float32), fc.astype(np.float32),
                     fc.astype(np.float32))


def test_vegacorr_recovers_velocity():
    vega = _toy_vega()
    wv = vega.wvega.astype(float)
    fnorm = vega.fvega / vega.fcvega
    v_in = 30.0
    wave = np.linspace(0.995, 1.015, 400)
    flux = np.interp(wave, wv * (1 + v_in / 2.99792458e5), fnorm)
    v, _ = vegacorr(wave, flux, wv, vega.fvega, vega.fcvega)
    assert v == pytest.approx(v_in, abs=1.0)


def test_vegaconv_kernel_reproduces_broadened_line():
    # Lorentzian line (like the real Vega H lines): with the default window (twf=10) the
    # deconvolved kernel reproduces the broadened line to ~0.1%.
    n = 40000
    wv = 0.98 + 1.5e-6 * np.arange(n)
    fn = 1 - 0.6 / (1 + ((wv - 1.005) / 2e-4) ** 2)
    k = np.exp(-0.5 * (np.arange(-150, 151) / 25.0) ** 2)
    k /= k.sum()
    star = nm.convol(fn - 1, k) + 1
    r = vegaconv(wv[::10], star[::10], wv, None, fn, 0.999, 1.011)
    assert r.scale == pytest.approx(1.0, abs=1e-4)
    assert r.maxdev < 0.003 and r.rmsdev < 3e-4
    kk = order_kernels(r.kernel, np.full(3, 15e-6), 1, vdisp=1.5e-6)
    assert len(kk) == 3 and all(abs(x.sum() - 1) < 1e-12 for x in kk)


def test_telluric_returns_model_over_flux():
    vega = load_vega()
    wave = np.linspace(1.50, 1.55, 3000)
    k = np.exp(-0.5 * (np.arange(-60, 61) / 15.0) ** 2)
    tc0, _, model = telluric(wave, np.ones(3000), np.full(3000, 0.01), 9.0, 0.0, k, np.ones(3000), vega, 0.0)
    flux = model / 0.5                                    # fake "atmosphere" of 0.5
    tc, te, _ = telluric(wave, flux, flux * 0.01, 9.0, 0.0, k, np.ones(3000), vega, 0.0)
    assert np.allclose(tc, 0.5, rtol=1e-12)
    assert np.allclose(tc0, model, rtol=1e-12)
    assert np.allclose(te, 0.5 * 0.01, rtol=1e-6)


def test_scalelines_defaults_constant_and_cut():
    hl, _ = load_hlines()
    w = np.linspace(1.27, 1.30, 300)                      # contains Pa beta
    cp = initial_control_points([w], hl, 0.8)[0]
    assert cp.shape[0] == 2 and cp.shape[1] == 3
    assert np.all(make_scale(cp, w) == 0.8)
    t = np.ones(300)
    t[100:150] = 5.0
    t2 = apply_cutreg(w, t, [(w[95], w[155])])
    assert np.allclose(t2[95:156], 1.0)


def test_shift_spec_and_autofind():
    n = 400
    x = np.arange(n, dtype=float)
    tel = 1 + 0.5 * np.exp(-0.5 * ((x - 200) / 3.0) ** 2)
    obj_true = 1.0 / np.interp(x - 0.4, x, tel)          # object needs the correction shifted by +0.4
    assert np.allclose(shift_spec(tel, 0.0), tel, atol=1e-6)
    s = autofind(np.linspace(1, 2, n), obj_true, tel, initshift=0.0)
    assert s == pytest.approx(-0.4, abs=0.05) or s == pytest.approx(0.4, abs=0.05)


def test_correct_spectrum_identity_and_finish_error():
    npix = 50
    tel = np.zeros((1, 3, npix), dtype=np.float32)
    tel[0, 0] = np.linspace(1, 2, npix)
    tel[0, 1] = 2.0
    tel[0, 2] = 0.1
    obj = tel.copy()
    obj[0, 1] = 3.0
    obj[0, 2] = 0.3
    c, nn = correct_spectrum(tel, obj, [0.0])
    assert np.allclose(c[0, 1], 6.0) and np.allclose(nn, 2.0)
    assert np.allclose(c[0, 2], np.sqrt(4 * 0.09 + 9 * 0.01), rtol=1e-6)
    c2, _ = correct_spectrum(tel, obj, [0.0], finish_error=True)
    assert np.allclose(c2[0, 2], np.sqrt(4 * 0.09 + 36 * 0.01), rtol=1e-6)


def test_telluric_filenames():
    assert telluric_filenames("Object/Obj_2030_2031.fits") == ("Tel_2030_2031_tellspec.fits", "Tel_2030_2031")
