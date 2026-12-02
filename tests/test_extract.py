"""Unit tests (synthetic data) for the extraction stage: fire_echextobj and its callees."""
import numpy as np
import pytest
from astropy.io import fits
from scipy.special import erfc

from firehose_pyro.echelle import _extract_numerics as xn
from firehose_pyro.echelle import extract as ex
from firehose_pyro.echelle import objstruct
from firehose_pyro.echelle._objstr_io import ObjRow, read_objstr, write_objstr
from firehose_pyro.echelle.localsky import long_extract_optimal
from firehose_pyro.echelle.profile import fire_gprofile, long_findfwhm

rng = np.random.default_rng(1)


def test_asymbox2_constant_and_fractions():
    img = np.ones((10, 50), dtype=np.float32)
    left = np.full(10, 10.0, np.float32)
    right = np.full(10, 20.0, np.float32)
    np.testing.assert_allclose(xn.extract_asymbox2(img, left, right), 10.0)
    np.testing.assert_allclose(xn.extract_asymbox2(img, left + 0.25, right), 9.75, rtol=1e-6)
    ramp = np.tile(np.arange(50, dtype=np.float32), (10, 1))
    # pixels 11..19 fully, 10 and 20 half: sum = sum(11..19) + 0.5*(10+20)
    np.testing.assert_allclose(xn.extract_asymbox2(ramp, left, right), np.arange(11, 20).sum() + 15.0)
    np.testing.assert_allclose(xn.extract_boxcar(img, np.full(10, 25.0), np.arange(10.0), 3), 6.0)


def test_rebin_conserves_flux():
    nspec, nspat = 200, 3
    wv = np.tile((10000.0 + 2.0 * np.arange(nspec))[:, None], (1, nspat))
    fx = np.ones((nspec, nspat), np.float32)
    new = 10000.0 + 3.0 * np.arange(120) + 6
    nwfx, nwvar = ex.x_rebin2dspec(wv, fx, new)
    # output bin 3 A wide covers 1.5 input pixels of 3 columns each
    np.testing.assert_allclose(nwfx[2:-2], 4.5, rtol=1e-6)
    np.testing.assert_allclose(nwvar[2:-2], 4.5, rtol=1e-6)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_rebin_ignores_nonfinite_wavelengths(bad):
    """User report (v1.1.1, fire_2098): NaN wavelengths from a weak OH solution made x_rebin2dspec index one
    past the last output bin (IndexError: index 3001 ... size 3001). Non-finite pixels are now dropped."""
    nspec, nspat = 200, 3
    wv = np.tile((10000.0 + 2.0 * np.arange(nspec))[:, None], (1, nspat))
    fx = np.ones((nspec, nspat), np.float32)
    new = 10000.0 + 3.0 * np.arange(120) + 6
    ref, _ = ex.x_rebin2dspec(wv, fx, new)
    wv[100, 1] = bad
    wv[-1, 2] = bad                          # last row: its upper edge is extrapolated from a non-finite value
    nwfx, nwvar = ex.x_rebin2dspec(wv, fx, new)
    assert np.all(np.isfinite(nwfx)) and np.all(np.isfinite(nwvar))
    changed = np.flatnonzero(np.abs(nwfx - ref) > 1e-6)
    assert changed.size <= 4                 # only the bins those pixels (and their neighbours' edges) fed
    assert np.all(nwfx <= ref + 1e-6)


def test_rows_per_bin_ignores_nonfinite():
    nspec, nspat = 200, 5
    wv = np.tile((10000.0 + 2.0 * np.arange(nspec))[:, None], (1, nspat))
    prof = np.tile(np.array([0.1, 0.2, 0.4, 0.2, 0.1]), (nspec, 1))
    new = 10000.0 + 3.0 * np.arange(120) + 6
    ref = ex._rows_per_bin(wv, prof, new)
    wv[50, 2] = np.inf
    wv[60, 1] = np.nan
    out = ex._rows_per_bin(wv, prof, new)
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out[10:-10], ref[10:-10], rtol=1e-3)


def test_djs_reject_groupbadpix():
    y = np.zeros(10)
    model = np.zeros(10)
    y[[2, 3, 4]] = [10, 30, 20]
    y[8] = 15
    qdone, mask = xn.djs_reject(y, model, np.ones(10), np.ones(10, bool), upper=5, lower=5, maxrej=1,
                                groupbadpix=True)
    assert not qdone
    assert list(np.flatnonzero(~mask)) == [3, 8]


def test_bspline_iterfit_and_longslit_agree():
    x = np.linspace(0, 10, 400)
    y = np.sin(x) + 0.01 * rng.standard_normal(x.size)
    sset, yfit, mask, _ = xn.bspline_iterfit(x, y, invvar=np.full(x.size, 1e4), bkspace=0.5)
    assert np.std(yfit - np.sin(x)) < 0.01
    fullbkpt, _ = xn.bspline_bkpts(x, bkspace=0.5)
    res = xn.bspline_longslit(x, y, np.full(x.size, 1e4), np.ones((x.size, 1)), fullbkpt=fullbkpt, maxiter=0)
    np.testing.assert_allclose(res.yfit, xn.bspline_valu(x, sset), atol=2e-3)


def test_bspline_everyn_float():
    x = np.arange(798.0)
    full, bk = xn.bspline_bkpts(x, everyn=1.5)
    assert bk.size == 532 and bk[-1] == 797.0


def test_dierfc_inverts_erfc():
    y = np.array([0.01, 0.3, 1.0, 1.7])
    np.testing.assert_allclose(erfc(xn.dierfc(y)), y, rtol=1e-6)


def test_median_reflect_even():
    a = np.arange(20, dtype=float)
    out = xn.djs_median_reflect(a, 10)
    assert out.shape == a.shape
    assert np.all(np.isfinite(out))


def test_setaper_symmetric():
    x = np.arange(60, dtype=float)
    spec = np.exp(-0.5 * ((x - 30) / 3.0) ** 2)
    ap = ex.x_setaper(spec, 30.0, 0.025, radius=14)
    assert abs(ap[0] - ap[1]) < 0.05
    assert 5.5 < ap[0] < 6.5          # ~1.96 sigma


def _synthetic_order(flux=500.0, sigma=2.0, nspec=300, nspat=40, sky=50.0):
    trace = 18.0 + 0.01 * np.arange(nspec)
    cols = np.arange(nspat)
    prof = np.exp(-0.5 * ((cols[None, :] - trace[:, None]) / sigma) ** 2)
    prof /= prof.sum(axis=1, keepdims=True)
    obj = flux * prof
    wv = np.tile((12000.0 + 1.0 * np.arange(nspec))[:, None], (1, nspat))
    return trace, prof.astype(np.float32), obj.astype(np.float32), wv, sky


def test_x_extobjopt_recovers_flux():
    trace, prof, obj, wv, sky = _synthetic_order()
    var = (obj + sky + 25).astype(np.float32)
    spec = ex.x_extobjopt(obj, wv, var, np.full_like(obj, sky), prof, crval1=np.log10(12010.0), npix=500)
    good = spec.fx != 0
    assert good.sum() > 100
    # rebinned numerator/denominator ratio: flux per *input* pixel
    np.testing.assert_allclose(np.median(spec.fx[good]), 500.0, rtol=0.02)


def test_x_extobjopt_per_bin_matches_count_conserving_rebin():
    """per_bin (PUNCHLIST 60): optimal flux in the boxcar's units (counts per output bin)."""
    trace, prof, obj, wv, sky = _synthetic_order()
    var = (obj + sky + 25).astype(np.float32)
    # dispersion varying along the order: 1.0 -> 1.6 A/row
    y = np.arange(obj.shape[0], dtype=float)
    wv = np.tile((12000.0 + y + 0.001 * y ** 2)[:, None], (1, obj.shape[1]))
    kw = dict(crval1=np.log10(12010.0), npix=500)
    row = ex.x_extobjopt(obj, wv, var, np.full_like(obj, sky), prof, **kw)
    pb = ex.x_extobjopt(obj, wv, var, np.full_like(obj, sky), prof, per_bin=True, **kw)
    box, _ = ex.x_rebin2dspec(wv, obj, pb.wv)
    inner = (row.fx != 0) & (pb.fx != 0) & (box > 0)
    inner[np.flatnonzero(inner)[[0, 1, -2, -1]]] = False       # partially covered end bins
    assert inner.sum() > 100
    np.testing.assert_allclose(pb.fx[inner], box[inner], rtol=0.01)
    jac = pb.fx[inner] / row.fx[inner]
    assert jac.max() / jac.min() > 1.3                           # the ramp the fix removes
    np.testing.assert_allclose(pb.var[inner], row.var[inner] * jac ** 2, rtol=1e-4)


def test_long_extract_optimal_matches_truth():
    trace, prof, obj, wv, sky = _synthetic_order()
    ivar = np.ones_like(obj)
    res = long_extract_optimal(wv, obj, ivar, prof, np.ones_like(obj), trace)
    np.testing.assert_allclose(res.flux_opt, 500.0, rtol=1e-5)
    np.testing.assert_allclose(res.wave_opt, wv[:, 0], rtol=1e-9)


def test_gprofile_gaussian_and_bspline():
    trace, prof, obj, wv, sky = _synthetic_order(flux=2000.0)
    noise = rng.standard_normal(obj.shape).astype(np.float32) * 3
    img = obj + noise
    ivar = np.full_like(img, 1 / 9.0)
    flux = img.sum(axis=1)
    fivar = np.full(flux.size, 1 / (9.0 * 40))
    # faint -> Gaussian of the requested FWHM
    res = fire_gprofile(img * 0.001, ivar / 1e-6, wv, trace.astype(np.float32), wv[:, 0], flux * 0.001,
                        fivar / 1e-6 * 1e-6, hwidth=15, thisfwhm=4.71, sn_gauss=3.5)
    assert res.gaussian
    np.testing.assert_allclose(res.profile.sum(axis=1), 1.0, rtol=1e-5)
    # bright -> B-spline profile close to the true one
    res = fire_gprofile(img, ivar, wv, trace.astype(np.float32), wv[:, 0], flux, fivar, hwidth=15,
                        thisfwhm=4.71, sn_gauss=3.5)
    assert not res.gaussian
    np.testing.assert_allclose(res.profile.sum(axis=1), 1.0, rtol=1e-5)
    assert np.abs(res.profile - prof).max() < 0.03
    assert abs(np.median(res.fwhmfit) - 4.71) < 0.5


def test_findfwhm():
    x = np.linspace(-5, 5, 1001)
    peak, px, lw, rw = long_findfwhm(np.exp(-0.5 * x**2), x)
    assert abs(px) < 1e-9 and abs((rw - lw) - 2.3548) < 0.03


def test_helio_gamma_and_velocity():
    assert ex.helio_gamma(0.0) == 1.0
    assert ex.helio_gamma(30.0) == pytest.approx(1 + 30 / ex.C_KMS, rel=1e-8)
    hdr = fits.Header({"ACQTIME": 2458491.8018518523, "RA": 166.3431278, "DEC": 21.4729255,
                       "EQUINOX": 2019.01644, "SITELAT": -29.01423, "SITELONG": -70.69242, "SITEALT": 2400})
    v = ex.helio_velocity(hdr)
    assert abs(v - 23.143424) < 0.2          # IDL HELIO keyword of golden frame 3050


def test_readnoise():
    assert ex.readnoise_from_header({"READMODE": "Fowler 1"}) == pytest.approx(20 / 1.34, rel=1e-6)
    assert ex.readnoise_from_header({"READMODE": "SUTR", "NRAMP": 172}) == pytest.approx(
        20 * np.sqrt(12 * 171 / (172 * 173) / 2), rel=1e-6)


def test_output_wave_grid():
    w = ex.output_wave(0)
    assert w.size == 3000 and abs(w[0] - 8240.0) < 0.2
    np.testing.assert_allclose(np.diff(np.log10(w)), ex.CDELT, rtol=1e-6)


def test_objstr_roundtrip(tmp_path):
    t = objstruct.empty(2)
    t["FX"][1, 5] = 3.5
    hdr = fits.Header({"OBJECT": "test", "HELIO": "1.0"})
    write_objstr(t, tmp_path / "Obj.fits", header=hdr)
    back = read_objstr(tmp_path / "Obj.fits")
    assert back["FX"][1, 5] == 3.5
    assert fits.getheader(tmp_path / "Obj.fits", 1)["OBJECT"] == "test"
    r = ObjRow(back, 1)
    r["XPOS"][:] = 7.0
    r["FWHM"] = 2.5
    assert back["XPOS"][1, 0] == 7.0 and back["FWHM"][1] == 2.5
