"""Unit tests for echelle/flat.py on synthetic data."""
import numpy as np
import pytest

from firehose_pyro.echelle import flat as F


def _tset(nx=200, ny=256, nslit=3, width=40.0, gap=20.0, x0=30.0):
    """Vertical slits (constant-x edges): Legendre c0 = edge position, other coeffs 0."""
    coeff = np.zeros((2, nslit, 5))
    for k in range(nslit):
        coeff[0, k, 0] = x0 + k * (width + gap)
        coeff[1, k, 0] = x0 + k * (width + gap) + width
    return F.TraceSet(coeff=coeff, xmin=0.0, xmax=float(ny - 1), dims=(nx, ny))


def test_traceset2xy_constant_and_linear():
    ts = _tset()
    xx = F.traceset2xy(ts, 0)
    assert xx.shape == (256, 3) and xx.dtype == np.float32
    np.testing.assert_allclose(xx[:, 1], 90.0)
    c = ts.coeff.copy()
    c[0, 0, 1] = 10.0                                    # P1(x) = x in [-1, 1]
    lin = F.traceset2xy(F.TraceSet(c, 0.0, 255.0, dims=(200, 256)), 0)[:, 0]
    np.testing.assert_allclose(lin[[0, -1]], [20.0, 40.0], atol=1e-4)


def test_slits2mask_and_slits2x():
    ts = _tset()
    m = F.slits2mask(ts)
    assert m[0, 29] == 0 and m[0, 30] == 1 and m[0, 70] == 1 and m[0, 71] == 0 and m[0, 90] == 2
    ximg, edg = F.slits2x(ts, tol_edg=3)
    np.testing.assert_allclose(ximg[5, 30:71], np.arange(41) / 40.0, atol=1e-6)
    assert edg[5, 30:33].all() and not edg[5, 33:68].any() and edg[5, 68:71].all()
    # round() vs ceil()/floor(): a right edge at x.6 leaves the rounded-up pixel at ximg = 0
    ts2 = ts.shifted(0.0, 0.6)
    ximg2, edg2 = F.slits2x(ts2)
    assert F.slits2mask(ts2)[0, 71] == 1 and ximg2[0, 71] == 0.0 and edg2[0, 71]


def test_slits2mask_xshift_and_round_half_away():
    ts = _tset().shifted(0.5, 0.5)                       # 30.5 -> 31 (IDL round), 70.5 -> 71
    m = F.slits2mask(ts)
    assert m[0, 30] == 0 and m[0, 31] == 1 and m[0, 71] == 1
    assert F.slits2mask(_tset(), xshift=-5)[0, 25] == 1


def test_djs_median_reflect_quirk():
    a = np.array([5.0, 1.0, 2.0, 3.0, 4.0, 10.0])
    # pad=2: left [1, 5] (reversed), right [4, 10] (NOT reversed)
    out = F.djs_median_reflect(a, 3)
    big = np.array([1, 5, 5, 1, 2, 3, 4, 10, 4, 10.0])
    ref = np.array([np.median(big[i - 1:i + 2]) for i in range(2, 8)])
    np.testing.assert_array_equal(out, ref)
    np.testing.assert_array_equal(F.djs_median_reflect(a, 1), a)


def test_gauss1_kernel_and_convol():
    k = F.gauss1_kernel(3)
    assert k.size == 25 and abs(k.sum() - 1) < 1e-3 and k[12] == k.max()
    a = np.zeros(11, dtype=np.float32)
    a[0] = 1.0
    out = F.convol_edge_truncate(a, np.array([1.0, 1.0, 1.0]))
    assert out.dtype == np.float32
    np.testing.assert_allclose(out[:3], [2.0, 1.0, 0.0])    # edge value replicated


def test_avsigclip_matches_c_semantics():
    rng = np.random.default_rng(1)
    stack = rng.normal(100, 1, size=(8, 5, 5)).astype(np.float32)
    stack[3, 2, 2] = 1000.0
    out = F.avsigclip(stack, 2.0)
    assert abs(out[2, 2] - 100) < 1.5
    # all-masked pixels: plain mean
    inmask = np.zeros(stack.shape, bool)
    inmask[:, 0, 0] = True
    out2 = F.avsigclip(stack, 2.0, inmask=inmask)
    np.testing.assert_allclose(out2[0, 0], stack[:, 0, 0].mean(), rtol=1e-6)
    # identical values: zero dispersion, nothing rejected
    np.testing.assert_allclose(F.avsigclip(np.ones((4, 2, 2)), 1.0), 1.0)


def test_bspline_bkpts_float32_and_padding():
    x = np.linspace(0.3, 10.3, 1000)
    bk = F.bspline_bkpts(x, bkspace=0.5)
    assert bk.dtype == np.float32 and bk.size == 21 + 6
    np.testing.assert_allclose(np.diff(bk), 0.5, rtol=1e-5)
    assert bk[3] <= x.min() + 1e-6 and bk[-4] >= np.float32(x.max()) - 1e-6


def test_bspline_iterfit_smooth_function():
    x = np.sort(np.random.default_rng(0).uniform(0, 100, 5000))
    y = np.sin(x / 10.0) + 2
    sset, yfit = F.bspline_iterfit(x, y, bkspace=2.0, upper=5, lower=5, maxiter=20, maxrej=10)
    np.testing.assert_allclose(yfit, y, atol=1e-4)
    np.testing.assert_allclose(F.bspline_valu(np.array([50.0]), sset), np.sin(5.0) + 2, atol=1e-4)


def test_legendre_fit_rows_rejects_outlier():
    x = np.arange(100, dtype=np.float32)
    y = np.tile(1.0 + 0.01 * x, (3, 1))
    y[1, 50] = 100.0
    coeff, yfit = F._legendre_fit_rows(x, y, np.ones_like(y), 3, 0.0, 99.0, 3, 3)
    np.testing.assert_allclose(yfit[1, :50], y[0, :50], atol=1e-6)


def test_maskinterp_rows_extrapolates():
    img = np.array([[0.0, 1.0, 2.0, 3.0, 99.0]])
    out = F.maskinterp_rows(img, np.array([[True, False, False, False, True]]))
    np.testing.assert_allclose(out, [[0.0, 1.0, 2.0, 3.0, 4.0]])


def test_tweak_grid_idl_float_step():
    g = F._tweak_grid(0.5, 0.0, -0.005)
    assert g.size == 101 and g[-1] > 0 and g[-1] < 1e-7


def test_apply_tweaks():
    ts = _tset()
    tw = np.full((3, 2), -1.0)
    tw[0] = (0.1, 0.8)
    out = F._apply_tweaks(ts, tw)
    assert out.coeff[0, 0, 0] == pytest.approx(34.0) and out.coeff[1, 0, 0] == pytest.approx(62.0)
    np.testing.assert_array_equal(out.coeff[:, 1:], ts.coeff[:, 1:])


def _synthetic_flat(ts, rng):
    """Smooth spectral shape x illumination profile x pixel response, plus faint scattered light."""
    ny, nx = ts.dims[1], ts.dims[0]
    ximg, _ = F.slits2x(ts)
    m = F.slits2mask(ts)
    yy = np.arange(ny)[:, None] * np.ones((1, nx))
    spec = 2e4 * (1 + 0.3 * np.sin(yy / 60.0))
    prof = np.where(m > 0, 1.0 + 0.05 * (ximg - 0.5), 0.0)
    pixresp = 1 + 0.01 * rng.standard_normal((ny, nx))
    return (spec * prof * pixresp + 50.0).astype(np.float32), pixresp, prof


def test_normalize_orders_recovers_pixel_response():
    rng = np.random.default_rng(3)
    ts = _tset(nx=200, ny=256)
    img, pixresp, prof = _synthetic_flat(ts, rng)
    img -= 50.0
    m = F.slits2mask(ts)
    ximg, edg = F.slits2x(ts)
    om = np.where(m > 0, 32 - m, 0).astype(np.int16)        # slits 1..3 -> orders 31..29
    geom = F.OrderGeometry(ts, om, ximg, edg, np.zeros_like(edg))
    piximg = np.arange(256, dtype=np.float64)[:, None] + 0.013 * np.arange(200)[None, :]   # slight tilt
    image = img.copy()
    illum, tweaks, fits_ = F._normalize_orders(image, geom, piximg, 5.0, 1.0, True, False, None)
    inner = (om > 0) & ~edg
    ratio = image[inner] / pixresp[inner]
    assert np.std(ratio) < 2e-3 and abs(np.median(ratio) - 1) < 3e-3
    sel = inner & (ximg > 0.1) & (ximg < 0.9)
    np.testing.assert_allclose(illum[sel] / prof[sel], 1.0, atol=5e-3)


def test_flats_header_list():
    assert F.flats_header_list(["/a/fire_1003.fits", "fire_1004.fits"]) == "1003;1004"


def test_scattlight_recovers_smooth_background():
    ts = _tset(nx=200, ny=256, nslit=3, width=30.0, gap=30.0, x0=40.0)
    yy, xx = np.mgrid[0:256, 0:200].astype(np.float64)
    bg = 30.0 + 0.05 * xx + 0.02 * yy
    m = F.slits2mask(ts)
    img = (bg + np.where(m > 0, 1e4, 0.0)).astype(np.float32)
    model = F.scattlight(img, ts, scatt_shift=5)
    sm = F._scatt_regions(ts, 5, left_floor=1)
    assert model.dtype == np.float32
    np.testing.assert_allclose(model[sm], bg[sm], rtol=0.02)
    assert abs(F._scatt_amp(img, model, sm) - 1) < 0.01
