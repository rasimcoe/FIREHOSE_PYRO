"""Order tracing (fire_findslits / fire_traceorders / fire_find_edges / fire_ordermask) on synthetic data."""
import numpy as np
import pytest
from numpy.polynomial import legendre
from scipy.special import expit

from firehose_pyro.echelle import trace as T
from firehose_pyro.echelle.ordermask import ordermask, slits2mask
from firehose_pyro.echelle.traceset import TraceSet, flegendre, traceset_table, tracesets_from_table, xy2traceset


# ----------------------------------------------------------------- traceset
def test_flegendre_matches_numpy():
    x = np.linspace(-1, 1, 11)
    p = flegendre(x, 5)
    for k in range(5):
        np.testing.assert_allclose(p[k], legendre.legval(x, np.eye(5)[k]), atol=1e-12)
    assert flegendre(x.astype(np.float32), 3).dtype == np.float32


def test_xy2traceset_recovers_coeffs_and_rejects():
    rows = np.arange(2048, dtype=np.float64)
    truth = TraceSet(np.array([[300.0, 50.0, -10.0, 1.0, 0.2], [900.0, 40.0, -5.0, 0.5, 0.0]]), 0.0, 2047.0)
    y = truth.eval(rows).astype(np.float64)
    y[:, 100] += 20.0                                   # outlier
    ts, yfit, mask = xy2traceset(np.broadcast_to(rows, y.shape), y, ncoeff=5, maxdev=1.0)
    assert not mask[0, 100] and mask[0].sum() == 2047
    np.testing.assert_allclose(ts.coeff, truth.coeff, atol=1e-6)
    assert ts.xmin == 0 and ts.xmax == 2047


def test_traceset_eval_is_float32_like_idl():
    ts = TraceSet(np.array([[100.25, 3.0, 0.0]]), 0.0, 2047.0)
    out = ts.eval()
    assert out.dtype == np.float32 and out.shape == (1, 2048)
    assert ts.eval(np.arange(2048.0)).dtype == np.float64


def test_traceset_table_roundtrip():
    ts = [TraceSet(np.random.default_rng(1).normal(size=(21, 5)), 0.0, 2047.0, dims=(2048, 2048)) for _ in range(2)]
    hdu = traceset_table(ts)
    assert hdu.columns["COEFF"].dim == "(5, 21)"
    back = tracesets_from_table(hdu.data)
    for a, b in zip(ts, back, strict=True):
        np.testing.assert_array_equal(a.coeff, b.coeff)
        assert (b.xmin, b.xmax, b.func, b.dims) == (0.0, 2047.0, "legendre", (2048, 2048))


# ----------------------------------------------------------------- IDL helpers
def test_idl_convol_rows_is_centered_correlation():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(3, 40))
    k = T.sawtooth_kernel(4)
    out = T.idl_convol_rows(a, k)
    m = k.size
    t = 20
    np.testing.assert_allclose(out[:, t], sum(a[:, t + i - m // 2] * k[i] for i in range(m)))
    # a step up gives a positive response centred between t-1 and t
    step = np.zeros((1, 60))
    step[0, 30:] = 1.0
    r = T.idl_convol_rows(step, T.sawtooth_kernel(13))[0]
    assert np.argmax(r) == 30 and r.max() > 0


def test_djs_maskinterp_interpolates_and_extrapolates():
    y = np.array([[0.0, 1, 2, 99, 99, 5, 6, 99]])
    m = y == 99
    out = T.djs_maskinterp(y, m, axis=1)
    np.testing.assert_allclose(out[0], [0, 1, 2, 3, 4, 5, 6, 7])


def test_median_filters():
    a = np.arange(25, dtype=np.float32).reshape(5, 5)
    a[2, 2] = 1000
    out = T.idl_median_filter(a, 3)
    assert out[2, 2] == 13 and out[0, 0] == a[0, 0]          # edges untouched (IDL median)
    v = np.array([1.0, 5, 2, 8, 3, 9, 4])
    r = T.djs_median_reflect_1d(v, 4)
    assert r.shape == v.shape
    np.testing.assert_allclose(r[3], np.median([5, 2, 8, 3]))


def test_iterstat_sigma_clips_outliers():
    x = np.random.default_rng(3).normal(0, 2.0, 20000)
    x[:50] = 1e4
    assert abs(T.iterstat_sigma(x) - 2.0) < 0.1


# ----------------------------------------------------------------- centroiding
def _edge_image(ny=200, nx=120, x0=60.3, slope=0.02):
    """Positive 'line' profile (Gaussian, sigma 2) whose centre drifts with row."""
    yy, xx = np.mgrid[0:ny, 0:nx]
    cen = x0 + slope * (yy - ny / 2)
    return 1000.0 * np.exp(-0.5 * ((xx - cen) / 2.0) ** 2), cen[:, 0]


def test_trace_fweight_and_gweight_find_centre():
    img, cen = _edge_image()
    rows = np.arange(img.shape[0])
    xf, ef = T.trace_fweight(img, cen + 0.7, rows, radius=6.0)
    xg, eg = T.trace_gweight(img, cen + 0.3, rows, sigma=2.0)
    assert np.all(ef < 999) and np.all(eg < 999)
    assert np.abs(xf - cen).max() < 0.1
    # gweight is biased toward the start position but iterating converges
    for _ in range(20):
        xg, _ = T.trace_gweight(img, xg, rows, sigma=2.0)
    assert np.abs(xg - cen).max() < 0.01


def test_trace_crude_follows_drift():
    img, cen = _edge_image(slope=0.3)
    xset, xerr = T.trace_crude(img, [cen[100] + 0.05], 100, radius=5, nave=7, maxerr=0.5, maxshift=1.0, maxshift0=0.1)
    assert xset.shape == (1, 200)
    assert np.abs(xset[0] - cen).max() < 0.3


# ----------------------------------------------------------------- edges / full trace
def _synthetic_flat(ny=512, norders=21, curvature=8.0):
    """Orders of width 60 (gap 30) with gently curved edges; background 50, order flux 3000."""
    nx = 2048
    rows = np.arange(ny)
    t = (rows - ny / 2) / (ny / 2)
    left = np.array([100 + 90 * i + curvature * t**2 + 3 * t for i in range(norders)])
    right = left + 60 + 2 * t
    img = np.full((ny, nx), 50.0, dtype=np.float32)
    xx = np.arange(nx)
    for i in range(norders):
        # smooth edges (erf-like) so centroids are sub-pixel meaningful
        lo = expit((xx[None, :] - left[i][:, None]) / 0.7)
        hi = expit(-(xx[None, :] - right[i][:, None]) / 0.7)
        img += (3000.0 * lo * hi).astype(np.float32)
    return img, left, right


def test_find_edges_on_sawtooth_cut():
    img, left, right = _synthetic_flat()
    cimg = T.sawtooth_image(img, 13)
    fsum = np.median(cimg[250:261], axis=0)
    out = T.find_edges(fsum, nsecs=10, nord=21)
    assert out is not None
    front, back = out[0], out[1]
    assert front.size == back.size == 21
    assert np.abs(front - left[:, 255]).max() <= 1.5
    assert np.abs(back - right[:, 255]).max() <= 1.5


def test_traceorders_synthetic():
    img, left, right = _synthetic_flat()
    seen = {}
    res = T.traceorders(img, y1=250, y2=260, check_orders=False, chk=lambda im, le, re: seen.update(n=le.shape))
    assert seen["n"] == (21, 512)
    xl, xr = res.left.eval(), res.right.eval()
    # the saw-tooth edge sits ~half a pixel left of the logistic midpoint; compare shapes and offsets
    dl = xl - left
    dr = xr - right
    assert np.abs(dl - np.median(dl)).max() < 0.15 and np.abs(np.median(dl)) < 1.0
    assert np.abs(dr - np.median(dr)).max() < 0.15 and np.abs(np.median(dr)) < 1.0
    np.testing.assert_allclose(res.tset_slits[0].coeff[:, 0], res.left.coeff[:, 0] - 4.0)
    np.testing.assert_allclose(res.tset_slits[1].coeff[:, 0], res.right.coeff[:, 0] + 2.0)
    assert list(res.ordr_str.order) == list(range(31, 10, -1))


def test_traceorders_raises_without_edges():
    img = np.full((512, 2048), 100.0, dtype=np.float32)
    with pytest.raises(T.TraceError):
        T.traceorders(img, y1=250, y2=260, check_orders=False)


# ----------------------------------------------------------------- order mask and I/O
def _const_tsets(lefts, rights, ny=2048):
    lc = np.zeros((len(lefts), 5))
    rc = np.zeros((len(rights), 5))
    lc[:, 0], rc[:, 0] = lefts, rights
    return TraceSet(lc, 0.0, ny - 1.0, dims=(2048, ny)), TraceSet(rc, 0.0, ny - 1.0, dims=(2048, ny))


def test_slits2mask_rounding():
    ts = _const_tsets([10.5, 30.4], [20.49, 40.5])
    m = slits2mask(ts)
    row = m[0]
    assert row[10] == 0 and row[11] == 1 and row[20] == 1 and row[21] == 0     # IDL round: half away from zero
    assert row[30] == 2 and row[41] == 2 and row[42] == 0


def test_ordermask_order_numbers_and_hardwired_cuts():
    lefts = 100 + 90 * np.arange(21.0)
    ts = _const_tsets(lefts, lefts + 60)
    m = ordermask(ts)
    assert m.dtype == np.int16
    assert m[1000, 130] == 31 and m[1000, int(lefts[-1]) + 30] == 11
    assert m[600, 130] == 0 and m[700, 130] == 31                  # order 31 cut at row 660
    assert m[300, 220] == 0 and m[320, 220] == 30                  # order 30 cut at row 317
    mp = ordermask(ts, left_pad=4, right_pad=2)
    assert mp[1000, 96] == 31 and m[1000, 96] == 0


def test_orders_and_ostr_roundtrip(tmp_path):
    ts = _const_tsets(100 + 90 * np.arange(21.0), 160 + 90 * np.arange(21.0))
    m = ordermask(ts)
    p = tmp_path / "Orders_0001.fits"
    T.write_orders(p, m, ts, flats=["fire_0001.fits"])
    m2, ts2 = T.read_orders(p)
    np.testing.assert_array_equal(m, m2)
    np.testing.assert_array_equal(ts2[0].coeff, ts[0].coeff)
    os_ = T.OrderStruct(order=np.arange(31, 10, -1, dtype=np.int16), lhedg=ts[0].eval(), rhedg=ts[1].eval(),
                        lhc=np.zeros((21, 6), np.float32), rhc=np.ones((21, 6), np.float32))
    q = tmp_path / "OStr_fire_0001.fits"
    os_.write(q)
    back = T.OrderStruct.read(q)
    np.testing.assert_array_equal(back.lhedg, os_.lhedg)
    assert back.ycen[0] == 1024.0 and back.ymax[0] == 2048 and back.profile0.shape == (21, 251)


def test_traceorders_ignore_failed_option():
    img, left, right = _synthetic_flat()
    a = T.traceorders(img, y1=250, y2=260, check_orders=False)
    b = T.traceorders(img, y1=250, y2=260, check_orders=False, ignore_failed=True)
    # all edges are well inside the detector, so excluding failed rows changes nothing material
    assert np.abs(a.left.eval() - b.left.eval()).max() < 0.05
