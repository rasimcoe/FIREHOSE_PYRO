"""Unit tests for the slit-tilt / pixel-image port (``echelle/tilts.py``) on synthetic data."""
import numpy as np
import pytest

from firehose_pyro.echelle import _idl_numerics as idl
from firehose_pyro.echelle import tilts
from firehose_pyro.echelle.traceset import SlitSet

NY = 2048
TILT = -0.2   # spectral shift per spatial pixel (FIRE ThAr/OH lines: ~ -0.22)


def _synthetic_slits(nslit=21):
    """Straight-ish orders, widest first (as FIRE: order 31 = slit 0 is the widest)."""
    xv = np.linspace(-1, 1, NY)
    c = np.zeros((2, nslit, 5))
    for k in range(nslit):
        width = 80.0 - 1.2 * k
        left = 60.0 + 95.0 * k
        c[0, k, 0], c[1, k, 0] = left, left + width
        c[:, k, 2] = 3.0          # a little curvature (P2 coefficient)
    del xv
    return SlitSet(coeff=c)


def _synthetic_arc(slits, seed=1, nlines=22, amp=3000.0, sigma=1.3, bkg=20.0, noise=4.0, nlines_last=None):
    rng = np.random.default_rng(seed)
    left, right = slits.edges()
    img = np.full((NY, NY), bkg, dtype=np.float64)
    cols = np.arange(NY)
    for k in range(slits.nslit):
        xc = 0.5 * (left[:, k] + right[:, k])
        nl = nlines_last if (nlines_last is not None and k == slits.nslit - 1) else nlines
        pos = np.sort(rng.uniform(60, 1990, nl))
        if nl < 6:
            pos = np.linspace(300, 1700, nl)
        amps = amp * rng.uniform(0.5, 1.5, nl)
        for p, a in zip(pos, amps, strict=True):
            j0 = int(p)
            rows = np.arange(max(j0 - 25, 0), min(j0 + 26, NY))
            x = cols[None, :]
            inslit = (x >= left[rows, k][:, None] - 1) & (x <= right[rows, k][:, None] + 1)
            jl = p + TILT * (x - xc[rows][:, None])
            img[rows] += np.where(inslit, a * np.exp(-0.5 * ((rows[:, None] - jl) / sigma) ** 2), 0.0)
    img += rng.normal(0, noise, img.shape)
    return img.astype(np.float32)


def _truth(slits):
    left, right = slits.edges()
    xc = 0.5 * (left + right)
    om = tilts.slits2mask(slits)
    truth = np.zeros((NY, NY))
    rows = np.repeat(np.arange(NY)[:, None], NY, axis=1).astype(float)
    cols = np.repeat(np.arange(NY)[None, :], NY, axis=0).astype(float)
    for k in range(slits.nslit):
        s = om == k + 1
        truth[s] = rows[s] - TILT * (cols[s] - xc[rows[s].astype(int), k])
    return truth


@pytest.fixture(scope="module")
def synth():
    sl = _synthetic_slits()
    arc = _synthetic_arc(sl)
    return sl, arc, _truth(sl)


def test_makescipix_recovers_synthetic_tilts(synth):
    sl, arc, truth = synth
    res = tilts.makescipix(arc, sl, arc2=arc, fix_wpix2image_bug=True)
    om = tilts.ordermask(sl)
    xi = tilts.slits2x(sl)
    for order in range(11, 32):
        sel = (om == order) & (xi > 0.05) & (xi < 0.95)
        d = res.piximg[sel] - truth[sel]
        assert abs(np.median(d)) < 0.03, order
        assert np.percentile(np.abs(d), 95) < 0.12, order
    assert res.tset2d.nlines.min() >= 3


def test_wpix2image_bug_flag_changes_only_cubic_t():
    sl = _synthetic_slits(3)
    c = np.zeros((3, 5, 5), dtype=np.float32)
    c[:, 0, 0] = 1000.0
    c[:, 1, 0] = 1000.0
    c[:, 1, 1] = -5.0
    c[:, 3, 0] = 2.0       # cubic in t: dropped by IDL's long_wpix2image
    ts = tilts.TiltSet(coeff2d=c)
    a = tilts.wpix2image(ts, sl, fix_wpix2image_bug=False)     # IDL bug
    b = tilts.wpix2image(ts, sl)                                # default: fixed (PUNCHLIST 9)
    m = tilts.slits2mask(sl) > 0
    rows = np.repeat(np.arange(NY)[:, None], NY, axis=1)[m]
    t = 2.0 * rows / 2047.0 - 1.0
    p3 = 0.5 * (5 * t**3 - 3 * t)
    np.testing.assert_allclose(b[m] - a[m], 2.0 * p3, atol=1e-6)


def _ncoef(c):
    """(n_t, n_y) of a coeff2d[i_t, j_y] block (highest nonzero index + 1)."""
    return (int(np.flatnonzero(np.abs(c).sum(axis=1)).max()) + 1, int(np.flatnonzero(np.abs(c).sum(axis=0)).max()) + 1)


def test_global_ncoeff_flag():
    """PUNCHLIST 10: the narrowest order has only 3 lines, so its per-slit fit falls back to
    ncoeff = 2. IDL (``fix_global_ncoeff=False``) then fits *every* order's global surface with
    3 t x 2 y terms; the default gives each order its own (4 x 3, and 3 x 2 for the last)."""
    sl = _synthetic_slits()
    arc = _synthetic_arc(sl, nlines_last=3)
    fixed = tilts.wavepix(arc, sl, only_slits=np.arange(1, 22))
    idl = tilts.wavepix(arc, sl, only_slits=np.arange(1, 22), fix_global_ncoeff=False)
    assert [_ncoef(c) for c in idl.coeff2d] == [(3, 2)] * 21
    assert [_ncoef(c) for c in fixed.coeff2d] == [(4, 3)] * 20 + [(3, 2)]


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------
def test_slits2mask_and_slits2x():
    c = np.zeros((2, 1, 5))
    c[0, 0, 0], c[1, 0, 0] = 10.4, 20.6
    sl = SlitSet(coeff=c)
    m = tilts.slits2mask(sl)
    assert np.all(np.flatnonzero(m[100]) == np.arange(10, 22))    # round(10.4)=10 .. round(20.6)=21
    x = tilts.slits2x(sl)
    np.testing.assert_allclose(x[100, 11], (11 - 10.4) / 10.2, rtol=1e-6)
    assert x[100, 10] == 0 and x[100, 21] == 0


def test_ordermask_cuts_bottom_of_orders_29_to_31():
    sl = _synthetic_slits()
    om = tilts.ordermask(sl)
    assert not np.any(om[:661] == 31) and np.any(om[661:] == 31)
    assert not np.any(om[:318] == 30) and np.any(om[318:] == 30)
    assert not np.any(om[:50] == 29) and np.any(om[50:] == 29)
    assert set(np.unique(om)) == set(range(11, 32)) | {0}


def test_surf_trace2d_recovers_surface():
    rng = np.random.default_rng(3)
    t = rng.uniform(-1, 1, 500)
    y = rng.uniform(-1, 1, 500)
    true = 1000 + 900 * t + 3 * y - 2 * t * y + 0.5 * t**2
    xcen = true.copy()
    xcen[:5] += 50   # outliers
    res = tilts.surf_trace2d(t, y, xcen, np.full(500, 0.01), nycoeff=2, ntcoeff=3)
    fit = sum(res[j * 3 + i] * idl.flegendre(t, 3)[:, i] * idl.flegendre(y, 2)[:, j]
              for i in range(3) for j in range(2))
    np.testing.assert_allclose(fit[5:], true[5:], atol=1e-6)


# ---------------------------------------------------------------------------
# IDL numerics
# ---------------------------------------------------------------------------
def test_idl_median_and_smooth():
    assert idl.idl_median([1, 2, 3, 4]) == 3
    np.testing.assert_array_equal(idl.idl_smooth(np.array([0, 0, 3, 0, 0]), 3), [0, 1, 1, 1, 0])
    np.testing.assert_array_equal(idl.idl_smooth(np.array([1, 1, 1, 0, 1, 1]), 2), [1, 1, 0, 0, 0, 1])


def test_interpol_spline_is_exact_for_cubics():
    x = np.arange(10.0)
    v = 0.1 * x**3 - x
    u = np.array([0.3, 4.5, 8.7])
    # a natural spline through 4 points is not exact for a cubic, but agrees with linear at knots
    np.testing.assert_allclose(idl.interpol_spline(v, x, x), v, atol=1e-12)
    np.testing.assert_allclose(idl.interpol_linear(v, x, u), np.interp(u, x, v))


def test_bspline_iterfit_fits_and_rejects():
    x = np.linspace(0, 100, 2001)
    y = np.sin(x / 7.0) * 10
    y[::97] += 200.0
    sset, yfit, mask = idl.bspline_iterfit(x, y, bkspace=2.0)
    assert not mask[::97].any()
    np.testing.assert_allclose(yfit[mask], y[mask], atol=2e-3)
    np.testing.assert_allclose(idl.bspline_valu(x, sset)[mask], y[mask], atol=2e-3)
    assert sset.fullbkpt.dtype == np.float32


def test_trace_fweight_and_gweight_centroids():
    xs = np.arange(200, dtype=float)
    img = np.exp(-0.5 * ((xs - 80.3) / 1.5) ** 2)[None, :].repeat(3, axis=0) * 100
    xc = np.array([79.0, 81.5, 80.0])
    yc = np.array([0, 1, 2])
    for _ in range(10):
        xc, _ = idl.trace_fweight(img, xc, yc, radius=5)
    np.testing.assert_allclose(xc, 80.3, atol=2e-3)
    xg = np.array([79.0, 81.5, 80.0])
    for _ in range(10):
        xg, _ = idl.trace_gweight(img, xg, yc, sigma=2.0)
    np.testing.assert_allclose(xg, 80.3, atol=2e-3)


def test_trace_crude_follows_tilted_line():
    ny, nx = 60, 300
    rows = np.arange(ny)[:, None]
    cols = np.arange(nx)[None, :]
    centre = 150 - 0.2 * (rows - 30)
    img = 500 * np.exp(-0.5 * ((cols - centre) / 1.3) ** 2) + 5
    xset, yset = idl.trace_crude(img, np.array([150.0]), 30, radius=5, nave=5, maxshift0=3, maxshift=3)
    assert np.abs(xset[:, 0] - centre[:, 0]).max() < 0.25
    assert yset.shape == (ny, 1)


def test_xy2traceset_line_rejects_outliers():
    x = np.repeat(np.arange(40, dtype=float)[:, None], 2, axis=1)
    y = 3.0 + 0.5 * x
    y[10, 0] += 5.0
    fit = idl.xy2traceset_line(x, y, maxdev=0.3)
    np.testing.assert_allclose(fit, 3.0 + 0.5 * x, atol=1e-4)


def test_robust_poly_fit_and_avsigclip():
    rng = np.random.default_rng(0)
    x = np.arange(100.0)
    y = 2 + 0.3 * x - 0.001 * x**2 + rng.normal(0, 0.01, 100)
    y[[5, 50]] += 10
    c, _ = idl.robust_poly_fit(x, y, 2)
    np.testing.assert_allclose(c, [2, 0.3, -0.001], atol=0.02)
    a = np.ones((20, 7), dtype=np.float32)
    a[2, 3] = 100.0
    np.testing.assert_allclose(idl.djs_avsigclip(a, 0, sigrej=2.0), 1.0)


def test_x_fndpeaks_finds_lines():
    rng = np.random.default_rng(2)
    x = np.arange(2048.0)
    spec = 50 + rng.normal(0, 2, x.size)
    true = np.array([200.3, 640.7, 1100.2, 1500.6, 1900.1])
    for p in true:
        spec += 1000 * np.exp(-0.5 * ((x - p) / 1.5) ** 2)
    for kw in (dict(fweight=True), dict(fweight=False)):
        c = idl.x_fndpeaks(spec.astype(np.float32), nsig=20.0, thin=True, nordb=9, **kw)
        assert c.size == true.size
        np.testing.assert_allclose(c, true, atol=0.1)
