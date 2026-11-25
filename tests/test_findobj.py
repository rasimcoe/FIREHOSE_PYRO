"""Unit tests for the object finder (fire_findobj / fire_echjoefind / long_objfind) on synthetic data."""
import numpy as np
import pytest

from firehose_pyro.echelle import findobj as F
from firehose_pyro.echelle import objstruct as OS
from firehose_pyro.echelle.traceset import TraceSet

NY = NX = 2048


def _tset(nslit=21, width=50.0, gap=40.0, x0=100.0, tilt=10.0):
    """Synthetic tset_slits: slits drifting ``tilt`` px from bottom to top, slightly curved."""
    c0 = np.zeros((nslit, 5))
    c1 = np.zeros((nslit, 5))
    for i in range(nslit):
        left = x0 + i * (width + gap)
        c0[i, :3] = [left, tilt, 3.0]
        c1[i, :3] = [left + width, tilt * 1.02, 3.2]
    return (TraceSet(c0, 0.0, NY - 1.0, dims=(NX, NY)), TraceSet(c1, 0.0, NY - 1.0, dims=(NX, NY)))


def _image(tset, xfrac=0.3, amp=40.0, sigma=1.6, dark=(), seed=1):
    rng = np.random.default_rng(seed)
    left, right = tset[0].eval().astype(float), tset[1].eval().astype(float)
    img = rng.normal(0.0, 1.0, (NY, NX)).astype(np.float32)
    cols = np.arange(NX)[None, :]
    truth = left + xfrac * (right - left)
    for i in range(left.shape[0]):
        if i in dark:
            continue
        img += (amp * np.exp(-0.5 * ((cols - truth[i][:, None]) / sigma) ** 2)).astype(np.float32)
    return img, truth


def test_extract_asymbox2_integer_and_fractional():
    img = np.arange(20 * 10, dtype=np.float32).reshape(20, 10)
    left = np.full((1, 20), 2.0)
    right = np.full((1, 20), 5.0)
    # pixels 2..5 with half weights at the ends: 0.5*x2 + x3 + x4 + 0.5*x5
    exp = 0.5 * img[:, 2] + img[:, 3] + img[:, 4] + 0.5 * img[:, 5]
    np.testing.assert_allclose(F.extract_asymbox2(img, left, right)[0], exp, rtol=1e-6)
    ones = np.ones((20, 10), dtype=np.float32)
    np.testing.assert_allclose(F.extract_asymbox2(ones, left + 0.3, right + 0.1)[0], 2.8, rtol=1e-6)


def test_median_filter_even_and_odd():
    a = np.array([5, 1, 4, 2, 8, 7, 3, 6, 0, 9], dtype=float)
    odd = F._median_filter_even(a, 3)
    assert odd[0] == a[0] and odd[-1] == a[-1]
    assert odd[1] == 4 and odd[4] == 7
    even = F._median_filter_even(a, 4)       # window i-2..i+1
    assert even[2] == np.median(a[0:4]) and even[0] == a[0] and even[-2] == a[-2]


def test_spheregroup_1d():
    g = F.spheregroup_1d(np.array([0.0, 0.5, 5.0, 1.2, 5.6, 20.0]), 1.0)
    assert g[0] == g[1] == g[3] and g[2] == g[4] and len(set(g)) == 3


def test_long_find_nminima_centroids():
    x = np.arange(60.0)
    y = -(10 * np.exp(-0.5 * ((x - 20.3) / 1.5) ** 2) + 4 * np.exp(-0.5 * ((x - 41.7) / 1.5) ** 2))
    xp = F.long_find_nminima(y, nfind=2, width=3, minsep=3)
    np.testing.assert_allclose(xp, [20.3, 41.7], atol=1e-3)


def test_objstruct_roundtrip(tmp_path):
    obj = OS.empty(3)
    obj["OBJ_ID"] = "a"
    obj["ORDER"] = [0, 1, 2]
    obj["TRACE"][1, 10] = 12.5
    obj["XPOS"][2] = 7.0
    OS.write(tmp_path / "Obj_0001.fits", obj)
    back, _ = OS.read(tmp_path / "Obj_0001.fits")
    assert back.dtype.names == obj.dtype.names and len(back.dtype.names) == 55
    assert list(back["OBJ_ID"]) == ["a"] * 3 and back["FIELD"][0] == ""
    assert back["TRACE"][1, 10] == 12.5 and np.all(back["XPOS"][2] == 7.0)


def test_long_objfind_traces_object():
    ts = _tset(nslit=2)
    img, truth = _image(ts)
    res = F.long_objfind(img, ts, invvar=np.ones_like(img), fwhm=2.5, nperslit=1, ncoeff=6, masks=True)
    obj = res.objstruct
    assert len(obj) == 2 and list(obj["SLITID"]) == [1, 2]
    assert np.max(np.abs(obj["XPOS"] - truth)) < 0.05
    # XFRACPOS = xcen/nsamp with xcen a bin index: IDL's half-bin offset (bin i covers [i, i+1) * width/nsamp)
    np.testing.assert_allclose(obj["XFRACPOS"], 0.3 - 0.5 / 51, atol=0.003)
    assert not res.skymask[1000, int(round(truth[0, 1000]))] and res.skymask[1000, int(truth[0, 1000]) + 15]


@pytest.fixture
def plain_ordermask(monkeypatch):
    """The FSR row cuts need the archived map at real FIRE positions; use the plain slit mask here."""
    def om(tset, fsr=False, **kw):
        s = F.slits2mask(tset)
        return np.where(s > 0, 32 - s, 0).astype(np.int16)
    monkeypatch.setattr(F, "fire_ordermask", om)


def test_fire_findobj_synthetic(plain_ordermask):
    ts = _tset()
    dark = (3, 12)
    img, truth = _image(ts, dark=dark)
    ivar = np.ones_like(img)
    wave = np.full_like(img, 15000.0)
    res = F.fire_findobj(img, ivar, wave, ts, nfind=1, archive_shift=(44, 0))
    o = res.objstr
    assert res.nobj == 1 and len(o) == 21 and set(o["OBJ_ID"]) == {"a"}
    assert sorted(k for _, k in res.info.extrapolated) == sorted(d + 1 for d in dark)
    lit = [i for i in range(21) if i not in dark]
    assert np.max(np.abs(o["TRACE"][lit] - truth[lit])) < 0.05
    # extrapolated orders follow the guide (slit-centre) trace at the median offset
    assert np.max(np.abs(o["TRACE"][list(dark)] - truth[list(dark)])) < 0.5
    np.testing.assert_array_equal(o["ORDER"], np.arange(21))
    assert np.all(o["APER"] == 10.0) and np.all(o["XCEN"] == 1024)
    np.testing.assert_allclose(o["YCEN"], o["TRACE"][:, 1024])
    # IDL-run tweak: order 11 forced to order 12's fraction + 0.05
    r2 = F.fire_findobj(img, ivar, wave, ts, nfind=1, archive_shift=(44, 0), std=True, last_order_xfrac_offset=0.05)
    assert np.all(r2.objstr["APER"] == 20.0)
    np.testing.assert_allclose(r2.objstr["XFRACPOS"][20], r2.objstr["XFRACPOS"][19] + 0.05, atol=1e-6)


def test_fire_findobj_inter_callback(plain_ordermask):
    ts = _tset()
    img = np.zeros((NY, NX), dtype=np.float32)
    xx = ts[0].eval() + 20.0

    def inter(img_, wave_, tset_, box_rad, title):
        return {"xx": xx, "yy": np.arange(NY, dtype=np.float32), "box_rad": 4.0}
    res = F.fire_findobj(img, np.ones_like(img), img + 1e4, ts, inter=inter, box_rad=4.0, archive_shift=(44, 0))
    np.testing.assert_allclose(res.objstr["TRACE"], xx)
    assert np.all(res.objstr["APER"] == 4.0)
