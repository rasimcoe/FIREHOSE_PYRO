"""Nod-partner (A-B) subtraction in selected orders (echelle/nod.py; PUNCHLIST 59). Synthetic frames."""
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from firehose_pyro import cli
from firehose_pyro.echelle import nod as NOD
from firehose_pyro.echelle import objstruct as OS
from firehose_pyro.echelle import pipeline as P
from firehose_pyro.echelle.ordermask import slits2mask
from firehose_pyro.echelle.traceset import TraceSet
from firehose_pyro.io.firestrct import FireRecord, FireStruct

NY, W = 64, 60
O11 = 20 * W                     # first column of order 11
NX = 21 * W
SKY = 1000.0
RN = 5.0
XA, XB = 0.33, 0.70


def _rec(n, obj="QSO", exptime=900.0, **kw):
    return FireRecord(fitsfile=f"fire_{n:04d}.fits", exptype="SCIENCE", object=obj, exptime=exptime, **kw)


# ---------------------------------------------------------------- candidates
def test_nod_candidates_order_and_filters():
    fs = FireStruct([_rec(28), _rec(29), _rec(30), _rec(31), _rec(32, exptime=600.0), _rec(33, obj="OTHER"),
                     _rec(34, exptime=905.0), _rec(35, use=0),
                     FireRecord(fitsfile="fire_0036.fits", exptype="TELL", object="QSO", exptime=900.0)])
    c = NOD.nod_candidates(fs, fs[2])
    # nearest first, ties -> later frame; other exptime (>1%), other object, USE=0 and non-SCIENCE excluded
    assert c == ["fire_0031.fits", "fire_0029.fits", "fire_0028.fits", "fire_0034.fits"]
    assert "fire_0035.fits" in NOD.nod_candidates(fs, fs[2], honor_use=False)
    assert NOD.nod_candidates(FireStruct([_rec(30)]), _rec(30)) == []
    # another night (JD > 0.5 d away) is not a candidate
    fs2 = FireStruct([_rec(1030, jd=58500.6), _rec(1031, jd=58500.62), _rec(3031, jd=58502.6)])
    assert NOD.nod_candidates(fs2, fs2[0]) == ["fire_1031.fits"]


# ---------------------------------------------------------------- synthetic echelle frames
def _slits():
    left = np.array([[W * i + 0.5] for i in range(21)], dtype=np.float64)
    ts = lambda c: TraceSet(c, 0.0, NY - 1.0, "legendre", (NX, NY))    # noqa: E731
    return ts(left), ts(left + (W - 1.0))


def _omask(tset):
    m = slits2mask(tset).astype(np.int16)
    return np.where(m > 0, 32 - m, 0).astype(np.int16)        # slit i (1-based) = order 32 - i


def _xfrac(tset):
    from firehose_pyro.echelle.ordermask import slits2x
    return slits2x(tset, tol_edg=0)[0]


def _frame(tset, xobj, seed, amp=200.0):
    rng = np.random.default_rng(seed)
    x = _xfrac(tset)
    on = _omask(tset) > 0
    img = np.where(on, SKY + amp * np.exp(-0.5 * ((x - xobj) / 0.05) ** 2), 0.0)
    img = img + rng.normal(0, 3.0, img.shape) * on
    ivar = np.where(on, 1.0 / (SKY + RN ** 2), 0.0)
    return img.astype(np.float32), ivar.astype(np.float32)


def _objstr(tset, xobj=XA):
    left, right = (t.eval() for t in tset)
    o = OS.empty(21)
    o["ORDER"] = np.arange(21)
    o["OBJ_ID"] = "a"
    o["XFRACPOS"] = xobj
    o["FWHM"] = 1.5
    o["APER"] = 2.0
    for q in range(21):
        o["TRACE"][q, :NY] = left[q] + xobj * (right[q] - left[q])
    return o


def test_verify_partner_accepts_opposite_rejects_same():
    tset = _slits()
    om, x = _omask(tset), _xfrac(tset)
    a, ivar = _frame(tset, XA, 1)
    b, _ = _frame(tset, XB, 2)
    a2, _ = _frame(tset, XA, 3, amp=190.0)
    good = (om == 15) & (ivar > 0) & (x > 0)
    ok = NOD.verify_partner(a - b, good, x, XA)
    assert ok.ok and abs(ok.x_neg - XB) < 0.03 and ok.signif < -3
    same = NOD.verify_partner(a - a2, good, x, XA)
    assert not same.ok
    flat = NOD.verify_partner(a - (a - np.float32(0.0)), good, x, XA)        # identical frame: no negative
    assert not flat.ok
    # same position (object cancels) plus a sky-residual dip elsewhere (J0439 1038-1039)
    a4, _ = _frame(tset, XA, 9)
    dip = np.where((np.abs(x - 0.55) < 0.03) & (om > 0), 6.0, 0.0).astype(np.float32)
    same2 = NOD.verify_partner(a - a4 - dip, good, x, XA)
    assert not same2.ok and "object not in the difference" in same2.reason
    weak, _ = _frame(tset, XB, 7, amp=30.0)                                  # a sky dip, not the object
    shallow = NOD.verify_partner(a - weak, good, x, XA)
    assert not shallow.ok and "shallow" in shallow.reason


def test_select_partner_first_valid_and_fallback():
    tset = _slits()
    om, x = _omask(tset), _xfrac(tset)
    a, ivar = _frame(tset, XA, 1)
    frames = {"fire_0031.fits": _frame(tset, XA, 4, amp=180.0), "fire_0029.fits": _frame(tset, XB, 5),
              "fire_0028.fits": _frame(tset, XB, 6)}
    loaded = []

    def load(n):
        loaded.append(n)
        return frames[n]
    p = NOD.select_partner(["fire_0031.fits", "fire_0029.fits", "fire_0028.fits"], load, a, ivar, om, x, XA)
    assert p.name == "fire_0029.fits" and loaded == ["fire_0031.fits", "fire_0029.fits"]   # stops at the first
    assert NOD.select_partner(["fire_0031.fits"], load, a, ivar, om, x, XA) is None
    assert NOD.select_partner([], load, a, ivar, om, x, XA) is None

    # same position, object 30% fainter, and a deep sky-residual dip elsewhere (J0439 1041-1040): the
    # residual object is many sigma, but only 0.3 of the object's own peak -> rejected with the sky model
    fainter, fi = _frame(tset, XA, 10, amp=140.0)
    fainter = fainter + np.where((np.abs(x - 0.15) < 0.03) & (om > 0), 40.0, 0.0).astype(np.float32)
    frames["fire_0040.fits"] = (fainter, fi)
    sky = np.where(om > 0, SKY, 0.0).astype(np.float32)
    assert NOD.select_partner(["fire_0040.fits"], load, a, ivar, om, x, XA) is not None   # fooled without it
    assert NOD.select_partner(["fire_0040.fits"], load, a, ivar, om, x, XA, skyimage=sky) is None

    def broken(n):
        raise OSError("gone")
    assert NOD.select_partner(["fire_0031.fits"], broken, a, ivar, om, x, XA) is None


def test_nod_inputs_bookkeeping():
    """Extractor gets D = A - B and the residual R as its sky; the variance and the reported sky are separate."""
    tset = _slits()
    om = _omask(tset)
    a, ia = _frame(tset, XA, 1)
    b, ib = _frame(tset, XB, 2)
    ib = ib * 0.5
    ib[3, O11 + 10] = 0.0                                         # a bad partner pixel (order 11)
    sky = np.where(om > 0, SKY - 1.0, 0.0).astype(np.float32)
    res = np.where(om == 11, 30.0, 0.0).astype(np.float32)
    neg = np.zeros(a.shape, bool)
    neg[:, O11 + 40:O11 + 44] = True
    s2, i2, k2, nx = NOD.nod_inputs(a, ia, sky, b, ib, om, (11,), RN, neg_mask=neg, residual=res)
    sel = om == 11
    for out, inp in ((s2, a), (i2, ia), (k2, sky)):                # other orders bit-identical
        assert np.array_equal(out[~sel], inp[~sel])
    np.testing.assert_allclose(s2[sel], (a - b)[sel], atol=2e-3)                # data = D
    np.testing.assert_allclose(k2[sel], 30.0)                                    # extractor's sky = R
    np.testing.assert_allclose(nx.report_sky[sel], sky[sel])                     # stored sky = sky_A
    # variance: sky_A + sky_B (= sky_A - R) + the partner's read noise
    np.testing.assert_allclose(nx.var_sky[sel], 2 * sky[sel] - 30.0 + RN ** 2, rtol=1e-6)
    assert np.all(nx.var_sky[~sel] == 0) and nx.orders == (11,)
    ok = sel & ~neg & (ib > 0)
    np.testing.assert_allclose(i2[ok], 1 / (1 / ia[ok] + 1 / ib[ok]), rtol=1e-6)
    assert i2[3, O11 + 10] == 0 and np.all(i2[sel & neg] == 0)
    _, _, k3, _ = NOD.nod_inputs(a, ia, sky, b, ib, om, (11,), RN)
    assert np.all(k3[sel] == 0)                                                  # no residual model -> 0


def _traces_mask(tset, o, scale=1.0):
    left, right = (t.eval() for t in tset)
    neg = NOD.negative_trace_mask(o, left, right, (11,), XB - XA, NX, fwhm_frac=0.1, scale=scale)
    pos = NOD.negative_trace_mask(o, left, right, (11,), XB - XA, NX, fwhm_frac=0.1, shift=0.0, scale=scale)
    return neg, pos


def test_residual_sky_model_fits_sky_change_not_object():
    """A sky change between the exposures varying along the order (and across the slit) is fitted away
    from both traces; the object's own flux does not leak into the model."""
    tset = _slits()
    om = _omask(tset)
    x = _xfrac(tset)
    a, ia = _frame(tset, XA, 1, amp=2000.0)                      # bright object: would bias an unmasked fit
    b, ib = _frame(tset, XB, 2, amp=2000.0)
    rows = np.arange(NY, dtype=np.float64)[:, None]
    change = (40.0 + 20.0 * np.sin(rows / 9.0)) * np.ones_like(x)
    d = (a - b + change * (om > 0)).astype(np.float32)
    piximg = np.broadcast_to(np.arange(NY, dtype=np.float32)[:, None], a.shape).copy()
    neg, pos = _traces_mask(tset, _objstr(tset))
    assert pos[10, O11 + 20] and neg[10, O11 + 41] and not pos[10, O11 + 55]
    r = NOD.residual_sky_model(d, ia * 0.5, piximg, x, om, (11,), neg | pos, bsp=4.0)
    sel = om == 11
    assert np.all(r[~sel] == 0)
    np.testing.assert_allclose(r[sel], change[sel], atol=2.5)
    # a slit gradient is followed with spatial_npoly=2
    grad = (om > 0) * (60.0 * (x - 0.5))
    r2 = NOD.residual_sky_model(d + grad.astype(np.float32), ia * 0.5, piximg, x, om, (11,), neg | pos, bsp=4.0,
                                spatial_npoly=2)
    np.testing.assert_allclose(r2[sel], (change + grad)[sel], atol=4.0)
    # without the object's own trace in the mask the bright object biases the model upwards
    r3 = NOD.residual_sky_model(d, ia * 0.5, piximg, x, om, (11,), neg, bsp=4.0, sigrej=50.0)
    assert np.median(r3[sel] - change[sel]) > 5.0
    # no background pixels -> zero model
    r4 = NOD.residual_sky_model(d, ia * 0.5, piximg, x, om, (11,), np.ones_like(neg), bsp=4.0)
    assert np.all(r4 == 0)


def test_negative_trace_mask():
    tset = _slits()
    left, right = (t.eval() for t in tset)
    o = _objstr(tset)
    m = NOD.negative_trace_mask(o, left, right, (11,), XB - XA, NX)
    xneg = left[20] + XB * (right[20] - left[20])              # half width max(2*1.5, 2) = 3
    cols = np.flatnonzero(m[10])
    assert cols.min() == int(np.ceil(xneg[0] - 3)) and cols.max() == int(np.floor(xneg[0] + 3))
    assert not m[:, :O11].any()
    o["FWHM"] = 6.0                                            # 2 FWHM = 12 px > half the throw (3.5 px)
    m2 = NOD.negative_trace_mask(o, left, right, (11,), XB - XA, NX)
    half = 0.5 * (XB - XA) * (right[20, 10] - left[20, 10])
    cols = np.flatnonzero(m2[10])
    assert cols.min() >= xneg[10] - half and cols.max() <= xneg[10] + half


# ---------------------------------------------------------------- pipeline integration
@pytest.fixture
def nodpipe(monkeypatch):
    tset = _slits()
    import firehose_pyro.echelle.ordermask as OM
    monkeypatch.setattr(OM, "ordermask", lambda ts, **kw: _omask(ts))
    frames = {"fire_0029.fits": _frame(tset, XB, 5), "fire_0031.fits": _frame(tset, XA, 4, amp=180.0)}
    fs = FireStruct([_rec(29), _rec(30), _rec(31), _rec(32, exptime=60.0)])
    pipe = P.FirePipe(fs, "/nonexistent", rawdir="/raw")
    procs = []

    def fake_proc(path, pixflat, illum, maskbadpix=True, telluric=False):
        procs.append((path, pixflat, illum))
        f, i = frames[path.split("/")[-1]]
        return SimpleNamespace(flux=f, ivar=i, hdr=fits.Header())
    monkeypatch.setattr(pipe, "_proc", fake_proc)
    a, ia = _frame(tset, XA, 1)
    sky = np.where(_omask(tset) > 0, SKY, 0.0).astype(np.float32)
    hdr = fits.Header({"NRAMP": 8})
    pix = np.broadcast_to(np.arange(NY, dtype=np.float32)[:, None], a.shape).copy()
    return SimpleNamespace(pipe=pipe, fs=fs, tset=tset, a=a, ia=ia, sky=sky, hdr=hdr, procs=procs, frames=frames,
                           pix=pix)


def test_pipeline_nod_subtract_picks_partner_and_records_it(nodpipe):
    n = nodpipe
    o = _objstr(n.tset)
    s2, i2, k2, h2, nx = n.pipe._nod_subtract(n.fs[1], "0030", n.a, n.ia, n.sky, n.hdr, o, n.tset, "PF", "IL",
                                              n.pix)
    assert [p[0] for p in n.procs] == ["/raw/fire_0031.fits", "/raw/fire_0029.fits"]   # same flats as science
    assert all(p[1:] == ("PF", "IL") for p in n.procs)
    assert h2["NODPART"] == "fire_0029.fits" and h2["NODORDS"] == "11" and abs(h2["NODXNEG"] - XB) < 0.03
    assert any("Nod subtraction" in str(c) for c in h2["HISTORY"])
    assert "NODPART" not in n.hdr                                              # input header untouched
    sel = _omask(n.tset) == 11
    assert np.array_equal(s2[~sel], n.a[~sel]) and np.array_equal(k2[~sel], n.sky[~sel])
    b = n.frames["fire_0029.fits"][0]
    np.testing.assert_allclose(s2[sel], (n.a - b)[sel], atol=2e-3)            # data = A - B
    assert abs(np.median(k2[sel])) < 1.0 and np.all(np.abs(k2[sel]) < 10.0)   # residual sky (no change: ~0)
    np.testing.assert_allclose(nx.report_sky[sel], n.sky[sel])                 # A's sky reported
    assert nx.orders == (11,)
    c = int(round(O11 + 0.5 + XB * (W - 1)))
    assert np.all(i2[10, c - 3:c + 4] == 0) and i2[10, O11 + 22] > 0          # partner's trace masked, not A's


def test_pipeline_nod_fallback_without_partner(nodpipe):
    n = nodpipe
    del n.frames["fire_0029.fits"]
    n.pipe.nod_candidates_given["fire_0030.fits"] = ["fire_0031.fits"]          # as a parallel task gets them
    o = _objstr(n.tset)
    s2, i2, k2, h2, nx = n.pipe._nod_subtract(n.fs[1], "0030", n.a, n.ia, n.sky, n.hdr, o, n.tset, "PF", "IL",
                                              n.pix)
    assert s2 is n.a and i2 is n.ia and k2 is n.sky and nx is None
    assert h2["NODPART"] == "NONE" and "sky model" in str(h2["HISTORY"])


# ---------------------------------------------------------------- prefs, CLI
def test_prefs_and_cli(tmp_path, monkeypatch):
    assert P.PipelinePrefs().nod_orders == (11,)
    assert P.PipelinePrefs.idl2019().nod_orders == ()
    assert P.PipelinePrefs(nod_orders=[12, 11]).nod_orders == (11, 12)
    assert P.PipelinePrefs().replace(nod_orders="none").nod_orders == ()
    assert P.parse_nod_orders("11, 12") == (11, 12) and P.parse_nod_orders(11) == (11,)
    with pytest.raises(ValueError):
        P.parse_nod_orders("40")
    f = tmp_path / "p.toml"
    f.write_text('[pipeline]\nnod_orders = "none"\n')
    assert P.PipelinePrefs.from_toml(f).nod_orders == ()
    f.write_text("nod_orders = [11, 12]\n")
    assert P.PipelinePrefs.from_toml(f).nod_orders == (11, 12)

    fs = FireStruct([_rec(30, tfiles="")])
    fs.write(str(tmp_path / "fs.fits"))
    seen = []
    monkeypatch.setattr(P.FirePipe, "run", lambda self, targets=None, frames=None: (seen.append(self.prefs),
                                                                                    P.PipelineResult())[1])
    base = [str(tmp_path / "fs.fits"), "--redux", str(tmp_path / "red"), "-q"]
    for extra, want in ((["--nod-orders", "none"], ()), (["--nod-orders", "11", "12"], (11, 12)),
                        (["--idl2019"], ()), ([], (11,)), (["--idl2019", "--nod-orders", "11"], (11,))):
        cli.main(base + extra)
        assert seen[-1].nod_orders == want
    assert cli.main(base + ["--nod-orders", "5"]) == 2
    for extra, want in ((["--profile-from", "none"], {}), (["--profile-from", "11:12", "13:12"], {11: 12, 13: 12}),
                        (["--idl2019"], {}), ([], {11: 12})):
        cli.main(base + extra)
        assert seen[-1].profile_from_order == want
    assert cli.main(base + ["--profile-from", "11"]) == 2


def test_profile_prefs():
    assert P.PipelinePrefs().profile_from_order == {11: 12}
    assert P.PipelinePrefs.idl2019().profile_from_order == {}
    assert P.PipelinePrefs(profile_from_order={"11": "12"}).profile_from_order == {11: 12}     # TOML table
    assert P.PipelinePrefs(profile_from_order="none").profile_from_order == {}
    assert P.PipelinePrefs().nod_resid_npoly == 1
    for bad in ("11:11", "11:40", "x"):
        with pytest.raises(ValueError):
            P.parse_profile_from(bad)
    with pytest.raises(ValueError):
        P.PipelinePrefs(nod_resid_npoly=0)
    a, b = P.PipelinePrefs(), P.PipelinePrefs()
    a.profile_from_order[13] = 12
    assert b.profile_from_order == {11: 12}                    # no shared mutable default


# ---------------------------------------------------------------- extraction: variance, sky, borrowed profile
def test_x_extobjopt_var_sky_separates_variance_and_reported_sky():
    from firehose_pyro.echelle import extract as X
    rng = np.random.default_rng(3)
    nspec, nspat = 200, 30
    cols = np.arange(nspat)
    prof = np.exp(-0.5 * ((cols[None, :] - 15.0) / 2.0) ** 2) * np.ones((nspec, 1))
    prof = (prof / prof.sum(axis=1, keepdims=True)).astype(np.float32)
    wv = np.tile((22000.0 + 1.0 * np.arange(nspec))[:, None], (1, nspat))
    vsky = np.full((nspec, nspat), 2 * 3000.0 + RN ** 2, np.float32)     # both frames' sky
    sky_a = np.full((nspec, nspat), 3000.0, np.float32)
    data = (300.0 * prof + rng.normal(0, np.sqrt(vsky))).astype(np.float32)
    var = (vsky + 300.0 * prof).astype(np.float32)
    kw = dict(crval1=np.log10(22010.0), npix=300, readno=RN)
    s = X.x_extobjopt(data, wv, var, sky_a, prof, var_sky=vsky, **kw)
    ref_var = X.x_extobjopt(data, wv, var, vsky, prof, **kw)            # old trick: variance from 'sky'
    ref_sky = X.x_extobjopt(data, wv, var, sky_a, prof, **kw)
    g = s.fx != 0
    np.testing.assert_array_equal(s.fx, ref_var.fx)
    np.testing.assert_array_equal(s.var, ref_var.var)                   # variance of both frames
    np.testing.assert_allclose(s.sky[g], ref_sky.sky[g], rtol=1e-5)    # SKY = sky_A, not 2x sky
    assert np.median(s.var[g]) > 1.8 * np.median(ref_sky.var[g])
    same = X.x_extobjopt(data, wv, var, sky_a, prof, **kw)              # default unchanged
    np.testing.assert_array_equal(same.var, ref_sky.var)


def test_borrowed_profile_recentred_and_rescaled():
    from firehose_pyro.echelle import extract as X
    ny, nx = 50, 200
    cols = np.arange(nx, dtype=np.float64)
    # source order: columns 20..79 (60 px), trace at 0.4 of the slit, Gaussian sigma = 0.05 slit = 3 px
    sl, sr = np.full(ny, 20.0), np.full(ny, 80.0)
    strc = sl + 0.4 * 60 + 0.01 * np.arange(ny)
    smask = np.zeros((ny, nx), bool)
    smask[:, 20:80] = True
    sp = np.exp(-0.5 * ((cols[None, :] - strc[:, None]) / 3.0) ** 2) * smask
    sp = sp / sp.sum(axis=1, keepdims=True)
    # destination order: columns 100..179 (80 px wide), trace at 0.3 -> sigma 4 px there
    dl, dr = np.full(ny, 100.0), np.full(ny, 180.0)
    dtrc = dl + 0.3 * 80
    dmask = np.zeros((ny, nx), bool)
    dmask[:, 100:180] = True
    p = X.borrowed_profile(sp, smask, strc, sl, sr, dmask, dtrc, dl, dr)
    assert p.dtype == np.float32 and np.all(p[~dmask] == 0)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=1e-5)
    want = np.exp(-0.5 * ((cols - dtrc[0]) / 4.0) ** 2) * dmask[0]
    np.testing.assert_allclose(p[7], want / want.sum(), atol=2e-3)
    peak = int(np.argmax(p[7]))
    assert peak == int(round(dtrc[0]))
    assert X.borrowed_profile(np.zeros_like(sp), smask, strc, sl, sr, dmask, dtrc, dl, dr) is None


def test_extraction_sequence_moves_borrower_after_source():
    from firehose_pyro.echelle import extract as X
    srt = np.array([5, 20, 3, 19, 0])               # order index: 20 = order 11, 19 = order 12
    assert X._extraction_sequence(srt, {11: 12}) == [5, 3, 19, 20, 0]
    assert X._extraction_sequence(np.array([19, 20, 1]), {11: 12}) == [19, 20, 1]
    assert X._extraction_sequence(srt, {}) == [5, 20, 3, 19, 0]
