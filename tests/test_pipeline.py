"""Unit tests of the fire_pipe driver's orchestration (stages mocked; no real data)."""
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from firehose_pyro import cli
from firehose_pyro.echelle import pipeline as P
from firehose_pyro.io.firestrct import FireRecord, FireStruct
from firehose_pyro.io.naming import Product, product_filename


def _raw(path, lamp=""):
    h = fits.Header()
    h["LAMP"] = lamp
    fits.PrimaryHDU(np.zeros((2, 2), np.float32), header=h).writeto(path, overwrite=True)


def _sci(n, obj="QSO", oh=1, arcs="0010", tfiles="0020;0021", tarcs="0022", **kw):
    d = dict(fitsfile=f"fire_{n:04d}.fits", exptype="SCIENCE", object=obj, exptime=1800.0, oh_cal=oh,
             arcs=arcs, flats="0001;0002", illums="0003", tfiles=tfiles, tarcs=tarcs, tellname="HD1",
             pixflatfile="/nonexistent/machine/redux//Flat/Pixflat_0001to0002.fits",
             illumflatfile="Flat/Illumflat_0.60_0003.fits", orderfile="Flat/Orders_0001.fits",
             ordr_str_file="Flat/OStr_fire_0001.fits")
    return FireRecord(**{**d, **kw})


@pytest.fixture
def env(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    red = tmp_path / "redux"
    raw.mkdir()
    (red / "Flat").mkdir(parents=True)
    for n in (30, 31, 32, 20, 21, 33, 40):
        _raw(raw / f"fire_{n:04d}.fits")
    for n in (10, 22):
        _raw(raw / f"fire_{n:04d}.fits", lamp="ThAr")
    _raw(raw / "fire_0011.fits", lamp="")              # an "arc" with the lamp off
    for f in ("Pixflat_0001to0002.fits", "Illumflat_0.60_0003.fits", "Orders_0001.fits"):
        fits.PrimaryHDU(np.ones((2, 2), np.float32)).writeto(red / "Flat" / f)
    calls = {k: [] for k in ("proc", "makescipix", "sky", "findobj", "extract", "arc", "arc_fix", "tiltfix")}
    slits = SimpleNamespace(left="L", right="R")
    monkeypatch.setattr(P, "read_orders", lambda path: (np.zeros((2, 2), np.int16), slits))

    def fake_proc(path, pixflat=None, illumflat=None, maskbadpix=False, fix_gain=False):
        calls["proc"].append((path.split("/")[-1], pixflat, illumflat))
        return SimpleNamespace(flux=np.ones((2, 2)), ivar=np.ones((2, 2)), hdr=fits.Header())
    monkeypatch.setattr(P, "proc", fake_proc)
    def fake_makescipix(a, s, arc2=None, thar=False, chk=None, fix_wpix2image_bug=True, fix_global_ncoeff=True):
        calls["makescipix"].append(thar)
        calls["tiltfix"].append((fix_wpix2image_bug, fix_global_ncoeff))
        return SimpleNamespace(piximg=np.zeros((2, 2)))
    monkeypatch.setattr(P.T, "makescipix", fake_makescipix)
    monkeypatch.setattr(P.S, "fire_skymodel", lambda *a, **k: (calls["sky"].append(k), np.zeros((2, 2)))[1])

    def fake_findobj(img, ivar, wave, tset, std=False, **kw):
        calls["findobj"].append(dict(std=std, **kw))
        return SimpleNamespace(objstr="objstr", box_rad=None, prof_img=None)
    monkeypatch.setattr(P.FO, "fire_findobj", fake_findobj)

    def fake_ext(*a, std=False, **kw):
        calls["extract"].append(dict(std=std, **kw))
        return SimpleNamespace()
    monkeypatch.setattr(P.X, "fire_echextobj", fake_ext)

    def write_obj(ext, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("obj")
    monkeypatch.setattr(P.X, "write_obj", write_obj)

    def write_final(ext, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        gz = path.with_name(path.name + ".gz")
        gz.write_text("final")
        return gz
    monkeypatch.setattr(P.X, "write_final", write_final)

    def fake_run_arc(job, slits, omask, outdir, chk=None, fix_idl_bugs=True):
        calls["arc"].append((job.name, job.lamp, job.tweak_with))
        calls["arc_fix"].append(fix_idl_bugs)
        (outdir / "Arcs").mkdir(exist_ok=True)
        img = outdir / product_filename(Product.ARCIMG, [job.arcraw])
        fits.PrimaryHDU(np.full((2, 2), 4.0)).writeto(img, overwrite=True)
        arcf = outdir / product_filename(Product.ARC, [job.arcraw])
        arcf.write_text("arc")
        return SimpleNamespace(arcimg=img, arcfits=arcf)
    monkeypatch.setattr(P.C, "run_arc", fake_run_arc)
    monkeypatch.setattr(P.NOD, "nod_candidates", lambda *a, **k: [])    # nod subtraction: test_nod.py
    return SimpleNamespace(raw=raw, red=red, calls=calls, tmp=tmp_path)


def _pipe(env, recs, **prefs):
    fs = FireStruct(recs)
    return fs, P.FirePipe(fs, env.red, rawdir=env.raw, prefs=P.PipelinePrefs(**prefs))


# ---------------------------------------------------------------- frame selection
def test_select_frames_targets_frames_ranges():
    fs = FireStruct([_sci(30, "A"), _sci(31, "B"), _sci(32, "A", use=0),
                     FireRecord(fitsfile="fire_0020.fits", exptype="TELL", object="A")])
    assert P.science_targets(fs) == ["A", "B"]
    assert P.select_frames(fs) == [("A", [0]), ("B", [1])]             # USE = 0 skipped (default)
    assert P.select_frames(fs, honor_use=False) == [("A", [0, 2]), ("B", [1])]   # IDL ignores USE
    assert P.select_frames(fs, targets=["B", "C"]) == [("B", [1]), ("C", [])]
    assert P.select_frames(fs, frames=["31"]) == [("B", [1])]
    assert P.select_frames(fs, frames=["0030-0031"]) == [("A", [0]), ("B", [1])]
    assert P.select_frames(fs, targets=["A"], frames=["fire_0032.fits"]) == [("A", [2])]
    with pytest.raises(ValueError):
        P.select_frames(fs, frames=["junk"])


# ---------------------------------------------------------------- calibration choice
def test_temporary_hack_forces_thar(env):
    fs, pipe = _pipe(env, [_sci(30, oh=1)], oh_from_struct=False)
    res = pipe.run()
    assert fs[0].oh_cal == 0                               # IDL stores the hack back
    assert env.calls["arc"][0] == ("0010", "ThAr", str(env.raw / "fire_0030.fits"))
    assert env.calls["makescipix"][:1] == [False]          # science ThAr tilts: no /THAR (IDL)
    assert fs[0].arcimgfits == "Arcs/ArcImg0010.fits.gz"
    assert res.by_status("done")[0].frame == "0030"


def test_stale_thar_names_rederived_for_oh(env):
    """A struct saved after a ThAr run (ARCIMGFITS = the arc's name) reduced again with OH: each frame
    must get its own ArcImg, not overwrite the shared ThAr one (owner's J0910 run, 2026-11-27)."""
    stale = dict(arcfits="Arcs/Arc0010.fits", arcimgfits="Arcs/ArcImg0010.fits.gz")
    custom = dict(arcimgfits="Arcs/MyArc.fits.gz")
    fs, pipe = _pipe(env, [_sci(30, oh=1, **stale), _sci(31, oh=1, **stale), _sci(32, oh=1, **custom)])
    pipe.run()
    assert fs[0].arcimgfits == "Arcs/ArcImg0030.fits.gz" and fs[1].arcimgfits == "Arcs/ArcImg0031.fits.gz"
    assert fs[2].arcimgfits == "Arcs/MyArc.fits.gz"                     # hand-set names are kept
    assert ("0030", "OH", None) in env.calls["arc"] and ("0031", "OH", None) in env.calls["arc"]


def test_oh_from_struct(env):
    fs, pipe = _pipe(env, [_sci(30, oh=1), _sci(31, oh=0)], oh_from_struct=True)
    pipe.run()
    arcs = env.calls["arc"]
    assert ("0030", "OH", None) in arcs and ("0010", "ThAr", str(env.raw / "fire_0031.fits")) in arcs
    assert fs[0].oh_cal == 1 and fs[0].arcimgfits == "Arcs/ArcImg0030.fits.gz"
    # OH frame: tilts on the science frame with the last ThAr of ARCS as arc2
    assert ("fire_0010.fits", str(env.red / "Flat/Pixflat_0001to0002.fits"),
            str(env.red / "Flat/Illumflat_0.60_0003.fits")) in env.calls["proc"]


def test_short_oh_frames_use_thar(env):
    """OH_CAL = 1 from an older struct (300 s cut) but EXPTIME < 500 s: the ThAr arc (owner decision 2026-12-01)."""
    fs, pipe = _pipe(env, [_sci(30, oh=1, exptime=305.0)], oh_from_struct=True)
    assert pipe.wavecal_mode(fs[0]) == "ThAr"
    pipe.run()
    assert all(lamp == "ThAr" for _, lamp, _ in env.calls["arc"])
    fs2, idl = _pipe(env, [_sci(31, oh=1, exptime=305.0)], **P.PipelinePrefs.IDL2019)
    assert idl.wavecal_mode(fs2[0]) == "OH"                 # --idl2019: the struct decides


def test_illumflat_pref_and_rerooted_paths(env):
    _, pipe = _pipe(env, [_sci(30)], apply_illumflat=False)
    pipe.run()
    name, pix, ill = env.calls["proc"][0]
    assert pix == str(env.red / "Flat" / "Pixflat_0001to0002.fits") and ill is None


def test_product_paths(env):
    _, pipe = _pipe(env, [])
    assert pipe.product("Final/f0030.fits") == env.red / "Final/f0030.fits"
    assert pipe.product("/data/x/redux//Flat/Orders_1.fits") == env.red / "Flat/Orders_1.fits"
    assert pipe.product(str(env.red / "Object/Obj_1.fits")) == env.red / "Object/Obj_1.fits"
    assert pipe.product("") is None


# ---------------------------------------------------------------- clobber
def test_existing_products_reused_and_clobber(env):
    fs, pipe = _pipe(env, [_sci(30, tfiles="")])
    pipe.run()
    assert len(env.calls["arc"]) == 1 and len(env.calls["extract"]) == 1
    _, pipe2 = _pipe(env, [_sci(30, tfiles="")])
    res = pipe2.run()
    assert len(env.calls["arc"]) == 1 and len(env.calls["extract"]) == 1     # nothing redone
    assert res.exposures[0].status == "exists"
    _, pipe3 = _pipe(env, [_sci(30, tfiles="")], clobber=True)
    pipe3.run()
    assert len(env.calls["arc"]) == 2 and len(env.calls["extract"]) == 2


# ---------------------------------------------------------------- tellurics
def test_tellurics_once_per_run(env):
    fs, pipe = _pipe(env, [_sci(30), _sci(31)], oh_from_struct=True)
    res = pipe.run()
    tel = [e for e in res.exposures if e.kind == "telluric"]
    assert [(e.frame, e.status, e.science) for e in tel] == [("0020", "done", "0030"), ("0021", "done", "0030")]
    assert [t.split("/")[-1] for t in pipe.tellsdone] == ["fire_0020.fits", "fire_0021.fits"]
    assert ("0022", "ThAr", None) in env.calls["arc"]
    assert (env.red / "Object/Obj_0020.fits").is_file() and (env.red / "Final/f0021.fits.gz").is_file()
    assert fs[0].tobjstrfile == "" and fs[0].objstrfile == "Object/Obj_0030.fits"   # IDL: telluric names not set
    stds = [c["std"] for c in env.calls["findobj"]]
    assert stds == [False, True, True, False]
    assert all(c["std"] for c in env.calls["extract"][1:3])
    assert env.calls["makescipix"].count(True) == 2           # telluric tilts with /THAR


def test_telluric_lamp_off_uses_oh(env):
    _, pipe = _pipe(env, [_sci(30, tarcs="0011")])
    pipe.run()
    assert ("0011", "OH", None) in env.calls["arc"]


def test_no_tellurics_warns(env, caplog):
    _, pipe = _pipe(env, [_sci(30, tfiles="")])
    res = pipe.run()
    assert [e.kind for e in res.exposures] == ["science"]
    assert "No tellurics matched" in caplog.text


# ---------------------------------------------------------------- skipping on error
def test_skip_and_continue(env, monkeypatch):
    recs = [_sci(30, arcs=""), _sci(31, arcs="0011"), _sci(32, orderfile="Flat/Orders_9999.fits"), _sci(33)]
    fs, pipe = _pipe(env, [r for r in recs], oh_from_struct=False)   # ThAr path for the arc checks
    for r in recs:
        r.tfiles = ""
    res = pipe.run()
    st = {e.frame: (e.status, e.message) for e in res.exposures}
    assert st["0030"][0] == "skipped" and "wavelength calibration file" in st["0030"][1]
    assert st["0031"][0] == "skipped" and "lamps are not on" in st["0031"][1]
    assert st["0032"][0] == "skipped" and "Order mask" in st["0032"][1]
    assert st["0033"][0] == "done" and not res.ok


def test_unexpected_error_is_caught_unless_raise_errors(env, monkeypatch):
    def boom(*a, **k):
        raise FloatingPointError("bad sky")
    monkeypatch.setattr(P.S, "fire_skymodel", boom)
    _, pipe = _pipe(env, [_sci(30), _sci(31)])
    res = pipe.run()
    assert [e.status for e in res.exposures] == ["failed", "failed"]   # tellurics of a failed frame are not tried
    assert "bad sky" in res.exposures[0].message
    _, pipe = _pipe(env, [_sci(30)], raise_errors=True)
    with pytest.raises(FloatingPointError):
        pipe.run()


def test_findobj_failure_skips(env, monkeypatch):
    monkeypatch.setattr(P.FO, "fire_findobj", lambda *a, **k: None)
    _, pipe = _pipe(env, [_sci(30, tfiles="")])
    assert pipe.run().exposures[0].status == "skipped"


def test_status_and_siren_callbacks(env):
    msgs, errs = [], []
    fs = FireStruct([_sci(30, arcs=""), _sci(31, tfiles="")])
    P.FirePipe(fs, env.red, rawdir=env.raw, callbacks=P.PipelineCallbacks(status=msgs.append, siren=errs.append)).run()
    assert any("Running pipeline on object QSO" in m for m in msgs)
    assert any("Skipping this exposure" in e for e in errs)


# ---------------------------------------------------------------- object finding / extraction modes
def test_bright_and_box_rad_modes(env, monkeypatch):
    _, pipe = _pipe(env, [_sci(30, tfiles="")], bright=True)
    pipe.run()
    assert env.calls["extract"][-1]["std"] is True

    def inter_findobj(img, ivar, wave, tset, std=False, inter=None, **kw):
        ans = inter(img, wave, tset, None, "t")
        return SimpleNamespace(objstr="o", box_rad=ans["box_rad"], prof_img=None)
    monkeypatch.setattr(P.FO, "fire_findobj", inter_findobj)
    seen = []
    cb = P.PipelineCallbacks(findobj_inter=lambda *a: (seen.append(a[-1]), {"box_rad": 6.0})[1])
    fs = FireStruct([_sci(31, tfiles=""), _sci(32, tfiles="")])
    pipe = P.FirePipe(fs, env.red, rawdir=env.raw, prefs=P.PipelinePrefs(chkobj=2), callbacks=cb)
    pipe.run()
    assert seen == ["xy", "xy"]
    br = env.calls["extract"][-1]["box_rad"]
    assert br.shape == (21,) and np.all(br == 6.0)


def test_extract_chk_callback(env, monkeypatch):
    """fire_echextobj CHK=chkext: sky-subtracted and residual images to the callback (not for box_rad runs)."""
    ext = SimpleNamespace(sciimg=np.full((2, 2), 10.0), skyimage=np.full((2, 2), 4.0),
                          objimage=np.full((2, 2), 5.0), modelivar=np.full((2, 2), 4.0), objstr="o")
    monkeypatch.setattr(P.X, "fire_echextobj", lambda *a, **k: (env.calls["extract"].append(k), ext)[1])
    monkeypatch.setattr(P, "read_orders", lambda path: (np.array([[0, 31], [30, 0]], np.int16),
                                                        SimpleNamespace(left="L", right="R")))
    seen = []
    cb = P.PipelineCallbacks(extract_chk=lambda s, r, o: seen.append((s, r, o)))
    P.FirePipe(FireStruct([_sci(30, tfiles="")]), env.red, rawdir=env.raw, prefs=P.PipelinePrefs(chkext=1),
               callbacks=cb).run()
    assert len(seen) == 1
    s, r, o = seen[0]
    np.testing.assert_allclose(s, [[0, 6], [6, 0]])
    np.testing.assert_allclose(r, [[0, 2], [2, 0]])            # (10-4-5)*sqrt(4), order mask applied
    assert o == "o"
    P.FirePipe(FireStruct([_sci(31, tfiles="")]), env.red, rawdir=env.raw, prefs=P.PipelinePrefs(chkext=0),
               callbacks=cb).run()
    assert len(seen) == 1                                      # chkext = 0: no display


def test_box_rad_below_one_pixel(env, monkeypatch):
    monkeypatch.setattr(P.FO, "fire_findobj", lambda *a, **k: SimpleNamespace(objstr="o", box_rad=0.5, prof_img=None))
    _, pipe = _pipe(env, [_sci(30, tfiles="")])
    assert pipe.run().exposures[0].status == "skipped"
    fs = FireStruct([_sci(31, tfiles="")])
    P.FirePipe(fs, env.red, rawdir=env.raw, callbacks=P.PipelineCallbacks(box_rad_fix=lambda b: 4.0)).run()
    assert np.all(env.calls["extract"][-1]["box_rad"] == 4.0)


def test_reference_star_mode(env):
    _, pipe = _pipe(env, [_sci(30, tfiles="")], chkobj=4)
    assert pipe.run().exposures[0].status == "skipped"           # no OBJTRACEFILE (IDL stops)
    _, pipe = _pipe(env, [_sci(31, tfiles="", objtracefile="fire_0040.fits")], chkobj=4)
    assert pipe.run().exposures[0].status == "done"
    assert any(c[0] == "fire_0040.fits" for c in env.calls["proc"])


# ---------------------------------------------------------------- separate sky / fire_match_skies
def _sky(n, jd):
    return FireRecord(fitsfile=f"fire_{n:04d}.fits", exptype="SKY", object="sky", jd=jd)


def test_match_skies():
    fs = FireStruct([_sci(30, jd=1.0), _sci(31, jd=2.0), _sky(40, 0.9), _sky(41, 2.2)])
    assert P.match_skies(fs) == 1                                   # nothing matched, no matcher
    assert P.match_skies(fs, auto=True) == 0
    assert [fs[0].skymodfile, fs[1].skymodfile] == ["fire_0040.fits", "fire_0041.fits"]
    assert P.match_skies(fs, matcher=lambda o, s: pytest.fail("not called when all set")) == 0
    assert P.match_skies(fs, reset=True, matcher=lambda o, s: {0: "fire_0041.fits"}) == 0
    assert fs[0].skymodfile == "fire_0041.fits"
    assert P.match_skies(fs, targets=["nobody"]) == 1
    assert P.match_skies(FireStruct([_sci(30)])) == 1                # no SKY frames


def test_sep_sky_branch(env, monkeypatch):
    got = {}

    def fake_sep(skyimg, skyivar, sky_piximg, sciimg, tset, waveimg=None, **kw):
        got["called"] = True
        return np.zeros((2, 2)), 0.3
    monkeypatch.setattr(P.S, "separate_sky_model", fake_sep)
    fs = FireStruct([_sci(30, tfiles="", jd=1.0), _sky(33, 1.1)])
    pipe = P.FirePipe(fs, env.red, rawdir=env.raw, prefs=P.PipelinePrefs(sep_sky_exp=True, auto_match_skies=True))
    res = pipe.run()
    assert res.exposures[0].status == "done" and got and pipe.shiftpix == 0.3
    assert any(c[0] == "fire_0033.fits" for c in env.calls["proc"])
    fs = FireStruct([_sci(30, tfiles=""), _sky(33, 1.1)])
    assert P.FirePipe(fs, env.red, rawdir=env.raw, prefs=P.PipelinePrefs(sep_sky_exp=True)).run().exposures == []


# ---------------------------------------------------------------- prefs, CLI
def test_prefs(tmp_path):
    p = P.PipelinePrefs.idl2019()
    assert p.oh_from_struct and p.archive_shift == "auto" and p.tweak_level == 0.8
    assert p.last_order_xfrac_offset == 0.05 and p.helio_mode == "idl" and not p.apply_illumflat
    assert not p.fix_idl_bugs                                            # idl2019 keeps the IDL bugs
    d = P.PipelinePrefs()
    assert d.oh_from_struct and d.archive_shift == "auto" and d.apply_illumflat and not d.clobber
    assert d.fix_idl_bugs and d.tweak_level == 0.8                       # owner decisions 2026-11-27
    f = tmp_path / "p.toml"
    f.write_text('[pipeline]\nchkobj = 1\nlast_order_xfrac_offset = "none"\n')
    q = P.PipelinePrefs.from_toml(f, base=p)
    assert q.chkobj == 1 and q.last_order_xfrac_offset is None and q.oh_from_struct
    f.write_text("nonsense = 1\n")
    with pytest.raises(ValueError):
        P.PipelinePrefs.from_toml(f)


@pytest.mark.parametrize("fix", [True, False])
def test_fix_idl_bugs_plumbing(env, fix):
    """``prefs.fix_idl_bugs`` reaches tilts, arcs, sky and extraction (True by default; False = idl2019)."""
    prefs = {} if fix else {"fix_idl_bugs": False}
    _, pipe = _pipe(env, [_sci(30, tfiles="")], **prefs)
    pipe.run()
    c = env.calls
    assert c["arc_fix"] == [fix] and set(c["tiltfix"]) == {(fix, fix)}
    assert all(k["bkspace_creep"] is (not fix) for k in c["sky"])
    assert all(k["fix_idl_bugs"] is fix for k in c["extract"]) and c["extract"]


def test_cli(env, monkeypatch, tmp_path):
    fs = FireStruct([_sci(30, tfiles=""), _sci(31, tfiles="", obj="B")])
    fs.write(str(tmp_path / "fs.fits"))
    seen = {}
    real_run = P.FirePipe.run

    def run(self, targets=None, frames=None):
        seen["prefs"], seen["frames"] = self.prefs, frames
        return real_run(self, targets, frames)
    monkeypatch.setattr(P.FirePipe, "run", run)
    out = tmp_path / "fs_out.fits"
    rc = cli.main([str(tmp_path / "fs.fits"), "--raw", str(env.raw), "--redux", str(env.red), "--frames", "30",
                   "--idl2019", "--clobber", "--save-struct", str(out), "-q"])
    assert rc == 0 and seen["frames"] == ["30"]
    assert seen["prefs"].clobber and seen["prefs"].oh_from_struct
    assert FireStruct.read(str(out))[0].objstrfile == "Object/Obj_0030.fits"
    assert cli.main([str(tmp_path / "fs.fits"), "--redux", str(env.red), "--frames", "99", "-q"]) == 2
    # missing calibrations: --calibrate without --tilt-arc is an error
    (env.red / "Flat" / "Orders_0001.fits").unlink()
    assert cli.main([str(tmp_path / "fs.fits"), "--raw", str(env.raw), "--redux", str(env.red), "--calibrate",
                     "-q"]) == 2


def test_ensure_calibrations_calls_calibrate_night(env, monkeypatch):
    got = {}

    def fake_cal(fs, rawdir, outdir, traceflat, tilt_arc, **kw):
        got.update(traceflat=traceflat, tilt_arc=tilt_arc, **kw)
        return SimpleNamespace(pixflatfile=None, illumflatfile=None)
    monkeypatch.setattr(P.C, "calibrate_night", fake_cal)
    _, pipe = _pipe(env, [_sci(30)], archive_shift="auto")
    assert P.ensure_calibrations(pipe, [0]) == []                   # all present
    (env.red / "Flat" / "Orders_0001.fits").unlink()
    P.ensure_calibrations(pipe, [0], tilt_arc="fire_0010.fits")
    assert got["traceflat"] == "fire_0001.fits" and got["steps"] == ("trace", "tilts", "flats")
    assert got["orderfile"] == env.red / "Flat/Orders_0001.fits" and got["archive_shift"] == "auto"
    assert [p.split("/")[-1] for p in got["pixflats"]] == ["fire_0001.fits", "fire_0002.fits"]
