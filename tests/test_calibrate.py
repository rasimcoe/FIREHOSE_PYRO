"""Sequencing of the end-to-end calibration (no data needed)."""
from firehose_pyro.echelle.calibrate import arc_jobs, use_oh
from firehose_pyro.io.firestrct import FireRecord, FireStruct


def _fs():
    recs = [FireRecord(fitsfile="fire_3023.fits", exptype="SCIENCE", oh_cal=1, exptime=1800.0,
                       arcs="3026", tarcs="3029"),
            FireRecord(fitsfile="fire_3024.fits", exptype="SCIENCE", oh_cal=1, exptime=1800.0,
                       arcs="3026", tarcs="3029"),
            FireRecord(fitsfile="fire_3026.fits", exptype="ARC"),
            FireRecord(fitsfile="fire_3027.fits", exptype="TELL", arcs="3029"),
            FireRecord(fitsfile="fire_3030.fits", exptype="SCIENCE", oh_cal=0, arcs="3033", tarcs="3036", use=0)]
    return FireStruct(recs)


def test_arc_jobs_oh_from_struct():
    jobs = arc_jobs(_fs(), "/raw", oh_from_struct=True)
    assert [(j.name, j.lamp, j.tweak_with) for j in jobs] == [("3023", "OH", None), ("3029", "ThAr", None),
                                                              ("3024", "OH", None)]
    assert jobs[0].arcraw == "/raw/fire_3023.fits"


def test_arc_jobs_source_default_forces_thar_with_tweak():
    # fire_pipe @ 650b720 sets OH_cal = 0 for every exposure: ThAr arc + fire_thar_tweak with the first frame
    jobs = arc_jobs(_fs(), "/raw", oh_from_struct=False)
    assert [(j.name, j.lamp) for j in jobs] == [("3026", "ThAr"), ("3029", "ThAr")]
    assert jobs[0].tweak_with == "/raw/fire_3023.fits" and jobs[1].tweak_with is None
    assert [j.name for j in arc_jobs(_fs(), "/raw", frames=["fire_3024.fits"], oh_from_struct=True)] == ["3024", "3029"]


def test_short_exposures_use_thar():
    """Owner decision 2026-12-01: OH lines only from 500 s, also for structs flagged OH_CAL = 1 (IDL cut 300 s)."""
    fs = _fs()
    fs[1].exptime = 305.0                       # flagged OH by a 300 s struct, too short for OH
    jobs = arc_jobs(fs, "/raw", oh_from_struct=True)
    assert [(j.name, j.lamp) for j in jobs] == [("3023", "OH"), ("3029", "ThAr"), ("3026", "ThAr")]
    assert use_oh(fs[1], min_time_for_oh=0.0)   # 0: the struct decides (IDL, --idl2019)
    assert not use_oh(fs[1]) and use_oh(fs[0]) and not use_oh(fs[0], oh_from_struct=False)
    fs[1].exptime = 500.0
    assert use_oh(fs[1])


def test_rerunning_flats_does_not_tweak_twice(tmp_path, monkeypatch):
    """PUNCHLIST 15/7: the flats step tweaks from the pre-tweak edges stored in the Orders file."""
    from types import SimpleNamespace

    import numpy as np
    from astropy.io import fits

    from firehose_pyro.echelle import calibrate as C
    from firehose_pyro.echelle.traceset import SlitSet, read_orders, read_orders_pretweak, write_orders
    coeff = np.zeros((2, 21, 3))
    coeff[0, :, 0] = 100 + 80 * np.arange(21)
    coeff[1, :, 0] = coeff[0, :, 0] + 60
    traced = SlitSet(coeff)
    raw = tmp_path / "raw"
    raw.mkdir()
    for n in ("3002", "3004", "3014"):
        fits.PrimaryHDU(np.zeros((4, 4), np.float32), fits.Header({"SLIT": "0.60"})).writeto(raw / f"fire_{n}.fits")
    out = tmp_path / "redux"
    (out / "Flat").mkdir(parents=True)
    orderfile = out / "Flat" / "Orders_3010.fits"
    write_orders(orderfile, np.zeros((4, 4), np.int16), traced, header=fits.Header({"ARCSHIFT": 44}))
    seen = []

    def fake_makeflat(pix, illum, slits, piximg, **kw):
        seen.append(slits.coeff.copy())
        return SimpleNamespace(pixflat=None, illumflat=None, tset_tweaked=slits.shifted(2.0, -3.0),
                               illum_result=SimpleNamespace(tweaks=None))
    monkeypatch.setattr(C, "proc", lambda f: SimpleNamespace(flux=np.zeros((4, 4))))
    monkeypatch.setattr(C.tilts, "makescipix", lambda *a, **k: SimpleNamespace(piximg=np.zeros((4, 4))))
    monkeypatch.setattr(C.F, "makeflat", fake_makeflat)
    monkeypatch.setattr(C, "ordermask", lambda *a, **k: np.zeros((4, 4), np.int16))
    for _ in range(2):                                   # Make Flat twice
        C.calibrate_night(C.FireStruct(), raw, out, "fire_3010.fits", "fire_3002.fits", pixflats=["fire_3004.fits"],
                          illumflats=["fire_3014.fits"], steps=("tilts", "flats"), orderfile=orderfile)
    np.testing.assert_array_equal(seen[0], traced.coeff)
    np.testing.assert_array_equal(seen[1], traced.coeff)            # not the tweaked edges
    _, final = read_orders(orderfile)
    np.testing.assert_array_equal(final.coeff, traced.shifted(2.0, -3.0).coeff)   # tweaked once
    np.testing.assert_array_equal(read_orders_pretweak(orderfile).coeff, traced.coeff)
    hdr = fits.getheader(orderfile)
    assert hdr["ARCSHIFT"] == 44 and hdr["TWEAKED"]                # header kept
