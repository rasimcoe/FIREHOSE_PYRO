import numpy as np
import pytest
from fire_synth import write_night

from firehose_pyro.io import firestrct_update as U
from firehose_pyro.io.firestrct import FireRecord, FireStruct, read_firestrct
from firehose_pyro.io.mkstrct import build_firestrct, flat_regions, list_flat_products, tell_weights


@pytest.fixture
def night(tmp_path):
    raw = tmp_path / "Raw"
    write_night(raw)
    redux = tmp_path / "redux"
    (redux / "Flat").mkdir(parents=True)
    for name in ("Pixflat_0010to0011.fits", "Illumflat_0.60_0010to0011.fits", "Orders_0010to0011.fits",
                 "OStr_fire_0010to0011.fits", "Pixflat_0021.fits", "Illumflat_1.00_0021.fits",
                 "Orders_0021.fits", "OStr_fire_0021.fits"):
        (redux / "Flat" / name).write_bytes(b"")
    return raw, redux


def _by_num(fs, n):
    return next(r for r in fs if r.fitsfile == f"fire_{n:04d}.fits")


def test_build_firestrct_end_to_end(night, tmp_path):
    raw, redux = night
    fs = build_firestrct(str(raw), **list_flat_products(str(redux)))
    types = {int(r.fitsfile[5:9]): r.exptype for r in fs}
    assert types == {10: "FLAT", 11: "FLAT", 12: "ARC", 13: "TELL", 14: "TELL", 15: "SCIENCE",
                     16: "SCIENCE", 17: "ARC", 18: "ARC", 19: "SCIENCE", 20: "JUNK", 21: "FLAT",
                     22: "SCIENCE"}
    # header-derived fields
    s = _by_num(fs, 15)
    assert s.exptime == 600.0 and s.slit == "0.60" and s.posslit == "A" and s.run == "05Oct2014"
    assert s.jd == pytest.approx(56936.465278, abs=1e-6)                 # reduced JD of 2014-10-05 23:10 UT
    # catalog match renames the telluric and copies magnitudes
    t = _by_num(fs, 13)
    assert t.object == "HD224820" and t.tvmags == "8.41" and t.tbmags == "8.43"
    # arcs: closest in time to 15 (23:10) is 17 (23:32, vs 12 at 22:10); 18 was taken within
    # 10 min of 17, and IDL then takes the LAST of that group -> 18
    assert _by_num(fs, 15).arcfile == "fire_0018.fits"
    assert _by_num(fs, 16).arcfile == "fire_0018.fits" and _by_num(fs, 16).arcs == "0018"
    # tellurics: whole group of consecutive tellurics, with magnitudes and telluric arcs
    assert s.tfiles == "0013;0014" and s.num_tfiles == 2 and s.tellname == "HD224820"
    assert s.tvmags == "8.41"
    # flats by slit region; the 1.00" frame gets the 1.00" products
    assert s.pixflatfile.endswith("Flat/Pixflat_0010to0011.fits")
    assert s.illumflatfile.endswith("Illumflat_0.60_0010to0011.fits")
    assert s.ordr_str_file.endswith("OStr_fire_0010to0011.fits")
    w = _by_num(fs, 22)
    assert w.pixflatfile.endswith("Pixflat_0021.fits") and w.orderfile.endswith("Orders_0021.fits")
    # one object -> one id; OH calibration only for long exposures
    assert {_by_num(fs, n).obj_id for n in (15, 16, 19, 22)} == {1}
    assert _by_num(fs, 15).oh_cal == 1 and _by_num(fs, 19).oh_cal == 0
    assert _by_num(fs, 12).obj_id == -1
    assert s.objstrfile == "Object/Obj_0015.fits"
    assert "Mirror in, no lamps on" in _by_num(fs, 20).warning
    # survives a save/load
    p = tmp_path / "firestrct.fits"
    fs.write(p)
    back = read_firestrct(p)
    assert [r.exptype for r in back] == [r.exptype for r in fs]
    assert back[5].hdr["OBJECT"] == "J0040-2000"


def test_no_catalogs_falls_back_to_name_patterns(night):
    raw, redux = night
    fs = build_firestrct(str(raw), tellcats=None, **list_flat_products(str(redux)))
    assert _by_num(fs, 13).exptype == "TELL"          # 'HD' in the object name
    assert _by_num(fs, 13).object == "HD224820"


def test_no_flats_raises(tmp_path):
    raw = tmp_path / "Raw"
    from fire_synth import standard_night
    write_night(raw, [f for f in standard_night() if f.lamp != "QuartzH"])
    with pytest.raises(ValueError, match="no raw or processed flats"):
        build_firestrct(str(raw))


def test_flat_regions():
    fs = FireStruct([FireRecord(slit=s) for s in ["0.60", "0.60", "DARK", "unknown", "1.00", "0.75", "0.60"]])
    assert list(flat_regions(fs)) == [1, 1, 1, 1, 2, 2, 3]


def test_tell_weights():
    w = tell_weights([0.0, 45.0, 100.0], [0.0, 0.5, 0.0], [0.5, 2.0, 0.5], 90.0, 1.0, 3.0)
    assert w[0] == pytest.approx(2 / 3)          # within an hour: time weight saturates at (3-1)/3
    assert w[1] == pytest.approx(0.5 * 0.5 * 1 / 3)
    assert w[2] == 0.0


def test_update_sci_info():
    fs = FireStruct([
        FireRecord(fitsfile="a", exptype="SCIENCE", object="Q", obj_id=2),
        FireRecord(fitsfile="b", exptype="SCIENCE", object="Q", obj_id=-1),
        FireRecord(fitsfile="c", exptype="ARC", object="ThAr", obj_id=5),
        FireRecord(fitsfile="d", exptype="SCIENCE", object="junk", obj_id=-1),
    ])
    U.update_sci_info(fs)
    assert [r.obj_id for r in fs] == [2, -1, -1, -1]   # b: mode of {2,-1} tie -> -1, so b becomes JUNK
    assert fs[1].exptype == "JUNK"


def test_update_tell_info_validates_and_copies():
    fs = FireStruct([
        FireRecord(fitsfile="fire_0015.fits", exptype="SCIENCE", tfiles="0013;0014;0099"),
        FireRecord(fitsfile="fire_0013.fits", exptype="TELL", object="HD1", arcs="0012", flats="0010;0011"),
        FireRecord(fitsfile="fire_0014.fits", exptype="TELL", object="HD2", magcat_comments="V=9.1;B=9.3"),
        FireRecord(fitsfile="fire_0016.fits", exptype="SCIENCE", tfiles=""),
    ])
    U.update_tell_info(fs)
    s = fs[0]
    assert s.tfiles == "0013;0014" and s.num_tfiles == 2
    assert s.tellname == "HD2" and s.tvmags == "9.1" and s.num_tarcs == 0 and s.num_tflats == 0
    assert fs[3].tfiles == "unknown" and np.isnan(float(fs[3].tvmags))
