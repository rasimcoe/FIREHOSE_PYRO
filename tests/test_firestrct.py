import re

import numpy as np
import pytest
from astropy.io import fits
from fire_synth import write_night

from firehose_pyro.io.firestrct import FIELD_NAMES, FireRecord, FireStruct, read_firestrct


def test_fields_match_idl_definition(legacy_dir):
    """Names and order of FireRecord fields equal firestrct__define.pro."""
    src = (legacy_dir / "Utils" / "firestrct__define.pro").read_text()
    body = src[src.index("tmp = {firestrct"):]
    body = body[: body.index("}")]
    tags = []
    for line in body.splitlines():
        tags += [m.group(1).lower() for m in re.finditer(r"(\w+)\s*:", line.split(";")[0])]
    assert tags == FIELD_NAMES


def test_defaults_match_idl_set_defaults():
    r = FireRecord()
    assert (r.use, r.airmass, r.ra_deg, r.dec_deg, r.obj_id) == (1, -1.0, 999.0, 999.0, -1)
    assert (r.tbmags, r.tvmags, r.oh_cal, r.exptime, r.comments) == ("NaN", "NaN", 0, 0.0, "")


def _sample() -> FireStruct:
    h = fits.Header({"OBJECT": "QSO J0040", "EXPTIME": 600.0})
    a = FireRecord(fitsfile="fire_0015.fits", exptype="SCIENCE", object="QSO J0040", obj_id=1,
                   hdr=h, jd=56936.47, flats="0010;0011", comments="")
    b = FireRecord(fitsfile="fire_0013.fits", exptype="TELL", object="HD224820",
                   magcat_comments="Tell;V=8.41;B=8.43")
    return FireStruct([a, b])


def test_roundtrip(tmp_path):
    fs = _sample()
    fs[0].extra["sensfunc"] = "old.sav"     # column from an older firestrct version
    p = tmp_path / "firestrct.fits"
    fs.write(p)
    back = read_firestrct(p)
    assert len(back) == 2
    for a, b in zip(fs, back, strict=True):
        for n in FIELD_NAMES:
            if n == "hdr":
                continue
            assert getattr(a, n) == getattr(b, n), n
    assert back[0].hdr["OBJECT"] == "QSO J0040" and back[0].hdr["EXPTIME"] == 600.0
    assert back[1].hdr is None
    assert back[0].extra["sensfunc"] == "old.sav"


def test_disk_layout_is_idl_compatible(tmp_path):
    """mwrfits layout: ext 1 binary table, upper-case columns, I/D/nA types, HDR as 500x80 chars, no empty strings."""
    p = tmp_path / "firestrct.fits"
    _sample().write(p)
    with fits.open(p) as h:
        t = h[1]
        assert t.columns.names == [n.upper() for n in FIELD_NAMES]
        fmt = {c.name: c.format for c in t.columns}
        assert fmt["USE"] == "I" and fmt["OBJ_ID"] == "I" and fmt["JD"] == "D"
        assert fmt["HDR"] == "40000A" and t.columns["HDR"].dim == "(80,500)"
        assert t.data["HDR"].shape == (2, 500)
        # firestrct_fix_empty_strings: empties stored as ' ' (astropy strips it again on read)
        assert fmt["COMMENTS"] == "1A"
        raw = t.data.base["COMMENTS"] if t.data.base is not None else t.data["COMMENTS"]
        assert all(bytes(v).ljust(1) == b" " for v in raw)


def test_get_list_fields_and_std(tmp_path):
    r = FireRecord(rawpath="/raw/", fitsfile="fire_0015.fits", flats="0010;0011",
                   tfiles="0013;0014", arcs="0017;0018", tarcs="0012")
    assert r.get("flats") == ["/raw/fire_0010.fits", "/raw/fire_0011.fits"]
    assert r.get("fitsfile", std=2) == "/raw/fire_0014.fits"       # std swaps to tfiles[std-1]
    assert r.get("arcs", onearc=True) == ["/raw/fire_0017.fits"]
    assert r.get("x", wavecalfile=True, oh=True) == "fire_0015.fits"
    assert r.get("x", wavecalfile=True, thar=True, std=1) == ["/raw/fire_0012.fits"]
    with pytest.raises(IndexError):
        r.get("fitsfile", std=3)


def test_get_derives_and_stores_product_names():
    r = FireRecord(rawpath="/raw/", fitsfile="fire_0015.fits", flats="0010;0011", arcs="0017", tfiles="0013;0014")
    assert r.get("pixflatfile") == "Flat/Pixflat_0010to0011.fits"
    assert r.pixflatfile == "Flat/Pixflat_0010to0011.fits"           # stored
    assert r.get("arcfits", oh=True) == "Arcs/Arc0015.fits"
    r.arcfits = ""
    assert r.get("arcimgfits", thar=True) == "Arcs/ArcImg0017.fits.gz"
    assert r.get("objstrfile") == "Object/Obj_0015.fits"
    # telluric product names are returned but never stored on the science record
    assert r.get("objstrfile", std=2) == "Object/Obj_0014.fits"
    assert r.tobjstrfile == ""
    # already-set file names are returned unchanged
    r.orderfile = "Flat/Orders_0001.fits"
    assert r.get("orderfile") == "Flat/Orders_0001.fits"


def test_get_illumflat_reads_slit_from_first_flat(tmp_path):
    write_night(tmp_path)
    r = FireRecord(rawpath=str(tmp_path) + "/", illums="0010;0011")
    assert r.get("illumflatfile") == "Flat/Illumflat_0.60_0010to0011.fits"


def test_get_fills_header_fields():
    h = fits.Header({"EXPTIME": 600.0, "OBJECT": "X", "AIRMASS": 1.2, "RA": 10.5, "DEC": -20.0,
                     "UT-DATE": "2010-01-01", "UT-TIME": "12:00:00", "SLIT": "0.60_arcsec", "FILE": "fire_0001.fits"})
    r = FireRecord(hdr=h)
    assert r.get("exptime") == 600.0 and r.get("object") == "X" and r.get("airmass") == 1.2
    assert (r.get("ra_deg"), r.get("dec_deg")) == (10.5, -20.0)
    assert r.get("jd") == pytest.approx(55198.0)                     # stored as REDUCED JD
    assert r.get("fitsfile") == "fire_0001.fits"
    r.exptime = 5.0
    assert r.get("exptime") == 5.0                                   # non-default values are kept


def test_set_coerces_types_and_lists():
    r = FireRecord()
    r.set("obj_id", "3")
    r.set("tfiles", ["/raw/fire_0013.fits", "fire_0014.fits"])
    r.set("tvmags", np.float64(8.41))
    assert (r.obj_id, r.tfiles, r.tvmags) == (3, "0013;0014", "8.41")
    r.set("tbmags", float("nan"))
    assert r.tbmags == "NaN"
