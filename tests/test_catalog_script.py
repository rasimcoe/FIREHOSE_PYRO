import pytest

from firehose_pyro.io.catalog import CatalogEntry, default_telluric_catalog, match_catalog, read_catalog
from firehose_pyro.io.edit_script import run_script
from firehose_pyro.io.firestrct import FireRecord, FireStruct


def test_packaged_telluric_catalog():
    cat = read_catalog(default_telluric_catalog())
    assert len(cat) == 5891
    e = cat[0]
    assert (e.ref, e.name, e.epoch, e.instr_rot_mode) == (7600, "HD224820", 2000.0, "HRZ")
    assert e.comments.startswith("Tell;") and "V=8.41" in e.comments
    assert e.ra_deg == pytest.approx(15 * (55.3 / 3600)) and e.dec_deg == pytest.approx(-(30 + 3 / 60 + 51 / 3600))


def test_precession_moves_positions():
    j2000 = read_catalog(default_telluric_catalog())[0]
    j2014 = read_catalog(default_telluric_catalog(), curr_epoch=2014.76)[0]
    shift = ((j2014.ra_deg - j2000.ra_deg) ** 2 + (j2014.dec_deg - j2000.dec_deg) ** 2) ** 0.5
    assert 0.1 < shift < 0.3                     # ~50"/yr general precession over 14.8 yr


def test_comments_with_spaces_kept(tmp_path):
    p = tmp_path / "obs.cat"
    p.write_text("# header\n1 MyQSO 01:00:00 -20:00:00 2000.0 0 0 0 EQU 00:00:00 00:00:00 2000.0 "
                 "00:00:00 00:00:00 2000.0 z=6.1 bright one   # trailing comment\n\n")
    (e,) = read_catalog(str(p))
    assert e.name == "MyQSO" and e.comments == "z=6.1 bright one"


def _entry(name, ra, dec):
    return CatalogEntry(0, name, "", "", 2000.0, 0, 0, 0, "", "", "", 0, "", "", 0, "", ra, dec)


def test_match_returns_first_within_cut():
    cat = [_entry("far", 10.0, 0.0), _entry("near2", 0.006, 0.0), _entry("near1", 0.001, 0.0)]
    m = match_catalog(0.0, 0.0, cat)
    assert m.index == 1                          # first in catalog order, not the closest (IDL behavior)
    assert match_catalog(50.0, 50.0, cat).index == -1


def _struct(tmp_path) -> FireStruct:
    recs = [FireRecord(fitsfile=f"fire_{n:04d}.fits", rawpath=str(tmp_path) + "/") for n in (35, 36, 37, 38, 101, 1010)]
    return FireStruct(recs)


def test_edit_script_doc_example(tmp_path):
    fs = _struct(tmp_path)
    script = tmp_path / "firestrct_script.txt"
    script.write_text(
        "; comment\n"
        "### object slit obj_id\n"
        "\n"
        "35-38 NeNeAr 0.8 -1\n"
        "fire_101* Moon 0.6 2\n"
        "### exptype ra junk\n"            # 'ra' is ambiguous (rawpath, ra_deg); 'junk' is not a tag
        "0035 ARC 1 2\n"
    )
    res = run_script(fs, str(script))
    # 'fire_101*' becomes the pattern 'fire_101*.fits': it matches fire_1010 but NOT the
    # zero-padded fire_0101 (same as IDL strmatch)
    assert [r.object for r in fs] == ["NeNeAr"] * 4 + ["", "Moon"]
    assert fs[0].slit == "0.8" and fs[5].obj_id == 2 and fs[0].obj_id == -1
    assert fs[0].exptype == "ARC"
    assert any("ambiguous" in e for e in res.errors) and any("'junk'" in e for e in res.errors)


def test_edit_script_arcs_keeps_arcfile_consistent(tmp_path):
    fs = _struct(tmp_path)
    (tmp_path / "fire_0099.fits").write_bytes(b"")
    script = tmp_path / "s.txt"
    script.write_text("### arcs\n35 0099\n### arcfile\n36 98\n### arcs\n37 0097\n")
    res = run_script(fs, str(script))
    assert (fs[0].arcs, fs[0].arcfile) == ("0099", "fire_0099.fits")
    assert (fs[1].arcs, fs[1].arcfile) == ("0098", "fire_0098.fits")
    assert fs[2].arcs == "" and any("does not exist" in e for e in res.errors)


def test_missing_script(tmp_path):
    res = run_script(_struct(tmp_path), str(tmp_path / "nope.txt"))
    assert res.errors and res.changes == 0
