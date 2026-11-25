"""Phase 1 regression against golden IDL bundles (skipped unless FIREHOSE_GOLDEN is set).

For each bundle ``<FIREHOSE_GOLDEN>/<night>/`` with ``redux/firestrct.fits`` and ``raw/``:
1. The IDL-written firestrct loads, and survives a Python write/read unchanged.
2. Rebuilding from ``raw/`` with ``build_firestrct`` reproduces the IDL
   classification and calibration matching.

Differences in (2) can be legitimate: the user may have edited the structure
in the GUI or with a script after generating it, or a documented deviation may
apply (mkstrct.py docstring). Known hand edits go in ``<bundle>/edits.txt``, a
standard FIREHOSE edit script (``firestrct_script.txt`` format) that is applied
to the Python rebuild before comparing. The failure message lists every
remaining differing field per frame, for review.
"""
import math
import os
from pathlib import Path

import pytest

from firehose_pyro.io.edit_script import run_script
from firehose_pyro.io.firestrct import FIELD_NAMES, FireStruct
from firehose_pyro.io.mkstrct import build_firestrct, list_flat_products
from firehose_pyro.validation.golden import golden_root

COMPARE = ["exptype", "object", "slit", "exptime", "airmass", "jd", "ra_deg", "dec_deg", "obj_id",
           "arcfile", "arcs", "tfiles", "tarcs", "pixflatfile", "illumflatfile", "orderfile",
           "ordr_str_file", "oh_cal", "posslit", "run", "objstrfile", "tellname"]


def _bundles():
    root = golden_root()
    if root is None:
        return []
    return sorted(p for p in root.iterdir() if (p / "redux" / "firestrct.fits").is_file())


pytestmark = [pytest.mark.golden,
              pytest.mark.skipif(not _bundles(), reason="no golden bundles (set FIREHOSE_GOLDEN)")]


def _same(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        try:
            a, b = float(a), float(b)
        except ValueError:
            return False
        return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-6)
    return str(a).strip() == str(b).strip()


@pytest.mark.parametrize("bundle", _bundles(), ids=lambda p: p.name)
def test_idl_firestrct_roundtrip(bundle, tmp_path):
    fs = FireStruct.read(bundle / "redux" / "firestrct.fits")
    assert len(fs) > 0
    fs.write(tmp_path / "rt.fits")
    back = FireStruct.read(tmp_path / "rt.fits")
    for a, b in zip(fs, back, strict=True):
        for n in FIELD_NAMES:
            if n != "hdr":
                assert _same(getattr(a, n), getattr(b, n)), (a.fitsfile, n)
        assert (a.hdr is None) == (b.hdr is None)


@pytest.mark.parametrize("bundle", _bundles(), ids=lambda p: p.name)
def test_rebuild_matches_idl(bundle, monkeypatch):
    idl = {r.fitsfile: r for r in FireStruct.read(bundle / "redux" / "firestrct.fits")}
    redux = bundle / "redux"
    monkeypatch.chdir(redux)                          # relative product names resolve as in IDL
    flats = list_flat_products(".")
    flats = {k: [os.path.relpath(p, ".") for p in v] for k, v in flats.items()}
    py = build_firestrct(str(bundle / "raw"), **flats)
    edits = bundle / "edits.txt"
    if edits.is_file():                               # hand edits the user made to the IDL structure
        res = run_script(py, str(edits), rawpath=str(bundle / "raw") + "/")
        assert not res.errors, res.errors
    diffs = []
    for r in py:
        ref = idl.get(r.fitsfile)
        if ref is None:
            diffs.append(f"{r.fitsfile}: not in IDL firestrct")
            continue
        for n in COMPARE:
            a, b = getattr(r, n), getattr(ref, n)
            if n.endswith("file") and Path(str(a)).name == Path(str(b)).name:
                continue                              # same product, different path prefix
            if not _same(a, b):
                diffs.append(f"{r.fitsfile}.{n}: python={a!r} idl={b!r}")
    assert not diffs, "differences vs IDL firestrct:\n" + "\n".join(diffs)
