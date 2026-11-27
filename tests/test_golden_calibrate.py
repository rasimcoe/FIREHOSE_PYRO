"""End-to-end calibration of night 3 (Jan 2019) from raw frames, compared with the IDL products.

``calibrate_night`` runs trace -> tilts -> flats (incl. the Orders tweak rewrite) -> 18
wavelength solutions (13 science frames on their own OH lines, 5 telluric ThAr arcs) with the
2019 settings (archive shift 'auto' -> 44, tweak threshold 0.8, OH_CAL from the FireStruct).
The measured numbers are printed (``pytest -s``) next to the stage-isolated ones.

Products that stay within their stage tolerance end to end: OStr/Orders (trace + tweak
rewrite), Illumflat. Where errors compound, the asserted bounds are the measured end-to-end
ones (regression guards), not the stage tolerances, and the reason is stated:

* ``piximg_flats``: our traced edges differ from IDL's by <= 0.01 pix, which flips the tilt
  solution of orders 14 and 15 (p95 0.52 pix, 30% of their pixels > 0.2 pix; order 16 median
  0.013 pix; the stage-isolated run, on IDL's edges, gives p95 <= 0.01). Other orders: as isolated.
* ``Pixflat``: follows the piximg (orders 14/15 median 2.6e-4/1.4e-4, p95 3.5e-3/1.8e-3;
  other orders median <= 1e-4 vs <= 1e-5 isolated).
* ``ArcImg``: ``fire_arc2`` builds its piximg with ``fire_makescipix`` on the arc frame
  itself. On ThAr arcs our piximg is within 0.01-0.02 pix (p95) of IDL's, on OH science
  frames only within 0.1-0.5 pix (tilt-surface and tweak terms differ by up to 0.7 pix at the
  order corners), and line identification amplifies that: the bulk of each image agrees to a
  float32 ulp (median over orders <= 0.33 km/s), but 4-6 orders per ThAr arc and 8-18 per OH
  frame have p95 > 1 km/s (worst orders 10-160 km/s, a different line set). The
  stage-isolated test (IDL piximg) has at most one such order per arc.

Takes ~7 minutes. ``FIREHOSE_E2E_DIR=<dir>`` reuses an existing output directory
(e.g. ``~/DATA/FIRE/jan19_pyro/work/integrate/e2e_night3``) instead of re-running.
"""
import os
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from firehose_pyro.echelle.calibrate import calibrate_night
from firehose_pyro.echelle.ordermask import ordermask
from firehose_pyro.echelle.traceset import SlitSet
from firehose_pyro.validation import calibrate_golden as cg
from firehose_pyro.validation.golden import golden_root

pytestmark = pytest.mark.golden


def _bundle():
    root = golden_root()
    if root is None:
        return None
    b = root / "jan19"
    return b if (b / "redux" / "Flat" / "Orders_3010.fits").is_file() and (b / "raw").is_dir() else None


BUNDLE = _bundle()
skip = pytest.mark.skipif(BUNDLE is None, reason="no jan19 golden bundle (set FIREHOSE_GOLDEN)")
OH_ARCS = ["3023", "3024", "3025", "3030", "3031", "3032", "3037", "3038", "3043", "3044", "3045", "3050",
           "3051", "3052"]
THAR_ARCS = ["3029", "3036", "3042", "3049", "3056"]


@pytest.fixture(scope="module")
def night3(tmp_path_factory):
    reuse = os.environ.get("FIREHOSE_E2E_DIR")
    if reuse and (Path(reuse) / "Arcs" / "ArcImg3056.fits.gz").exists():
        return Path(reuse)
    out = Path(reuse) if reuse else tmp_path_factory.mktemp("e2e_night3")
    calibrate_night(BUNDLE / "redux" / "firestrct.fits", BUNDLE / "raw", out, "fire_3010.fits", "fire_3002.fits",
                    archive_shift="auto", tweak_level=0.8, oh_from_struct=True, fix_idl_bugs=False,
                    row_cuts="idl")
    return out


@skip
def test_e2e_orders(night3):
    flat = BUNDLE / "redux" / "Flat"
    st = cg.ostr_stats(night3 / "Flat" / "OStr_fire_3010.fits", flat / "OStr_fire_3010.fits")
    worst = max(max(v) for v in st.values())
    print(f"\nOStr edge RMS: worst order {worst:.4f} pix")
    assert worst < 0.05                                       # stage tolerance (RMS_TOL)
    o = cg.orders_stats(night3 / "Flat" / "Orders_3010.fits", flat / "Orders_3010.fits")
    print(f"Orders_3010 (tweaked): {o}")
    assert o["edge_rms_left"] < 0.05 and o["edge_rms_right"] < 0.05
    assert o["mask_pixels_differ"] <= 500                     # stage tolerance (MASK_DIFF_MAX)


@skip
def test_e2e_piximg_flats(night3):
    """Stage tolerance, except up to three orders whose tilt solution flips (14-16 on night 3)."""
    flat = BUNDLE / "redux" / "Flat"
    mine = fits.getdata(night3 / "Flat" / "piximg_flats_3004to3011.fits")
    gold = fits.getdata(flat / "piximg_flats_3004to3011.fits")
    om = ordermask(SlitSet.from_ostr(flat / "OStr_fire_3010.fits"))   # pre-tweak padded edges (order labels)
    st = cg.piximg_stats(mine, gold, om)
    print("\npiximg_flats: " + "; ".join(f"{o}: {v[0]:+.4f}/{v[1]:.4f}" for o, v in st.items()))
    off = [o for o in range(12, 32) if st[o][1] > 0.05 or abs(st[o][0]) >= 0.01]
    print(f"orders 12-31 outside 0.01 (median) / 0.05 (p95) pix: {off}")
    assert len(off) <= 3                         # stage: at most one tweak-unstable order
    for o, (med, p95, _) in st.items():
        if o >= 12 and o not in off:
            assert abs(med) < 0.01 and p95 < 0.05, (o, med, p95)
        else:
            assert abs(med) < 0.03 and p95 < 0.6, (o, med, p95)


@skip
@pytest.mark.parametrize("prod,med_tol,p95_tol", [("Illumflat_0.60_3014to3020", 5e-4, 2e-3),     # stage tol
                                                  ("Pixflat_3004to3011", 5e-4, 5e-3)])  # e2e; stage 1e-5, 5e-4
def test_e2e_flats(night3, prod, med_tol, p95_tol):
    mine = fits.getdata(night3 / "Flat" / f"{prod}.fits")
    gold = fits.getdata(BUNDLE / "redux" / "Flat" / f"{prod}.fits")
    # fire_makeflat's final mask: pre-tweak edges trimmed by one pixel, /FSR
    pre = SlitSet.from_ostr(BUNDLE / "redux" / "Flat" / "OStr_fire_3010.fits")
    om = ordermask(pre.shifted(1.0, -1.0), fsr=True, archive_shift=44)
    st = cg.flat_stats(mine, gold, om)
    wmed, wp95 = max(v[1] for v in st.values()), max(v[2] for v in st.values())
    print(f"\n{prod}: worst order median {wmed:.2e}, worst p95 {wp95:.2e}")
    for o, (_, med, p95, _) in st.items():
        assert med < med_tol and p95 < p95_tol, (o, med, p95)


@skip
@pytest.mark.parametrize("name", OH_ARCS + THAR_ARCS)
def test_e2e_arcs(night3, name):
    """Measured end-to-end bounds (see module docstring); the stage verdict is printed."""
    a = cg.arc_stats(night3, BUNDLE / "redux", name, BUNDLE / "redux" / "Flat" / "Orders_3010.fits")
    st, same = a["stats"], a["same"]
    assert len(st) == 21
    meds = np.array([v[0] for v in st.values()])
    p95 = np.array([v[1] for v in st.values()])
    stage_exc = [o for o, (med, q, mx) in st.items() if med > 0.05 or q > 0.5 or mx > 1.0]
    worst = max(st.items(), key=lambda kv: kv[1][1])
    print(f"\nArcImg{name}: median of order medians {np.median(meds):.2f} km/s; orders with p95 > 1 km/s: "
          f"{int((p95 > 1).sum())}; worst order {worst[0]} p95 {worst[1][1]:.1f} km/s; line sets differ in "
          f"{21 - sum(same)} orders; stage tolerance {'met' if len(stage_exc) <= 1 else 'NOT met'}")
    assert np.median(meds) < 0.5
    if name in THAR_ARCS:
        assert (p95 > 1).sum() <= 7 and 21 - sum(same) <= 4
    else:
        assert (p95 > 1).sum() <= 19
