"""End-to-end ``fire_pipe`` regression against the IDL ``Final/`` and ``Object/`` products (needs FIREHOSE_GOLDEN).

Stage isolation: the reduction directory is seeded with the IDL calibrations only --
``Flat/Orders_3010.fits``, ``Pixflat_3004to3011``, ``Illumflat_0.60_3014to3020`` and the IDL
``Arcs/ArcImg*.fits.gz`` wavelength images -- so the driver runs ``fire_proc``, the per-exposure
tilts, sky model, object finding and extraction itself, and differences are attributable to
the driver and the Phase 3 stages, not to the calibrations. Settings: ``PipelinePrefs.idl2019()``.

Cases (each one ``fire_pipe`` call, science frame plus its two tellurics):

* 3050, J1104+2134 (faint z=6.6 quasar, 1807 s, OH-calibrated), tellurics 3054/3055 (HD109055);
* 1023, GD50 (flux standard, 30 s, ThAr-calibrated with ``fire_thar_tweak``, optimally
  extracted in 2019), tellurics 1026/1027 (HD33010).

Measured (Nov 2026; flux ratio = median FX_ours/FX_IDL per order over > 3 sigma pixels):

* ``Final`` ext 0 (sciimg) bit-exact, ext 1 to float32 rounding, for all six frames.
* Tellurics (ThAr tilts, boxcar): per-order flux and variance ratios 1 +- 1e-4; |dFX|/sigma
  median <= 0.12, p95 <= 0.95 (sky b-spline knife edges, see ``test_golden_sky``); piximg
  p95 <= 0.09 pix.
* 3050: flux ratio 0.995-1.007 in every order, variance ratio 1.0000-1.0005; |dFX|/sigma
  median <= 0.11 except order 11 (0.26), p95 <= 0.72 except order 11 (3.4). The per-exposure
  OH tilt map differs from IDL's by up to 0.6 pix p95 in a few orders (punch list 31), which
  feeds the sky model and is the main source of the residuals.
* 1023 (GD50, ThAr tilts): flux ratio 0.997-1.002, variance ratio 1.0000-1.0001,
  |dFX|/sigma median <= 0.05, p95 <= 0.23; piximg p95 <= 0.044 pix.
* HELIO keyword (``helio_mode='idl'``) within 7 m/s of IDL.
* Run time ~4 min per case (optimal extraction of 21 orders dominates).
"""
import shutil

import numpy as np
import pytest
from astropy.io import fits

from firehose_pyro.echelle.extract import read_final
from firehose_pyro.echelle.ordermask import slits2mask
from firehose_pyro.echelle.pipeline import FirePipe, PipelinePrefs
from firehose_pyro.echelle.traceset import read_orders
from firehose_pyro.io.firestrct import read_firestrct
from firehose_pyro.validation import pipeline_golden as PG
from firehose_pyro.validation.golden import golden_root

pytestmark = pytest.mark.golden


def _bundle():
    root = golden_root()
    if root is None:
        return None
    b = root / "jan19"
    return b if (b / "redux" / "Final" / "f3050.fits.gz").is_file() and (b / "raw").exists() else None


BUNDLE = _bundle()
needs_bundle = pytest.mark.skipif(BUNDLE is None, reason="no golden jan19 bundle (set FIREHOSE_GOLDEN)")

CASES = {"3050": ("3050", ["3054", "3055"], "3056"), "1023": ("1025", ["1026", "1027"], "1028")}
FLATS = ("Orders_3010.fits", "Pixflat_3004to3011.fits", "Illumflat_0.60_3014to3020.fits", "OStr_fire_3010.fits")
_runs = {}


def _run(tmp_path_factory, frame):
    if frame in _runs:
        return _runs[frame]
    arc, tells, tarc = CASES[frame]
    red = tmp_path_factory.mktemp(f"pipe{frame}")
    (red / "Flat").mkdir()
    (red / "Arcs").mkdir()
    for f in FLATS:
        shutil.copyfile(BUNDLE / "redux" / "Flat" / f, red / "Flat" / f)
    for a in (arc, tarc):
        shutil.copyfile(BUNDLE / "redux" / "Arcs" / f"ArcImg{a}.fits.gz", red / "Arcs" / f"ArcImg{a}.fits.gz")
    fs = read_firestrct(str(BUNDLE / "redux" / "firestrct.fits"))
    res = FirePipe(fs, red, rawdir=BUNDLE / "raw", prefs=PipelinePrefs.idl2019(raise_errors=True)).run(frames=[frame])
    _runs[frame] = (red, fs, res)
    return _runs[frame]


@pytest.fixture(scope="module")
def omask():
    return read_orders(BUNDLE / "redux" / "Flat" / "Orders_3010.fits")


@needs_bundle
@pytest.mark.parametrize("frame", list(CASES))
def test_products_and_struct(tmp_path_factory, frame):
    red, fs, res = _run(tmp_path_factory, frame)
    arc, tells, _ = CASES[frame]
    assert [(e.kind, e.frame, e.status) for e in res.exposures] == \
        [("science", frame, "done")] + [("telluric", t, "done") for t in tells]
    for fr in [frame] + tells:
        assert (red / "Final" / f"f{fr}.fits.gz").is_file() and (red / "Object" / f"Obj_{fr}.fits").is_file()
    rec = fs[fs.find(f"fire_{frame}.fits")[0]]
    assert rec.objstrfile == f"Object/Obj_{frame}.fits" and rec.echextfile == f"Final/f{frame}.fits"
    assert rec.arcimgfits == f"Arcs/ArcImg{arc}.fits.gz"


def _final_checks(red, fr, omask, piximg_p95):
    ours, idl = read_final(red / "Final" / f"f{fr}.fits.gz"), read_final(BUNDLE / "redux" / "Final" / f"f{fr}.fits.gz")
    np.testing.assert_array_equal(ours["sciimg"], idl["sciimg"])
    np.testing.assert_allclose(ours["sciivar"], idl["sciivar"], rtol=1e-6, atol=0)
    assert abs(float(ours["header"]["HELIO"]) - float(idl["header"]["HELIO"])) < 0.01
    sm = slits2mask(omask[1])
    worst = 0.0
    for s in range(1, 22):
        m = (sm == s) & (idl["sciivar"] > 0)
        worst = max(worst, float(np.percentile(np.abs(ours["piximg"][m] - idl["piximg"][m]), 95)))
    print(fr, "piximg worst per-order p95", worst)
    assert worst < piximg_p95


@needs_bundle
@pytest.mark.parametrize("frame", list(CASES))
def test_tellurics(tmp_path_factory, omask, frame):
    red, _, _ = _run(tmp_path_factory, frame)
    for fr in CASES[frame][1]:
        _final_checks(red, fr, omask, 0.1)
        stats = PG.compare_obj(red / "Object" / f"Obj_{fr}.fits", BUNDLE / "redux" / "Object" / f"Obj_{fr}.fits")
        print(PG.format_table(fr, stats))
        for s in stats:
            assert abs(s.flux_ratio - 1) < 1e-3 and abs(s.var_ratio - 1) < 1e-3, s
            assert s.dz50 < 0.2 and s.dz95 < 1.2, s


@needs_bundle
@pytest.mark.parametrize("frame", list(CASES))
def test_science(tmp_path_factory, omask, frame):
    red, _, _ = _run(tmp_path_factory, frame)
    _final_checks(red, frame, omask, 0.7 if frame == "3050" else 0.1)
    stats = PG.compare_obj(red / "Object" / f"Obj_{frame}.fits", BUNDLE / "redux" / "Object" / f"Obj_{frame}.fits")
    print(PG.format_table(frame, stats))
    a = fits.getdata(red / "Object" / f"Obj_{frame}.fits", 1)
    b = fits.getdata(BUNDLE / "redux" / "Object" / f"Obj_{frame}.fits", 1)
    np.testing.assert_allclose(a["WAVE"], b["WAVE"], rtol=2e-7, atol=0)
    for s in stats:
        assert abs(s.flux_ratio - 1) < 0.01, s          # plan section 6: extracted flux within 1% per order
        assert abs(s.var_ratio - 1) < 0.01, s
        if s.order != 11:                                # order 11: few lines, extrapolated tilts (punch list 8)
            assert s.dz50 < 0.2 and s.dz95 < 1.0, s
        else:
            assert s.dz50 < 0.4 and s.dz95 < 4.0, s
