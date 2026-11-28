"""Extraction regression against the IDL ``Final/f####.fits.gz`` and ``Object/Obj_####.fits`` (needs FIREHOSE_GOLDEN).

Stage isolation: inputs are IDL products only -- sciimg/sciivar/skyimage/piximg
from ``Final/`` ext 0-3, ``waveimg = 10**ArcImg``, the trace set of
``Flat/Orders_3010.fits`` and the object trace (``TRACE``) of the IDL Obj file;
the heliocentric velocity is IDL's ``HELIO`` keyword. For optimal extraction
ext 2 is IDL's sky *after* local-sky refinement (the global sky model is not
saved), so the first local-sky iteration and the S/N pre-pass start from a
slightly different sky; the mean profile FWHM that seeds the Gaussian widths is
therefore taken from IDL (``ave_fwhm``) and checked separately.

Cases: telluric HD33010 (1026, boxcar, all orders), faint z=6.6 quasar J1104+2134
(3050), bright J0439+1634 (1029) and the flux standard GD50 (1023, extracted
optimally in the Jan 2019 run). Optimal cases extract a few orders only (each
order takes ~10 s); full-frame numbers are in the stage report.
"""
import numpy as np
import pytest
from astropy.io import fits

from firehose_pyro.echelle import extract as ex
from firehose_pyro.echelle.traceset import tracesets_from_table
from firehose_pyro.validation.golden import golden_root

pytestmark = pytest.mark.golden


def _redux():
    root = golden_root()
    if root is None:
        return None
    for b in sorted(root.iterdir()):
        if (b / "redux" / "Final" / "f3050.fits.gz").is_file():
            return b / "redux"
    return None


REDUX = _redux()
needs_bundle = pytest.mark.skipif(REDUX is None, reason="no golden jan19 bundle (set FIREHOSE_GOLDEN)")

# frame: (arc frame, std, orders to extract (indices; None = all))
CASES = {
    "1026": ("1028", True, None),
    "3050": ("3050", False, [20, 9]),
    "1029": ("1029", False, [4, 15]),
    "1023": ("1023", False, [5]),
}
CASES["1023"] = ("1025", False, [5])
# Obj files of the frames later combined (1037-41, 2026-28, 2033-35, 2040-41, 30[23-52] science) were re-written
# after fire_echextobj with WAVE rounded to float32 (file dates Jan 9 vs Jan 8); FX/VAR are unchanged.
REWRITTEN = {"3050"}
# Orders where IDL fitted a non-parametric (B-spline) profile. With ext 2 (post-local-sky) as the input sky the
# iterative profile/sky fit converges to a slightly different profile (+1-2% flux, +2% variance; one order of
# 1029 is off by 60%). With the sky stage's global sky model as input instead, the same orders agree to <0.9%
# (see the stage report), so this is an input (stage-isolation) effect; bound kept explicit here.
BSPLINE_LOOSE = {("1029", 15): 0.03}


def _idl_ave_fwhm(idl):
    gs = [q for q in range(20) if idl["FWHMFIT"][q].std() < 1e-4]
    return float(np.median(idl["FWHM"][gs] / ex.SLITWIDTH_PIX[gs]))


_cache = {}


def _run(frame, fix_idl_bugs=False, orders=None):
    """IDL parity runs use ``fix_idl_bugs=False`` (the default port behaviour fixes PUNCHLIST 28)."""
    key = (frame, fix_idl_bugs, None if orders is None else tuple(orders))
    if key in _cache:
        return _cache[key]
    arc, std, case_orders = CASES[frame]
    orders = case_orders if orders is None else orders
    fin = ex.read_final(REDUX / "Final" / f"f{frame}.fits.gz")
    wave = np.power(np.float32(10), fits.getdata(REDUX / "Arcs" / f"ArcImg{arc}.fits.gz").astype(np.float32))
    ts = tuple(tracesets_from_table(fits.getdata(REDUX / "Flat" / "Orders_3010.fits", 1)))
    idl = ex.read_objstr(REDUX / "Object" / f"Obj_{frame}.fits")
    obj = ex.objstr_for_extraction(idl, aper=(20, 20) if std else (10, 10))
    hdr = fin["header"].copy()
    helio = float(hdr.pop("HELIO"))
    res = ex.fire_echextobj(fin["sciimg"], fin["sciivar"], hdr, fin["skyimage"], fin["piximg"], wave, ts, obj,
                            std=std, helio_kms=helio, ave_fwhm=None if std else _idl_ave_fwhm(idl), orders=orders,
                            progress=lambda m: None, fix_idl_bugs=fix_idl_bugs)
    _cache[key] = (res, idl, fin, orders if orders is not None else list(range(21)))
    return _cache[key]


def _order_stats(res, idl, q):
    a, b = res.objstr["FX"][q], idl["FX"][q]
    va, vb = res.objstr["VAR"][q], idl["VAR"][q]
    g = (va > 0) & (vb > 0) & (b != 0)
    dz = (a[g] - b[g]) / np.sqrt(vb[g])
    return dict(n=int(g.sum()), nmis=int(np.sum((va > 0) != (vb > 0))), ratio=float(np.median(a[g] / b[g]) - 1),
                dz50=float(np.median(np.abs(dz))), dz95=float(np.percentile(np.abs(dz), 95)),
                var=float(np.median(va[g] / vb[g]) - 1))


@needs_bundle
@pytest.mark.parametrize("frame", list(CASES))
def test_extracted_spectra(frame):
    res, idl, fin, orders = _run(frame)
    for q in orders:
        if frame in REWRITTEN:     # WAVE re-saved as float32 by a later IDL step: equal to float32 rounding
            np.testing.assert_allclose(res.objstr["WAVE"][q], idl["WAVE"][q], rtol=1.2e-7, atol=0)
        else:
            np.testing.assert_array_equal(res.objstr["WAVE"][q], idl["WAVE"][q])
        s = _order_stats(res, idl, q)
        print(frame, 31 - q, s)
        assert s["nmis"] <= 0.005 * s["n"]
        tol = BSPLINE_LOOSE.get((frame, q), 0.01)  # plan section 6: extracted flux within 1% (median per order)
        assert abs(s["ratio"]) < tol
        assert abs(s["var"]) < tol
        assert s["dz95"] < (0.25 if tol == 0.01 else 0.6)
        if CASES[frame][1]:                      # boxcar: exact up to float32 rounding
            np.testing.assert_array_equal(res.objstr["BOX_WV"][q], idl["BOX_WV"][q])
            np.testing.assert_allclose(res.objstr["APER"][q], idl["APER"][q], rtol=1e-5)
            np.testing.assert_allclose(res.objstr["GAUSS_SIG"][q], idl["GAUSS_SIG"][q], rtol=1e-4)
            assert s["dz95"] < 0.01
        np.testing.assert_allclose(res.objstr["FWHM"][q], idl["FWHM"][q], rtol=0.02 if tol == 0.01 else 0.05)


@needs_bundle
@pytest.mark.parametrize("frame", list(CASES))
def test_model_images(frame):
    res, idl, fin, orders = _run(frame)
    omask = ex.fire_ordermask(tuple(tracesets_from_table(fits.getdata(REDUX / "Flat" / "Orders_3010.fits", 1))),
                              fsr=True)
    sel = np.isin(omask, [31 - q for q in orders])
    for name in ("skyimage", "modelivar", "objimage", "outmask"):
        a, b = getattr(res, name)[sel], fin[name][sel]
        if CASES[frame][1]:
            np.testing.assert_array_equal(a, b)
            continue
        nz = b != 0
        rel = np.abs(a - b)[nz] / np.abs(b[nz])
        print(frame, name, "median rel", np.median(rel), "frac >1%", np.mean(rel > 0.01))
        if name == "outmask":
            assert np.mean(a != b) < 0.01
        elif name in ("objimage", "skyimage"):
            # sky and object models: compare in units of the pixel noise
            dz = np.abs(a - b) * np.sqrt(fin["modelivar"][sel])
            print(frame, name, "|delta|/sigma p50/p95", np.median(dz), np.percentile(dz, 95))
            assert np.percentile(dz, 95) < 0.2
        else:
            assert np.median(rel) < 2e-3


@needs_bundle
def test_ave_fwhm_prepass():
    """The S/N/FWHM pre-pass on IDL's (post-local-sky) sky image lands within 1.5% of IDL's mean FWHM."""
    res, idl, _, _ = _run("1026")      # boxcar: skyimage is the global sky, so this is exact stage isolation
    assert res.ave_fwhm == pytest.approx(_idl_ave_fwhm(idl), rel=1e-4)
    res, idl, _, _ = _run("3050")
    assert res.ave_fwhm == pytest.approx(_idl_ave_fwhm(idl), rel=0.015)


@needs_bundle
def test_default_fixes_extraction_bugs():
    """PUNCHLIST 28 (a, c, d): with the default ``fix_idl_bugs=True`` order 11 of the faint quasar keeps the
    measured FWHM instead of IDL's stale 16.45 px, Final ext 7 holds every extracted order's profile, and
    the spectra stay close to IDL in the orders the bugs don't touch."""
    orders = [20, 9, 15]                                   # order 11 extracted *before* others (S/N order)
    idl_res, idl, _, _ = _run("3050", fix_idl_bugs=False, orders=orders)
    res, _, _, _ = _run("3050", fix_idl_bugs=True, orders=orders)
    assert idl_res.objstr["FWHM"][20] == pytest.approx(16.45, abs=1e-3)      # IDL bug reproduced
    assert abs(res.objstr["FWHM"][20] - 16.45) > 1.0
    omask = ex.fire_ordermask(tuple(tracesets_from_table(fits.getdata(REDUX / "Flat" / "Orders_3010.fits", 1))),
                              fsr=True)
    for q in orders:
        assert np.any(res.prof_img[omask == 31 - q] != 0), q
    assert sum(np.any(idl_res.prof_img[omask == 31 - q] != 0) for q in orders) == 1
    for q in (9, 15):
        s = _order_stats(res, idl, q)
        print("fixed vs IDL", 31 - q, s)
        # PUNCHLIST 60 (e): fixed = IDL x rows-per-bin, a smooth ramp along the order (0.70-0.97 here:
        # the 12.5 km/s output bins are narrower than a detector row on average)
        a, b = res.objstr["FX"][q], idl["FX"][q]
        g = (res.objstr["VAR"][q] > 0) & (idl["VAR"][q] > 0) & (b != 0)
        i = np.flatnonzero(g)
        r = a[g] / b[g]
        ramp = np.polyval(np.polyfit(i, r, 2), i)
        print("  ramp", ramp.min(), ramp.max(), "scatter", np.median(np.abs(r / ramp - 1)))
        assert 0.5 < ramp.min() and ramp.max() < 1.3 and ramp.max() / ramp.min() > 1.15
        assert np.median(np.abs(r / ramp - 1)) < 0.05


@needs_bundle
def test_default_fixes_boxcar_weights():
    """PUNCHLIST 28b: the boxcar (telluric) extraction rebins the end-pixel-weighted flux by default, which
    lowers the flux slightly (fractional aperture ends) relative to IDL's unweighted sum."""
    res, idl, _, _ = _run("1026", fix_idl_bugs=True, orders=[5, 10])
    for q in (5, 10):
        s = _order_stats(res, idl, q)
        print("boxcar fixed vs IDL", 31 - q, s)
        assert -0.2 < s["ratio"] < 0.0


@needs_bundle
def test_helio_idl_mode_matches_header():
    """astropy reproduces IDL's HELIO keyword to <10 m/s in 'idl' mode; the corrected mode differs by <0.13 km/s."""
    worst_idl, worst_corr = 0.0, 0.0
    for f in sorted((REDUX / "Final").glob("f*.fits.gz"))[::3]:
        hdr = fits.getheader(f)
        v = float(hdr["HELIO"])
        worst_idl = max(worst_idl, abs(ex.helio_velocity(hdr, "idl") - v))
        worst_corr = max(worst_corr, abs(ex.helio_velocity(hdr, "correct") - v))
    print("helio |astropy - IDL| idl-mode", worst_idl, "correct-mode", worst_corr)
    assert worst_idl < 0.01
    assert worst_corr < 0.13


@needs_bundle
def test_live_plot_hook_events():
    """F1: the plot hook gets one 'profile' per order with S/N, one 'fwhm', and never changes the result."""
    fin = ex.read_final(REDUX / "Final" / "f1026.fits.gz")
    wave = np.power(np.float32(10), fits.getdata(REDUX / "Arcs" / "ArcImg1028.fits.gz").astype(np.float32))
    ts = tuple(tracesets_from_table(fits.getdata(REDUX / "Flat" / "Orders_3010.fits", 1)))
    obj = ex.objstr_for_extraction(ex.read_objstr(REDUX / "Object" / "Obj_1026.fits"), aper=(20, 20))
    hdr = fin["header"].copy()
    helio = float(hdr.pop("HELIO"))
    events = []

    def hook(ev, p):
        events.append((ev, p))
        if len(events) == 3:
            raise RuntimeError("a broken plot hook must not stop the extraction")
    res = ex.fire_echextobj(fin["sciimg"], fin["sciivar"], hdr, fin["skyimage"], fin["piximg"], wave, ts, obj,
                            std=True, helio_kms=helio, progress=lambda m: None, plot=hook)
    prof = [p for e, p in events if e == "profile"]
    fw = [p for e, p in events if e == "fwhm"]
    assert len(prof) >= 15 and len(fw) == 1
    assert {"xx", "yy", "xbin", "ybin", "gfit", "fwhm_arcsec", "order"} <= set(prof[0])
    assert np.allclose(fw[0]["fwhm"], res.ordr_fwhm[:, 0]) and fw[0]["measured"] == pytest.approx(res.ave_fwhm)
    ref = _run("1026", fix_idl_bugs=True)[0]
    np.testing.assert_array_equal(res.objstr["FX"], ref.objstr["FX"])
