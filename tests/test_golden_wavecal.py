"""Wavelength calibration regression against IDL ``Arcs/`` products (skipped unless FIREHOSE_GOLDEN is set).

Inputs (stage isolation): ``Arc####.fits`` (fire_proc output), the order trace
set of ``Flat/Orders_3010.fits`` (the order file the Jan 2019 reduction used for
all nights), and ``piximg`` recovered from the IDL ``ArcImg`` through the IDL
fits (see ``firehose_pyro.validation.wavecal_golden``). References:
``Arc_sol_####.fits.idl`` and ``ArcImg####.fits.gz``.

Cases: 1028 (ThAr, telluric arc), 3056 (ThAr), 3023 (OH, science frame),
1025 (ThAr + ``fire_thar_tweak`` with science frame 1023, ``OHCORR`` set).
"""
import numpy as np
import pytest
from astropy.io import fits

from firehose_pyro.echelle import wavecal as wc
from firehose_pyro.echelle.arcfit import x_calcfit
from firehose_pyro.validation.golden import golden_root

pytestmark = pytest.mark.golden

CASES = [("1028", "ThAr", None), ("3056", "ThAr", None), ("3023", "OH", None), ("1025", "ThAr", "1023")]
ORDERS = 31 - np.arange(21)


def _bundle():
    root = golden_root()
    if root is None:
        return None
    for b in sorted(root.iterdir()):
        if (b / "redux" / "Arcs" / "Arc_sol_1028.fits.idl").is_file():
            return b
    return None


BUNDLE = _bundle()
needs_bundle = pytest.mark.skipif(BUNDLE is None, reason="no golden jan19 bundle (set FIREHOSE_GOLDEN)")


@pytest.fixture(scope="module")
def loaded():
    from firehose_pyro.validation.wavecal_golden import load_golden_arc
    cache = {}

    def get(name):
        if name not in cache:
            cache[name] = load_golden_arc(BUNDLE / "redux", name)
        return cache[name]
    return get


def _lines_equal(a: wc.ArcSolution, b: wc.ArcSolution, i: int) -> bool:
    return np.array_equal(a.lines(i)[1], b.lines(i)[1])


@needs_bundle
def test_ordermask_matches_idl_footprint(loaded):
    g = loaded("1028")
    # fire_ordermask(tset_slits) reproduces the ArcImg footprint up to edge rounding of a few pixels
    assert np.count_nonzero((g.orderimg > 0) != (g.idl_logwave != 0)) <= 5


@needs_bundle
@pytest.mark.parametrize("name,lamp,sci", CASES, ids=[c[0] for c in CASES])
def test_line_id_and_fit_exact_given_idl_spectra(loaded, name, lamp, sci):
    """With IDL's own sv_aspec, line identification and fits reproduce Arc_sol exactly."""
    g = loaded(name)
    sol = wc.fit_pix_arc(g.arcimg, g.piximg, g.orderimg, ORDERS, lamp=lamp, sv_aspec=g.idl_sol.sv_aspec)
    for i in range(21):
        assert _lines_equal(sol, g.idl_sol, i), f"order {ORDERS[i]}"
        np.testing.assert_allclose(sol.lines(i)[0], g.idl_sol.lines(i)[0], atol=1e-4)
        f, fi = sol.fits[i], g.idl_sol.fits[i]
        assert f.nord == fi.nord and f.func == fi.func
        np.testing.assert_allclose(f.nrm, fi.nrm, rtol=1e-7)
        np.testing.assert_allclose(f.ffit, fi.ffit, rtol=1e-6, atol=1e-8)
        assert f.rms == pytest.approx(fi.rms, rel=1e-4, abs=1e-8)


@needs_bundle
@pytest.mark.parametrize("name,lamp,sci", CASES, ids=[c[0] for c in CASES])
def test_end_to_end_matches_idl(loaded, name, lamp, sci):
    """From the Arc frame: spectra, line IDs, fits (Arc_sol) and wavelength image (ArcImg)."""
    from firehose_pyro.echelle.proc import proc
    from firehose_pyro.validation.wavecal_golden import velocity_stats

    g = loaded(name)
    img, sol = wc.fire_arc2(g.arcimg, g.piximg, g.orderimg, ORDERS, lamp)

    # (a) spectra and solution
    peak = np.percentile(np.abs(g.idl_sol.sv_aspec[:21]), 99)
    assert np.median(np.abs(sol.sv_aspec[:21] - g.idl_sol.sv_aspec[:21])) < 1e-3 * peak
    same = [_lines_equal(sol, g.idl_sol, i) for i in range(21)]
    assert sum(same) >= 20, f"line sets differ in orders {ORDERS[~np.array(same)]}"
    grid = np.arange(2048.0)
    for i in range(21):
        if same[i]:
            assert np.max(np.abs(sol.lines(i)[0] - g.idl_sol.lines(i)[0])) < 0.05
        assert sol.fits[i].rms == pytest.approx(g.idl_sol.fits[i].rms, rel=0.2, abs=0.005)
        dv = np.abs(x_calcfit(grid, sol.fits[i]) / x_calcfit(grid, g.idl_sol.fits[i]) - 1) * wc.C_KMS
        assert np.median(dv) < 0.5, f"order {ORDERS[i]}"

    # (b) wavelength image (after the OH tweak for science ThAr frames)
    idl = g.idl_logwave
    if sci is not None:
        sky = proc(str(BUNDLE / "raw" / f"fire_{sci}.fits")).flux
        omask = fits.getdata(BUNDLE / "redux" / "Flat" / "Orders_3010.fits", 0)
        tw = wc.thar_tweak(img, sky, omask)
        assert tw.medshift == pytest.approx(g.ohcorr, abs=0.01)          # km/s
        img = tw.logwave
    fp = g.orderimg > 0
    stats = velocity_stats(np.where(fp, img, 0), np.where(fp, idl, 0), g.orderimg)
    assert len(stats) == 21
    for o, (med, p95, mx) in stats.items():
        rms_kms = g.idl_sol.fits[31 - o].rms / 10 ** np.median(idl[g.orderimg == o]) * wc.C_KMS
        assert med < 0.05, f"order {o}: median |dv| {med:.3f} km/s"
        assert p95 < min(1.0, 0.5 * rms_kms + 0.35), f"order {o}: p95 |dv| {p95:.3f} km/s (rms {rms_kms:.2f})"
        assert mx < 2.0, f"order {o}: max |dv| {mx:.3f} km/s"
