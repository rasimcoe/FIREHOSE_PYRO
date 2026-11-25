"""Unit tests for the wavelength-calibration port on synthetic data."""
import numpy as np
import pytest

from firehose_pyro.echelle import arcfit as af
from firehose_pyro.echelle import wavecal as wc
from firehose_pyro.paths import data_path

ORDERS = 31 - np.arange(21)


# --------------------------------------------------------------------------- primitives
def test_centspln_symmetric_peak():
    x = np.arange(100, 110)
    for c in (104.0, 104.3, 105.7):
        y = 1000 * np.exp(-0.5 * ((x - c) / 1.3) ** 2) + 5
        assert af.centspln(x, y) == pytest.approx(c, abs=0.01)


def test_centspln_edge_and_failure():
    x = np.arange(10)
    assert af.centspln(x, np.arange(10.0)) == 9          # max at edge -> xval[imx]
    assert af.centspln(x, -np.ones(10)) == -1             # negative peak -> fail


def test_x_calcfit_cheby_matches_numpy():
    f = af.FitStr(func="CHEBY", nord=4, nrm=np.array([1000.0, 2000.0]), ffit=np.array([1e4, 300.0, -5.0, 0.3]))
    x = np.linspace(0, 2047, 50)
    ref = np.polynomial.chebyshev.chebval(2 * (x - 1000) / 2000, f.ffit)
    np.testing.assert_allclose(af.x_calcfit(x, f), ref, rtol=1e-14)
    assert af.x_calcfit(x.astype(np.float32), f).dtype == np.float32


def test_x_fitrej_rejects_outlier_and_reports_rms():
    rng = np.random.default_rng(0)
    x = np.linspace(10, 2000, 30).astype(np.float32)
    y = 9000 + 0.5 * x + 1e-5 * x**2 + rng.normal(0, 0.01, x.size)
    y[7] += 5.0
    fs = af.FitStr(func="CHEBY", nord=3, lsig=2.5, hsig=2.5, niter=3, minpt=5, maxrej=10, flg_rej=1)
    r = af.x_fitrej(x, y, fs)
    assert 7 in r.rejpt and 7 not in r.gdpt
    assert r.fitstr.rms < 0.05
    # nrm is computed in float32 for float32 input, as in IDL
    assert r.fitstr.nrm[0] == np.float32(0.5) * (x.min() + x.max())


def test_djs_reject_maxrej_keeps_worst():
    y = np.zeros(20)
    y[[3, 5, 9]] = [10.0, 30.0, 20.0]
    mask, qdone = af.djs_reject(y, np.zeros(20), upper=2, lower=2, maxrej=2, sticky=True)
    assert not qdone
    assert set(np.nonzero(~mask)[0]) == {5, 9}


def test_c_correlate_and_gaussfit_recover_lag():
    x = np.arange(400.0)
    a = np.exp(-0.5 * ((x - 200) / 3) ** 2)
    b = np.exp(-0.5 * ((x - 207.4) / 3) ** 2)
    lags = np.arange(-30, 30)
    cc = af.c_correlate(a, b, lags)
    p = af.gaussfit(lags, cc, estimates=[1.0, lags[np.argmax(cc)], 3.0])
    assert p[1] == pytest.approx(7.4, abs=0.02)
    assert af.gaussfit(lags, cc)[1] == pytest.approx(7.4, abs=0.02)   # IDL-style estimates


def test_idl_helpers():
    a = np.array([1.0, 9.0, 2.0, 3.0, 8.0])
    np.testing.assert_array_equal(af.median3(a), [1.0, 2.0, 3.0, 3.0, 8.0])
    np.testing.assert_allclose(af.idl_smooth(np.arange(7.0) ** 2, 3), [0, 5 / 3, 14 / 3, 29 / 3, 50 / 3, 77 / 3, 36])
    assert af.idl_median([1, 2, 3, 4]) == 3


def test_bspline_bkpts_and_fit():
    x = np.linspace(3.2, 50.7, 2000).astype(np.float32)
    full = af.bspline_bkpts(x, 0.5)
    assert full.size == int((x.max() - x.min()) / 0.5) + 1 + 6
    assert full[3] == x.min() and full[-4] == np.float32(full[-4])
    y = np.sin(x / 3.0)
    s = af.bspline_iterfit(x, y, bkspace=0.5)
    np.testing.assert_allclose(s.value(np.array([10.0, 20.0])), np.sin(np.array([10.0, 20.0]) / 3), atol=1e-4)


# --------------------------------------------------------------------------- synthetic echelle
def _synthetic_orderimg(ncol=12):
    """Vertical order bands, 12 columns wide, with the fire_ordermask blue-end blanking."""
    om = np.zeros((2048, 21 * (ncol + 4)), dtype=np.int32)
    for i, o in enumerate(ORDERS):
        om[:, i * (ncol + 4) + 2:i * (ncol + 4) + 2 + ncol] = o
    y = np.arange(2048)[:, None]
    om[(om == 31) & (y <= 660)] = 0
    om[(om == 30) & (y <= 317)] = 0
    om[(om == 29) & (y <= 49)] = 0
    return om


def _synthetic_piximg(om):
    rows = np.broadcast_to(np.arange(2048.0)[:, None], om.shape)
    cols = np.broadcast_to(np.arange(om.shape[1], dtype=float)[None, :], om.shape)
    xc = cols - 8 - 16 * np.floor(cols / 16)            # column offset from the band center
    return rows + 0.15 * xc                              # small tilt


def _synthetic_arc(om, pix, guess, shift, fwhm=3.0):
    img = np.zeros(om.shape, dtype=np.float32) + 5
    sig = fwhm / 2.355
    for i, o in enumerate(ORDERS):
        m = om == o
        lp, _ = guess.lines(i)
        prof = np.zeros(m.sum())
        for k, p in enumerate(lp):
            prof += (2000 + 300 * k) * np.exp(-0.5 * ((pix[m] - (p + shift)) / sig) ** 2)
        img[m] += prof.astype(np.float32)
    return img


@pytest.fixture(scope="module")
def synth():
    guess = wc.read_arc_solution(data_path(wc.GUESS_FILES["THAR"]))
    om = _synthetic_orderimg()
    pix = _synthetic_piximg(om)
    arc = _synthetic_arc(om, pix, guess, shift=3.0)
    return guess, om, pix, arc


def test_read_packaged_guess():
    g = wc.read_arc_solution(data_path("arcs/OH_guess_v5.fits"))
    assert list(g.guess_ordr) == list(ORDERS)
    assert g.sv_aspec.shape == (50, 2048)
    assert g.fits[0].func == "CHEBY" and g.fits[0].valid and not g.fits[21].valid


def test_fit_pix_arc_recovers_shifted_template(synth):
    guess, om, pix, arc = synth
    sol = wc.fit_pix_arc(arc, pix, om, ORDERS, lamp="ThAr")
    assert sol.applied_shift == pytest.approx(3.0, abs=0.1)
    for i in range(21):
        tp, tw = guess.lines(i)
        if len(tp) < 3:
            continue
        p, w = sol.lines(i)
        assert len(p) >= len(tp) - 1
        # every identified line sits at template pixel + 3
        ref = dict(zip(tw, tp, strict=False))
        np.testing.assert_allclose([pp - ref[ww] for pp, ww in zip(p, w, strict=True)], 3.0, atol=0.1)


def test_wavelength_image_and_roundtrip(tmp_path, synth):
    guess, om, pix, arc = synth
    img = wc.wavelength_image(pix, om, guess)
    assert img.dtype == np.float32 and np.all(img[om == 0] == 0)
    i, o = 10, ORDERS[10]
    m = om == o
    np.testing.assert_allclose(10.0 ** img[m], af.x_calcfit(pix[m], guess.fits[i]), rtol=1e-6)
    guess.write(tmp_path / "sol.fits")
    back = wc.read_arc_solution(tmp_path / "sol.fits")
    np.testing.assert_array_equal(back.sv_pix, guess.sv_pix)
    np.testing.assert_array_equal(back.fits[i].ffit, guess.fits[i].ffit)


def test_interactive_callback_replaces_fit(synth):
    guess, om, pix, arc = synth
    seen = []

    def cb(order, spec, lpix, lwave, fit):
        seen.append(order)
        return (lpix[:3], lwave[:3], fit) if order == 20 else None

    sol = wc.fit_pix_arc(arc, pix, om, ORDERS, lamp="ThAr", interactive=cb)
    assert 20 in seen
    assert sol.sv_nlin[list(ORDERS).index(20)] == 3


def test_ordermask_from_tset():
    ny = nx = 2048
    coeff = np.zeros((2, 21, 5))
    for i in range(21):
        coeff[0, i, 0] = 50 + 90 * i
        coeff[1, i, 0] = 50 + 90 * i + 40.4
    tset = {"func": ["legendre"] * 2, "xmin": np.float32([0, 0]), "xmax": np.float32([2047, 2047]),
            "coeff": coeff, "dims": np.array([[nx, ny], [nx, ny]])}
    om = wc.ordermask_from_tset(tset)
    assert om[1000, 50] == 31 and om[1000, 90] == 31 and om[1000, 91] == 0
    assert om[600, 60] == 0 and om[700, 60] == 31          # order 31 blanked below y=660
    assert om[1000, 50 + 90 * 20] == 11


def test_arc_params():
    p = wc.arc_params("ThAr", 0.6)
    assert p.pkwdth == pytest.approx(8.0) and p.toler == 5 and p.fsig[0] == 8.0
    assert wc.arc_params("OH", 0.6).saturate == 2.0e4
    assert wc.slit_width({"SLITNAME": "0.75_arcsec"}) == 0.75
    assert wc.slit_width({}) == 0.6


def test_thar_tweak_recovers_velocity(synth):
    guess, om, pix, _ = synth
    logw = wc.wavelength_image(pix, om, guess)
    v0 = -12.0
    gamma = np.sqrt((1 + v0 / wc.C_KMS) / (1 - v0 / wc.C_KMS))
    sky = np.zeros(om.shape, dtype=np.float32)
    omask = om.copy()      # restrict to the archival model's wavelength range (it extrapolates wildly)
    for o in ORDERS:
        m = om == o
        ref = wc.read_oh_reference(int(o))
        bk = ref.fullbkpt.astype(np.float64)
        lam = 10.0 ** logw[m].astype(np.float64)
        sky[m] = ref.value(lam * gamma)
        sub = omask[m]
        sub[(lam < bk[3] + 20) | (lam > bk[-4] - 20)] = 0
        omask[m] = sub
    res = wc.thar_tweak(logw, sky, omask)
    assert res.medshift == pytest.approx(v0, abs=0.5)
    np.testing.assert_allclose(res.logwave[om > 0], np.log10(10.0 ** logw[om > 0].astype(np.float64) * gamma),
                               atol=1e-6)
    assert wc.thar_tweak(logw, sky, om, ohcorr=-3.0).medshift is None
