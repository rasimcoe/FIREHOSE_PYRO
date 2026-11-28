"""Controlled wavelength extrapolation beyond the arc lines and the flat wavelength cut (owner decisions 2026-11-28)."""
import numpy as np

from firehose_pyro.echelle.arcfit import FitStr, x_fitrej
from firehose_pyro.longslit.flat import lamp_limit
from firehose_pyro.longslit.wavecal import eval_wavelength


def test_quadratic_extrapolation_is_continuous_and_tame():
    rng = np.random.default_rng(0)
    pix = np.sort(rng.uniform(100, 1950, 37))
    true = lambda p: 8000 + 6.0 * p + 3e-3 * p ** 2 + 1e-6 * p ** 3          # noqa: E731
    wave = true(pix) + rng.normal(0, 3, pix.size)
    r = x_fitrej(pix, wave, FitStr(func="POLY", nord=10, lsig=3, hsig=3, niter=3, maxrej=10, flg_rej=1))
    p = np.arange(2048.0)
    raw = eval_wavelength(p, r.fitstr, pix.min(), pix.max(), extrapolate="none")
    ext = eval_wavelength(p, r.fitstr, pix.min(), pix.max())
    inside = (p >= pix.min()) & (p <= pix.max())
    assert np.array_equal(raw[inside], ext[inside])
    k = int(np.ceil(pix.max()))
    assert abs(ext[k] - raw[k]) < 1.0                                         # continuous at the edge
    assert np.all(np.diff(ext) > 0)                                           # monotonic
    assert abs(ext[-1] - true(2047.0)) < abs(raw[-1] - true(2047.0)) + 50.0   # no runaway


def test_lamp_limit_sets_flat_to_one_above_cut():
    flat = np.full((4, 3), 0.9, dtype=np.float32)
    wave = np.array([[18000.0] * 3, [19999.0] * 3, [20001.0] * 3, [0.0] * 3])
    out = lamp_limit(flat, wave, 2.0)
    assert np.all(out[:2] == np.float32(0.9)) and np.all(out[2] == 1.0) and np.all(out[3] == np.float32(0.9))
    assert lamp_limit(flat, wave, None) is flat
