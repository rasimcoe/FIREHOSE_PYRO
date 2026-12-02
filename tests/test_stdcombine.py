"""``fire_stdcombine`` default combination (PUNCHLIST 47, owner design 2026-12-01): synthetic tests.

Constant scaling to the brightest exposure, symmetric rejection from the per-pixel median in units of
the local noise, plain mean of the survivors, propagated variance.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import median_filter

from firehose_pyro.telluric.fire_telluric import _stdcombine_robust

NORD, NPIX = 3, 2000


def _spectrum(rng):
    """Smooth continuum with absorption lines (a telluric star seen through the atmosphere)."""
    x = np.arange(NPIX)
    cont = 1000.0 * (1.0 + 0.3 * np.sin(x / 400.0))
    lines = np.ones(NPIX)
    for c in rng.uniform(50, NPIX - 50, 40):
        lines *= 1 - 0.5 * np.exp(-0.5 * ((x - c) / 1.5) ** 2)
    return np.tile(cont * lines, (NORD, 1))


def _exposures(n, scales, rng, truth):
    objs = []
    for k in range(n):
        o = np.zeros(NORD, dtype=[("FX", "f4", NPIX), ("WAVE", "f8", NPIX), ("VAR", "f4", NPIX),
                                  ("NOVAR", "f4", NPIX)])
        o["WAVE"] = 10000.0 + np.arange(NPIX)[None, :] + 3000.0 * np.arange(NORD)[:, None]
        mean = truth * scales[k]
        var = mean + 25.0                                    # photon + read noise
        o["FX"] = mean + rng.normal(size=mean.shape) * np.sqrt(var)
        o["VAR"] = var
        o["NOVAR"] = 25.0
        objs.append(o)
    return objs


@pytest.mark.parametrize("n", [2, 4])
def test_scaled_to_brightest(n):
    rng = np.random.default_rng(3)
    truth = _spectrum(rng)
    scales = [0.8, 1.0, 0.9, 0.7][:n]
    comb, iref, info = _stdcombine_robust(_exposures(n, scales, rng, truth))
    assert iref == 1
    np.testing.assert_allclose(info["scale"], [1.0 / s for s in scales], rtol=5e-3)
    assert abs(np.median(comb["FX"] / truth) - 1.0) < 3e-3


@pytest.mark.parametrize("n", [2, 4])
@pytest.mark.parametrize("sign", [+1, -1])
def test_glitches_of_either_sign_rejected(n, sign):
    rng = np.random.default_rng(4)
    truth = _spectrum(rng)
    objs = _exposures(n, [1.0] * n, rng, truth)
    cand = np.arange(100, NPIX - 100)
    if n == 2:      # two values: the choice is only reliable off sharp lines (see _stdcombine_robust)
        depth = truth[1] / median_filter(truth[1], 31)
        cand = cand[np.convolve(depth > 0.97, np.ones(9), "same")[cand] == 9]
    rows = rng.choice(cand, 30, replace=False)
    for j, p in enumerate(rows):
        k = j % n                                            # glitches in every exposure, including the first
        objs[k]["FX"][1, p] += sign * 0.3 * truth[1, p]      # ~ 10 sigma, one pixel
    comb, _, _ = _stdcombine_robust(objs)
    sig_mean = np.sqrt((truth[1, rows] + 25.0) / (n - 1))    # worst case: one value dropped
    resid = (comb["FX"][1, rows] - truth[1, rows]) / sig_mean
    assert np.all(np.abs(resid) < 4), resid


@pytest.mark.parametrize("n", [2, 3, 4])
def test_no_bias_on_pure_noise(n):
    """No glitches: rejection must be rare and symmetric, so the combined spectrum is unbiased."""
    rng = np.random.default_rng(5)
    truth = _spectrum(rng)
    comb, _, info = _stdcombine_robust(_exposures(n, [1.0] * n, rng, truth))
    sig_mean = np.sqrt((truth + 25.0) / n)
    z = (comb["FX"] - truth) / sig_mean
    assert abs(np.mean(z)) < 0.02
    assert info["nrej"] / info["nval"] < 0.01
    neg, pos = np.sum(z < -4), np.sum(z > 4)
    assert neg + pos < 0.001 * z.size


def test_variance_propagated():
    rng = np.random.default_rng(6)
    truth = _spectrum(rng)
    objs = _exposures(4, [1.0, 1.0, 0.5, 1.0], rng, truth)
    comb, _, info = _stdcombine_robust(objs)
    expect = ((truth + 25.0) * (1 + 1 + (0.5 * truth + 25.0) / (0.25 * (truth + 25.0)) + 1)) / 16
    assert abs(np.median(comb["VAR"] / expect) - 1.0) < 0.02
    assert abs(np.median(comb["NOVAR"] / ((25.0 * (3 + 4 * info["scale"][2] ** 2 / 4)) / 16)) - 1.0) < 0.02


def test_missing_pixels_skipped():
    rng = np.random.default_rng(7)
    truth = _spectrum(rng)
    objs = _exposures(3, [1.0] * 3, rng, truth)
    objs[0]["VAR"][0, :200] = 0.0                            # off the order in exposure 0
    objs[0]["FX"][0, :200] = 0.0
    comb, _, _ = _stdcombine_robust(objs)
    assert abs(np.median(comb["FX"][0, :200] / truth[0, :200]) - 1.0) < 0.01
    assert np.all(comb["VAR"][0, :200] > 0)
