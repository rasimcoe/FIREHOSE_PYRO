"""Longslit extraction: xidl long_extract_optimal (optimal + boxcar) on a synthetic object."""
import numpy as np

from firehose_pyro.longslit.extract import long_extract_optimal


def test_long_extract_optimal_recovers_flux_and_sky():
    ny, nx = 300, 80
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    trace = 40.0 + 0.01 * (np.arange(ny) - 150)
    sigma = 2.0
    flux_true = 1000.0 + 200.0 * np.sin(np.arange(ny) / 30.0)
    prof = np.exp(-0.5 * ((xx - trace[:, None]) / sigma) ** 2)
    prof /= prof.sum(axis=1, keepdims=True)
    sky = np.full((ny, nx), 300.0)
    rng = np.random.default_rng(2)
    var = flux_true[:, None] * prof + sky + 25.0
    img = flux_true[:, None] * prof + rng.normal(0, np.sqrt(var))
    ivar = 1.0 / var
    wave = np.repeat((10000.0 + 5.0 * np.arange(ny))[:, None], nx, axis=1)
    mask = np.ones((ny, nx))
    out = long_extract_optimal(wave, img, ivar, prof, mask, sky, trace, box_rad=8.0, modelivar=ivar,
                               varnoobj=sky + 25.0, rn_img=5.0)
    good = out["MASK_OPT"] > 0
    assert good.all()
    np.testing.assert_allclose(np.median(out["FLUX_OPT"] / flux_true), 1.0, atol=0.01)
    np.testing.assert_allclose(out["WAVE_OPT"], wave[:, 0], atol=1e-6)
    neff = 1.0 / np.sum(prof ** 2, axis=1)            # sky/read noise are summed under the profile (IDL definition)
    np.testing.assert_allclose(out["SKY_OPT"], 300.0 * neff, rtol=1e-6)
    np.testing.assert_allclose(out["RN_OPT"], 5.0 * np.sqrt(neff), rtol=1e-6)
    chi = (out["FLUX_OPT"] - flux_true) * np.sqrt(out["IVAR_OPT"])
    assert 0.8 < np.std(chi) < 1.2                      # optimal variance matches the scatter
    np.testing.assert_allclose(np.median(out["FLUX_BOX"] / flux_true), 1.0, atol=0.02)
    assert np.median(out["IVAR_OPT"]) > np.median(out["IVAR_BOX"])   # optimal beats boxcar
