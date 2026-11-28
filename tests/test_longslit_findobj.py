"""Longslit object finding helpers: psf_reject_cr (idlutils port) on synthetic data."""
import numpy as np

from firehose_pyro.longslit.crreject import psf_reject_cr


def test_psf_reject_cr_flags_sharp_hits_not_a_resolved_star():
    rng = np.random.default_rng(5)
    ny, nx = 300, 200
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    sigma_psf = 2.0
    star = 3000.0 * np.exp(-0.5 * (((xx - 100) / sigma_psf) ** 2 + ((yy - 150) / sigma_psf) ** 2))
    img = 100.0 + star + rng.normal(0, 10.0, (ny, nx))
    hits = [(40, 30), (220, 170), (90, 60)]
    for y, x in hits:
        img[y, x] += 2000.0
    ivar = np.full((ny, nx), 1.0 / 100.0)
    psfvals = [np.exp(-1.0 / (2 * sigma_psf ** 2)), np.exp(-2.0 / (2 * sigma_psf ** 2))]
    cr = psf_reject_cr(img, ivar, psfvals, satmask=img > 8e4)
    for y, x in hits:
        assert cr[y, x]
    assert not cr[140:161, 90:111].any()             # the resolved star is untouched
    assert cr.sum() <= len(hits) + 5


def test_psf_reject_cr_respects_saturation():
    img = np.full((50, 50), 100.0)
    img[25, 25] = 5000.0
    img[25, 26] = 9e4
    ivar = np.full((50, 50), 0.01)
    cr = psf_reject_cr(img, ivar, [0.9, 0.8], satmask=img > 8e4)
    assert not cr[25, 25]
