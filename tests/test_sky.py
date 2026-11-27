"""Unit tests for the global sky model (``firehose_pyro.echelle.sky``) on synthetic data."""
import numpy as np
import pytest

import firehose_pyro.echelle.sky as sky
from firehose_pyro.echelle._idl_numerics import bspline_bkpts, bspline_valu
from firehose_pyro.echelle.traceset import TraceSet


def _skyfunc(p):
    """Smooth continuum plus a few resolved 'OH lines' as a function of spectral pixel."""
    lines = sum(a * np.exp(-0.5 * ((p - c) / 1.3) ** 2) for a, c in ((400, 61.3), (900, 97.8), (250, 140.2)))
    return 50.0 + 0.1 * p + lines


def _tilted_frame(ny=200, nx=60, x1=10.0, x2=50.0, tilt=0.15, shift=0.0, seed=1):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float64)
    piximg = (yy + tilt * (xx - 0.5 * (x1 + x2))).astype(np.float32)
    slitmask = ((xx >= x1) & (xx <= x2)).astype(np.int16)
    truth = _skyfunc(piximg + shift)
    ivar = np.where(slitmask > 0, 1.0 / truth, 0.0).astype(np.float32)
    img = (truth + rng.standard_normal(truth.shape) * np.sqrt(truth)).astype(np.float32)
    return img, ivar, piximg, slitmask, truth


def test_djs_reject_groupbadpix_limits_each_run():
    y = np.zeros(30)
    y[3:18] = 10.0            # one run of 15 bad points
    y[25] = 5.0               # isolated bad point
    q, m = sky.djs_reject(y, np.zeros(30), np.ones(30), np.ones(30, bool), upper=3, lower=3, maxrej=10,
                          groupbadpix=True)
    assert not q
    assert np.count_nonzero(~m[3:18]) == 10 and not m[25]
    # without groupbadpix maxrej applies to the whole vector
    _, m2 = sky.djs_reject(y, np.zeros(30), np.ones(30), np.ones(30, bool), upper=3, lower=3, maxrej=10)
    assert np.count_nonzero(~m2) == 10
    # inmask: previously rejected points stay rejected, and are not counted again
    _, m3 = sky.djs_reject(np.zeros(30), np.zeros(30), np.ones(30), m, inmask=m, upper=3, lower=3)
    assert np.array_equal(m3, m)


def test_bspline_longslit_rejects_outliers():
    rng = np.random.default_rng(3)
    x = np.sort(rng.uniform(0, 100, 4000))
    y = np.sin(x / 7.0) * 20 + 100 + rng.standard_normal(x.size)
    y[::97] += 50.0
    fb = bspline_bkpts(x.astype(np.float32), nord=4, bkspace=2.0)
    sset, yfit, mask = sky.bspline_longslit(x, y, np.ones(x.size), fb, upper=3, lower=3, maxrej=10,
                                            groupbadpix=True)
    assert not mask[::97].any()
    truth = np.sin(x / 7.0) * 20 + 100
    resid = np.abs(bspline_valu(x, sset) - truth)
    assert np.median(resid) < 0.15 and resid.max() < 1.0


def test_skysub_recovers_tilted_sky_and_shift():
    img, ivar, pix, slitmask, truth = _tilted_frame()
    model = sky.skysub(img, ivar, pix, slitmask, bsp=1.0)
    m = slitmask > 0
    sig = 1.0 / np.sqrt(ivar[m])
    assert model.dtype == np.float32
    assert np.median(np.abs(model[m] - truth[m]) / sig) < 0.15
    assert np.all(model[~m] == 0)
    # fire_skyshift: the frame's sky is sky(pix + 0.7); evaluating at pix + shiftpix reproduces a frame
    # whose sky is offset by the same amount
    img2, ivar2, pix2, _, truth2 = _tilted_frame(shift=0.0, seed=5)
    shifted = sky.skysub(img2, ivar2, pix2, slitmask, bsp=1.0, shiftpix=0.7)
    target = _skyfunc(pix2 + 0.7)
    assert np.median(np.abs(shifted[m] - target[m]) / sig) < 0.25


def test_skysub_object_mask_and_lsky_cut():
    img, ivar, pix, slitmask, truth = _tilted_frame(seed=7)
    xx = np.arange(img.shape[1])[None, :]
    obj = 2000.0 * np.exp(-0.5 * ((xx - 30.0) / 1.5) ** 2) * np.ones((img.shape[0], 1))
    data = (img + obj).astype(np.float32)
    skymask = (np.abs(xx - 30.0) > 6) * np.ones(img.shape, bool)
    m = slitmask > 0
    sig = 1.0 / np.sqrt(ivar[m])
    good = sky.skysub(data, ivar, pix, slitmask, skymask, bsp=1.0)
    assert np.median(np.abs(good[m] - truth[m]) / sig) < 0.2


def test_bkspace_creep(monkeypatch):
    """bspline_bkpts writes the realised spacing back into bkspace (IDL by-reference keyword)."""
    seen = []
    orig = sky.bspline_bkpts

    def spy(x, nord=4, bkspace=None, **kw):
        seen.append(bkspace)
        return orig(x, nord=nord, bkspace=bkspace, **kw)

    monkeypatch.setattr(sky, "bspline_bkpts", spy)
    img, ivar, pix, slitmask, _ = _tilted_frame()
    two = np.where(slitmask > 0, 1, 0).astype(np.int16)
    two[:, 31:] *= 2
    sky.skysub(img, ivar, pix, two, bsp=1.0, bkspace_creep=True)          # IDL (--idl2019)
    assert seen[0] == 1.0 and all(b2 >= b1 for b1, b2 in zip(seen, seen[1:], strict=False)) and seen[-1] > 1.0
    seen.clear()
    sky.skysub(img, ivar, pix, two, bsp=1.0)                              # default: no creep (PUNCHLIST 24)
    assert set(seen) == {1.0}


def test_slits2x_edgmask():
    left = TraceSet(np.array([[10.3, 0.0]]), 0.0, 99.0, dims=(40, 100))
    right = TraceSet(np.array([[29.6, 0.0]]), 0.0, 99.0, dims=(40, 100))
    sc = sky.slits2x((left, right), tol_edg=3)
    row = sc.ximg[50]
    assert row[11] == pytest.approx((11 - 10.3) / 19.3, rel=1e-6) and row[10] == 0 and row[30] == 0
    assert sc.edgmask[50, 11] and sc.edgmask[50, 29] and not sc.edgmask[50, 20]
    assert not sky.slits2x((left, right), tol_edg=0).edgmask.any()


def test_flexure_shiftpix_recovers_shift():
    ny, nx = 300, 40
    yy = np.arange(ny)[:, None] * np.ones((1, nx))
    sci = _skyfunc(yy).astype(np.float32)
    skyimg = _skyfunc(yy - 1.3).astype(np.float32)    # sky features appear 1.3 pix later in the sky frame
    assert sky.flexure_shiftpix(skyimg, sci) == pytest.approx(1.3, abs=0.1)
    with pytest.warns(UserWarning):
        assert sky.flexure_shiftpix(_skyfunc(yy - 3.5).astype(np.float32), sci) == 0.0


def test_oh_ratio_correct_switch():
    wave = np.linspace(15000, 15100, 400)[:, None] * np.ones((1, 5))
    model = np.full(wave.shape, 10.0, np.float32)
    sci = np.full(wave.shape, 12.0, np.float32)
    out, ohmask = sky.oh_ratio_correct(model, sci, wave)
    assert np.array_equal(out, model) and not ohmask.any()
    out, ohmask = sky.oh_ratio_correct(model, sci, wave, ohcorrect=True, ohlist=([15050.0], [3.0]))
    near = np.abs(wave - 15050.0) / 15050.0 < 50 / 299793.0
    assert np.allclose(out[near], 12.0) and np.allclose(out[~near], 10.0) and np.all(ohmask[near] == 3.0)
