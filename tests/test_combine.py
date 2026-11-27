"""Unit tests of the combine stage on synthetic data (no golden data needed)."""
import numpy as np
from astropy.io import fits

from firehose_pyro.combine import _fitsio as F
from firehose_pyro.combine._numerics import djs_iterstat, gauss1, long_grow_mask
from firehose_pyro.combine.echcombspec import fire_esi_echcombspec
from firehose_pyro.combine.guicombine import combine_target
from firehose_pyro.combine.longcombspec import fire_long_combspec
from firehose_pyro.combine.onedspec import CDELT, _blaze_cnst, fire_1dspec, fire_grid
from firehose_pyro.echelle import objstruct


def test_long_grow_mask_matches_loop():
    rng = np.random.default_rng(1)
    m = (rng.random(200) > 0.05).astype(int)
    ref = m.copy()
    for i in np.flatnonzero(m == 0):
        ref[max(i - 3, 0):i + 4] = 0
    np.testing.assert_array_equal(long_grow_mask(m, 3), ref)
    np.testing.assert_array_equal(long_grow_mask(np.ones(5), 2), np.ones(5))


def test_iterstat_invvar_and_gauss1():
    x = np.r_[np.full(50, 2.0), 100.0]
    mean, med, sig = djs_iterstat(x, invvar=np.ones(x.size))
    assert mean == 2.0 and med == 2.0
    k = gauss1(np.arange(-40, 41, dtype=float), [0.0, 5, 1.0])
    assert abs(k.sum() - 1) < 1e-6


def test_long_combspec_scale_and_reject():
    rng = np.random.default_rng(2)
    n = 3000
    loglam = np.log10(10000.0) + np.arange(n) * CDELT
    truth = 50.0 + 10 * np.sin(np.arange(n) / 200.0)
    sig = 2.0
    flux = np.array([truth + rng.normal(0, sig, n) for _ in range(3)])
    flux[2] *= 0.8
    ivar = np.full((3, n), 1 / sig ** 2)
    ivar[2] /= 0.8 ** 2
    flux[0, 1234] += 500.0  # cosmic
    res = fire_long_combspec(flux.astype(np.float32), ivar, loglam, iref=1)
    assert res.outmask[0, 1234] == 1
    assert abs(res.ymult[2] - 1 / 0.8) < 0.01
    good = res.newmask
    assert abs(np.median(res.newflux[good] / truth[good]) - 1) < 1e-2  # ref median biased ~0.3%
    # ~sigma/sqrt(3) per pixel
    assert 0.8 < np.median(1 / np.sqrt(res.newivar[good])) / (sig / np.sqrt(3)) < 1.25


def _synthetic_obj(nexp, level=1e-17, sig=1e-18, seed=0):
    rng = np.random.default_rng(seed)
    grid = fire_grid()
    cnst = float(_blaze_cnst())
    objs = []
    for _ in range(nexp):
        o = objstruct.empty(21)
        for i in range(21):
            m = 31 - i
            k0 = min(max(int(np.argmin(np.abs(grid - cnst / m))) - 1500, 0), grid.size - 3000)
            o["ORDER"][i] = i
            o["NPIX"][i] = 3000
            o["EXP"][i] = 600.0
            o["WAVE"][i] = grid[k0:k0 + 3000].astype(np.float32)
            o["FLUX"][i] = level + rng.normal(0, sig, 3000)
            o["SIG"][i] = sig
            o["NOSIG"][i] = sig
        objs.append(o)
    return objs


def test_echcombspec_and_1dspec_flat_spectrum():
    allobj = np.concatenate(_synthetic_obj(3))
    fs = fire_esi_echcombspec(allobj)
    assert fs.snr_out.shape == (21, 3) and np.all(fs.snr_out > 5)
    sp = fire_1dspec(fs, zero=True)
    w = sp.wave
    ok = (w > 8400) & ~((w > 13600) & (w < 14100)) & ~((w > 17900) & (w < 19300)) & (sp.flux != 0)
    assert abs(np.median(sp.flux[ok]) / 1e-17 - 1) < 2e-3
    assert np.all(sp.flux[(w > 13600) & (w < 14100)] == np.float32(1e-30))
    assert sp.nmatch.max() >= 2  # orders overlap
    # single-order pixels: sigma ~ 1e-18/sqrt(3)
    one = ok & (sp.nmatch == 1)
    assert 0.8 < np.median(sp.sig[one]) / (1e-18 / np.sqrt(3)) < 1.25


def test_single_exposure_copies_orders():
    allobj = _synthetic_obj(1)[0]
    fs = fire_esi_echcombspec(allobj)
    np.testing.assert_array_equal(fs.fx[31, :3000], allobj["FLUX"][0])
    np.testing.assert_allclose(fs.var[20, :3000], np.float32(1e-18) ** 2)


def test_format_card_and_write_image(tmp_path):
    assert F.format_card("CDELT1", CDELT).rstrip() == "CDELT1  =    1.81081307382E-05 /"
    assert F.format_card("EXPTIME", 5421.3).rstrip() == "EXPTIME =        5421.30000000 /"
    assert F.format_card("CTYPE1", "LINEAR").rstrip() == "CTYPE1  = 'LINEAR  '           /"
    cards = F.sxaddpar([F.format_card("SIMPLE", True), F.format_card("NAXIS", 1, "Required value")], "FOO", 3)
    p = tmp_path / "x.fits"
    F.write_image(p, np.arange(10, dtype=np.float32), cards)
    with fits.open(p) as h:
        assert h[0].header["NAXIS1"] == 10 and h[0].header["FOO"] == 3
        np.testing.assert_array_equal(h[0].data, np.arange(10))


def test_combine_target_skips_uncorrected(tmp_path):
    objs = _synthetic_obj(3)
    objs[1]["FLUX"] = 0.0
    files = []
    for i, o in enumerate(objs):
        hdr = fits.Header()
        hdr["EXPTIME"] = 600.0
        f = tmp_path / f"Obj_{i}.fits"
        objstruct.write(f, o, header=hdr)
        files.append(f)
    res = combine_target(files, "TEST", tmp_path / "FSpec")
    assert len(res.used) == 2 and len(res.skipped) == 1
    h = fits.getheader(res.outfile)
    assert h["EXPTIME"] == 1200.0 and h["SIGFILE"] == "TEST_E.fits"
    assert fits.getdata(res.sigfile).shape == fits.getdata(res.outfile).shape


def test_fix_overlap_sigma_flag():
    fs = fire_esi_echcombspec(np.concatenate(_synthetic_obj(2, seed=3)))
    a = fire_1dspec(fs, zero=False, fix_overlap_sigma=False)    # IDL bug (--idl2019)
    b = fire_1dspec(fs, zero=False)                             # default: fixed (PUNCHLIST 40)
    np.testing.assert_array_equal(a.flux, b.flux)
    one = a.nmatch == 1
    np.testing.assert_array_equal(a.sig[one], b.sig[one])
    two = (a.nmatch == 2) & (a.sig > 0)
    assert np.median(b.sig[two] / a.sig[two]) < 0.95
