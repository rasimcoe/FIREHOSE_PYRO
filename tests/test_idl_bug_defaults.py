"""The known IDL bugs are fixed by default and reproduced with the IDL flags (owner decision 2026-11-27).

One small synthetic test per ``docs/PUNCHLIST.md`` row (9, 10 and 24 are in ``test_tilts.py`` /
``test_sky.py``; 40 in ``test_combine.py``; the pipeline plumbing in ``test_pipeline.py``; the GUI panel
default in ``test_telluric_panels.py``). Golden (real-data) checks are in the ``test_golden_*`` files.
"""
from __future__ import annotations

import importlib
import inspect
from types import SimpleNamespace

import numpy as np
from astropy.io import fits

from firehose_pyro.echelle import extract as ex
from firehose_pyro.echelle import localsky, objstruct
from firehose_pyro.echelle import wavecal as wc
from firehose_pyro.echelle.pipeline import PipelinePrefs
from firehose_pyro.telluric import io as tio
from firehose_pyro.telluric import xtellcor as xt
from firehose_pyro.telluric.shift import allshift

FT = importlib.import_module("firehose_pyro.telluric.fire_telluric")   # the package re-exports the function


def _default(fn, name):
    return inspect.signature(fn).parameters[name].default


def test_prefs_master_switch():
    assert PipelinePrefs().fix_idl_bugs and not PipelinePrefs.idl2019().fix_idl_bugs
    assert PipelinePrefs().archive_shift == "auto" and PipelinePrefs().tweak_level == 0.8   # group 3 (5, 14)


# ------------------------------------------------------------------ 19: f_fitpixarc template shift
def test_template_shift_order11():
    rng = np.random.default_rng(4)
    orders = np.arange(31, 10, -1)
    x = np.arange(wc.NPIX)
    guess = np.zeros((21, wc.NPIX))
    for i in range(21):
        for p in rng.uniform(700, 1900, 25):
            guess[i] += 500 * np.exp(-0.5 * ((x - p) / 1.5) ** 2)
    sv = np.roll(guess, 3, axis=1)
    sv[20] = np.roll(guess[20], 12)                       # order 11 off by 9 px from the others
    fixed, _ = wc._template_shift(sv, guess, orders, orders)
    idl, _ = wc._template_shift(sv, guess, orders, orders, fix_idl_bugs=False)
    assert idl[20] == -999.0                              # IDL: always replaced by the unfilled svshft
    assert abs(fixed[20] - np.median(fixed[:20])) < 0.1   # default: replaced by the other orders' median
    assert abs(abs(fixed[20]) - 3) < 0.1
    np.testing.assert_allclose(fixed[:20], idl[:20])


# ------------------------------------------------------------------ 28b: boxcar end-pixel weights
def test_extobjbox_end_pixel_weights():
    nspec, nspat = 400, 40
    wv = np.tile((10000.0 + 0.3 * np.arange(nspec))[:, None], (1, nspat))
    cols = np.arange(nspat, dtype=np.float32)
    trc = np.full(nspec, 19.3, np.float32)
    fx = (5.0 + 2000.0 * np.exp(-0.5 * ((cols[None, :] - trc[:, None]) / 2.0) ** 2)).astype(np.float32)
    fx = np.repeat(fx[:1], nspec, axis=0) if fx.shape[0] == 1 else fx
    var = fx.copy()
    kw = dict(collmnx=(10000.0, 10120.0), npix=200, nocrrej=True, radius=10)
    a = ex.f_extobjbox(fx, wv, var.copy(), trc, np.log10(10010.0), **kw)
    b = ex.f_extobjbox(fx, wv, var.copy(), trc, np.log10(10010.0), fix_endpix_weights=False, **kw)
    good = (a.fx > 0) & (b.fx > 0)
    assert good.sum() > 100
    r = np.median(a.fx[good] / b.fx[good])
    assert 0.9 < r < 1.0                                  # the fractional aperture ends now count partially
    assert np.median(a.var[good] / b.var[good]) < 1.0


# ------------------------------------------------------------------ 28d: local-sky object mask
def test_skyoptimal_no_object_mask_in_joint_fit(monkeypatch):
    """Fixed default: no object mask in the joint sky+object fit (an aligned mask removes the object pixels
    and leaves the object terms unconstrained -- owner's J0910 run lost whole orders, 2026-11-27)."""
    seen = []

    def spy(x, y, ivar, basis, inmask=None, **kw):
        seen.append(None if inmask is None else np.asarray(inmask).copy())
        return SimpleNamespace(yfit=np.zeros(len(x)), sset=None, outmask=None)

    monkeypatch.setattr(localsky, "bspline_longslit", spy)
    n = 50
    wave = np.linspace(0, 10, n)[::-1].copy()            # sorted order differs from input order
    ivar = np.ones(n)
    ivar[:5] = 0                                          # not "good"
    inmask = np.ones(n, bool)
    inmask[10:15] = False                                 # object pixels (input order)
    args = (wave, np.ones(n), ivar, np.ones((n, 1)), np.arange(n), 3.0, 1, None, np.linspace(0, 10, 8))
    localsky.long_skyoptimal(*args, inmask=inmask)
    assert seen[0] is None                                 # fixed: mask not applied
    seen.clear()
    localsky.long_skyoptimal(*args, inmask=inmask, fix_inmask=False)
    np.testing.assert_array_equal(seen[0], inmask)          # IDL: the full-length (truncated) mask


def test_extraction_defaults():
    assert _default(ex.fire_echextobj, "fix_idl_bugs") is True
    assert _default(localsky.fire_localskysub, "fix_inmask") is True


# ------------------------------------------------------------------ 47: stdcombine mask
def test_stdcombine_mask(monkeypatch):
    npix = 600
    rng = np.random.default_rng(2)
    recs = {}
    for k in range(3):
        o = np.zeros(2, dtype=[("FX", "f4", npix), ("WAVE", "f8", npix), ("VAR", "f4", npix)])
        o["WAVE"] = 10000.0 + np.arange(npix)[None, :] + 1000.0 * np.arange(2)[:, None]
        o["FX"] = 100.0 + rng.normal(0, 1, (2, npix))
        o["VAR"] = 1.0
        if k == 1:
            o["FX"][0, 300] += 1000.0                      # outlier in the second exposure
            o["FX"][0, 400] -= 30.0                        # negative glitch in the second exposure
        recs[f"f{k}"] = o
    monkeypatch.setattr(FT, "objstruct", SimpleNamespace(read=lambda f: (recs[f], fits.Header()),
                                                         write=lambda *a, **k: None))
    _, fixed = FT.fire_stdcombine(["f0", "f1", "f2"], outfil="x")
    _, idl = FT.fire_stdcombine(["f0", "f1", "f2"], outfil="x", fix_mask=False)
    assert abs(fixed["FX"][0, 300] - 100.0) < 5           # outlier rejected
    assert abs(fixed["FX"][0, 400] - 100.0) < 5           # negative glitch rejected too
    assert idl["FX"][0, 300] > 500                         # IDL: only the flagged value kept


# ------------------------------------------------------------------ 48, 52: xtellcor defaults
def test_xtellcor_defaults():
    assert _default(allshift, "use_wave_window") is True
    assert _default(xt.xtellcor, "allshift_windows") is True
    assert _default(xt.xtellcor, "fix_scale_order") is True
    assert _default(xt.construct_tellspec, "fix_scale_order") is True
    assert _default(FT.fire_telluric, "fix_idl_bugs") is True


# ------------------------------------------------------------------ 49b: SKY not re-multiplied
def test_update_objstruct_sky_idempotent():
    n = 20
    obj = np.zeros(2, dtype=[(c, "f8" if c == "WAVE" else "f4", n)
                             for c in ("WAVE", "FLUX", "SIG", "SKY", "SKY_CTS", "NOVAR", "NOSIG")])
    obj["SKY"] = obj["SKY_CTS"] = 10.0
    obj["NOVAR"] = 4.0
    cor = np.ones((2, 3, n), np.float32)
    nn = np.full((2, n), 2.0)
    once = xt.update_objstruct(obj, cor, nn)
    twice = xt.update_objstruct(once, cor, nn)
    np.testing.assert_array_equal(twice["SKY"], 20.0)                    # default: SKY_CTS * correction
    idl = xt.update_objstruct(xt.update_objstruct(obj, cor, nn, fix_sky=False), cor, nn, fix_sky=False)
    np.testing.assert_array_equal(idl["SKY"], 40.0)                      # IDL: accumulates


# ------------------------------------------------------------------ 49c: SHIFTnn labels
def test_shift_labels_both_conventions(tmp_path):
    shifts = np.arange(21, dtype=np.float32) / 10.0          # shifts[i] belongs to order 31 - i
    spec = np.zeros((21, 3, 5), np.float32)
    new = tio.tellspec_header(spec, "t", 11, 31, "", 1.0, 0.0, shifts, [])
    assert new["SHIFTLAB"] == "ORDER" and new["SHIFT31"] == 0.0 and new["SHIFT11"] == np.float32(2.0)
    old = tio.tellspec_header(spec, "t", 11, 31, "", 1.0, 0.0, shifts, [], label_by_order=False)
    assert old["SHIFTLAB"] == "INDEX" and old["SHIFT11"] == 0.0           # IDL: SHIFT11 holds order 31
    del old["SHIFTLAB"]                                                    # an IDL product has no SHIFTLAB
    for name, hdr in (("new", new), ("old", old)):
        p = tmp_path / f"{name}.fits"
        tio.write_image(p, spec, hdr)
        np.testing.assert_allclose(tio.fire_readspec(p).shifts, shifts)


def test_objstruct_has_sky_cts():
    assert "SKY_CTS" in objstruct.OBJ_DTYPE.names


def test_gain_134_by_default():
    """PUNCHLIST 1 (owner 2026-11-28): gain 1.34 e-/DN by default; --idl2019 keeps the header's 1.2."""
    assert PipelinePrefs().fix_gain is True
    assert PipelinePrefs.idl2019().fix_gain is False
