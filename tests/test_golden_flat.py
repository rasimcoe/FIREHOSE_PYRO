"""fire_makeflat regression against the IDL Jan 2019 products (skipped unless FIREHOSE_GOLDEN is set).

Inputs (stage isolation): raw flat frames, ``Flat/piximg_flats_*.fits`` and the order trace
set. ``Flat/Orders_XXXX.fits`` on disk is the *output* of the illumination-flat tweak; the
pre-tweak trace set is recovered with ``flat_golden_helpers.untweak``.

Which products are reproducible (file times in the bundle):
- night 3: Orders_3010 (09:41:37) and Illumflat_0.60_3014to3020 (09:41:40) come from the same
  fire_makeflat run, so the full chain is tested: tweaks, rewritten Orders, illum, pixel flat;
- nights 1-2: the pixel flats were rebuilt later (11:2x) from the tweaked Orders files and are
  tested; their illumination flats were also rebuilt at 11:2x by a run that did not rewrite the
  Orders files and are not reproducible (see the module docstring of echelle/flat.py).
"""
import numpy as np
import pytest
from astropy.io import fits
from flat_golden_helpers import GOLDEN_ARCHIVE_SHIFT, frames_from_header, rel_stats, untweak

from firehose_pyro.echelle import flat as F
from firehose_pyro.echelle.proc import proc
from firehose_pyro.validation.golden import golden_root

NIGHTS = {"1": ("1003to1010", "1013to1020"), "2": ("2003to2012", "2014to2020"), "3": ("3004to3011", "3014to3020")}
GOLDEN_TWEAK_LEVEL = 0.8   # the Jan 2019 IDL run used 0.8 (source @ 650b720: 0.9)

pytestmark = pytest.mark.golden


def _bundle():
    root = golden_root()
    if root is None:
        return None
    for b in sorted(root.iterdir()):
        if (b / "redux" / "Flat" / "Orders_3010.fits").is_file() and (b / "raw").is_dir():
            return b
    return None


BUNDLE = _bundle()
skip = pytest.mark.skipif(BUNDLE is None, reason="Jan 2019 golden bundle not found (set FIREHOSE_GOLDEN)")


def _inputs(night):
    flat = BUNDLE / "redux" / "Flat"
    _, tw = F.read_orders(flat / f"Orders_{night}010.fits")
    pre, tweaks = untweak(tw, flat / f"OStr_fire_{night}010.fits")
    pixfile, illfile = NIGHTS[night]
    return flat, tw, pre, tweaks, F.read_piximg(flat / f"piximg_flats_{pixfile}.fits"), \
        flat / f"Pixflat_{pixfile}.fits", flat / f"Illumflat_0.60_{illfile}.fits"


def _raw(paths):
    return [str(BUNDLE / "raw" / f) for f in paths]


def _report(name, stats):
    for o, (n, med, p95, mx) in stats.items():
        print(f"{name} order {o:2d} n={n:6d} median={med:.2e} p95={p95:.2e} max={mx:.2e}")


@skip
@pytest.mark.parametrize("night", ["1", "2", "3"])
def test_ordermask_matches_orders_file(night):
    om, tw = F.read_orders(BUNDLE / "redux" / "Flat" / f"Orders_{night}010.fits")
    np.testing.assert_array_equal(F.fire_ordermask(tw, archive_shift=GOLDEN_ARCHIVE_SHIFT), om)


@skip
def test_makeflat_night3_full_chain():
    flat, tw, pre, tweaks, piximg, pixfile, illfile = _inputs("3")
    res = F.makeflat(_raw(frames_from_header(pixfile)), _raw(frames_from_header(illfile)), pre, piximg,
                     archive_shift=GOLDEN_ARCHIVE_SHIFT, tweak_level=GOLDEN_TWEAK_LEVEL)
    # the tweak step reproduces the rewritten Orders_3010.fits exactly
    np.testing.assert_array_equal(res.illum_result.tweaks, tweaks)
    np.testing.assert_allclose(res.tset_tweaked.coeff, tw.coeff, rtol=0, atol=1e-9)
    # the final masks: everything outside fire_ordermask(pre-tweak edges trimmed by 1 pix) is 1
    ill_idl, pix_idl = fits.getdata(illfile), fits.getdata(pixfile)
    assert np.all(ill_idl[res.ordermask == 0] == 1) and np.all(res.illumflat[res.ordermask == 0] == 1)
    assert np.all(pix_idl[res.ordermask == 0] == 1) and np.all(res.pixflat[res.ordermask == 0] == 1)
    ill = rel_stats(res.illumflat, ill_idl, res.ordermask)
    pix = rel_stats(res.pixflat, pix_idl, res.ordermask)
    _report("illum", ill)
    _report("pix", pix)
    for o, (_, med, p95, _) in ill.items():
        assert med < 5e-4 and p95 < 2e-3, (o, med, p95)
    for o, (_, med, p95, _) in pix.items():
        assert med < 1e-5 and p95 < 5e-4, (o, med, p95)
    r = np.abs(res.pixflat / pix_idl - 1)[res.ordermask > 0]
    assert np.mean(r > 0.01) < 2e-4


@skip
@pytest.mark.parametrize("night", ["1", "2"])
def test_pixflat_nights_1_2(night):
    """Pixel flats rebuilt at 11:2x from the already-tweaked Orders files."""
    flat, tw, pre, _, piximg, pixfile, _ = _inputs(night)
    res = F.superfast_superflat(_raw(frames_from_header(pixfile)), tw, piximg, archive_shift=GOLDEN_ARCHIVE_SHIFT)
    om = F.fire_ordermask(pre.shifted(F.EDG_TRIM[0], -F.EDG_TRIM[1]), archive_shift=GOLDEN_ARCHIVE_SHIFT)
    pf = res.image.copy()
    pf[(pf > 3.0) | (pf <= 0.0) | (om == 0)] = 1.0
    stats = rel_stats(pf, fits.getdata(pixfile), om)
    _report(f"pix n{night}", stats)
    for o, (_, med, p95, _) in stats.items():
        assert med < 1e-5 and p95 < 5e-4, (o, med, p95)


@skip
@pytest.mark.parametrize("frame", ["fire_1023.fits", "fire_3023.fits"])
def test_divideflat_matches_idl_final_image(frame):
    """fire_pipe: fire_proc(pixflatfile=, /MASKBADPIX) is stored as ext 0/1 of Final/fXXXX.fits.

    The Jan 2019 run used Pixflat_3004to3011 for every frame and no illumination flat.
    """
    redux = BUNDLE / "redux"
    with fits.open(redux / "Final" / f"f{frame[5:9]}.fits.gz") as h:
        sci, ivar = h[0].data.astype(np.float32), h[1].data.astype(np.float32)
    f = proc(str(BUNDLE / "raw" / frame), pixflat=str(redux / "Flat" / "Pixflat_3004to3011.fits"), maskbadpix=True)
    np.testing.assert_array_equal(f.flux, sci)
    np.testing.assert_allclose(f.ivar, ivar, rtol=1e-6, atol=0)
