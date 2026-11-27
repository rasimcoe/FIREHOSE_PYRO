"""Pixel-image regression against IDL ``redux/Flat/piximg_flats_*.fits`` (skipped unless FIREHOSE_GOLDEN is set).

Provenance of the reference (worked out from the code and the products, see
``echelle/tilts.py`` and ``_tilts_slits.SlitSet.from_ostr``):

* ``fire_makeflat`` (run from the GUI, ``arcfile = scifile =`` the "Slit Tilt
  File") calls ``fire_makescipix(arcimg, tset_slits, arc2=arcimg)`` on an
  unflattened ``fire_proc`` frame. For Jan 2019 that frame is the second ThAr
  of each night (fire_1002 / fire_2002 / fire_3002): every science frame
  leaves a ~0.2 pix order-dependent offset, the later ThArs ~0.01-0.05 pix,
  X001 a little worse than X002.
* ``tset_slits`` is the padded, pre-illumination-tweak trace (``OStr`` + pads);
  the ``Orders_XXXX.fits`` on disk was overwritten afterwards.

Measured (port vs IDL, inside the order mask), orders 31-12: per-order median
|d| <= 0.003 pix, p95 <= 0.035 pix, except order 29 on night 1 (p95 0.10: the
final tilt "tweak" chi^2 curve has two nearly equal minima). Order 11 (3 ThAr
lines, mostly extrapolated, flat tweak chi^2) has p95 0.23-0.46 pix. A handful
of single pixels at slit edges differ by > 1 pix where ``ceil(edge)`` flips
because ``OStr`` stores the edge coefficients as float32.
"""
import numpy as np
import pytest
from astropy.io import fits

from firehose_pyro.echelle import tilts
from firehose_pyro.echelle.proc import proc
from firehose_pyro.echelle.traceset import SlitSet
from firehose_pyro.validation.golden import golden_root

NIGHTS = [("1", "fire_1002.fits", "1010", "1003to1010"),
          ("2", "fire_2002.fits", "2010", "2003to2012"),
          ("3", "fire_3002.fits", "3010", "3004to3011")]


def _bundle():
    root = golden_root()
    if root is None:
        return None
    b = root / "jan19"
    return b if (b / "redux" / "Flat").is_dir() and (b / "raw").is_dir() else None


pytestmark = pytest.mark.golden


@pytest.mark.skipif(_bundle() is None, reason="no jan19 golden bundle (set FIREHOSE_GOLDEN)")
@pytest.mark.parametrize("night,frame,ofile,pfile", NIGHTS, ids=[n[0] for n in NIGHTS])
def test_piximg_matches_idl(night, frame, ofile, pfile):
    b = _bundle()
    flat = b / "redux" / "Flat"
    slits = SlitSet.from_ostr(flat / f"OStr_fire_{ofile}.fits")
    img = proc(str(b / "raw" / frame)).flux
    res = tilts.makescipix(img, slits, arc2=img, fix_wpix2image_bug=False, fix_global_ncoeff=False)  # IDL bugs
    gold = fits.getdata(flat / f"piximg_flats_{pfile}.fits")

    # same footprint (long_slits2mask of the reconstructed tset)
    assert np.count_nonzero((gold != 0) ^ (res.piximg != 0)) <= 10

    om = tilts.ordermask(slits)
    diff = res.piximg - gold
    assert np.count_nonzero(np.abs(diff[om > 0]) > 1.0) <= 20   # single edge pixels (float32 ceil flips)

    rows, p95s = [], {}
    for order in range(31, 10, -1):
        d = diff[(om == order) & (np.abs(diff) < 1.0)]
        med, p95 = np.median(d), np.percentile(np.abs(d), 95)
        p95s[order] = p95
        rows.append(f"order {order}: median {med:+.4f} p95 {p95:.4f} max {np.abs(d).max():.4f}")
        if order >= 12:
            assert abs(med) < 0.01, rows[-1]
            assert p95 < 0.12, rows[-1]
        else:
            assert abs(med) < 0.03, rows[-1]
            assert p95 < 0.6, rows[-1]
    print(f"\nnight {night} ({frame})\n" + "\n".join(rows))
    # at most one tweak-unstable order (besides order 11) above 0.05 pix
    assert sum(p95s[o] > 0.05 for o in range(12, 32)) <= 1, "\n".join(rows)
    sel = (om >= 12) & (np.abs(diff) < 1.0)
    assert np.percentile(np.abs(diff[sel]), 95) < 0.05
