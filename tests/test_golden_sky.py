"""Global sky model regression against IDL ``Final/f####.fits`` ext 2 (skipped unless FIREHOSE_GOLDEN is set).

Inputs (stage isolation): ``Final`` ext 0 (sciimg), 1 (sciivar), 3 (piximg) and the trace set
of ``Flat/Orders_3010.fits``; the sky mask comes from ``findobj.long_objfind`` as in IDL.

What ext 2 is (see the ``echelle.sky`` docstring): for tellurics (boxcar, ``/STD``) it is
exactly ``fire_skymodel``'s output; for optimally extracted frames ``fire_localskysub``
overwrote it order by order, except in orders where the local fit was not run (on 3050:
orders 31-29), which keep the global sky.

Measured (port vs IDL, |d|/sigma with sigma = 1/sqrt(sciivar), per order):
* 6 of 24 tellurics (1026, 1034, 1035, 2030, 2038, 3055) match in every order: median
  <= 5e-5, p95 <= 1e-2 (a few slit-edge pixels below the lowest sky ``piximg`` are
  extrapolated and differ more).
* The other 18 differ (median ~0.03 sigma, broad high-frequency b-spline wiggles) from the
  first order whose breakpoint count is a float32 knife edge (see ``skysub``:
  ``long(range/bkspace)`` with the creeping ``bkspace``, which IDL evaluated with its float64
  piximg). Changing that count by one in 1-3 orders per frame (``nbkpts_hook``) makes every
  order of all 24 tellurics match at the 1e-5 level (``test_telluric_knife_edge``).
* Science 3050: orders 31-29 (global sky kept by IDL) match at <= 5e-4; in the other orders
  the local sky differs from the global one by median 0.05-0.45 sigma away from the object.
"""
import numpy as np
import pytest
from astropy.io import fits

from firehose_pyro.echelle import sky
from firehose_pyro.echelle.findobj import long_objfind
from firehose_pyro.echelle.ordermask import slits2mask
from firehose_pyro.echelle.traceset import tracesets_from_table
from firehose_pyro.validation.golden import golden_root

pytestmark = pytest.mark.golden


def _bundle():
    root = golden_root()
    if root is None:
        return None
    for b in sorted(root.iterdir()):
        if (b / "redux" / "Final" / "f1026.fits.gz").is_file():
            return b
    return None


BUNDLE = _bundle()
needs_bundle = pytest.mark.skipif(BUNDLE is None, reason="no golden jan19 bundle (set FIREHOSE_GOLDEN)")


@pytest.fixture(scope="module")
def tset():
    return tuple(tracesets_from_table(fits.getdata(BUNDLE / "redux" / "Flat" / "Orders_3010.fits", 1)))


def _load(fr, exts=(0, 1, 2, 3)):
    with fits.open(BUNDLE / "redux" / "Final" / f"f{fr}.fits.gz") as h:
        return [np.asarray(h[i].data, dtype=np.float32) for i in exts]


def _order_stats(model, ref, ivar, slitmask, slitid, keep=None):
    m = (slitmask == slitid) & (ivar > 0)
    if keep is not None:
        m &= keep
    r = np.abs(model[m] - ref[m]) * np.sqrt(ivar[m])
    return np.median(r), np.percentile(r, 95), np.mean(r > 0.1)


@needs_bundle
@pytest.mark.parametrize("fr", ["1026", "2030"])
def test_telluric_exact(tset, fr):
    sci, ivar, ref, pix = _load(fr)
    model = sky.fire_skymodel(sci, ivar, pix, tset, bkspace_creep=True)      # IDL parity (PUNCHLIST 24)
    sm = slits2mask(tset)
    assert np.all(model[sm == 0] == 0) and np.all(ref[sm == 0] == 0)
    for s in range(1, 22):
        med, p95, fbad = _order_stats(model, ref, ivar, sm, s)
        assert med < 1e-4, (32 - s, med)
        assert p95 < 2e-2 and fbad < 1e-2, (32 - s, p95, fbad)
    # default (no creep, PUNCHLIST 24): small differences (the creep starts within order 31's two fits)
    fixed = sky.fire_skymodel(sci, ivar, pix, tset)
    meds = [_order_stats(fixed, ref, ivar, sm, s)[0] for s in range(1, 22)]
    print(fr, "no-creep median |delta|/sigma per order:", np.round(meds, 4))
    assert max(meds) > 1e-3 and max(meds) < 0.2


@needs_bundle
def test_telluric_knife_edge(tset):
    """3027: one breakpoint count (order 17) resolves differently in IDL; with it, every order matches."""
    sci, ivar, ref, pix = _load("3027")
    sm = slits2mask(tset)
    edg = sky.slits2x(tset, tol_edg=0).edgmask
    skymask = long_objfind(sci, tset, invvar=ivar, nperslit=1, fwhm=2.5, masks=True).skymask
    default = sky.skysub(sci, ivar, pix, sm, skymask, edg, bsp=1.0, bkspace_creep=True)
    assert _order_stats(default, ref, ivar, sm, 14)[0] < 1e-4          # order 18: still exact
    assert _order_stats(default, ref, ivar, sm, 15)[0] > 1e-2          # order 17: knife edge
    model = sky.skysub(sci, ivar, pix, sm, skymask, edg, bsp=1.0, bkspace_creep=True,
                       nbkpts_hook=lambda s, which, nb: nb - 1 if (s, which) == (15, "sky") else nb)
    for s in range(1, 22):
        med, p95, fbad = _order_stats(model, ref, ivar, sm, s)
        assert med < 1e-4 and fbad < 1e-2, (32 - s, med, fbad)


@needs_bundle
def test_science_global_vs_ext2(tset):
    """3050 (1807 s, OH), away from the object (prof_img = 0, objimage < 0.1 sigma).

    IDL kept the global sky there in orders 31-29; elsewhere ext 2 is the local sky.
    """
    sci, ivar, ref, pix, objimg, prof = _load("3050", (0, 1, 2, 3, 5, 7))
    model = sky.fire_skymodel(sci, ivar, pix, tset, bkspace_creep=True)
    sm = slits2mask(tset)
    far =(prof == 0) & (np.abs(objimg) * np.sqrt(ivar) < 0.1)
    for s in (1, 2, 3):
        assert _order_stats(model, ref, ivar, sm, s, far)[0] < 1e-3
    for s in range(4, 22):
        med = _order_stats(model, ref, ivar, sm, s, far)[0]
        assert med < 0.6, (32 - s, med)
