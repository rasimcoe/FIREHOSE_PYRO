"""Object-finder regression against the IDL ``Object/Obj_####.fits`` (skipped unless FIREHOSE_GOLDEN is set).

Inputs (stage isolation): ``img_minsky = Final ext0 - ext2``, ``sciivar = ext1``, ``waveimg =
10**ArcImg`` (the science frame's for tellurics), ``tset_slits = Orders_3010``. The finder's
output in the IDL file is ``TRACE`` (= ``XPOS`` as found; ``fire_localskysub`` later refines
``XPOS`` of bright science objects, ``TRACE`` is never touched again). ``XFRACPOS``/``PEAKFLUX``
are also finder outputs; ``OBJID``/``SLITID``/``FWHM``/``MASKWIDTH``/``APER`` are rewritten by
``fire_echextobj``.

The IDL run overwrote the order-11 trace (see ``fire_findobj(last_order_xfrac_offset=)``); these
tests reproduce that with 0.05.

Tellurics (``/STD``, boxcar extraction, so Final ext2 is exactly the global ``fire_skymodel`` sky
that ``fire_findobj`` saw): same detections in all 21 orders; per-order |dTRACE| median <= 0.013,
p95 <= 0.057, max <= 0.16 pix (worst: 3054 order 13; typical p95 0.01).

Science frames (optimal extraction): Final ext2 is the sky *after* ``fire_localskysub`` replaced
it inside every order, not the global sky the finder used, so the input differs near the
object. Measured: faint objects (3050, 2026, 1023) per-order median |dTRACE| 0.05-0.8 pix and 1-3
orders near the S/N cut (sn 0.6-0.7 vs MIN_SN 0.5) kept here but extrapolated by IDL; bright
J0439 (1029) 0.06-0.35 pix. These are checked loosely (same object, same side of the slit) until
the sky stage provides the global sky.
"""
import numpy as np
import pytest
from astropy.io import fits

from firehose_pyro.echelle import findobj as F
from firehose_pyro.echelle import objstruct as OS
from firehose_pyro.echelle.traceset import tracesets_from_table
from firehose_pyro.validation.golden import golden_root

pytestmark = pytest.mark.golden


def _redux():
    root = golden_root()
    if root is None:
        return None
    r = root / "jan19" / "redux"
    return r if (r / "Object").is_dir() and (r / "Final").is_dir() else None


def _run(frame, arc, std):
    r = _redux()
    with fits.open(r / "Final" / f"f{frame}.fits.gz") as h:
        sci, ivar, sky = h[0].data, h[1].data, h[2].data
    wave = 10.0 ** fits.getdata(r / "Arcs" / f"ArcImg{arc}.fits.gz").astype(np.float64)
    ts = tracesets_from_table(fits.getdata(r / "Flat" / "Orders_3010.fits", 1))
    res = F.fire_findobj(sci - sky, ivar, wave, (ts[0], ts[1]), std=std, nfind=1, archive_shift=(44, 0),
                         last_order_xfrac_offset=0.05)
    gold, _ = OS.read(r / "Object" / f"Obj_{frame}.fits")
    return res, gold


def _extrapolated_idl(gold):
    """Orders IDL filled by extrapolation: they carry objstruct[0]'s PEAKFLUX (repeated value).

    Includes the order objstruct[0] itself came from when that one was detected (same value).
    """
    vals, counts = np.unique(gold["PEAKFLUX"][:20], return_counts=True)
    rep = vals[counts > 1]
    return set(np.nonzero(np.isin(gold["PEAKFLUX"][:20], rep))[0]) if rep.size else set()


TELLURICS = [("1043", "1037"), ("1026", "1025"), ("2030", "2026"), ("3054", "3050")]


@pytest.mark.skipif(_redux() is None, reason="no jan19 golden bundle (set FIREHOSE_GOLDEN)")
@pytest.mark.parametrize("frame,arc", TELLURICS, ids=[t[0] for t in TELLURICS])
def test_telluric_traces_match_idl(frame, arc):
    res, gold = _run(frame, arc, std=True)
    o = res.objstr
    assert len(o) == len(gold) == 21 and res.nobj == 1
    assert res.info.extrapolated == [] and _extrapolated_idl(gold) == set()
    d = np.abs(o["TRACE"] - gold["TRACE"])
    med, p95, mx = np.median(d, axis=1), np.percentile(d, 95, axis=1), d.max(axis=1)
    assert med.max() < 0.02 and np.median(p95) < 0.02 and p95.max() < 0.06 and mx.max() < 0.2, (med, p95, mx)
    np.testing.assert_allclose(o["XFRACPOS"], gold["XFRACPOS"], atol=2e-4)
    np.testing.assert_allclose(o["PEAKFLUX"], gold["PEAKFLUX"], rtol=2e-4)
    np.testing.assert_array_equal(o["ORDER"], gold["ORDER"])
    assert list(o["OBJ_ID"]) == list(gold["OBJ_ID"])
    np.testing.assert_allclose(o["YCEN"], gold["YCEN"], atol=0.2)


SCIENCE = [("3050", "3050"), ("2026", "2026"), ("1029", "1029"), ("1023", "1025")]


@pytest.mark.skipif(_redux() is None, reason="no jan19 golden bundle (set FIREHOSE_GOLDEN)")
@pytest.mark.parametrize("frame,arc", SCIENCE, ids=[s[0] for s in SCIENCE])
def test_science_traces_close_to_idl(frame, arc):
    res, gold = _run(frame, arc, std=False)
    o = res.objstr
    assert len(o) == 21 and res.nobj == 1 and set(o["OBJ_ID"]) == {"a"}
    d = np.abs(o["TRACE"] - gold["TRACE"])
    assert np.median(np.median(d, axis=1)) < 0.4, np.median(d, axis=1)
    assert np.median(d[:20]) < 0.4
    # the same object: fractional slit positions agree to ~1 pix in every order but 11
    assert np.max(np.abs(o["XFRACPOS"][:20] - gold["XFRACPOS"][:20])) < 0.02
    ours = {k - 1 for _, k in res.info.extrapolated if k < 21}
    idl = _extrapolated_idl(gold)
    assert len(ours ^ idl) <= 4, (sorted(ours), sorted(idl))
