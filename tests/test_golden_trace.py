"""Order tracing regression against IDL ``Flat/Orders_*.fits`` and ``Flat/OStr_fire_*.fits`` (needs FIREHOSE_GOLDEN).

What the IDL products are (from the legacy code):

* ``OStr_fire_N.fits`` is written by ``fire_traceorders`` and holds the
  *unpadded* traced edges (LHEDG/RHEDG, float32) and their Legendre
  coefficients (LHC/RHC). Nothing later rewrites it, so it is the direct
  reference for the tracing.
* ``Orders_N.fits`` was rewritten by ``fire_makeflat`` (``fire_superfast_superflat,
  /TWEAK``): coefficients 1..4 are the traced ones, coefficient 0 includes the
  pads (-4/+2) *and* the flat-stage illumination tweak, and the mask is
  ``fire_ordermask(tweaked tset, /FSR)``. (Its primary header has no FLATS card,
  confirming the rewrite.) The tweak is the flats stage, so here we (a) check
  ``ordermask`` bit-exactly on the IDL trace sets and (b) apply the IDL tweak
  offsets to our traces and count mask pixels that differ.
* Each night was traced from a single flat, ``fire_N.fits`` (GUI: one trace flat
  -> ``fire_proc`` with no keywords).
"""
import numpy as np
import pytest

from firehose_pyro.echelle.drift import auto_archive_shift
from firehose_pyro.echelle.ordermask import GOLDEN_ARCHIVE_SHIFT, ordermask
from firehose_pyro.echelle.trace import OrderStruct, findslits, read_orders, write_orders
from firehose_pyro.validation.golden import golden_root

pytestmark = pytest.mark.golden

RMS_TOL = 0.05        # pix, plan section 6
MASK_DIFF_MAX = 500   # pixels (of ~2e6 on-order), all must sit on an order boundary


def _cases():
    root = golden_root()
    if root is None:
        return []
    out = []
    for b in sorted(p for p in root.iterdir() if (p / "redux" / "Flat").is_dir()):
        for f in sorted((b / "redux" / "Flat").glob("OStr_fire_*.fits")):
            num = f.stem.split("_")[-1]
            if (b / "redux" / "Flat" / f"Orders_{num}.fits").is_file() and (b / "raw" / f"fire_{num}.fits").exists():
                out.append((b, num))
    return out


CASES = _cases()
skip = pytest.mark.skipif(not CASES, reason="no golden bundles with Flat/Orders_*.fits (set FIREHOSE_GOLDEN)")


@skip
@pytest.mark.parametrize("bundle,num", CASES, ids=lambda x: getattr(x, "name", x))
def test_ordermask_bitexact_on_idl_tracesets(bundle, num):
    gmask, gts = read_orders(bundle / "redux" / "Flat" / f"Orders_{num}.fits")
    m = ordermask(gts, fsr=True, archive_shift=GOLDEN_ARCHIVE_SHIFT)
    np.testing.assert_array_equal(m, gmask)
    # the automatic archive shift (default) reproduces 44 and hence the IDL mask
    assert auto_archive_shift(gts, kind="orders")[:2] == (GOLDEN_ARCHIVE_SHIFT, 0)
    np.testing.assert_array_equal(ordermask(gts, fsr=True), gmask)


@skip
@pytest.mark.parametrize("bundle,num", CASES, ids=lambda x: getattr(x, "name", x))
def test_orders_file_roundtrip(bundle, num, tmp_path):
    gmask, gts = read_orders(bundle / "redux" / "Flat" / f"Orders_{num}.fits")
    write_orders(tmp_path / "o.fits", gmask, gts)
    m2, ts2 = read_orders(tmp_path / "o.fits")
    np.testing.assert_array_equal(m2, gmask)
    for a, b in zip(gts, ts2, strict=True):
        np.testing.assert_array_equal(a.coeff, b.coeff)
        assert (a.xmin, a.xmax, a.dims) == (b.xmin, b.xmax, b.dims)
    g = OrderStruct.read(bundle / "redux" / "Flat" / f"OStr_fire_{num}.fits")
    g.write(tmp_path / "s.fits")
    back = OrderStruct.read(tmp_path / "s.fits")
    np.testing.assert_array_equal(back.lhedg, g.lhedg)
    np.testing.assert_array_equal(back.rhc, g.rhc)


@skip
@pytest.mark.parametrize("bundle,num", CASES, ids=lambda x: getattr(x, "name", x))
def test_trace_matches_idl(bundle, num, tmp_path):
    flat = bundle / "raw" / f"fire_{num}.fits"
    res = findslits(str(flat), orderfile=tmp_path / f"Orders_{num}.fits",
                    ordr_str_file=tmp_path / f"OStr_fire_{num}.fits")
    g = OrderStruct.read(bundle / "redux" / "Flat" / f"OStr_fire_{num}.fits")
    np.testing.assert_array_equal(res.ordr_str.order, g.order)
    assert (res.archive_shift, res.archive_row_shift) == (GOLDEN_ARCHIVE_SHIFT, 0)   # 'auto' from our traces
    np.testing.assert_array_equal(res.archive_match.orders, g.order)   # numbering confirmed from wavelengths

    rms_l = np.sqrt(np.mean((res.ordr_str.lhedg - g.lhedg) ** 2, axis=1))
    rms_r = np.sqrt(np.mean((res.ordr_str.rhedg - g.rhedg) ** 2, axis=1))
    print(f"\n{bundle.name}/{num}: edge RMS per order (pix) left max {rms_l.max():.4f}, right max {rms_r.max():.4f}")
    assert rms_l.max() < RMS_TOL and rms_r.max() < RMS_TOL

    # file written by findslits reads back as what was returned
    m_file, ts_file = read_orders(tmp_path / f"Orders_{num}.fits")
    np.testing.assert_array_equal(m_file, res.ordermask)
    np.testing.assert_array_equal(ts_file[0].coeff, res.tset_slits[0].coeff)

    # Order mask: apply the IDL flat-stage coefficient-0 offsets (pads + tweak) to our traces
    gmask, gts = read_orders(bundle / "redux" / "Flat" / f"Orders_{num}.fits")
    left, right = res.left.copy(), res.right.copy()
    left.coeff[:, 0] += gts[0].coeff[:, 0] - g.lhc[:, 0].astype(np.float64)
    right.coeff[:, 0] += gts[1].coeff[:, 0] - g.rhc[:, 0].astype(np.float64)
    m = ordermask((left, right), fsr=True, archive_shift=GOLDEN_ARCHIVE_SHIFT)
    diff = np.argwhere(m != gmask)
    print(f"{bundle.name}/{num}: order-mask pixels differing: {len(diff)}")
    assert len(diff) <= MASK_DIFF_MAX
    # every differing pixel is next to a boundary of the IDL mask: an order edge
    # (column rounding) or an FSR row cut (slit-centre column truncation moves it by a row)
    n_rowcut = 0
    for y, x in diff:
        if np.unique(gmask[y, max(x - 1, 0):x + 2]).size > 1:
            continue
        assert np.unique(gmask[max(y - 1, 0):y + 2, x]).size > 1, (y, x)
        n_rowcut += 1
    print(f"{bundle.name}/{num}:   of which at FSR row cuts: {n_rowcut}")


# ----------------------------------------------------------------------------- drift robustness
SHIFTS = [(5, 0), (-5, 0), (15, 0), (-15, 0), (30, 0), (-30, 0), (0, 10), (0, -10), (30, 10), (-30, -10)]
REF = 4   # H2RG reference-pixel border (dark); it does not move when the optics drift


def _shift_image(img, dx, dy):
    """Move the light-sensitive area by (dx, dy), replicating its edge into the vacated strip; keep the border."""
    a = img[REF:-REF, REF:-REF]
    ny, nx = a.shape
    p = np.pad(a, ((abs(dy), abs(dy)), (abs(dx), abs(dx))), mode="edge")
    out = img.copy()
    out[REF:-REF, REF:-REF] = p[abs(dy) - dy:abs(dy) - dy + ny, abs(dx) - dx:abs(dx) - dx + nx]
    return out


@pytest.fixture(scope="module")
def night1_flat():
    if not CASES:
        pytest.skip("no golden bundles")
    from firehose_pyro.echelle.proc import proc
    bundle, num = CASES[0]
    flux = proc(str(bundle / "raw" / f"fire_{num}.fits")).flux
    return flux, findslits(f"fire_{num}.fits", image=flux)


@skip
@pytest.mark.parametrize("dx,dy", SHIFTS, ids=lambda v: str(v))
def test_trace_follows_shifted_flat(night1_flat, dx, dy):
    """The first night's flat moved by (dx, dy) pixels: same 21 orders, numbered right, archive shift follows."""
    flux, base = night1_flat
    res = findslits("shifted.fits", image=_shift_image(flux, dx, dy))
    assert list(res.archive_match.orders) == list(range(31, 10, -1))
    assert res.archive_shift == base.archive_shift + dx
    assert res.archive_row_shift == base.archive_row_shift + dy
    # edges move with the image where they are on the detector in both frames (rows of the order mask)
    rms = {}
    for side, new, old in (("L", res.left, base.left), ("R", res.right, base.right)):
        for i in range(21):
            rows = np.nonzero((base.ordermask == 31 - i).any(axis=1))[0]
            rows = rows[(rows + dy >= 0) & (rows + dy < 2048)]
            xo = old.eval(rows.astype(np.float64))[i] + dx
            d = new.eval((rows + dy).astype(np.float64))[i] - xo
            on = (xo > abs(dx) + 2 * REF) & (xo < 2047 - abs(dx) - 2 * REF)
            rms[(31 - i, side)] = float(np.sqrt(np.mean(d[on] ** 2))) if on.any() else 0.0
    worst_2911 = max(v for (o, _), v in rms.items() if o <= 29)
    print(f"\nshift ({dx},{dy}): archive shift {res.archive_shift}/{res.archive_row_shift}; edge RMS orders 29-11 "
          f"<= {worst_2911:.3f}; 31L {rms[(31, 'L')]:.2f} 31R {rms[(31, 'R')]:.2f} "
          f"30L {rms[(30, 'L')]:.2f} 30R {rms[(30, 'R')]:.2f}")
    assert worst_2911 < 0.1
    # the order mask moves too (orders 29-11, away from the strips shifted in)
    moved = _shift_image(base.ordermask, dx, dy)
    inner = (slice(abs(dy) + 60, 2048 - abs(dy) - 60), slice(abs(dx) + 10, 2048 - abs(dx) - 10))
    a, b = res.ordermask[inner], moved[inner]
    sel = (a < 30) & (b < 30)
    ndiff = int((a[sel] != b[sel]).sum())
    print(f"   mask pixels differing (orders 29-11): {ndiff}; including 30/31: {int((a != b).sum())}")
    assert ndiff < 2000
