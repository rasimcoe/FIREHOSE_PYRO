"""Drift measurement against the archived wavelength map, and drift-robust edge pairing (synthetic data)."""
import numpy as np
import pytest
from scipy import ndimage

from firehose_pyro.echelle import trace as T
from firehose_pyro.echelle.drift import auto_archive_shift, auto_row_cuts, match_archive
from firehose_pyro.echelle.ordermask import _wvmap_archive_raw, ordermask, wvmap_archive
from firehose_pyro.echelle.traceset import TraceSet


def _footprint_flat(dx, dy):
    """A flat whose orders are the archive's order footprint moved by (dx, dy) pixels."""
    foot = (_wvmap_archive_raw() > 1).astype(np.float32)
    f = np.roll(np.roll(foot, dx, axis=1), dy, axis=0)
    return ndimage.gaussian_filter(50 + 3000 * f, 1.0).astype(np.float32)


@pytest.fixture(scope="module")
def traced_pair():
    return [T.traceorders(_footprint_flat(dx, dy)) for dx, dy in ((0, 0), (20, 8))]


def test_archive_match_follows_shift(traced_pair):
    r0, r1 = traced_pair
    for r in (r0, r1):                                    # order check ran and confirmed 31..11
        assert list(r.archive_match.orders) == list(range(31, 10, -1))
    c0, k0, m0 = auto_archive_shift((r0.left, r0.right), kind="traced")
    c1, k1, m1 = auto_archive_shift((r1.left, r1.right), kind="traced")
    assert abs(m0.dy) < 0.5 and abs(m1.dy - 8) < 0.5
    assert abs((m1.offset - m0.offset) - 20) < 0.5
    assert c1 - c0 == 20 and abs((k1 - k0) - 8) <= 1
    assert m0.rms < 1.0


def test_order_numbers_detect_misnumbering(traced_pair):
    r0 = traced_pair[0]
    # drop the first order: the remaining 20 traces must be recognized as 30..11
    left = TraceSet(r0.left.coeff[1:], r0.left.xmin, r0.left.xmax, dims=r0.left.dims)
    right = TraceSet(r0.right.coeff[1:], r0.right.xmin, r0.right.xmax, dims=r0.right.dims)
    assert list(match_archive((left, right)).orders) == list(range(30, 10, -1))


def test_wvmap_archive_row_shift():
    a0 = wvmap_archive(44)
    a1 = wvmap_archive(44, row_shift=5)
    np.testing.assert_array_equal(a1[5:], a0[:-5])
    assert np.all(a1[:5] == 0)


def test_robust_pairing_handles_spurious_section_peak():
    # rising/falling edges of 3 orders, plus a spurious extra front inside order 2 and a leading back
    mid = np.zeros(400, dtype=np.float32)
    fronts = np.array([50, 150, 170, 250])
    backs = np.array([10, 110, 210, 310])
    mid[fronts] = [5, 5, 1, 5]
    mid[backs] = -5
    f, b = T._pair_edges_robust(fronts, backs, mid, 3, 20, 300)
    np.testing.assert_array_equal(f, [50, 150, 250])
    np.testing.assert_array_equal(b, [110, 210, 310])


def test_auto_row_cuts_and_option():
    lefts = 100 + 90 * np.arange(21.0)
    lc = np.zeros((21, 3))
    rc = np.zeros((21, 3))
    lc[:, 0], rc[:, 0] = lefts, lefts + 60
    lc[:3, 1] = 400.0                       # orders 31-29 rise from x = lefts-400 at row 0
    rc[:3, 1] = 400.0
    left, right = TraceSet(lc, 0.0, 2047.0), TraceSet(rc, 0.0, 2047.0)
    cuts = auto_row_cuts(left, kind="traced")
    xl = left.eval(np.arange(2048.0))
    for order, row in cuts.items():
        assert xl[31 - order, row] < 33.06 <= xl[31 - order, row + 1]
    m = ordermask((left, right), row_cuts="auto")
    i = 0                                   # order 31: kept only above its cut
    col = int(round(xl[i, cuts[31] + 5])) + 5
    assert m[cuts[31] + 5, col] == 31 and m[cuts[31] - 5, col] == 0
    with pytest.raises(ValueError):
        ordermask((left, right), row_cuts="bogus")
