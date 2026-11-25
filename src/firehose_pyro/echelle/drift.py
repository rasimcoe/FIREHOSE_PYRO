"""Measure how far tonight's order pattern has moved, instead of trusting hard-coded pixel positions.

FIRE's optics and detector shift slightly with each thermal cycle, so pixel
constants in the IDL order code go stale. This module measures the shift from
the traced orders, using the archived wavelength map
(``Calib/fire_wvmap_archive.fits.gz``) as the reference pattern. Nothing here
is in IDL; it replaces two kinds of hand-set numbers:

* the column shift of the archived wavelength map in ``fire_ordermask(/FSR)``
  (34 in the reference source, 44 in the IDL that reduced Jan 2019), and
* the rows where orders 29-31 are cut because they run off the left edge of
  the detector (49, 317, 660 in ``fire_ordermask``).

Archive shift. The archive's footprint (pixels with a wavelength) is a set of
order stripes. For every traced order and every 4th row we take the slit
centre, find the matching archive stripe and record ``centre - stripe
centre``. A line ``offset(x) = a + b (x - 1024)`` fits these well (rms ~0.5 pix,
``b`` ~ -0.007: the archive's order spacing is ~1.4% narrower than in 2019).
``a`` is the measured geometric offset. It is *not* the IDL archive shift: in
2019 ``a`` = 24.9-25.4 pix while the shift that reproduces the IDL masks is 44,
i.e. the IDL value was tuned on the FSR cuts, not on the footprint. So the
automatic shift keeps IDL's tuning and only follows the drift::

    shift = 44 + round(a - a_2019)

with ``a_2019`` the mean over the three Jan 2019 nights. ``a`` depends on
which edges are used (padding and the flat-stage tweak move the slit centre by
1-2 pix), so references exist for the raw traces (``kind='traced'``, OStr) and
for the flat-tweaked trace sets in ``Orders_*.fits`` (``kind='orders'``).

Row shift. Because the orders are curved, comparing at shifted archive rows
constrains a row shift ``dy`` too (2019: +1.1 to +1.6 rows relative to the
archive, the same on all nights to 0.15 rows). The automatic mode moves the
archive by ``round(dy - dy_2019)`` rows, which is 0 for Jan 2019, so IDL is
reproduced there; IDL itself never shifts the archive in rows.

Order numbers. The archive wavelength under each matched stripe gives the order
number from the grating equation (``m * lambda ~ const``), which checks the
IDL assumption that the leftmost traced order is 31.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

from firehose_pyro.echelle.ordermask import _wvmap_archive_raw, slits2mask
from firehose_pyro.echelle.traceset import TraceSet

ARCHIVE_REF_SHIFT = 44                 # IDL shift that reproduces the Jan 2019 golden masks
# Geometric offset a (pix, at x = 1024) measured on the three Jan 2019 nights, mean; see module docstring.
ARCHIVE_REF_OFFSET = {"traced": 25.0814, "orders": 23.2282}
# Row shift (archive -> tonight) measured on the Jan 2019 nights, mean; the archive is moved by round(dy - this).
ARCHIVE_REF_DY = {"traced": 1.497, "orders": 1.137}
# Left-edge column at which IDL's hand-set row cuts for orders 29-31 sit (Jan 2019 mean), per edge kind.
ROW_CUT_IDL = {31: 660, 30: 317, 29: 49}
ROW_CUT_XEDGE = {"traced": 33.06, "orders": 31.86}

_ROWS = np.arange(40, 2008, 4)
_COARSE = np.arange(-60, 111)          # coarse integer offsets scanned (pix)


@cache
def _archive_stripes():
    """Per detector row: centres of archive order stripes not touching the detector edges, and their wavelengths."""
    a = _wvmap_archive_raw()
    foot = a > 1.0
    out = []
    for r in range(a.shape[0]):
        d = np.diff(np.r_[0, foot[r].astype(np.int8), 0])
        s = np.nonzero(d == 1)[0]
        e = np.nonzero(d == -1)[0] - 1
        ok = (s > 0) & (e < foot.shape[1] - 1)
        c = (s[ok] + e[ok]) / 2.0
        out.append((c, a[r, np.round(c).astype(int)]))
    return out


@cache
def _archive_footprint_profile():
    """Archive footprint on the sampled rows (bool, (nrow, nx))."""
    return _wvmap_archive_raw()[_ROWS] > 1.0


@dataclass
class ArchiveMatch:
    """Result of :func:`match_archive`.

    ``offset``: traced slit centre minus archive stripe centre at x = 1024 (pix);
    ``stretch``: d(offset)/dx; ``rms``: scatter about the line (pix);
    ``nmatch``: number of (order, row) samples; ``coarse``: integer footprint
    overlap peak; ``orders``: order number of each trace from the grating
    equation; ``dy``: best row shift (archive rows -> tonight), if measured.
    """
    offset: float
    stretch: float
    rms: float
    nmatch: int
    coarse: int
    orders: np.ndarray
    dy: float | None = None


def _centres(tset_slits):
    left, right = tset_slits
    return (left.eval(np.arange(left.dims[1], dtype=np.float64))
            + right.eval(np.arange(right.dims[1], dtype=np.float64))) / 2.0


def _coarse_offset(tset_slits) -> int:
    """Integer column offset maximizing the overlap (IoU) of the archive footprint with the traced orders."""
    traced = slits2mask(tset_slits)[_ROWS] > 0
    foot = _archive_footprint_profile()
    best, best_s = -1.0, 0
    for s in _COARSE:
        f = np.roll(foot, s, axis=1)
        if s > 0:
            f[:, :s] = False
        elif s < 0:
            f[:, s:] = False
        iou = (f & traced).sum() / max((f | traced).sum(), 1)
        if iou > best:
            best, best_s = iou, int(s)
    return best_s


def _match(mid, a, b, window, dy=0):
    """Pair each (order, row) centre with the archive stripe nearest to the model prediction."""
    stripes = _archive_stripes()
    dd, xs, ords, waves = [], [], [], []
    for r in _ROWS:
        ra = r - int(round(dy))
        if ra < 0 or ra >= len(stripes):
            continue
        c, w = stripes[ra]
        if c.size == 0:
            continue
        m = mid[:, r]
        pred = m - (a + b * (m - 1024.0))
        j = np.argmin(np.abs(c[None, :] - pred[:, None]), axis=1)
        good = np.abs(c[j] - pred) < window
        dd.append((m - c[j])[good])
        xs.append(m[good])
        ords.append(np.nonzero(good)[0])
        waves.append(w[j][good])
    return np.concatenate(dd), np.concatenate(xs), np.concatenate(ords), np.concatenate(waves)


def _order_numbers(ords, waves, ntrace) -> np.ndarray:
    """Order number of each trace, from ``m * lambda = const`` with consecutive orders.

    ``lambda_i`` is the median archive wavelength under trace ``i``. For traces
    numbered ``m_i = m0 - i`` the products ``lambda_i * m_i`` must be equal; the
    integer ``m0`` minimizing their fractional scatter is chosen. This is
    independent of the grating constant and of the cryo factor.
    """
    idx = np.arange(ntrace)
    lam = np.array([np.median(waves[ords == i]) if np.any(ords == i) else np.nan for i in idx])
    ok = np.isfinite(lam)
    best, m0 = np.inf, 0
    for cand in range(ntrace, 3 * ntrace + 20):
        prod = lam[ok] * (cand - idx[ok])
        scat = np.std(prod) / np.mean(prod)
        if scat < best:
            best, m0 = scat, cand
    return np.where(ok, m0 - idx, -1)


def match_archive(tset_slits: tuple[TraceSet, TraceSet], dy: float = 0.0, measure_dy: bool = False) -> ArchiveMatch:
    """Measure the column offset between the traced orders and the archived wavelength map.

    ``tset_slits``: (left, right) edge trace sets. Robust to shifts of about
    +/-40 columns relative to 2019 (the coarse overlap scan locks onto the
    right stripes as long as the shift is below roughly half an order spacing).
    """
    mid = _centres(tset_slits)
    coarse = _coarse_offset(tset_slits)
    a, b = float(coarse) + 2.0, 0.0
    for window in (20.0, 8.0, 4.0):
        dd, xs, ords, waves = _match(mid, a, b, window, dy=dy)
        if dd.size < 50:
            raise RuntimeError("archive match failed: too few matched order samples")
        b, a = np.polyfit(xs - 1024.0, dd, 1)
    resid = dd - (a + b * (xs - 1024.0))
    orders = _order_numbers(ords, waves, mid.shape[0])
    res = ArchiveMatch(float(a), float(b), float(np.sqrt(np.mean(resid**2))), int(dd.size), coarse, orders)
    if measure_dy:
        res.dy = measure_row_shift(tset_slits, a, b)
    return res


def measure_row_shift(tset_slits, a: float, b: float, span: int = 45) -> float:
    """Row shift (archive -> tonight) minimizing the match scatter; parabola through the best 3-row step."""
    mid = _centres(tset_slits)
    steps = np.arange(-span, span + 1, 3)
    rms = []
    for dy in steps:
        dd, xs, _, _ = _match(mid, a, b, 4.0, dy=float(dy))
        p = np.polyfit(xs - 1024.0, dd, 1)
        rms.append(np.sqrt(np.mean((dd - np.polyval(p, xs - 1024.0)) ** 2)))
    rms = np.array(rms)
    i = int(np.clip(np.argmin(rms), 1, len(rms) - 2))
    y0, y1, y2 = rms[i - 1:i + 2]
    den = y0 - 2 * y1 + y2
    frac = 0.5 * (y0 - y2) / den if den > 0 else 0.0
    return float(steps[i] + 3.0 * np.clip(frac, -1, 1))


def auto_archive_shift(tset_slits: tuple[TraceSet, TraceSet],
                       kind: str = "orders") -> tuple[int, int, ArchiveMatch]:
    """Archive shift (columns, rows) for ``fire_ordermask(/FSR)`` that follows the measured drift.

    ``kind='traced'`` for raw traced edges (OStr), ``'orders'`` for the
    padded + flat-tweaked trace sets stored in ``Orders_*.fits``.

    The row shift is measured first (``k = round(dy - dy_2019)``, 0 on all Jan
    2019 nights); the column offset is then measured with the archive moved by
    ``k`` rows, so that a vertical drift of the curved orders does not leak into
    the column shift. Returns ``(col_shift, row_shift, match)`` with
    ``col_shift = 44 + round(offset - offset_2019)``.
    """
    m = match_archive(tset_slits)
    dy = measure_row_shift(tset_slits, m.offset, m.stretch)
    k = int(np.round(dy - ARCHIVE_REF_DY[kind]))
    if k:
        m = match_archive(tset_slits, dy=k)
    m.dy = dy
    return ARCHIVE_REF_SHIFT + int(np.round(m.offset - ARCHIVE_REF_OFFSET[kind])), k, m


def auto_row_cuts(left: TraceSet, kind: str = "orders") -> dict[int, int]:
    """Rows below which orders 31/30/29 are dropped, from where their left edge crosses the calibrated column.

    IDL keeps rows ``> cut``; here ``cut`` is the last row whose left edge is
    below ``ROW_CUT_XEDGE[kind]``. On the Jan 2019 nights this lands within a
    couple of rows of IDL's hand-set 660/317/49 (the hand-set rows do not
    correspond to one edge column on all three nights).
    """
    xl = left.eval(np.arange(left.dims[1], dtype=np.float64))
    out = {}
    for order in ROW_CUT_IDL:
        below = np.nonzero(xl[31 - order] < ROW_CUT_XEDGE[kind])[0]
        out[order] = int(below.max()) if below.size else -1
    return out
