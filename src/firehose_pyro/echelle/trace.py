"""Echelle order tracing: find and trace the left/right edges of the 21 FIRE orders.

Ports of ``Flat/fire_findslits.pro`` (``fire_findslits``), ``Flat/fire_traceorders.pro``
(``fire_traceorders``) and ``Flat/fire_find_edges.pro`` (``fire_find_edges``,
``fire_find_sawtooth_peaks``), with numpy ports of the idlutils/xidl helpers they
call: ``trace_crude``, ``trace_fweight``, ``trace_gweight`` (C code in idlutils,
``src/trace/*.c``), ``djs_median``, ``djs_maskinterp``, ``djs_iterstat`` and
xidl ``long_find_nminima``.

Orientation: images are numpy ``(ny, nx)`` = (spectral row, spatial column), the
``proc`` output orientation; IDL ``image[x, y]`` is ``image[y, x]`` here. Traces
are arrays ``(ntrace, ny)`` giving the spatial column of an edge at every row;
trace ``i`` (left to right) is order ``31 - i``.

Algorithm (as IDL): 5x5 median of the processed flat; interpolate over pixels
< 10 along x, then y; correlate each row with a 26-pixel saw-tooth kernel
(``cimg``: > 0 on left edges, < 0 on right edges); median of rows 1250-1260
gives a 1-D cut where ``fire_find_edges`` picks 21 positive and 21 negative
peaks; ``trace_crude`` follows each edge from row 1255 and a 4-term Legendre
fit makes the crutch; 12 iterations of flux-weighted recentering + 5-term fit
(``maxdev=1``) and 12 of Gaussian-weighted recentering + fit give the final
edges. ``Orders`` gets the edges padded by 4 (left) and 2 (right) pixels;
``OStr`` keeps the unpadded ones.

Deviations from IDL (documented, flagged for the owner):

* ``long_find_nminima`` (start position of each edge inside its window) fits a
  Gaussian with ``mpfitpeak``; here the same model is fit with
  ``scipy.optimize.curve_fit``. This only seeds ``trace_crude`` (whose first
  recentering is clamped to +/-0.1 pix), and the 24 recentering iterations
  that follow erase sub-pixel differences in the seed.
* The ``x_fndpeaks`` fallback, used by IDL only when ``fire_find_edges`` does
  not return 21 edges, is not ported. Instead a position-based edge pairing
  runs (``find_edges(robust=True)``), which survives drifts of the order
  pattern that break the IDL bookkeeping; if that fails too we raise
  :class:`TraceError` (or an ``edit_edges`` callback supplies the edges,
  replacing the ``/INTER`` ``f_splot`` editing). The traced orders are checked
  against the archived wavelength map (``check_orders``), so a mis-numbering
  cannot pass silently.
* Several traced flats (``FIRE_COMBINE_FLATS``) are not combined here; pass a
  combined image with ``image=``.
* The IDL ``/CHK`` display (``xatv``) becomes the optional ``chk`` callback.
* IDL ``median(x, 4, /even)`` (inside ``djs_median``) is assumed to use the
  window ``i-2 .. i+1``; it only shifts the trace seed (see above).

Drift-sensitive constants (audit, see also :mod:`firehose_pyro.echelle.drift`):

* Central cut rows ``y1:y2 = 1250:1260`` and ``trace_crude`` start row 1255:
  need all 21 orders to cross those rows; at row 1255 order 31's left edge is
  at x~154 and order 11's right edge at x~1962, so the pattern may move by
  about -150/+85 columns before an order leaves the cut. Tested: -80..+70
  columns (+80 drops order 11 and is caught by the order check), +/-30 rows.
* ``nsecs=10`` piecewise cutoff of ``fire_find_edges``: an edge near a section
  boundary (multiples of 204.8 px) creates a spurious peak and the IDL
  bookkeeping fails (happens at shifts of -15, +30, +-60 columns for Jan 2019);
  handled by the robust pairing fallback.
* Order widths 20..300 (orders are 55-115 px wide), ``ksize``, pads, radii:
  relative scales, not positions; not drift-sensitive.
* Order numbering 31..11 from the left: checked against the archived
  wavelengths (``check_orders``).
* The 4-pixel reference border of the H2RG is fixed; edges within ``ksize`` of
  it are poorly measured. With IDL's fitting (all rows weight 1), the parts of
  orders 30/31 that run off the left edge at low rows make those edges depend
  on the starting guess: under 5-30 column shifts they move by 0.1-0.8 pix RMS
  (31L up to 5 pix at +30), while orders 29..11 follow to < 0.05 pix.
  ``ignore_failed=True`` (off by default) fixes this (<= 0.1 pix, 1 pix for 31L
  at +30) at the cost of moving order 31's right edge by 0.4-0.8 pix RMS and
  order 30 by ~0.1 pix relative to IDL on the 2019 nights.

IDL quirks noted (harmless, not copied): ``fire_findslits`` tests the misspelled
keyword ``TRACEFFLAT``; ``fire_traceorders`` builds an order mask it never uses
and its right-edge ``x_fndpeaks`` fallback hard-codes 21 orders. The order mask
for ``/FSR`` depends on an archive shift that differs between the reference
source and the golden run; see :mod:`firehose_pyro.echelle.ordermask`.

Golden result (Jan 2019, flats fire_1010/2010/3010): edge RMS per order
<= 0.02 pix against ``OStr_fire_*.fits`` (tolerance 0.05).
"""
from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from astropy.io import fits
from scipy.optimize import curve_fit

from firehose_pyro.echelle import _idl_numerics as idl
from firehose_pyro.echelle.ordermask import ordermask
from firehose_pyro.echelle.traceset import (  # noqa: F401  (OStr/Orders IO re-exported for callers)
    OrderStruct,
    SlitSet,
    TraceSet,
    read_orders,
    write_orders,
    xy2traceset,
)

log = logging.getLogger(__name__)

NORDERS = 21
TOP_ORDER = 31


class TraceError(RuntimeError):
    """Order edges could not be found automatically."""


# ============================================================ IDL numerics (shared, see _idl_numerics)
def idl_median_filter(img: np.ndarray, width: int) -> np.ndarray:
    """IDL ``median(img, width)`` (``djs_median(width=)``, boundary 'none'): :func:`_idl_numerics.idl_median_filter`."""
    return idl.idl_median_filter(img, width)


def djs_median_reflect_1d(a: np.ndarray, width: int) -> np.ndarray:
    """idlutils ``djs_median(a, width=w, boundary='reflect')`` of a 1-D array, in float64 (:func:`idl.djs_median`)."""
    return idl.djs_median(np.asarray(a, dtype=np.float64), width)


djs_maskinterp = idl.djs_maskinterp


def sawtooth_kernel(ksize: int) -> np.ndarray:
    """``[-(1..ksize), ksize..1] / (2*ksize)`` from ``fire_traceorders``."""
    k = np.arange(1, ksize + 1, dtype=np.float64)
    return np.concatenate([-k, k[::-1]]) / (2.0 * ksize)


def idl_convol_rows(img: np.ndarray, kern: np.ndarray) -> np.ndarray:
    """IDL ``convol(img, kern, /center, /edge_truncate)`` with a 1-D kernel along IDL x (numpy axis 1), float64."""
    return idl.convol(np.asarray(img, dtype=np.float64), np.asarray(kern)[None, :])


def iterstat_sigma(x: np.ndarray, sigrej: float = 3.0, maxiter: int = 10) -> float:
    """``djsig`` = sigma from idlutils ``djs_iterstat`` (no invvar)."""
    return float(idl.djs_iterstat(x, sigrej=sigrej, maxiter=maxiter)[2])


trace_fweight = idl.trace_fweight
trace_gweight = idl.trace_gweight


def trace_crude(img, xstart, ystart, radius=3.0, nave=5, maxerr=0.2, maxshift=0.1, maxshift0=0.5):
    """idlutils ``trace_crude`` (:func:`_idl_numerics.trace_crude`) with traces as rows.

    Returns ``(xset, xerr)`` with shape ``(ntrace, ny)``.
    """
    xset, _, xerr = idl.trace_crude(img, xstart, int(ystart), radius=radius, nave=nave, maxerr=maxerr,
                                    maxshift=maxshift, maxshift0=maxshift0, return_xerr=True)
    return xset.T.astype(np.float64), xerr.T.astype(np.float64)


# ============================================================ xidl long_find_nminima
def _gauss_const(x, a, mu, sig, c):
    return a * np.exp(-0.5 * ((x - mu) / sig) ** 2) + c


def find_nminima1(yflux: np.ndarray, width: int = 3) -> float:
    """xidl ``long_find_nminima(y, nfind=1, width=w)``: sub-pixel position of the global minimum.

    IDL fits a negative Gaussian + constant (``mpfitpeak``) to the points within
    ``width`` of the minimum; here ``scipy.optimize.curve_fit`` does the same.
    Falls back to the integer minimum on the same error conditions as
    ``long_zfitmin`` (fit fails, positive amplitude, centre outside the window,
    minimum at an end).
    """
    y = np.asarray(yflux, dtype=np.float64)
    n = y.size
    if n == 1:
        return 0.0
    x = np.arange(n, dtype=np.float64)
    imin = int(np.argmin(y))
    xguess = x[imin]
    if imin == 0 or imin == n - 1 or y.min() == y.max():
        return xguess
    sel = (x >= xguess - width) & (x <= xguess + width)
    tx, ty = x[sel] - xguess, y[sel]
    if tx.size < 3:
        return xguess
    if tx.size == 3:
        c = np.linalg.solve(np.vstack([np.ones(3), tx, tx**2]).T, ty)
        if c[2] < 0:
            return xguess
        xbest = -c[1] / (2 * c[2]) + xguess
    else:
        try:
            p0 = [ty.min() - np.median(ty), 0.0, max(width / 2.0, 1.0), np.max(ty)]
            p, _ = curve_fit(_gauss_const, tx, ty, p0=p0, maxfev=2000)
        except (RuntimeError, ValueError):
            return xguess
        if p[0] > 0:
            return xguess
        xbest = p[1] + xguess
    if xbest < xguess - width or xbest > xguess + width:
        return xguess
    return float(xbest)


# ============================================================ fire_find_edges
def find_sawtooth_peaks(mid_line: np.ndarray, cutoff: np.ndarray, min_width: int = 2) -> np.ndarray | None:
    """Port of ``fire_find_sawtooth_peaks`` (``Flat/fire_find_edges.pro``): peak of each run above ``cutoff``."""
    sig = (mid_line >= cutoff).astype(np.int16)
    if not sig.any():
        log.error("fire_find_sawtooth_peaks: no signal found")
        return None
    diffs = sig - np.roll(sig, 1)
    diffs[0] = 1 if sig[0] == 1 else 0
    firsts = np.nonzero(diffs == 1)[0]
    lasts = np.nonzero(diffs == -1)[0]
    if firsts.size > lasts.size:
        firsts = firsts[:lasts.size]
    if lasts.size > firsts.size:
        lasts = lasts[:firsts.size]
    if lasts.size == 0 or lasts[0] <= firsts[0]:
        log.error("fire_find_sawtooth_peaks: something weird going on with edges")
        return None
    widths = lasts - firsts
    good = widths >= min_width
    if good.any():
        firsts, lasts = firsts[good], lasts[good]
    edges = np.zeros(firsts.size, dtype=np.int64)
    for i, (f, last) in enumerate(zip(firsts, lasts, strict=True)):
        tmp = np.asarray(mid_line[f:last + 1], dtype=np.float32)
        d1 = (tmp - np.roll(tmp, 1)).astype(np.float64)       # float32 difference, then double
        d1[0] = 0.0
        vals1 = np.concatenate([[0.0], np.cumsum(d1)])
        vals2 = np.concatenate([[0.0], np.cumsum(d1[::-1])])[::-1]
        vals = vals1 - vals2
        max_ind = np.nonzero(vals == vals.max())[0][-1] - 1
        edges[i] = max_ind + f
    return edges


def find_edges(mid_line: np.ndarray, nsecs: int = 10, nord: int = NORDERS, min_order_width: int = 20,
               max_order_width: int = 300, robust: bool = True):
    """Port of ``fire_find_edges`` with ``/SAW_TOOTH`` (the only mode ``fire_traceorders`` uses).

    ``mid_line`` is the saw-tooth-filtered cut across the orders. Returns
    ``(front_edges, back_edges, front_vals, back_vals)`` (edges as float64 pixel
    indices), or ``None`` when IDL would return its 0 error value.

    ``robust=True`` (not IDL): when the IDL bookkeeping fails or does not give
    ``nord`` orders, where IDL falls back to ``x_fndpeaks``, use
    :func:`_pair_edges_robust` instead. The IDL path fails when an order edge
    falls near one of the ``nsecs`` section boundaries of the piecewise-constant
    cutoff (a spurious peak appears there), which a drift of the order pattern
    by ~15 columns can cause. Results where the IDL path succeeds are unchanged.
    """
    mid_line = np.asarray(mid_line, dtype=np.float32)
    nx = mid_line.size
    pix_per_sec = float(nx) / float(nsecs)
    noise = np.zeros(nx)
    siglev = np.zeros(nx)
    for i in range(nsecs):
        first = int(pix_per_sec * i)
        last = nx - 1 if i == nsecs - 1 else min(int(pix_per_sec * (i + 1) - 1), nx - 1)
        srt = np.sort(mid_line[first:last + 1])
        noise[first:last + 1] = srt[int(pix_per_sec / 2)]
        siglev[first:last + 1] = srt[int((9 * pix_per_sec) / 10)]
    cutoff = (3.1 if nord == 1 else 0.5) * (noise + siglev)

    front = find_sawtooth_peaks(mid_line, cutoff)
    if front is None or front.size == 1:
        return None
    back = find_sawtooth_peaks(-mid_line, cutoff)
    if back is None or back.size == 1:
        return None

    pairs = _pair_edges_idl(front, back, nord, min_order_width, max_order_width)
    if robust and (pairs is None or pairs[0].size != nord):
        log.warning("fire_find_edges: IDL edge bookkeeping failed; pairing edges robustly")
        pairs = _pair_edges_robust(front, back, mid_line, nord, min_order_width, max_order_width)
    if pairs is None:
        return None
    front, back = pairs
    return front.astype(np.float64), back.astype(np.float64), mid_line[front], mid_line[back]


def _pair_edges_idl(front, back, nord, min_order_width, max_order_width):
    """The edge bookkeeping of ``fire_find_edges`` (codes 1-4, width filter, drop a 22nd order)."""
    nf, nb = front.size, back.size
    if nf == nb:
        if back[0] < front[0] and front[-1] > back[-1]:
            front, back = front[:-1], back[1:]
        elif back[0] < front[0] or front[-1] > back[-1]:
            log.error("fire_find_edges: bad edges (code 1)")
            return None
    elif nf == nb + 1:
        if front[0] < back[0] and front[-1] > back[-1]:
            front = front[:-1]
        else:
            log.error("fire_find_edges: bad edges (code 2)")
            return None
    elif nb == nf + 1:
        if back[0] < front[0] and back[-1] > front[-1]:
            back = back[1:]
        else:
            log.error("fire_find_edges: bad edges (code 3)")
            return None
    else:
        log.error("fire_find_edges: bad edges (code 4)")
        return None

    widths = back - front
    badw = (widths < min_order_width) | (widths > max_order_width)
    if badw.any():
        if badw.all():
            log.error("fire_find_edges: no good orders found")
            return None
        front, back = front[~badw], back[~badw]
    if front.size == nord + 1:
        front, back = front[1:], back[1:]
    return front, back


def _pair_edges_robust(front, back, mid_line, nord, min_order_width, max_order_width):
    """Pair rising (front) and falling (back) edges by position (not IDL).

    Walks the merged, sorted edge list; of several fronts in a row keeps the
    strongest (largest ``mid_line``), of several backs the most negative; pairs
    each front with the following back; drops pairs of implausible width; if
    one pair too many remains, drops the first (partial order 32), as IDL does.
    The order numbering is then checked against the archived wavelengths by
    :func:`traceorders`.
    """
    ev = sorted([(int(x), +1) for x in front] + [(int(x), -1) for x in back])
    merged = []
    for x, kind in ev:
        if merged and merged[-1][1] == kind:
            px = merged[-1][0]
            stronger = mid_line[x] > mid_line[px] if kind > 0 else mid_line[x] < mid_line[px]
            if stronger:
                merged[-1] = (x, kind)
            continue
        merged.append((x, kind))
    pf, pb = [], []
    for (x0, k0), (x1, k1) in zip(merged[:-1], merged[1:], strict=True):
        if k0 > 0 and k1 < 0 and min_order_width <= x1 - x0 <= max_order_width:
            pf.append(x0)
            pb.append(x1)
    if len(pf) == nord + 1:
        pf, pb = pf[1:], pb[1:]
    if not pf:
        return None
    return np.array(pf, dtype=np.int64), np.array(pb, dtype=np.int64)


# ============================================================ fire_traceorders
@dataclass
class TraceResult:
    """Output of :func:`traceorders`.

    ``tset_slits``: padded (left, right) trace sets written to ``Orders_*.fits``;
    ``left``/``right``: unpadded fits; ``ordr_str``: the ``OStr`` table;
    ``ordermask``: ``fire_ordermask(tset_slits, /FSR)`` (only from :func:`findslits`).
    """
    tset_slits: tuple[TraceSet, TraceSet]
    left: TraceSet
    right: TraceSet
    ordr_str: OrderStruct
    xstart: np.ndarray
    xend: np.ndarray
    fsum: np.ndarray
    cimg: np.ndarray = field(repr=False)
    ordermask: np.ndarray | None = field(default=None, repr=False)   # set by findslits
    archive_match: object | None = None          # drift.ArchiveMatch, if the order check ran
    archive_shift: int | None = None             # set by findslits
    archive_row_shift: int | None = None         # set by findslits


def sawtooth_image(image: np.ndarray, ksize: int = 13) -> np.ndarray:
    """``cimg`` of ``fire_traceorders``: fill pixels < 10 (x, then y), correlate with the saw-tooth kernel."""
    img = np.asarray(image, dtype=np.float32)
    t1 = djs_maskinterp(img, img < 10.0, axis=1)       # IDL iaxis=0
    t2 = djs_maskinterp(t1, t1 < 10.0, axis=0)          # IDL iaxis=1
    return idl_convol_rows(t2, sawtooth_kernel(ksize)).astype(np.float32)


def traceorders(image: np.ndarray, ksize: int = 13, y1: int = 1250, y2: int = 1260, norders: int = NORDERS,
                radius: float = 5.0, nave: int = 7, maxshifte: float = 1.0, maxshift0: float = 0.1,
                maxerr: float = 0.1, ncoeff: int = 4, left_pad: float = 4.0, right_pad: float = 2.0,
                niter: int = 12, edit_edges: Callable | None = None, chk: Callable | None = None,
                check_orders: bool = True, ignore_failed: bool = False, edge_guard: int = 4) -> TraceResult:
    """Port of ``Flat/fire_traceorders.pro`` (``fire_traceorders``, ``/CRUDE`` path).

    ``image``: processed (and median-filtered) trace flat, numpy ``(ny, nx)``.
    ``edit_edges(fsum, xleft, xright, image=image, row=ycen) -> (xleft, xright)``: optional
    hook replacing the ``/INTER`` editing (IDL ``f_splot`` of ``fsum`` with the left, then the
    right edge seeds); ``xleft``/``xright`` are None when automatic finding failed. ``image``
    is the trace image and ``row`` the reference row of ``fsum`` (for an image display).
    ``chk(image, left_edges, right_edges)``: optional display hook (IDL ``/CHK``).
    ``check_orders``: match the traces to the archived wavelength map
    (:func:`firehose_pyro.echelle.drift.match_archive`) and raise
    :class:`TraceError` unless the traced orders are 31..11 left to right (IDL
    assumes this without checking). Not in IDL.
    ``ignore_failed`` (not IDL, default off): give zero weight in the edge fits
    to rows where recentering failed or the edge lies within ``ksize`` of the
    ``edge_guard``-pixel reference border. IDL fits those rows at weight 1 with
    the trace stuck at its previous guess, which makes the edges of orders 30/31
    (partly off the detector at low rows) depend on the starting guess.
    """
    image = np.asarray(image, dtype=np.float32)
    ny, nx = image.shape
    if y1 > y2 or y1 < 0 or y2 > ny - 1:
        raise ValueError("Invalid values for Y1,Y2")
    cimg = sawtooth_image(image, ksize)
    fsum = np.median(cimg[y1:y2 + 1, :], axis=0).astype(np.float32)

    found = find_edges(fsum, nsecs=10, nord=norders)
    xleft = xright = None
    if found is not None:
        xleft, xright = found[0], found[1]
    ok = xleft is not None and xleft.size == norders and xright.size == norders
    if edit_edges is not None:
        xleft, xright = edit_edges(fsum, xleft, xright, image=image, row=(y1 + y2) / 2.0)
        ok = xleft is not None and xright is not None
        if ok:
            xleft, xright = np.atleast_1d(np.asarray(xleft, np.float64)), np.atleast_1d(np.asarray(xright, np.float64))
            ok = xleft.size == norders and xright.size == norders
    if not ok:
        n_l = 0 if xleft is None else xleft.size
        n_r = 0 if xright is None else xright.size
        raise TraceError(f"fire_find_edges found {n_l} left / {n_r} right edges, expected {norders} "
                         "(after the robust pairing; IDL would try x_fndpeaks). Supply edges via edit_edges=.")
    xleft = np.sort(xleft)
    xright = np.sort(xright)

    xstart = np.zeros(norders)
    xend = np.zeros(norders)
    for i in range(norders):
        seg = fsum[int(xleft[i]):int(xright[i]) + 1]
        f_iord = djs_median_reflect_1d(seg, 4)
        xstart[i] = find_nminima1(-f_iord, width=3) + xleft[i]
        xend[i] = find_nminima1(f_iord, width=3) + xleft[i]
    swap = xend < xstart                                # make sure xstart is always before xend
    xstart[swap], xend[swap] = xend[swap], xstart[swap].copy()

    ycen = (y1 + y2) / 2.0
    minval = -iterstat_sigma(cimg)
    rows = np.broadcast_to(np.arange(ny, dtype=np.float64), (norders, ny))
    irows = rows.astype(np.int64)

    def crude(img, x0):
        xpos, xerr = trace_crude(np.maximum(img, minval), x0, ycen, radius=radius, nave=nave, maxerr=maxerr,
                                 maxshift=maxshifte, maxshift0=maxshift0)
        ts, _, _ = xy2traceset(rows, xpos, ncoeff=ncoeff, invvar=1.0 / xerr**2, dims=(nx, ny))
        return ts.eval(np.arange(ny, dtype=np.float32)).astype(np.float64)

    def refine(img, crutch):
        pos = np.maximum(img, 0.0)
        xfit = crutch
        lo, hi = edge_guard + ksize, nx - 1 - edge_guard - ksize

        def wts(xp, xe):
            if not ignore_failed:
                return None                                  # IDL: every row, failed or not, weight 1
            return ((xe < 999) & (xp > lo) & (xp < hi)).astype(np.float64)

        for i in range(1, niter + 1):
            rad = 3.0 * ksize if i < niter // 3 else (ksize if i < 2 * niter // 3 else ksize / 2.0)
            xp, xe = trace_fweight(pos, xfit.astype(np.float32), irows, radius=rad)
            _, xfit, _ = xy2traceset(rows, xp.astype(np.float32), ncoeff=5, maxdev=1.0, dims=(nx, ny),
                                     invvar=wts(xp, xe))
        for _ in range(niter):
            xp, xe = trace_gweight(pos, xfit.astype(np.float32), irows, sigma=ksize / 3.0 / 2.3548)
            tset, xfit, _ = xy2traceset(rows, xp.astype(np.float32), ncoeff=5, maxdev=1.0, dims=(nx, ny),
                                        invvar=wts(xp, xe))
        return tset

    cimg64 = cimg.astype(np.float64)
    left_set = refine(cimg64, crude(cimg64, xstart))
    right_set = refine(-cimg64, crude(-cimg64, xend))

    pl, pr = left_set.copy(), right_set.copy()
    if left_pad:
        pl.coeff[:, 0] -= left_pad
    if right_pad:
        pr.coeff[:, 0] += right_pad

    xl, xr = left_set.eval(), right_set.eval()
    lhc = np.zeros((norders, 6), np.float32)
    rhc = np.zeros((norders, 6), np.float32)
    lhc[:, :5] = left_set.coeff
    rhc[:, :5] = right_set.coeff
    ostr = OrderStruct(order=(TOP_ORDER - np.arange(norders)).astype(np.int16), lhedg=xl.astype(np.float32),
                       rhedg=xr.astype(np.float32), lhc=lhc, rhc=rhc)
    match = None
    if check_orders:
        from firehose_pyro.echelle.drift import match_archive
        match = match_archive((left_set, right_set))
        expect = TOP_ORDER - np.arange(norders)
        if not np.array_equal(match.orders, expect):
            raise TraceError(f"traced orders are {match.orders.tolist()} by the archived wavelengths, "
                             f"not {expect.tolist()} as fire_traceorders assumes")
        log.info("order check: orders 31..11 confirmed; archive offset %.2f pix (rms %.2f)", match.offset, match.rms)
    if chk is not None:
        chk(image, pl.eval(), pr.eval())
    return TraceResult((pl, pr), left_set, right_set, ostr, xstart, xend, fsum, cimg, archive_match=match)


# ============================================================ fire_findslits
def findslits(traceflat: str | Sequence[str], orderfile: str | os.PathLike | None = None,
              ordr_str_file: str | os.PathLike | None = None, image: np.ndarray | None = None,
              clobber: bool = True, archive_shift: int | str = "auto", archive_row_shift: int = 0,
              edit_edges: Callable | None = None,
              chk: Callable | None = None) -> TraceResult | None:
    """Port of ``Flat/fire_findslits.pro`` (``fire_findslits``).

    Processes the trace flat with ``fire_proc`` (no flats, no bad-pixel mask),
    applies a 5x5 median filter, traces the orders with ``ksize=13``, builds the
    order mask with ``fire_ordermask(/FSR)`` and writes ``orderfile`` /
    ``ordr_str_file`` if given. Several flats need a pre-combined ``image``
    (``FIRE_COMBINE_FLATS`` is not part of this stage).

    ``archive_shift='auto'`` measures the archive shift from the raw traces
    (``drift.auto_archive_shift(kind='traced')``; 44 on the Jan 2019 nights); it
    is recorded as ARCSHIFT (row shift ARCYSHFT, measured offset ARCOFFS) in the
    Orders header. An integer ``archive_shift`` (with ``archive_row_shift``) overrides.

    Returns ``None`` (like IDL's 0) if ``orderfile`` exists and ``clobber`` is False.
    """
    from firehose_pyro.echelle.proc import proc

    files = [traceflat] if isinstance(traceflat, (str, os.PathLike)) else list(traceflat)
    if orderfile is not None and not clobber and os.path.exists(orderfile):
        log.info("fire_findslits: %s exists and clobber not set", orderfile)
        return None
    hdr = None
    if image is None:
        if len(files) != 1:
            raise NotImplementedError("several trace flats: combine them first and pass image=")
        frame = proc(str(files[0]))
        image, hdr = frame.flux, frame.hdr
    trcimg = idl_median_filter(np.asarray(image, dtype=np.float32), 5)
    res = traceorders(trcimg, ksize=13, edit_edges=edit_edges, chk=chk)
    if archive_shift == "auto":
        from firehose_pyro.echelle.drift import auto_archive_shift
        archive_shift, archive_row_shift, match = auto_archive_shift((res.left, res.right), kind="traced")
        res.archive_match = match
    res.archive_shift = int(archive_shift)
    res.archive_row_shift = int(archive_row_shift)
    omask = ordermask(res.tset_slits, fsr=True, archive_shift=res.archive_shift,
                      archive_row_shift=res.archive_row_shift)
    if orderfile is not None:
        hdr = fits.Header() if hdr is None else hdr.copy()
        hdr["ARCSHIFT"] = (res.archive_shift, "wvmap archive column shift used for /FSR")
        hdr["ARCYSHFT"] = (res.archive_row_shift, "wvmap archive row shift used for /FSR")
        if res.archive_match is not None:
            hdr["ARCOFFS"] = (round(res.archive_match.offset, 3), "measured trace-archive offset at x=1024 (pix)")
        write_orders(orderfile, omask, res.tset_slits, header=hdr, flats=[str(f) for f in files])
    if ordr_str_file is not None:
        res.ordr_str.write(ordr_str_file)
    res.ordermask = omask
    return res
