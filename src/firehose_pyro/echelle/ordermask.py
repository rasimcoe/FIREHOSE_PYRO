"""Order-number mask and slit coordinates from the slit-edge trace sets.

Ports of ``Flat/fire_ordermask.pro`` (``fire_ordermask``) and xidl
``Spec/Longslit/pro/Slits/long_slits2mask.pro`` (``long_slits2mask``) and
``long_slits2x.pro`` (``long_slits2x``). This is the only copy of these routines;
the trace, tilt, flat and wavelength stages all use it. ``tset_slits`` is a
:class:`~firehose_pyro.echelle.traceset.SlitSet` or a ``(left, right)`` pair of
:class:`~firehose_pyro.echelle.traceset.TraceSet`; edges are evaluated as IDL
``traceset2xy`` does (float32), which decides the pixel ``round()``/``ceil()``
picks at half-pixel edges.

Orientation: masks are numpy ``(ny, nx)`` = (spectral row, spatial column), the
processed-frame orientation; IDL ``mask[x, y]`` is ``mask[y, x]`` here. Order
numbers are 11..31 with 0 off-order; trace index ``i`` (left to right on the
detector) is order ``31 - i``.

Archive shift: ``fire_ordermask(/FSR)`` shifts the archived wavelength map by
34 columns in the legacy repo (650b720), with a commented-out line using 44.
The golden Jan 2019 ``Orders_*.fits`` masks are reproduced exactly only with
44 (34 moves the FSR row cuts by 2-3 rows, ~7000 pixels). Because the optics
drift between thermal cycles, the default is now ``archive_shift='auto'``:
the drift of the order pattern relative to Jan 2019 is measured against the
archive's footprint (:mod:`firehose_pyro.echelle.drift`) and added to 44. On
all three Jan 2019 nights this gives exactly 44. An integer overrides it
(``ARCHIVE_SHIFT`` = 34 is the reference-source value).

Row cuts: orders 31/30/29 are cut below hand-set rows 660/317/49 (where their
left edge is at ~32 pix). ``row_cuts='auto'`` derives them from the traced
left edge instead (off by a few rows from IDL even on the 2019 nights, which
is why it is not the default).
"""
from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
from functools import cache

import numpy as np
from astropy.io import fits

from firehose_pyro.echelle.traceset import SlitSet, TraceSet
from firehose_pyro.paths import data_path

#: Default ``row_cuts`` for :func:`ordermask` calls that don't pass one. ``'idl'`` for library
#: calls (golden parity); the pipeline and ``calibrate_night`` set their preference with
#: :func:`use_row_cuts` (default ``'auto'``, PUNCHLIST 13b).
_ROW_CUTS: contextvars.ContextVar[str] = contextvars.ContextVar("row_cuts", default="idl")


@contextlib.contextmanager
def use_row_cuts(value: str):
    """Within the block, :func:`ordermask` calls without ``row_cuts`` use ``value``."""
    if value not in ("idl", "auto"):
        raise ValueError(f"row_cuts must be 'idl' or 'auto', not {value!r}")
    token = _ROW_CUTS.set(value)
    try:
        yield
    finally:
        _ROW_CUTS.reset(token)


def row_cuts_from_kwarg(fn):
    """Decorator: run ``fn`` under :func:`use_row_cuts` with its own ``row_cuts`` argument."""
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        with use_row_cuts(bound.arguments["row_cuts"]):
            return fn(*args, **kwargs)
    return wrapper


NORDERS = 21
FIRST_ORDER = 11
CRYO_DEFAULT = 0.9875
WIDTH_DEFAULT = 0.8
ARCHIVE_SHIFT = 34          # fire_ordermask @650b720: shift(archive, 34, 0)
GOLDEN_ARCHIVE_SHIFT = 44   # value that reproduces the Jan 2019 golden Orders masks (commented-out IDL line)


def _idl_round(x):
    """IDL ``round``: half away from zero."""
    return np.where(x >= 0, np.floor(x + 0.5), np.ceil(x - 0.5)).astype(np.int64)


def slits2mask(tset_slits: tuple[TraceSet, TraceSet] | SlitSet, xshift: float = 0.0) -> np.ndarray:
    """Port of xidl ``long_slits2mask``: pixel -> slit index (1-based, 0 = no slit), int16 ``(ny, nx)``.

    For every row the columns ``round(left) .. round(right)`` (clipped to the
    detector) get the slit number; later slits overwrite earlier ones.
    """
    left, right = (t.copy() for t in tset_slits)
    if xshift:
        left.coeff[:, 0] += xshift
        right.coeff[:, 0] += xshift
    nx, ny = left.dims
    xx1, xx2 = left.eval(), right.eval()          # (nslit, ny)
    cols = np.arange(nx)
    mask = np.zeros((ny, nx), dtype=np.int16)
    for islit in range(left.ntrace):
        x1 = np.maximum(_idl_round(xx1[islit]), 0)
        x2 = np.minimum(_idl_round(xx2[islit]), nx - 1)
        inside = (cols[None, :] >= x1[:, None]) & (cols[None, :] <= x2[:, None])
        mask[inside] = islit + 1
    return mask


def slits2x(tset_slits: tuple[TraceSet, TraceSet] | SlitSet, tol_edg: float | tuple[float, float] = 3
            ) -> tuple[np.ndarray, np.ndarray]:
    """Port of xidl ``long_slits2x``: fractional slit position ``ximg`` (float32) and ``edgmask`` (bool), ``(ny, nx)``.

    ``ximg`` (0 at the left edge, 1 at the right) is set only on ``ceil(left) <= x <=
    floor(right)``: slit-mask pixels outside that range (one pixel at either edge for about
    half of the rows) keep ``ximg = 0``, as in IDL. ``edgmask`` flags slit-mask pixels closer
    than ``tol_edg`` pixels to either edge (including those left at ``ximg = 0``).
    """
    left, right = tset_slits
    tol = np.broadcast_to(np.asarray(tol_edg, dtype=float), (2,))
    nx, ny = left.dims
    xx1, xx2 = left.eval(), right.eval()           # (nslit, ny) float32
    ximg = np.zeros((ny, nx), dtype=np.float32)
    pixleft = np.zeros((ny, nx), dtype=np.float32)
    pixright = np.zeros((ny, nx), dtype=np.float32)
    colf = np.arange(nx, dtype=np.float32)[None, :]
    for islit in range(left.ntrace):
        x1, x2 = xx1[islit][:, None], xx2[islit][:, None]
        xsize = x2 - x1
        if np.any(xsize <= 0):
            raise ValueError(f"long_slits2x: slit {islit + 1} has non-positive width")
        ix1 = np.minimum(np.maximum(np.ceil(x1), 0), nx - 1)
        ix2 = np.maximum(np.minimum(np.floor(x2), nx - 1), 0)
        sel = (colf >= ix1) & (colf <= ix2)
        dl = np.broadcast_to(colf - x1, sel.shape)
        ximg[sel] = (dl / xsize)[sel]
        pixleft[sel] = dl[sel]
        pixright[sel] = np.broadcast_to(x2 - colf, sel.shape)[sel]
    slitmask = slits2mask((left, right))
    edgmask = (slitmask > 0) & ((pixleft < tol[0]) | (pixright < tol[1]))
    return ximg, edgmask


@cache
def _wvmap_archive_raw() -> np.ndarray:
    with fits.open(data_path("calib/fire_wvmap_archive.fits.gz")) as h:
        return 10.0 ** np.asarray(h[0].data, dtype=np.float64)


def wvmap_archive(shift: int = ARCHIVE_SHIFT, row_shift: int = 0) -> np.ndarray:
    """``shift(10^(fire_wvmap_archive), shift, 0)``: archived wavelength map (Angstrom), numpy ``(ny, nx)``.

    IDL ``shift(a, s, 0)`` moves IDL x (spatial, numpy axis 1) by ``s`` columns
    (wrapping). ``row_shift`` (not IDL) moves it by whole rows, filling with 0
    (no wavelength).
    """
    arc = np.roll(_wvmap_archive_raw(), shift, axis=1)
    if row_shift:
        out = np.zeros_like(arc)
        if row_shift > 0:
            out[row_shift:] = arc[:-row_shift]
        else:
            out[:row_shift] = arc[-row_shift:]
        arc = out
    return arc


def order_lam0(cryo_factor: float = CRYO_DEFAULT) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Blaze wavelengths and FSRs (Angstrom) of orders 11..31, in IDL float32 arithmetic."""
    f = np.float32
    lines_per_micron = f(54.49) / f(1000.0)
    blaze_angle = f(46.0) * f(3.14159) / f(180.0)
    orders = FIRST_ORDER + np.arange(NORDERS)
    lam0 = (f(2) / lines_per_micron * np.sin(blaze_angle)) / orders.astype(f) * f(10000.0)
    lam0 = (lam0 * f(cryo_factor)).astype(f)
    return orders, lam0, (lam0 / orders.astype(f)).astype(f)


def ordermask(tset_slits: tuple[TraceSet, TraceSet], fsr: bool = False, cryo_factor: float | None = None,
              width: float | None = None, left_pad: float = 0.0, right_pad: float = 0.0,
              archive_shift: int | str = "auto", archive_row_shift: int = 0, edge_kind: str = "orders",
              row_cuts: str | None = None) -> np.ndarray:
    """Port of ``Flat/fire_ordermask.pro`` (``fire_ordermask``): order-number image, int16 ``(ny, nx)``.

    ``fsr=True`` zeroes rows outside ``lam0 +/- width*FSR`` of each order,
    using the archived wavelength map sampled along the slit center. Hard-wired
    cuts follow IDL: order 30 keeps rows > 317, order 29 rows > 49, and order 31
    rows > 660 unless ``fsr`` is set.

    ``archive_shift``: column shift applied to the archived wavelength map, or
    ``'auto'`` to measure it together with a row shift (see the module
    docstring); ``archive_row_shift`` is the row shift used with an integer
    ``archive_shift`` (IDL: 0). ``edge_kind`` says which
    edges ``tset_slits`` holds, for the auto measurement: ``'orders'`` (padded and
    flat-tweaked, as stored in ``Orders_*.fits``) or ``'traced'`` (raw traces).
    ``row_cuts``: ``'idl'`` (hand-set rows) or ``'auto'`` (from the left edges); None = the
    context default (:func:`use_row_cuts`; ``'idl'`` outside the pipeline).
    """
    if row_cuts is None:
        row_cuts = _ROW_CUTS.get()
    if width is None or width == 0:
        width = WIDTH_DEFAULT
    elif width < 0:
        width = WIDTH_DEFAULT
    if cryo_factor is None or cryo_factor == 0 or not (0.97 <= cryo_factor <= 1.03):
        cryo_factor = CRYO_DEFAULT

    left, right = (t.copy() for t in tset_slits)
    if left_pad:
        left.coeff[:, 0] -= left_pad
    if right_pad:
        right.coeff[:, 0] += right_pad
    nx, ny = left.dims
    slit = slits2mask((left, right)).astype(np.int16)
    omask = np.where(slit > 0, 32 - slit, 0).astype(np.int16)
    yarr = np.arange(ny, dtype=np.float32)[:, None]

    if fsr:
        if archive_shift == "auto":
            from firehose_pyro.echelle.drift import auto_archive_shift
            archive_shift, archive_row_shift, _ = auto_archive_shift(tset_slits, kind=edge_kind)
        archive = wvmap_archive(int(archive_shift), int(archive_row_shift))
        orders, lam0, fsr_ang = order_lam0(cryo_factor)
        # IDL uses the *unpadded* input trace sets here
        slit_mid = (tset_slits[0].eval() + tset_slits[1].eval()) / 2.0
        rows = np.arange(ny)
        w = np.float32(width)
        for k, order in enumerate(orders):
            lam_min = float(np.float32(lam0[k] - w * fsr_ang[k]))
            lam_max = float(np.float32(lam0[k] + w * fsr_ang[k]))
            # IDL float subscripts truncate toward zero and clip to the array bounds
            cols = np.clip(np.trunc(slit_mid[31 - order]).astype(np.int64), 0, nx - 1)
            waves = archive[rows, cols]
            gd = np.nonzero((waves > lam_min) & (waves < lam_max))[0]
            if gd.size == 0:
                raise RuntimeError(f"fire_ordermask: no archived wavelengths in range for order {order}")
            ymin, ymax = gd.min(), gd.max()
            omask[(omask == order) & ((yarr > ymax) | (yarr < ymin))] = 0

    if row_cuts == "auto":
        from firehose_pyro.echelle.drift import auto_row_cuts
        cuts = auto_row_cuts(tset_slits[0], kind=edge_kind)
    elif row_cuts == "idl":
        cuts = {31: 660, 30: 317, 29: 49}
    else:
        raise ValueError(f"row_cuts must be 'idl' or 'auto', not {row_cuts!r}")
    keep = np.ones_like(omask, dtype=bool)
    if not fsr:
        keep &= (omask != 31) | (yarr > cuts[31])
    keep &= (omask != 30) | (yarr > cuts[30])
    keep &= (omask != 29) | (yarr > cuts[29])
    return np.where(keep, omask, 0).astype(np.int16)
