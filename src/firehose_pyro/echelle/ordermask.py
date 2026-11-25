"""Order-number mask from the slit-edge trace sets.

Ports of ``Flat/fire_ordermask.pro`` (``fire_ordermask``) and xidl
``Spec/Longslit/pro/Slits/long_slits2mask.pro`` (``long_slits2mask``).

Orientation: masks are numpy ``(ny, nx)`` = (spectral row, spatial column), the
processed-frame orientation; IDL ``mask[x, y]`` is ``mask[y, x]`` here. Order
numbers are 11..31 with 0 off-order; trace index ``i`` (left to right on the
detector) is order ``31 - i``.

Open question for the owner: ``fire_ordermask(/FSR)`` shifts the archived
wavelength map by 34 columns in the legacy repo (650b720), with a commented-out
line using 44. The golden Jan 2019 ``Orders_*.fits`` masks match the 44-column
shift to within a couple of pixels and are off by ~7000 pixels (FSR row cuts
moved by 2-3 rows) with 34. So the IDL installation that reduced that run used
44. The default here follows the reference source (34); pass
``archive_shift=GOLDEN_ARCHIVE_SHIFT`` to reproduce the golden products.
"""
from __future__ import annotations

from functools import cache

import numpy as np
from astropy.io import fits

from firehose_pyro.echelle.traceset import TraceSet
from firehose_pyro.paths import data_path

NORDERS = 21
FIRST_ORDER = 11
CRYO_DEFAULT = 0.9875
WIDTH_DEFAULT = 0.8
ARCHIVE_SHIFT = 34          # fire_ordermask @650b720: shift(archive, 34, 0)
GOLDEN_ARCHIVE_SHIFT = 44   # value that reproduces the Jan 2019 golden Orders masks (commented-out IDL line)


def _idl_round(x):
    """IDL ``round``: half away from zero."""
    return np.where(x >= 0, np.floor(x + 0.5), np.ceil(x - 0.5)).astype(np.int64)


def slits2mask(tset_slits: tuple[TraceSet, TraceSet], xshift: float = 0.0) -> np.ndarray:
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


@cache
def _wvmap_archive_raw() -> np.ndarray:
    with fits.open(data_path("calib/fire_wvmap_archive.fits.gz")) as h:
        return 10.0 ** np.asarray(h[0].data, dtype=np.float64)


def wvmap_archive(shift: int = ARCHIVE_SHIFT) -> np.ndarray:
    """``shift(10^(fire_wvmap_archive), shift, 0)``: archived wavelength map (Angstrom), numpy ``(ny, nx)``.

    IDL ``shift(a, s, 0)`` moves IDL x (spatial, numpy axis 1) by ``s`` columns.
    """
    return np.roll(_wvmap_archive_raw(), shift, axis=1)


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
              archive_shift: int = ARCHIVE_SHIFT) -> np.ndarray:
    """Port of ``Flat/fire_ordermask.pro`` (``fire_ordermask``): order-number image, int16 ``(ny, nx)``.

    ``fsr=True`` zeroes rows outside ``lam0 +/- width*FSR`` of each order,
    using the archived wavelength map sampled along the slit center. Hard-wired
    cuts follow IDL: order 30 keeps rows > 317, order 29 rows > 49, and order 31
    rows > 660 unless ``fsr`` is set.

    ``archive_shift``: column shift applied to the archived wavelength map. The
    legacy source at 650b720 uses 34; the Jan 2019 golden reduction is only
    reproduced with 44 (the commented-out line in ``fire_ordermask.pro``), so the
    IDL that produced it ran the older value. See the module docstring.
    """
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
        archive = wvmap_archive(archive_shift)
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

    keep = np.ones_like(omask, dtype=bool)
    if not fsr:
        keep &= (omask != 31) | (yarr > 660.0)
    keep &= (omask != 30) | (yarr > 317.0)
    keep &= (omask != 29) | (yarr > 49.0)
    return np.where(keep, omask, 0).astype(np.int16)
