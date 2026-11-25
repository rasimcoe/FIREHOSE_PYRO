"""idlutils / xidl numerics used by the combine stage (private to :mod:`firehose_pyro.combine`).

Complements :mod:`firehose_pyro.echelle._idl_numerics` (which has ``djs_median``,
``convol``, ``interpol_linear``, unweighted ``djs_iterstat``) with:

* idlutils ``djs_iterstat`` with ``invvar=`` (``pro/math/djs_iterstat.pro``);
* xidl ``long_grow_mask`` (``Spec/Longslit/pro/General/long_grow_mask.pro``);
* idlutils ``gauss1`` (``pro/mpfit/gauss1.pro``);
* :func:`idl_subscript`, the IDL rule that an array subscript of ``where(...)``
  that found nothing (``-1``) reads element 0 (array subscripts are clipped).

Pure numpy; no PypeIt, no Qt.
"""
from __future__ import annotations

import numpy as np

from firehose_pyro.echelle._idl_numerics import djs_iterstat as _iterstat_plain


def idl_round(x):
    """IDL ``ROUND``: half away from zero (int64)."""
    x = np.asarray(x, dtype=np.float64)
    return (np.sign(x) * np.floor(np.abs(x) + 0.5)).astype(np.int64)


def idl_subscript(mask) -> np.ndarray:
    """``where(mask)`` used as an array subscript: an empty result (``-1``) is clipped to ``[0]``."""
    idx = np.flatnonzero(mask)
    return idx if idx.size else np.array([0])


def djs_iterstat(image, invvar=None, sigrej: float = 3.0, maxiter: int = 10) -> tuple[float, float, float]:
    """Port of idlutils ``djs_iterstat`` (``pro/math/djs_iterstat.pro``). Returns ``(mean, median, sigma)``.

    With ``invvar`` (and ``total(invvar) > 0``) the rejection is per point,
    ``|image - mean| * sqrt(invvar) < sigrej`` (not in units of the sample sigma),
    and the mean is ``invvar``-weighted. The median is ``median(/even)`` of the
    survivors of the last iteration that left >= 2 points.
    """
    image = np.ravel(np.asarray(image, dtype=np.float64))
    qivar = False
    if invvar is not None:
        invvar = np.ravel(np.asarray(invvar, dtype=np.float64))
        if invvar.size != image.size:
            raise ValueError("Number of elements in IMAGE and INVVAR must agree!")
        if invvar.size and invvar.min() < 0:
            raise ValueError("Invalid (negative) values for INVVAR!")
        qivar = invvar.sum() > 0
    if not qivar:
        return _iterstat_plain(image, sigrej=sigrej, maxiter=maxiter)
    ngood = image.size
    if ngood == 0:
        return 0.0, 0.0, 0.0
    if ngood == 1:
        return image[0], image[0], 0.0
    invsig = np.sqrt(invvar)
    mask = invvar > 0
    fmean = (image * invvar).sum() / invvar.sum()
    fsig = np.sqrt(((image - fmean) ** 2 * mask).sum() / (ngood - 1))
    iiter, nlast, savemask = 1, -1, None
    while iiter < maxiter and nlast != ngood and ngood >= 2:
        nlast = ngood
        mask = (np.abs(image - fmean) * invsig < sigrej) & (invvar > 0)
        ngood = int(mask.sum())
        if ngood >= 2:
            fmean = (image * invvar * mask).sum() / (invvar * mask).sum()
            fsig = np.sqrt(((image - fmean) ** 2 * mask).sum() / (ngood - 1))
            savemask = mask
        iiter += 1
    fmedian = np.median(image[savemask]) if savemask is not None else fmean
    return fmean, fmedian, fsig


def long_grow_mask(mask, ngrow: int) -> np.ndarray:
    """Port of xidl ``long_grow_mask``: every 0 (bad) pixel zeroes its ``+-ngrow`` neighbours. Returns int."""
    mask = np.asarray(mask).astype(np.int64)
    bad = mask == 0
    if not bad.any():
        return mask.copy()
    n = mask.size
    # a pixel is bad in the output if any bad pixel lies within ngrow of it
    cs = np.concatenate(([0], np.cumsum(bad)))
    lo = np.clip(np.arange(n) - ngrow, 0, n)
    hi = np.clip(np.arange(n) + ngrow + 1, 0, n)
    near = (cs[hi] - cs[lo]) > 0
    out = mask.copy()
    out[near] = 0
    return out


def gauss1(x, p) -> np.ndarray:
    """Port of idlutils ``gauss1(x, [mean, sigma, area])`` (double precision branch, ``smax = 26``)."""
    x = np.asarray(x, dtype=np.float64)
    u = ((x - p[0]) / max(abs(p[1]), 1e-20)) ** 2
    m = u < 26.0 ** 2
    norm = p[2] / (np.sqrt(2.0 * np.pi) * p[1])
    return norm * m * np.exp(-0.5 * u * m)
