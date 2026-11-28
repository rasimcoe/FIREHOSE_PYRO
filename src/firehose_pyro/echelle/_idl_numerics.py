"""Faithful re-implementations of the idlutils / xidl / astrolib / IDL-library numerics FIREHOSE uses.

Shared by all echelle stages (trace, tilts, flats, wavelength calibration and
later stages); this is the one copy of each routine. They exist because the
calibrations have to reproduce IDL at the few-hundredths-of-a-pixel level, and
the PypeIt equivalents differ in conventions that matter at that level:

* ``bspline_iterfit``: idlutils rounds breakpoints to float32, stores the
  coefficients as float32, defaults ``invvar`` to ``1/variance(y)`` and rejects
  through ``djs_reject`` with ``inmask`` (cumulative). ``pypeit.core.fitting.
  iterative_bspline_fit`` (PypeIt 3.0) is a rewrite with float64 knots and
  different stopping rules.
* ``trace_crude`` / ``trace_fweight`` / ``trace_gweight`` are C in idlutils
  (float32 arithmetic, specific window/edge rules); ``pypeit.core.moment``
  uses different window and error conventions.
* ``x_fndpeaks`` (xidl) and ``robust_poly_fit`` (astrolib) have no PypeIt
  counterpart.

Each function names its IDL source. Axis convention: these work on numpy
arrays exactly as the C code sees memory, i.e. a 2D IDL array ``a[nx, ny]``
is numpy ``a[ny, nx]`` (row = IDL second index).

This module is pure numpy; it deliberately does not import PypeIt (see
``CLAUDE.md`` rule 1) and does not depend on any IDL-era Python package.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy import ndimage

F32 = np.float32
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# IDL built-ins
# ---------------------------------------------------------------------------
def idl_median(a) -> float:
    """IDL ``MEDIAN(a)`` without ``/EVEN``: for an even count, the upper of the two middle values."""
    a = np.sort(np.ravel(a))
    return a[a.size // 2]


def idl_smooth(a: np.ndarray, width: float) -> np.ndarray:
    """IDL ``SMOOTH(a, width)`` for 1D arrays (no edge keywords).

    Even widths use ``width + 1``; the first and last ``(w-1)/2`` points are
    returned unchanged. Integer input gives a truncated integer result, as in IDL.
    """
    a = np.asarray(a)
    w = int(width)
    if w % 2 == 0:
        w += 1
    if w <= 1 or a.size < w:
        return a.copy()
    h = (w - 1) // 2
    out = a.copy()
    c = np.cumsum(np.concatenate(([0], a.astype(np.float64))))
    mean = (c[w:] - c[:-w]) / w
    if np.issubdtype(a.dtype, np.integer):
        out[h:a.size - h] = np.trunc(mean).astype(a.dtype)
    else:
        out[h:a.size - h] = mean.astype(a.dtype)
    return out


def idl_median_filter(a: np.ndarray, width: int) -> np.ndarray:
    """IDL ``MEDIAN(a, width)`` median filter (1D or 2D); edges within ``width/2`` are left unchanged.

    2D (``djs_median(width=)``, boundary 'none'): a ``width x width`` box, odd
    ``width`` only. 1D, even ``width``: IDL's exact window is undocumented; we use
    the odd window ``width + 1`` (the convention of ``SMOOTH``). That case is only
    used for a soft mask inside :func:`x_fndpeaks`; for ``MEDIAN(x, w, /EVEN)`` see
    :func:`djs_median`.
    """
    a = np.asarray(a)
    w = int(width)
    if a.ndim > 1:
        if w % 2 == 0:
            raise NotImplementedError("2D IDL median with an even width")
        out = np.array(a, copy=True)
        h = w // 2
        filt = ndimage.median_filter(a, size=w, mode="nearest")
        sl = tuple(slice(h, n - h) for n in a.shape)
        out[sl] = filt[sl]
        return out
    if w % 2 == 0:
        w += 1
    if a.size < w:
        return a.copy()
    h = w // 2
    out = a.copy()
    win = np.lib.stride_tricks.sliding_window_view(a, w)
    srt = np.sort(win, axis=1)
    out[h:a.size - h] = srt[:, w // 2]
    return out


def djs_median(a: np.ndarray, width: int, boundary: str = "reflect") -> np.ndarray:
    """idlutils ``djs_median(a, width=width, boundary='reflect')`` for a 1-D vector.

    IDL pads with ``ceil(width/2)`` values: the reversed first values on the left and the
    last values *in their original order* on the right (an idlutils quirk of the 1-D
    branch), then runs ``median(pad, width, /even)``. For even ``width`` the window of
    point ``i`` is ``i - w/2 .. i + w/2 - 1`` and the value is the mean of the two middle
    values (verified against the golden pixel flats: orders with even widths match to 1e-6
    only so). The result has the dtype of ``a``.
    """
    if boundary != "reflect":
        raise NotImplementedError(f"djs_median boundary={boundary!r}")
    a = np.asarray(a)
    n = a.size
    width = int(width)
    if width <= 1 or n == 1:
        return a.copy()
    pad = int(np.ceil(width / 2.0))
    if pad > n:
        raise ValueError("djs_median: width larger than twice the vector length")
    big = np.concatenate([a[:pad][::-1], a, a[n - pad:]])
    if width % 2:
        med = ndimage.median_filter(big, size=width, mode="nearest")
    else:
        h = width // 2
        lo = ndimage.rank_filter(big, h - 1, size=width, mode="nearest")
        hi = ndimage.rank_filter(big, h, size=width, mode="nearest")
        med = ((lo.astype(np.float64) + hi) / 2.0).astype(big.dtype)
    return med[pad:pad + n]


def convol(arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """IDL ``CONVOL(arr, kernel, /EDGE_TRUNCATE)`` (centered, no normalization; result in ``arr``'s dtype).

    Centered IDL CONVOL is a correlation, ``R[t] = sum_i A[t + i - m//2] K[i]``, with
    indices clamped to the array. ``kernel`` has the dimensionality of ``arr`` (numpy axis
    order); a 1-D kernel along IDL x is ``kernel[None, :]`` for a 2-D image.
    """
    arr = np.asarray(arr)
    out = ndimage.correlate(arr.astype(np.float64), np.asarray(kernel, dtype=np.float64), mode="nearest")
    return out.astype(arr.dtype)


def djs_maskinterp(yval: np.ndarray, mask: np.ndarray, axis: int) -> np.ndarray:
    """idlutils ``djs_maskinterp`` (no ``xval``, no ``/const``) along numpy ``axis``.

    IDL ``iaxis=0`` (along x) is numpy ``axis=1``; ``iaxis=1`` is ``axis=0``. Masked points
    are linearly interpolated from the unmasked ones and extrapolated linearly beyond the
    first/last good point; a line with a single good point is set to it.
    """
    y = np.moveaxis(np.array(yval, copy=True), axis, -1)
    m = np.moveaxis(np.asarray(mask, dtype=bool), axis, -1)
    idx = np.arange(y.shape[-1])
    for i in np.ndindex(y.shape[:-1]):
        bad = m[i]
        nbad = int(bad.sum())
        if nbad == 0:
            continue
        ngood = y.shape[-1] - nbad
        if ngood == 0:
            continue
        if ngood == 1:
            y[i] = y[i][~bad][0]
            continue
        igood = idx[~bad]
        y[i + (bad,)] = interpol_linear(y[i][igood], igood, idx[bad])
    return np.moveaxis(y, -1, axis)


def value_locate(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """IDL ``VALUE_LOCATE`` for monotonically increasing ``x``."""
    return np.searchsorted(x, u, side="right") - 1


def interpol_linear(v, x, u) -> np.ndarray:
    """IDL ``INTERPOL(v, x, u)`` (linear, extrapolating with the end segments)."""
    v, x, u = (np.asarray(t, dtype=np.float64) for t in (v, x, u))
    n = x.size
    s = np.clip(value_locate(x, u), 0, n - 2)
    return (u - x[s]) * (v[s + 1] - v[s]) / (x[s + 1] - x[s]) + v[s]


def _spl_init(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """IDL ``SPL_INIT`` with natural end conditions (second derivatives zero)."""
    n = x.size
    y2 = np.zeros(n)
    u = np.zeros(n)
    for i in range(1, n - 1):
        sig = (x[i] - x[i - 1]) / (x[i + 1] - x[i - 1])
        p = sig * y2[i - 1] + 2.0
        y2[i] = (sig - 1.0) / p
        u[i] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]) - (y[i] - y[i - 1]) / (x[i] - x[i - 1])
        u[i] = (6.0 * u[i] / (x[i + 1] - x[i - 1]) - sig * u[i - 1]) / p
    for k in range(n - 2, -1, -1):
        y2[k] = y2[k] * y2[k + 1] + u[k]
    return y2


def _spl_interp(x, y, y2, t):
    n = x.size
    klo = np.clip(np.searchsorted(x, t, side="right") - 1, 0, n - 2)
    khi = klo + 1
    h = x[khi] - x[klo]
    a = (x[khi] - t) / h
    b = (t - x[klo]) / h
    return a * y[klo] + b * y[khi] + ((a**3 - a) * y2[klo] + (b**3 - b) * y2[khi]) * h * h / 6.0


def interpol_spline(v, x, u) -> np.ndarray:
    """IDL ``INTERPOL(v, x, u, /SPLINE)``: a natural cubic spline through the 4 points around each ``u``."""
    v, x, u = (np.asarray(t, dtype=np.float64) for t in (v, x, u))
    n = x.size
    if n < 4:
        raise ValueError("INTERPOL /SPLINE needs at least 4 points")
    s = np.clip(value_locate(x, u), 0, n - 2)
    s0 = np.clip(s - 1, 0, n - 4)
    out = np.empty(u.shape)
    for start in np.unique(s0):
        sel = s0 == start
        xx, yy = x[start:start + 4], v[start:start + 4]
        out[sel] = _spl_interp(xx, yy, _spl_init(xx, yy), u[sel])
    return out


def interpolate_cubic_rows(img: np.ndarray, xpos: np.ndarray) -> np.ndarray:
    """IDL ``INTERPOLATE(img, xpos, yrow, CUBIC=-0.5)`` for integer ``yrow`` = numpy row index.

    ``img`` is numpy ``[y, x]``; ``xpos`` has shape ``(ny, ...)`` giving the
    (fractional) IDL x coordinate to sample in each row. With integer y the
    cubic-convolution kernel reduces to a 1D interpolation along x. Neighbours
    beyond the array edge are clamped to the edge pixel.
    """
    a = -0.5
    ny, nx = img.shape
    ix = np.floor(xpos).astype(np.int64)
    dx = xpos - ix
    rows = np.arange(ny).reshape((ny,) + (1,) * (xpos.ndim - 1))
    out = np.zeros(xpos.shape)
    for k in (-1, 0, 1, 2):
        s = np.abs(dx - k)
        w = np.where(s <= 1, (a + 2) * s**3 - (a + 3) * s**2 + 1,
                     np.where(s < 2, a * s**3 - 5 * a * s**2 + 8 * a * s - 4 * a, 0.0))
        out += w * img[rows, np.clip(ix + k, 0, nx - 1)]
    return out


def flegendre(x, m: int, dtype=np.float64) -> np.ndarray:
    """``flegendre(x, m)``: Legendre polynomials P_0..P_{m-1}, shape ``x.shape + (m,)``.

    Computed in ``dtype`` (float64 by default; float32 reproduces IDL ``flegendre`` of a
    float array, as used by ``traceset2xy``).
    """
    x = np.asarray(x, dtype=dtype)
    out = np.empty(x.shape + (m,), dtype=dtype)
    out[..., 0] = 1.0
    if m > 1:
        out[..., 1] = x
    for k in range(2, m):
        out[..., k] = ((2.0 * k - 1.0) * x * out[..., k - 1] - (k - 1.0) * out[..., k - 2]) / k
    return out


# ---------------------------------------------------------------------------
# IDL library: c_correlate, gaussfit/curvefit
# ---------------------------------------------------------------------------
def c_correlate(x, y, lags) -> np.ndarray:
    """IDL ``c_correlate(x, y, lag, /double)``."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = x.size
    xd, yd = x - x.mean(), y - y.mean()
    out = np.empty(len(lags))
    for k, lag in enumerate(lags):
        lag = int(lag)
        if lag >= 0:
            out[k] = np.sum(xd[: n - lag] * yd[lag:])
        else:
            out[k] = np.sum(yd[: n + lag] * xd[-lag:])
    return out / np.sqrt(np.sum(xd**2) * np.sum(yd**2))


def _gauss_funct(x, a):
    """IDL ``gauss_funct`` (NTERMS=3): model and analytic partial derivatives."""
    z = (x - a[1]) / a[2]
    ez = np.exp(-z**2 / 2.0)
    pder = np.stack([ez, a[0] * ez * z / a[2], a[0] * ez * z**2 / a[2]], axis=1)
    return a[0] * ez, pder


def curvefit_gauss(x, y, a, tol: float = 1e-3, itmax: int = 20) -> np.ndarray:
    """IDL ``curvefit`` (Bevington Levenberg-Marquardt, unit weights) for a 3-term Gaussian.

    Ported rather than replaced by scipy because CURVEFIT stops on a relative
    chi^2 change of ``tol``; on broad, noisy cross-correlation peaks the
    stopping point differs from the converged minimum by up to ~0.3 pixel,
    which changes the median template shift in f_fitpixarc (verified on
    golden arc 1030: only this version reproduces the IDL line centroids).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64).copy()
    n = a.size
    nfree = y.size - n
    flam = 0.001
    diag = np.diag_indices(n)
    for _ in range(itmax):
        yfit, pder = _gauss_funct(x, a)
        beta = (y - yfit) @ pder
        alpha = pder.T @ pder
        chisq1 = np.sum((y - yfit) ** 2) / nfree
        if chisq1 < np.sum(np.abs(y)) / 1e7 / nfree:
            break
        d = np.diag(alpha)
        if np.any(~np.isfinite(d)) or np.any(d < np.finfo(np.float32).tiny):
            # IDL evaluates gauss_funct in float32 (float estimates): the curvature underflows to 0
            # when the start is far from the data, CURVEFIT fails and the input estimates come back.
            # (Reproduces golden arc 2026, order 31.)
            return a
        c = np.sqrt(np.outer(d, d))
        while True:
            arr = alpha / c
            arr[diag] *= 1.0 + flam
            try:
                arr = np.linalg.inv(arr)
            except np.linalg.LinAlgError:
                return a
            b = a + (arr / c) @ beta
            yfit, _ = _gauss_funct(x, b)
            chisq = np.sum((y - yfit) ** 2) / nfree
            if np.isfinite(chisq) and chisq <= chisq1:
                break
            flam *= 10.0
            if flam > 1e30:
                log.warning("curvefit: failed to converge")
                return a
        flam /= 10.0
        a = b
        if (chisq1 - chisq) / chisq1 <= tol:
            break
    return a


def gaussfit(x, y, estimates=None) -> np.ndarray:
    """IDL ``gaussfit(x, y, coeffs, NTERMS=3[, ESTIMATES=])``: returns ``coeffs``.

    Model ``a0*exp(-((x-a1)/a2)^2/2)``, fit with :func:`curvefit_gauss`.
    Without ``estimates`` the starting values follow ``gaussfit.pro``.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if estimates is None:
        n = y.size
        imax, imin = int(np.argmax(y)), int(np.argmin(y))
        i0 = imax if abs(y[imax]) > abs(y[imin]) else imin
        i0 = min(max(i0, 1), n - 2)
        dy = y[i0]
        dl = dy / np.e
        i = 0
        while (i0 + i + 1) < n and (i0 - i) > 0 and abs(y[i0 + i]) > abs(dl) and abs(y[i0 - i]) > abs(dl):
            i += 1
        estimates = [dy, x[i0], abs(x[i0] - x[i0 + i]) or 1.0]
    return curvefit_gauss(x, y, estimates)


# ---------------------------------------------------------------------------
# idlutils math
# ---------------------------------------------------------------------------
def djs_iterstat(image, sigrej: float = 3.0, maxiter: int = 10) -> tuple[float, float, float]:
    """Port of idlutils ``djs_iterstat`` (no invvar). Returns ``(mean, median, sigma)``."""
    image = np.ravel(np.asarray(image, dtype=np.float64))
    ngood = image.size
    if ngood == 0:
        return 0.0, 0.0, 0.0
    if ngood == 1:
        return image[0], image[0], 0.0
    fmean = image.sum() / ngood
    fsig = np.sqrt(((image - fmean) ** 2).sum() / (ngood - 1))
    iiter, nlast, savemask = 1, -1, None
    while iiter < maxiter and nlast != ngood and ngood >= 2:
        nlast = ngood
        mask = (image > fmean - sigrej * fsig) & (image < fmean + sigrej * fsig)
        ngood = int(mask.sum())
        if ngood >= 2:
            fmean = image[mask].sum() / ngood
            fsig = np.sqrt(((image[mask] - fmean) ** 2).sum() / (ngood - 1))
            savemask = mask
        iiter += 1
    fmedian = np.median(image[savemask]) if savemask is not None else fmean
    return fmean, fmedian, fsig


def djs_avsigclip(array: np.ndarray, axis: int, sigrej: float = 3.0, maxiter: int = 10, inmask=None,
                  outmask: bool = False) -> np.ndarray:
    """Port of idlutils ``djs_avsigclip``: sigma-clipped mean along ``axis``.

    Without masks this is the C ``arravsigclip`` (float32; each iteration clips the
    survivors of the previous one with strict inequalities). With ``inmask`` (True =
    bad) or ``outmask=True`` (IDL passes ``outmask=``) IDL calls a different C routine,
    ``arravsigclip_mask`` (:func:`_avsigclip_mask`), whose clipping restarts from
    ``inmask`` at every iteration.
    """
    if inmask is not None or outmask:
        a = np.moveaxis(np.asarray(array), axis, 0)
        im = None if inmask is None else np.moveaxis(np.asarray(inmask, dtype=bool), axis, 0)
        return _avsigclip_mask(a, sigrej, maxiter, im)
    a = np.moveaxis(np.asarray(array, dtype=F32), axis, -1)
    sig = F32(sigrej)

    def mean_disp(good):
        cnt = good.sum(axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = (np.where(good, a, F32(0)).sum(axis=-1, dtype=F32) / cnt.astype(F32)).astype(F32)
            d = np.where(good, a - m[..., None], F32(0))
            disp = np.sqrt(np.add.reduce(d * d, axis=-1, dtype=F32) / (cnt - 1).astype(F32)).astype(F32)
        return m, np.where(cnt > 1, disp, F32(0)), cnt

    # vectorised over pixels (same float32 steps as the per-pixel loop, :func:`_avsigclip_loop`; sums may
    # differ in the last bit because of the summation order)
    mval, mdisp, _ = mean_disp(np.ones(a.shape, dtype=bool))
    for _ in range(maxiter):
        good = (a > (mval - sig * mdisp)[..., None]) & (a < (mval + sig * mdisp)[..., None])
        m, d, cnt = mean_disp(good)
        upd = cnt > 0                       # an empty set stops that pixel (and stays empty: mval is unchanged)
        mval, mdisp = np.where(upd, m, mval), np.where(upd, d, mdisp)
    return mval.astype(F32)


def _avsigclip_loop(array: np.ndarray, axis: int, sigrej: float = 3.0, maxiter: int = 10) -> np.ndarray:
    """Per-pixel reference of the unmasked :func:`djs_avsigclip` (used by the tests)."""
    a = np.moveaxis(np.asarray(array, dtype=F32), axis, -1)
    out = np.empty(a.shape[:-1], dtype=F32)
    for idx in np.ndindex(out.shape):
        v = a[idx]
        mval, mdisp = _mean_disp(v)
        for _ in range(maxiter):
            good = v[(v > mval - F32(sigrej) * mdisp) & (v < mval + F32(sigrej) * mdisp)]
            if good.size == 0:
                break
            mval, mdisp = _mean_disp(good)
        out[idx] = mval
    return out


def _avsigclip_mask(stack: np.ndarray, sigrej: float, maxiter: int = 10, inmask: np.ndarray | None = None):
    """idlutils C ``arravsigclip_mask`` (``arravsigmask.c``) along the first numpy axis.

    ``inmask`` is True for *bad* values. Each iteration restarts from ``inmask`` and rejects
    values with ``|v - mean| >= sigrej * sdev`` (only if sdev > 0). If every value is masked,
    the plain mean of all values is returned. Accumulation is float64 here (float32 in C).
    """
    data = np.asarray(stack, dtype=np.float64)
    nimg = data.shape[0]
    bad_in = np.zeros(data.shape, dtype=bool) if inmask is None else np.asarray(inmask, dtype=bool)

    def mean_disp(bad):
        good = ~bad
        ngood = good.sum(axis=0)
        s = np.where(good, data, 0.0).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(ngood > 0, s / np.maximum(ngood, 1), data.mean(axis=0))
            dev2 = np.where(good, (data - mean) ** 2, 0.0).sum(axis=0)
            disp = np.where(ngood > 1, np.sqrt(dev2 / np.maximum(ngood - 1, 1)), 0.0)
            all_bad = ngood == 0
            if all_bad.any():
                disp_all = np.sqrt(((data - mean) ** 2).sum(axis=0) / max(nimg - 1, 1)) if nimg > 1 else 0.0
                disp = np.where(all_bad, disp_all, disp)
        return mean, disp

    nmask = bad_in.sum(axis=0)
    mval, mdisp = mean_disp(bad_in)
    active = np.ones(mval.shape, dtype=bool)
    for _ in range(maxiter):
        rej = (~bad_in) & (mdisp > 0) & ((data <= mval - sigrej * mdisp) | (data >= mval + sigrej * mdisp))
        bad = bad_in | rej
        nbad = nmask + rej.sum(axis=0)
        newm, newd = mean_disp(bad)
        upd = active & (nbad != nimg)
        mval = np.where(upd, newm, mval)
        mdisp = np.where(upd, newd, mdisp)
        active &= nbad != nimg
    return mval.astype(np.float32)


def _mean_disp(v: np.ndarray) -> tuple[np.float32, np.float32]:
    vmean = F32(np.add.reduce(v, dtype=F32) / F32(v.size))
    if v.size > 1:
        d = v - vmean
        vdisp = F32(np.sqrt(np.add.reduce(d * d, dtype=F32) / F32(v.size - 1)))
    else:
        vdisp = F32(0.0)
    return vmean, vdisp


# ---------------------------------------------------------------------------
# astrolib robust_poly_fit
# ---------------------------------------------------------------------------
def poly_fit(x, y, ndeg: int, weights=None) -> np.ndarray:
    """IDL ``POLY_FIT`` (least squares; ``weights`` = 1/measure_errors^2). Coefficients low→high.

    IDL solves the normal equations by matrix inversion; we use a scaled,
    numerically stable least-squares solve, which is the same estimator.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.ones_like(x) if weights is None else np.asarray(weights, dtype=np.float64)
    xs = np.max(np.abs(x)) or 1.0
    V = np.vander(x / xs, ndeg + 1, increasing=True)
    sw = np.sqrt(w)
    c, *_ = np.linalg.lstsq(V * sw[:, None], y * sw, rcond=None)
    return c / xs ** np.arange(ndeg + 1)


def _poly(x, c):
    return np.polynomial.polynomial.polyval(np.asarray(x, dtype=np.float64), c)


def robust_sigma_zero(y: np.ndarray) -> float:
    """astrolib ``ROBUST_SIGMA(y, /ZERO)``."""
    eps = 1.0e-20
    y0 = 0.0
    mad = np.median(np.abs(y - y0)) / 0.6745
    if mad < eps:
        mad = np.mean(np.abs(y - y0)) / 0.80
    if mad < eps:
        return 0.0
    u = (y - y0) / (6.0 * mad)
    uu = u * u
    q = uu <= 1.0
    if q.sum() < 3:
        return -1.0
    n = np.isfinite(y).sum()
    num = np.sum((y[q] - y0) ** 2 * (1 - uu[q]) ** 4)
    den1 = np.sum((1.0 - uu[q]) * (1.0 - 5.0 * uu[q]))
    s = n * num / (den1 * (den1 - 1.0))
    return float(np.sqrt(s)) if s > 0 else 0.0


def _rob_checkfit(y, yfit, eps, delta):
    """astrolib ``ROB_CHECKFIT``; returns (istat, sig, ngood, w)."""
    dev = y - yfit
    sig = robust_sigma_zero(dev)
    if sig < eps:
        return 0, sig, None, None
    if delta > 0.0:
        q = np.abs(yfit) > eps
        fracdev = 0.0 if q.sum() < 3 else np.median(np.abs(dev[q] / yfit[q]))
        if fracdev < delta:
            return 0, sig, None, None
    b = np.abs(dev) / (6.0 * sig)
    s = b > 1.0
    b[s] = 1.0
    ngood = y.size - int(s.sum())
    w = 1.0 - b**2
    w = w / w.sum()
    return 1, sig, ngood, w


def robust_poly_fit(x, y, ndeg: int, numit: int = 25) -> tuple[np.ndarray, float]:
    """Port of astrolib ``ROBUST_POLY_FIT`` (current IDLAstro version). Returns ``(coeffs, sig)``.

    For fewer than 10000 points the initial fit is a plain least-squares fit
    (later astrolib versions; older ones used segment medians for > 3*(ndeg+2)
    points). Iterates bisquare-weighted fits as in astrolib.
    """
    eps, delta, degmax = 1.0e-20, 5.0e-07, 6
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    npts = x.size
    minpts = ndeg + 1
    if ndeg < degmax:
        x0, y0 = x.sum() / npts, y.sum() / npts
        u, v = x - x0, y - y0
    else:
        x0 = y0 = 0.0
        u, v = x.copy(), y.copy()
    if npts < 10000:
        cc = poly_fit(u, v, ndeg)
        yfit = _poly(u, cc)
    else:  # segment-median start (astrolib), rarely used here
        q = np.argsort(u, kind="stable")
        u, v = u[q], v[q]
        nseg = ndeg + 2
        if nseg % 2 == 0:
            nseg += 1
        nper = np.full(nseg, npts // nseg)
        nper[nseg // 2] += npts - nper[0] * nseg
        edges = np.concatenate(([0], np.cumsum(nper)))
        r = np.array([np.median(u[edges[i]:edges[i + 1]]) for i in range(nseg)])
        s = np.array([np.median(v[edges[i]:edges[i + 1]]) for i in range(nseg)])
        cc = poly_fit(r, s, ndeg)
        yfit = _poly(u, cc)
    istat, sig, ngood, w = _rob_checkfit(v, yfit, eps, delta)
    if istat != 0:
        if ngood < minpts:
            raise RuntimeError("ROBUST_POLY_FIT: No Fit Possible!")
        close_enough = max(0.03 * np.sqrt(0.5 / (npts - 1)), delta)
        diff = 1.0e10
        sig_1 = min(100.0 * sig, 1.0e20)
        nit = 0
        while diff > close_enough and nit < numit:
            nit += 1
            sig_2, sig_1 = sig_1, sig
            g = w > 0
            if g.sum() < w.size:
                u, v, w = u[g], v[g], w[g]
            # MEASURE_ERRORS = 1/W^2  ->  weights 1/err^2 = W^4
            cc = poly_fit(u, v, ndeg, weights=w**4)
            yfit = _poly(u, cc)
            istat, sig, ngood, w = _rob_checkfit(v, yfit, eps, delta)
            if istat == 0:
                break
            if ngood < minpts:
                break
            diff = min(abs(sig_1 - sig) / sig, abs(sig_2 - sig) / sig)
    cc = np.array(cc, dtype=np.float64)
    if ndeg < degmax:
        # shift the polynomial back from (x - x0, y - y0) to (x, y)
        p = np.polynomial.Polynomial(cc)
        p = p(np.polynomial.Polynomial([-x0, 1.0]))
        cc = np.zeros(ndeg + 1)
        cc[:p.coef.size] = p.coef
        cc[0] += y0
    return cc, sig


# ---------------------------------------------------------------------------
# idlutils bspline (1D, no x2)
# ---------------------------------------------------------------------------
class BsplineSet:
    """idlutils ``create_bsplineset`` structure (1D): float32 breakpoints and coefficients."""

    def __init__(self, fullbkpt: np.ndarray, nord: int):
        self.fullbkpt = np.asarray(fullbkpt, dtype=F32)
        self.nord = int(nord)
        self.bkmask = np.ones(self.fullbkpt.size, dtype=bool)
        self.coeff = np.zeros(self.fullbkpt.size - nord, dtype=F32)

    @classmethod
    def from_sset(cls, fullbkpt, coeff, bkmask=None, nord: int = 4) -> BsplineSet:
        """Build from a saved idlutils ``bsplineset`` structure (e.g. ``FIRE_OH_BsplineSset.fits``)."""
        s = cls(np.ravel(fullbkpt), nord)
        if bkmask is not None:
            s.bkmask = np.ravel(np.asarray(bkmask)) != 0
        s.coeff = np.asarray(np.ravel(coeff), dtype=F32)
        return s

    def value(self, x) -> np.ndarray:
        return bspline_valu(x, self)


def bspline_bkpts(x, nord: int = 4, bkspace=None, nbkpts=None, everyn=None, bkspread: float = 1.0) -> np.ndarray:
    """Port of idlutils ``bspline_bkpts`` (note the float32 rounding of the breakpoints)."""
    x = np.asarray(x)
    xmin, xmax = x.min(), x.max()
    rng = xmax - xmin
    if bkspace is not None:
        nb = max(int(rng / F32(bkspace)) + 1, 2)
        bkpt = np.arange(nb, dtype=F32).astype(np.float64) * float(rng / F32(nb - 1)) + xmin
    elif nbkpts is not None:
        nb = max(int(nbkpts), 2)
        bkpt = np.arange(nb, dtype=F32).astype(np.float64) * float(rng / F32(nb - 1)) + xmin
    elif everyn is not None:
        nb = max(x.size // everyn, 1)
        xspot = np.array([0]) if nb == 1 else np.arange(nb) * (x.size // (nb - 1))
        bkpt = x[xspot]
    else:
        raise ValueError("No information for bkpts")
    bkpt = np.asarray(bkpt, dtype=F32)
    if xmin < bkpt.min():
        bkpt[np.argmin(bkpt)] = xmin
    if xmax > bkpt.max():
        bkpt[np.argmax(bkpt)] = xmax
    space = F32(bkspread) if bkpt.size == 1 else (bkpt[1] - bkpt[0]) * F32(bkspread)
    i = np.arange(1, nord, dtype=F32)
    return np.concatenate((bkpt[0] - space * i[::-1], bkpt, bkpt[-1] + space * i)).astype(F32)


def _intrv(x: np.ndarray, gb: np.ndarray, nord: int) -> np.ndarray:
    """idlutils ``intrv`` for sorted ``x``."""
    n = gb.size - nord
    idx = np.searchsorted(gb, x, side="left") - 1   # largest i with gb[i] < x  (x > gb[i+1] advances)
    return np.clip(idx, nord - 1, n - 1)


def _bsplvn(bkpt: np.ndarray, nord: int, x: np.ndarray, ileft: np.ndarray) -> np.ndarray:
    """idlutils ``bsplvn``."""
    nx = x.size
    vnikx = np.zeros((nx, nord))
    deltap = np.zeros((nx, nord))
    deltam = np.zeros((nx, nord))
    vnikx[:, 0] = 1.0
    for j in range(nord - 1):
        deltap[:, j] = bkpt[ileft + j + 1] - x
        deltam[:, j] = x - bkpt[ileft - j]
        vmprev = 0.0
        for ll in range(j + 1):
            vm = vnikx[:, ll] / (deltap[:, ll] + deltam[:, j - ll])
            vnikx[:, ll] = vm * deltap[:, ll] + vmprev
            vmprev = vm * deltam[:, j - ll]
        vnikx[:, j + 1] = vmprev
    return vnikx


def _action(xsorted: np.ndarray, sset: BsplineSet):
    """idlutils ``bspline_action``: basis values and the left-interval index of each point."""
    nord = sset.nord
    gb = sset.fullbkpt[sset.bkmask].astype(np.float64)
    if gb.size < 2 * nord:
        return None, None
    indx = _intrv(xsorted, gb, nord)
    return _bsplvn(gb, nord, xsorted, indx), indx


def bspline_valu(x, sset: BsplineSet) -> np.ndarray:
    """Port of idlutils ``bspline_valu`` (1D)."""
    x = np.asarray(x, dtype=np.float64)
    shape = x.shape
    x = x.ravel()
    xsort = np.argsort(x, kind="stable")
    xw = x[xsort]
    action, indx = _action(xw, sset)
    if action is None:
        return np.zeros(shape)
    nord = sset.nord
    goodcoeff = sset.coeff[sset.bkmask[nord:]].astype(np.float64)
    i0 = indx - nord + 1
    yf = np.zeros(x.size)
    for k in range(nord):
        yf += action[:, k] * goodcoeff[i0 + k]
    out = np.empty(x.size)
    out[xsort] = yf
    return out.reshape(shape)


def _cholesky_band(lower: np.ndarray, mininf: float):
    """idlutils ``cholesky_band`` on ``lower[bw, n+bw]`` (numpy ``lower[d, col]``). Returns -1 or bad indices."""
    bw = lower.shape[0]
    n = lower.shape[1] - bw
    neg = np.flatnonzero(lower[0, :n] <= mininf)
    if neg.size:
        return neg
    kn = bw - 1
    for j in range(n):
        with np.errstate(invalid="ignore", divide="ignore"):   # NaN is trapped just below, as in IDL
            lower[0, j] = np.sqrt(lower[0, j])
            lower[1:, j] /= lower[0, j]
        x = lower[1:, j]
        if not np.all(np.isfinite(x)):
            return np.array([j])
        for i in range(kn):          # lower[m, j+1+i] -= x[i+m]*x[i]
            lower[: kn - i, j + 1 + i] -= x[i:] * x[i]
    return -1


def _cholesky_solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    bw = a.shape[0]
    n = b.size - bw
    kd = bw - 1
    for j in range(n):
        b[j] /= a[0, j]
        b[j + 1:j + 1 + kd] -= b[j] * a[1:, j]
    for j in range(n - 1, -1, -1):
        b[j] = (b[j] - np.sum(a[1:, j] * b[j + 1:j + 1 + kd])) / a[0, j]
    return b


def _maskpoints(sset: BsplineSet, errb: np.ndarray) -> int:
    """idlutils ``bspline_maskpoints`` (npoly = 1)."""
    goodbk = np.flatnonzero(sset.bkmask)
    nbkpt = goodbk.size
    nord = sset.nord
    if nbkpt <= 2 * nord:
        return -2
    hmm = np.unique(errb)
    n = nbkpt - nord
    if np.any(hmm >= n):
        return -2
    test = np.zeros(nbkpt, dtype=bool)
    jj = -int(np.ceil(nord / 2.0))
    while jj <= nord / 2.0 - 1:
        inside = np.minimum(np.maximum(hmm + jj, 0) + nord, n - 1)
        test[inside] = True
        jj += 1
    if not test.any():
        return -2
    reality = goodbk[test]
    if not sset.bkmask[reality].any():
        return -2
    sset.bkmask[reality] = False
    return -1


def bspline_fit(xw: np.ndarray, yw: np.ndarray, invvar: np.ndarray, sset: BsplineSet):
    """Port of idlutils ``bspline_fit`` (1D, sorted ``xw``). Returns ``(error, yfit)``."""
    nord = sset.nord
    goodcb = np.flatnonzero(sset.bkmask[nord:])
    nn = goodcb.size
    if nn < nord:
        return -2, np.zeros(yw.size)
    bw = nord
    action, indx = _action(xw, sset)
    if action is None:
        return -2, np.zeros(yw.size)
    i0 = indx - nord + 1
    a2 = action * invvar[:, None]
    alpha = np.zeros((bw, nn + bw))
    beta = np.zeros(nn + bw)
    for k in range(bw):
        beta += np.bincount(i0 + k, weights=yw * a2[:, k], minlength=nn + bw)[:nn + bw]
        for m in range(bw - k):
            alpha[m] += np.bincount(i0 + k, weights=a2[:, k] * action[:, k + m], minlength=nn + bw)[:nn + bw]
    mininf = 1.0e-10 * np.sum(invvar) / nn
    errb = _cholesky_band(alpha, mininf)
    if not (isinstance(errb, int) and errb == -1):
        yfit = _valu_action(action, i0, sset)          # IDL evaluates yfit before masking breakpoints
        return _maskpoints(sset, np.atleast_1d(errb)), yfit
    beta = _cholesky_solve(alpha, beta)
    coeff = np.zeros_like(sset.coeff)
    coeff[goodcb] = beta[:nn].astype(F32)
    sset.coeff = coeff
    return 0, _valu_action(action, i0, sset)


def _valu_action(action, i0, sset):
    goodcoeff = sset.coeff[sset.bkmask[sset.nord:]].astype(np.float64)
    yf = np.zeros(action.shape[0])
    for k in range(sset.nord):
        yf += action[:, k] * goodcoeff[i0 + k]
    return yf


def _reject(ydata, ymodel, invvar, inmask, outmask, upper, lower, maxrej=None, sticky=False):
    """``djs_reject`` as called by ``bspline_iterfit`` (invvar given, no sigma). Returns ``(qdone, newmask)``."""
    newmask, qdone = djs_reject(ydata, ymodel, outmask=outmask, inmask=inmask, invvar=invvar, upper=upper,
                                lower=lower, maxrej=maxrej, sticky=sticky)
    return qdone, newmask


def bspline_iterfit(xdata, ydata, invvar=None, nord: int = 4, bkspace=None, nbkpts=None, everyn=None,
                    upper: float = 5.0, lower: float = 5.0, maxiter: int = 10, maxrej=None, sticky=False):
    """Port of idlutils ``bspline_iterfit`` (1D). Returns ``(sset, yfit, outmask)`` in input order.

    ``xdata``/``ydata`` may be multi-dimensional; they are flattened (as IDL does).
    As in IDL, the breakpoints are computed in the dtype of ``xdata`` (float32 data give a
    float32 range, which decides the number of breakpoints), and without ``invvar`` the
    weights are ``0.0*ydata + 1.0/variance(ydata)`` (float32 for float32 ``ydata``), so the
    rejection thresholds are in units of the *data* standard deviation. Each rejection
    pass uses the previous mask as ``inmask`` (rejections are permanent).
    """
    xin = np.ravel(np.asarray(xdata))
    yin = np.ravel(np.asarray(ydata))
    xdata = xin.astype(np.float64)
    ydata = yin.astype(np.float64)
    nx = xdata.size
    if invvar is None:
        var = np.var(ydata, ddof=1) if nx > 1 else 0.0
        if var == 0:
            var = 1.0
        iv = 1.0 / var
        if yin.dtype == np.float32:
            iv = float(F32(iv))
        invvar = np.full(nx, iv)
    else:
        invvar = np.ravel(np.asarray(invvar, dtype=np.float64))
    xsort = np.argsort(xdata, kind="stable")
    maskwork = (invvar > 0)[xsort]
    if not maskwork.any():
        return None, np.zeros(nx), np.ones(nx, dtype=bool)
    xb = xin if xin.dtype in (np.float32, np.float64) else xdata
    fullbkpt = bspline_bkpts(xb[xsort][maskwork], nord=nord, bkspace=bkspace, nbkpts=nbkpts, everyn=everyn)
    sset = BsplineSet(fullbkpt, nord)
    if maskwork.sum() < nord:
        return sset, np.zeros(nx), np.ones(nx, dtype=bool)
    xw, yw, iw = xdata[xsort], ydata[xsort], invvar[xsort]
    yfit = np.zeros(nx)
    iiter, error, qdone = 0, 0, False
    while (error != 0 or not qdone) and iiter <= maxiter:
        ngood = maskwork.sum()
        if ngood <= 1 or not sset.bkmask.any():
            sset.coeff[:] = 0
            iiter = maxiter + 1
        else:
            error, yfit = bspline_fit(xw, yw, iw * maskwork, sset)
        iiter += 1
        inmask = maskwork.copy()
        if error == -2:
            break
        elif error == 0:
            qdone, maskwork = _reject(yw, yfit, iw, inmask, maskwork, upper, lower, maxrej=maxrej, sticky=sticky)
    outmask = np.empty(nx, dtype=bool)
    outmask[xsort] = maskwork
    yout = np.empty(nx)
    yout[xsort] = yfit
    return sset, yout, outmask


def djs_reject(ydata, ymodel, outmask=None, inmask=None, sigma=None, invvar=None, upper=None, lower=None,
               maxrej=None, sticky=False) -> tuple[np.ndarray, bool]:
    """Port of idlutils ``djs_reject`` (1D, no GROUPDIM/GROUPSIZE/MAXDEV/GROW).

    Returns ``(outmask, qdone)``; ``outmask`` is True for good points. Without ``sigma``
    and ``invvar`` the standard deviation of the residuals of the good points is used.
    """
    ydata = np.asarray(ydata, dtype=np.float64)
    ymodel = np.asarray(ymodel, dtype=np.float64)
    n = ydata.size
    outmask = np.ones(n, dtype=bool) if outmask is None else np.asarray(outmask, dtype=bool).copy()
    inm = None if inmask is None else np.asarray(inmask, dtype=bool)
    if sigma is None and invvar is None:
        igood = outmask & inm if inm is not None else outmask
        sigma = float(np.std(ydata[igood] - ymodel[igood], ddof=1)) if igood.sum() > 1 else 0.0
    ydiff = ydata - ymodel
    badness = np.zeros(n)
    use_sigma = sigma is not None and np.any(np.asarray(sigma) != 0)
    if lower:
        if use_sigma:
            qbad = ydiff < -lower * sigma
            badness += np.maximum(-ydiff / (sigma + (np.asarray(sigma) == 0)), 0) * qbad
        else:
            sq = np.sqrt(np.asarray(invvar, dtype=np.float64))
            qbad = ydiff * sq < -lower
            badness += np.maximum(-ydiff * sq, 0) * qbad
    if upper:
        if use_sigma:
            qbad = ydiff > upper * sigma
            badness += np.maximum(ydiff / (sigma + (np.asarray(sigma) == 0)), 0) * qbad
        else:
            sq = np.sqrt(np.asarray(invvar, dtype=np.float64))
            qbad = ydiff * sq > upper
            badness += np.maximum(ydiff * sq, 0) * qbad
    if inm is not None:
        badness *= inm
    if sticky:
        badness *= outmask
    if maxrej:
        if np.count_nonzero(badness) > maxrej:
            isort = np.argsort(badness, kind="stable")
            badness[isort[: n - int(maxrej)]] = 0
    newmask = badness == 0
    if inm is not None:
        newmask &= inm
    if sticky:
        newmask &= outmask
    qdone = bool(np.all(newmask == outmask))
    return newmask, qdone


# ---------------------------------------------------------------------------
# idlutils tracing (C code in libtrace; float32 arithmetic)
# ---------------------------------------------------------------------------
def recenter_fweight(imrows: np.ndarray, invrows: np.ndarray, radius: float, xinit: np.ndarray):
    """Vectorised port of idlutils ``evilmath.c:recenter_fweight``.

    ``imrows``/``invrows``: (n, nx) rows (one per centre); ``xinit``: (n,).
    Returns ``(xcen, xerr)`` as float32.
    """
    r = F32(radius)
    xinit = np.asarray(xinit, dtype=F32)
    n, nx = imrows.shape
    xcen = xinit.copy()
    xerr = np.full(n, F32(999.0))
    ok = (xinit > r - F32(0.5)) & (xinit < F32(nx) - F32(0.5) - r)
    if not ok.any():
        return xcen, xerr
    idx = np.flatnonzero(ok)
    xi = xinit[idx]
    x1 = xi - r + F32(0.5)
    x2 = xi + r + F32(0.5)
    ix1 = np.floor(x1).astype(np.int64)
    ix2 = np.floor(x2).astype(np.int64)
    npix = ix2 - ix1 + 1
    width = int(npix.max())
    jj = np.arange(width)
    pix = ix1[:, None] + jj[None, :]
    inwin = jj[None, :] < npix[:, None]
    conv = np.ones(pix.shape, dtype=F32)
    conv[:, 0] = F32(1.0) + ix1.astype(F32) - x1
    last = npix - 1
    conv[np.arange(idx.size), last] = x2 - ix2.astype(F32)
    conv = np.where(inwin, conv, F32(0.0))
    pixc = np.clip(pix, 0, nx - 1)
    rows = idx[:, None]
    vals = imrows[rows, pixc].astype(F32)
    ivs = invrows[rows, pixc].astype(F32)
    xdiff = pix.astype(F32) - xi[:, None]
    sumw = np.add.reduce(conv * vals, axis=1, dtype=F32)
    sumxw = np.add.reduce(conv * vals * xdiff, axis=1, dtype=F32)
    qbad = np.any(inwin & (ivs <= 0), axis=1)
    good = (sumw > 0) & ~qbad
    xc = np.where(good, sumxw / np.where(good, sumw, F32(1)) + xi, xi).astype(F32)
    xd = pix.astype(F32) - xc[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(inwin, xd * xd * conv * conv / (sumw[:, None] * sumw[:, None] * ivs), F32(0))
    xe = np.where(good, np.sqrt(np.add.reduce(terms, axis=1, dtype=F32)), F32(999.0)).astype(F32)
    out_of_range = (xc > xi + r + F32(0.5)) | (xc < xi - r - F32(0.5))
    xc = np.where(out_of_range, xi, xc)
    xe = np.where(out_of_range, F32(999.0), xe)
    xcen[idx] = xc
    xerr[idx] = xe
    return xcen, xerr


def trace_fweight(fimage: np.ndarray, xcen: np.ndarray, ycen: np.ndarray, radius: float = 3.0, invvar=None):
    """Port of idlutils ``trace_fweight`` (C). ``fimage`` is numpy ``[ny, nx]``; returns float32 ``xnew``."""
    img = np.asarray(fimage, dtype=F32)
    iv = np.ones_like(img) if invvar is None else np.asarray(invvar, dtype=F32)
    xc = np.asarray(xcen, dtype=F32)
    yc = np.asarray(ycen).astype(np.int64)
    flat_x, flat_y = xc.ravel(), yc.ravel()
    xnew, xerr = recenter_fweight(img[flat_y], iv[flat_y], radius, flat_x)
    return xnew.reshape(xc.shape), xerr.reshape(xc.shape)


def trace_gweight(fimage: np.ndarray, xcen: np.ndarray, ycen: np.ndarray, sigma: float = 1.0, invvar=None):
    """Port of idlutils ``trace_gweight`` (C). Returns float32 ``xnew``."""
    img = np.asarray(fimage, dtype=F32)
    ny, nx = img.shape
    iv = np.ones_like(img) if invvar is None else np.asarray(invvar, dtype=F32)
    xc = np.asarray(xcen, dtype=F32).ravel()
    yc = np.asarray(ycen).astype(np.int64).ravel()
    sig = F32(sigma)
    denom = F32(1.0 / np.sqrt(2.0 * 3.1416 * float(sig) * float(sig)))
    lower = np.trunc(xc - F32(3.0) * sig).astype(np.int64)       # C (long) cast truncates toward zero
    upper = np.trunc(xc + F32(3.0) * sig).astype(np.int64) + 1
    xnew = xc.copy()
    xerr = np.full(xc.size, F32(999.0))
    ok = (lower >= 0) & (upper < nx)
    if ok.any():
        idx = np.flatnonzero(ok)
        lo = lower[idx]
        width = int((upper[idx] - lo).max()) + 1
        i = lo[:, None] + np.arange(width)[None, :]
        inwin = i <= upper[idx][:, None]
        ic = np.clip(i, 0, nx - 1)
        rows = yc[idx][:, None]
        vals = img[rows, ic]
        ivs = iv[rows, ic]
        xt = xc[idx][:, None]
        fr = F32(-0.4)
        ssum = np.zeros(i.shape, dtype=F32)
        while fr < F32(0.5):
            fact = (xt + fr - i.astype(F32)) / sig
            ssum = ssum + np.exp(F32(-0.5) * fact * fact).astype(F32)
            fr = F32(fr + F32(0.2))
        profile = F32(0.2) * ssum * denom
        use = inwin & (ivs > 0)
        bad = np.any(inwin & ~(ivs > 0), axis=1)
        mean = np.add.reduce(np.where(use, profile * vals * i.astype(F32), F32(0)), axis=1, dtype=F32)
        weight = np.add.reduce(np.where(use, profile * vals, F32(0)), axis=1, dtype=F32)
        dd = i.astype(F32) - xt
        with np.errstate(divide="ignore", invalid="ignore"):
            mv = np.where(use, profile * profile * dd * dd / ivs, F32(0))
        meanvar = np.add.reduce(mv, axis=1, dtype=F32)
        good = (weight > 0) & ~bad
        gi = idx[good]
        xnew[gi] = mean[good] / weight[good]
        xerr[gi] = np.sqrt(meanvar[good]) / weight[good]
    return xnew.reshape(np.shape(xcen)), xerr.reshape(np.shape(xcen))


def trace_crude(fimage: np.ndarray, xstart: np.ndarray, ystart: int, radius: float = 3.0, nave: int = 5,
                maxerr: float = 0.2, maxshift: float = 0.1, maxshift0: float = 0.5, return_xerr: bool = False):
    """Port of idlutils ``trace_crude`` (IDL wrapper + C core), no ``invvar`` given.

    ``fimage`` is numpy ``[ny, nx]``; traces run along numpy axis 0 starting
    at row ``ystart``. Returns ``(xset, yset)`` with shape ``(ny, ntrace)``
    (``(xset, yset, xerr)`` with ``return_xerr``).
    """
    ystart = int(ystart)
    img = np.asarray(fimage, dtype=F32)
    ny, nx = img.shape
    nave = min(nave, ny)
    inv = (F32(1.0) / np.maximum(img, F32(1.0))).astype(F32)
    if nave > 1:
        # convol(..., kernel of nave ones along y, /edge_truncate): IDL's CONVOL is not normalised here
        def _conv(a):
            h = nave // 2
            pad = np.concatenate([np.repeat(a[:1], h, axis=0), a, np.repeat(a[-1:], nave - 1 - h, axis=0)])
            c = np.cumsum(np.concatenate([np.zeros((1, nx), dtype=np.float64), pad.astype(np.float64)]), axis=0)
            return (c[nave:] - c[:-nave]).astype(F32)
        imgconv = _conv(img * inv)
        invconv = _conv(inv)
        bad = invconv == 0
        invconv[bad] = 1
        imgconv[bad] = img[bad]
        img = (imgconv / invconv).astype(F32)
        inv = invconv
    xstart = np.atleast_1d(np.asarray(xstart, dtype=F32))
    ntrace = xstart.size
    xset = np.zeros((ny, ntrace), dtype=F32)
    xerr = np.zeros((ny, ntrace), dtype=F32)
    ms0, ms, me = F32(maxshift0), F32(maxshift), F32(maxerr)

    def step(iy, xinit, lim):
        xf, xe = recenter_fweight(np.broadcast_to(img[iy], (ntrace, nx)), np.broadcast_to(inv[iy], (ntrace, nx)),
                                  radius, xinit)
        shift = np.where((xe < me) & (xe != 0), np.clip(xf - xinit, -lim, lim), F32(0.0))
        return (xinit + shift).astype(F32), xe

    xset[ystart], xerr[ystart] = step(ystart, xstart, ms0)
    for iy in range(ystart + 1, ny):
        xset[iy], xerr[iy] = step(iy, xset[iy - 1], ms)
    for iy in range(ystart - 1, -1, -1):
        xset[iy], xerr[iy] = step(iy, xset[iy + 1], ms)
    yset = np.repeat(np.arange(ny, dtype=F32)[:, None], ntrace, axis=1)
    if return_xerr:
        return xset, yset, xerr
    return xset, yset


def xy2traceset_line(xpos: np.ndarray, ypos: np.ndarray, maxdev=None, maxiter: int = 10) -> np.ndarray:
    """Port of idlutils ``xy2traceset`` for ``ncoeff=2`` (legendre/poly identical), unit invvar.

    ``xpos``, ``ypos``: shape ``(nx, ntrace)`` (numpy rows = IDL first index).
    Rejection is ``djs_reject`` with ``maxdev`` only (non-sticky). Returns ``yfit`` (float32).
    """
    xpos = np.asarray(xpos, dtype=F32)
    ypos = np.asarray(ypos, dtype=F32)
    if xpos.ndim == 1:
        xpos, ypos = xpos[:, None], ypos[:, None]
        squeeze = True
    else:
        squeeze = False
    nx, ntr = ypos.shape
    xmin, xmax = xpos.min(), xpos.max()
    xmid = F32(0.5) * (xmin + xmax)
    xrange = xmax - xmin
    xn = (F32(2.0) * (xpos - xmid) / xrange).astype(F32)
    md = None if maxdev is None else F32(maxdev)
    mask = np.ones((nx, ntr), dtype=bool)
    yfit = np.zeros((nx, ntr), dtype=F32)
    active = np.ones(ntr, dtype=bool)
    iiter = 0
    while active.any() and iiter <= maxiter:
        a = np.flatnonzero(active)
        m = mask[:, a].astype(np.float64)
        x = xn[:, a].astype(np.float64)
        y = ypos[:, a].astype(np.float64)
        s0 = m.sum(0)
        s1 = (m * x).sum(0)
        s11 = (m * x * x).sum(0)
        sy = (m * y).sum(0)
        s1y = (m * x * y).sum(0)
        det = s0 * s11 - s1 * s1
        with np.errstate(divide="ignore", invalid="ignore"):
            c0 = np.where(det != 0, (s11 * sy - s1 * s1y) / det, 0.0)
            c1 = np.where(det != 0, (s0 * s1y - s1 * sy) / det, 0.0)
        one = s0 == 1
        if one.any():   # func_fit: a single good point gives a constant
            first = np.argmax(m, axis=0)
            c0 = np.where(one, y[first, np.arange(a.size)], c0)
            c1 = np.where(one, 0.0, c1)
        zero = s0 == 0
        c0 = np.where(zero, 0.0, c0)
        c1 = np.where(zero, 0.0, c1)
        fit = (c0.astype(F32)[None, :] + xn[:, a] * c1.astype(F32)[None, :]).astype(F32)
        yfit[:, a] = fit
        iiter += 1
        if md is None:
            active[a] = False
            continue
        ad = np.abs(ypos[:, a] - fit)
        newmask = ~(ad > md)
        done = np.all(newmask == mask[:, a], axis=0)
        mask[:, a] = newmask
        active[a[done]] = False
    return yfit[:, 0] if squeeze else yfit


# ---------------------------------------------------------------------------
# xidl x_fndpeaks
# ---------------------------------------------------------------------------
def x_fndpeaks(spec, nsig: float = 5.0, pkwdth: float = 3, toler: float = 1.0, thin: bool = False,
               nordb: int = 5, fweight: bool = False, autofit=None, nedg: int = 5, iclse: int = 4) -> np.ndarray:
    """Port of xidl ``x_fndpeaks`` (the code paths FIREHOSE uses).

    Returns the peak centres (float64); an empty array where IDL returns -1.
    Centring is ``/FWEIGHT`` (20 ``trace_fweight`` passes) or, without it, the
    spline half-maximum centroid :func:`x_centspln`. Under ``/FWEIGHT`` IDL also
    computes an unused ``x_centspln`` value; that is skipped.
    """
    spec = np.asarray(spec)
    npix = spec.size
    xdat = np.arange(npix, dtype=F32)
    pkwdth = int(pkwdth) if float(pkwdth).is_integer() else pkwdth
    if autofit is None:
        bkspace = 50.0
        rmed = idl_median_filter(spec, 50)
        gdr = np.flatnonzero(rmed != 0.0)
        ratio = spec[:gdr.size] / rmed[gdr]          # IDL truncates to the shorter operand
        _, _, dsig = djs_iterstat(ratio)
        flg = (spec < rmed + 3 * dsig).astype(np.int64)
        ivar = ((spec <= 1e6) & (flg == 1) & (np.abs(spec) > 1e-3)).astype(np.float64)
        _, autofit_guess, _ = bspline_iterfit(xdat, spec, invvar=ivar, nord=3, bkspace=bkspace,
                                               maxrej=10, sticky=True)
        peak_pos0 = x_fndpeaks(idl_smooth(spec, 3), nsig=5.0, pkwdth=pkwdth, toler=toler, thin=thin,
                               nordb=nordb, fweight=fweight, autofit=autofit_guess)
        mask = np.ones(npix, dtype=np.int64)
        if peak_pos0.size:
            mask[np.clip(peak_pos0.astype(np.int64), 0, npix - 1)] = 0
        else:
            mask[0] = 0                                  # IDL: mask[-1] clips to element 0
        mask_sm = idl_smooth(mask, pkwdth * 4.0)
        ifit = np.flatnonzero(mask_sm)
        if ifit.size == 0:
            ifit = np.arange(npix)
        coeff, _ = robust_poly_fit(xdat[ifit], spec[ifit], nordb)
        autofit = _poly(xdat, coeff)
    autofit = np.asarray(autofit, dtype=np.float64)
    gdp = np.abs(spec) > 1e-3
    _, _, rms = djs_iterstat((spec - autofit)[gdp], sigrej=2.0)
    gdpix = np.flatnonzero((spec > autofit + nsig * rms) & (xdat >= nedg) & (xdat <= npix - nedg - 1))
    if gdpix.size == 0:
        return np.zeros(0)
    if not thin:
        g = gdpix
        sel = (spec[g - 1] >= spec[g - 2]) & (spec[g] >= spec[g - 1]) & (spec[g] >= spec[g + 1]) & \
              (spec[g + 1] >= spec[g + 2])
        peak = g[sel]
    else:
        g = gdpix
        sel = (spec[g] >= spec[g - 1]) & (spec[g] >= spec[g + 1])
        spk = np.sort(g[sel]).astype(np.int64)
        npk = spk.size
        if npk == 0:
            return np.zeros(0)
        pkmsk = np.zeros(npk, dtype=bool)
        sep = np.abs(np.roll(spk, -1) - spk)
        for i in range(npk - 1):
            if sep[i] <= iclse:
                spk[i] = int((spk[i] + spk[i + 1]) / 2.0)   # stored back into a LONG array: truncation
                pkmsk[i + 1] = True
        peak = spk[~pkmsk]
    if peak.size == 0:
        return np.zeros(0)
    if not fweight:
        center = np.empty(peak.size)
        for i, pk in enumerate(peak):
            pmn, pmx = max(pk - pkwdth, 0), min(pk + pkwdth, npix - 1)
            pmn, pmx = int(pmn), int(pmx)
            center[i] = x_centspln(xdat[pmn:pmx + 1].astype(np.float64), spec[pmn:pmx + 1] - autofit[pmn:pmx + 1])
        ok = np.abs(center - xdat[peak]) <= toler
        return center[ok]
    xc = peak.astype(F32)
    one = np.ones((1, npix), dtype=F32)
    img = np.asarray(spec, dtype=F32)[None, :]
    for _ in range(20):
        xc, _ = trace_fweight(img, xc, np.zeros(xc.size, dtype=np.int64), radius=pkwdth, invvar=one)
    center = xc.astype(np.float64)
    ok = np.abs(center - xdat[peak]) <= toler
    return center[ok]


def _x_fndspln(sx, sy, val, y2, ipx, neg):
    """xidl ``x_fndspln``: bisection for the spline crossing of ``val`` (note the wrap-around ``shift``)."""
    prod = (sy - val) * (np.roll(sy, -1) - val)
    a = np.flatnonzero(prod <= 0)
    if a.size == 0:
        return -1.0
    gda = a[a <= ipx] if neg else a[a >= ipx]
    if gda.size == 0:
        return -1.0
    q = gda[0]
    if q == sx.size - 1:
        x1, val1, x2 = sx[q - 1], sy[q - 1], sx[q]
    else:
        x1, val1, x2 = sx[q], sy[q], sx[q + 1]
    diff, it, xcen = 1e5, 1, 0.0
    while abs(diff) > 1e-4 and it < 50:
        xcen = (x1 + x2) / 2.0
        cval = float(_spl_interp(sx, sy, y2, np.array([xcen]))[0])
        diff = (cval - val) / val
        if (val - val1) * (val - cval) <= 0:
            x2 = xcen
        else:
            x1, val1 = xcen, cval
        it += 1
    return xcen


def x_centspln(xval: np.ndarray, yval: np.ndarray, fracpk: float = 0.3333) -> float:
    """Port of xidl ``FIT/x_centspln.pro``: centre = midpoint of the ``fracpk`` crossings of a natural spline.

    Returns -1 when a crossing is not bracketed (IDL without ``/FORCE``).
    """
    xval = np.asarray(xval, dtype=np.float64)
    yval = np.asarray(yval, dtype=np.float64)
    nval = yval.size
    imx = int(np.argmax(yval))
    mn = max(yval.min(), 0.0)
    if imx == 0 or imx == nval - 1:
        return float(xval[imx])
    sy = -yval
    y2 = _spl_init(xval, sy)

    def f(t):
        return float(_spl_interp(xval, sy, y2, np.array([t]))[0])

    # x_golden on (xval[imx-1], xval[imx], xval[imx+1]), tol 1e-5
    a, b, c = xval[imx - 1], xval[imx], xval[imx + 1]
    r, cg = 0.61803399, 1.0 - 0.61803399
    x0, x3 = a, c
    if abs(c - b) > abs(b - a):
        x1, x2 = b, b + cg * (c - b)
    else:
        x2, x1 = b, b - cg * (b - a)
    f1, f2 = f(x1), f(x2)
    while abs(x3 - x0) > 1e-5 * (abs(x1) + abs(x2)):
        if f2 < f1:
            x0, x1 = x1, x2
            x2 = r * x1 + cg * x3
            f1, f2 = f2, f(x2)
        else:
            x3, x2 = x2, x1
            x1 = r * x2 + cg * x0
            f2, f1 = f1, f(x1)
    spmx = x1 if f1 < f2 else x2
    mxval = f(spmx)
    val = -mn + (mxval + mn) * fracpk
    e0 = _x_fndspln(xval, sy, val, y2, imx, neg=True)
    e1 = _x_fndspln(xval, sy, val, y2, imx, neg=False)
    if min(e0, e1) == -1:
        return -1.0
    return (e0 + e1) / 2.0
