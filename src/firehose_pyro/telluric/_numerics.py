"""IDL / astrolib / Spextool numerical helpers used by the xtellcor port.

Each function names the IDL routine it reproduces. Pure numpy/scipy: no IDL-era
Python packages, no PypeIt (``CLAUDE.md`` rule 1). Generic IDL routines that the
echelle stages already ported (``c_correlate``, ``gaussfit``, ``djs_avsigclip``...)
are imported from :mod:`firehose_pyro.echelle._idl_numerics` instead of copied.

Spectral arrays here are plain 1-D vectors; nothing in this module knows about
orders or files.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

F32 = np.float32


# ---------------------------------------------------------------------------
# astrolib / Spextool index helpers
# ---------------------------------------------------------------------------
def tabinv(xarr, x) -> np.ndarray:
    """astrolib ``TABINV``: effective (fractional) index of ``x`` in monotonic ``xarr``.

    Out-of-range values are clipped to ``[0, n-1]`` (no NaNs, unlike :func:`findidx`).
    Works for increasing and decreasing tables.
    """
    xarr = np.asarray(xarr, dtype=np.float64)
    x = np.atleast_1d(np.asarray(x, dtype=np.float64))
    n = xarr.size
    if xarr[-1] < xarr[0]:
        xs = xarr[::-1]
        ieff = (n - 1) - _effidx_increasing(xs, x)
    else:
        ieff = _effidx_increasing(xarr, x)
    return np.clip(ieff, 0.0, n - 1)


def _effidx_increasing(xarr, x):
    n = xarr.size
    loc = np.clip(np.searchsorted(xarr, x, side="right") - 1, 0, n - 2)
    dx = xarr[loc + 1] - xarr[loc]
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(dx != 0, (x - xarr[loc]) / np.where(dx != 0, dx, 1.0), 0.0)
    return loc + frac


def findidx(xarr, x) -> np.ndarray:
    """Spextool ``FINDIDX``: like :func:`tabinv` but NaN for ``x`` outside ``[xarr[0], xarr[-1]]``.

    (Increasing ``xarr`` only, which is all the telluric code uses.)
    """
    xarr = np.asarray(xarr, dtype=np.float64)
    x = np.atleast_1d(np.asarray(x, dtype=np.float64))
    ieff = _effidx_increasing(xarr, x)
    ieff = np.clip(ieff, 0.0, xarr.size - 1)
    out = np.where((x < xarr[0]) | (x > xarr[-1]) | ~np.isfinite(x), np.nan, ieff)
    return out


def linterp(xtab, ytab, xnew) -> np.ndarray:
    """astrolib ``LINTERP``: linear interpolation that clamps to the end values outside ``xtab``."""
    xtab = np.asarray(xtab, dtype=np.float64)
    ytab = np.asarray(ytab, dtype=np.float64)
    xnew = np.asarray(xnew, dtype=np.float64)
    if xtab[-1] < xtab[0]:
        xtab, ytab = xtab[::-1], ytab[::-1]
    return np.interp(xnew, xtab, ytab)


def interpol(v, x, u) -> np.ndarray:
    """IDL ``INTERPOL(v, x, u)`` (linear, extrapolates with the end segments)."""
    v, x, u = (np.asarray(t, dtype=np.float64) for t in (v, x, u))
    n = x.size
    s = np.clip(np.searchsorted(x, u, side="right") - 1, 0, n - 2)
    return (u - x[s]) * (v[s + 1] - v[s]) / (x[s + 1] - x[s]) + v[s]


def interpolv(v, x, u) -> np.ndarray:
    """Spextool ``INTERPOLV(v, x, u)`` (irregular, linear): same as IDL ``INTERPOL``."""
    return interpol(v, x, u)


def interpspec(xa, ya, x, yaerror=None, leavenans: bool = False, float32: bool = False):
    """Spextool ``INTERPSPEC``: linear interpolation of a spectrum (and its errors).

    Points of ``x`` outside ``xa`` get ``y = 0`` and ``yerror = NaN`` (IDL ``fltarr`` / NaN fill).
    Non-finite ``ya`` are dropped first unless ``leavenans``. The error propagation is the
    Spextool one: ``var = min(var_bot + m1*(var_bot+var_top), var_top + m2*(var_bot+var_top))``.
    Returns ``(y, yerror)``; ``yerror`` is None without ``yaerror``.

    ``float32=True`` does the arithmetic in float32 like IDL does on float spectra. This
    matters: wavelength differences between neighbouring pixels are ~1e-4 of the wavelength,
    so the float32 slope ``dy/dx`` carries ~1e-3 relative errors that IDL's products contain.
    """
    dt = F32 if float32 else np.float64
    xa = np.asarray(xa).astype(dt)
    ya = np.asarray(ya).astype(dt)
    x = np.atleast_1d(np.asarray(x)).astype(dt)
    nx = x.size
    y = np.zeros(nx, dtype=dt)
    yerr = None if yaerror is None else np.full(nx, np.nan, dtype=dt)
    ea = None if yaerror is None else np.asarray(yaerror).astype(dt)
    if not leavenans:
        z = np.isfinite(ya)
        if not z.any():
            return y, yerr
        xa, ya = xa[z], ya[z]
        if ea is not None:
            ea = ea[z]
    idx = findidx(xa, x)
    zgood = np.isfinite(idx)
    if not zgood.any():
        return y, yerr
    idx = idx[zgood]
    bot = np.floor(idx).astype(np.int64)
    top = np.ceil(idx).astype(np.int64)
    xx = x[zgood]
    same = bot == top
    dif = ~same
    yy = np.empty(idx.size, dtype=dt)
    yy[same] = ya[bot[same]]
    if dif.any():
        b, t = bot[dif], top[dif]
        m = (ya[t] - ya[b]) / (xa[t] - xa[b])
        yy[dif] = ya[b] + m * (xx[dif] - xa[b])
    y[zgood] = yy
    if ea is not None:
        var = ea ** 2
        yyvar = np.full(idx.size, np.nan, dtype=dt)
        yyvar[same] = var[bot[same]]
        if dif.any():
            b, t = bot[dif], top[dif]
            den = xa[t] - xa[b]
            m1 = ((xx[dif] - xa[b]) / den) ** 2
            v1 = var[b] + m1 * (var[b] + var[t])
            m2 = ((xa[t] - xx[dif]) / den) ** 2
            v2 = var[t] + m2 * (var[b] + var[t])
            yyvar[dif] = np.minimum(v1, v2)
        yerr[zgood] = np.sqrt(yyvar)
    return y, yerr


# ---------------------------------------------------------------------------
# IDL built-ins
# ---------------------------------------------------------------------------
def convol(arr, kernel, scale_factor: float = 1.0) -> np.ndarray:
    """IDL ``CONVOL(arr, kernel[, scale_factor])`` with the default (zeroed) edges.

    Centered IDL CONVOL is a correlation: ``R[t] = sum_i A[t + i - m//2] K[i] / S`` for
    ``m//2 <= t <= n - m//2 - 1``; all other points are 0.
    """
    a = np.asarray(arr, dtype=np.float64)
    k = np.asarray(kernel, dtype=np.float64)
    n, m = a.size, k.size
    h = m // 2
    out = np.zeros(n)
    if m > n:
        return out
    full = np.correlate(a, k, mode="valid")          # full[j] = sum_i a[j+i] k[i], j = t - h
    t0, t1 = h, n - h - 1
    if t1 >= t0:
        out[t0:t1 + 1] = full[: t1 - t0 + 1]
    return out / scale_factor


def moments(data) -> tuple[float, float, float]:
    """Spextool ``MOMENTS`` (IDL ``MOMENT(/NAN)``): ``(mean, var, stddev)`` with N-1 variance."""
    d = np.asarray(data, dtype=np.float64)
    d = d[np.isfinite(d)]
    if d.size <= 1:
        return float("nan"), float("nan"), float("nan")
    mean = d.mean()
    var = np.sum((d - mean) ** 2) / (d.size - 1)
    return float(mean), float(var), float(np.sqrt(var))


def poly(x, c) -> np.ndarray:
    """IDL ``POLY(x, c)``."""
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    for coef in c[::-1]:
        out = out * x + coef
    return out


def poly_fit1d(x, y, order: int, yerr=None) -> np.ndarray:
    """Spextool ``POLY_FIT1D`` (default GAUSSJ normal equations; NaNs dropped)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    e = np.ones_like(x) if yerr is None else np.asarray(yerr, dtype=np.float64)
    z = np.isfinite(x) & np.isfinite(y) & np.isfinite(e)
    xx, yy, ee = x[z], y[z], e[z]
    if order == 0:
        return np.array([yy.mean(), 0.0])
    a = np.vstack([xx ** i / ee for i in range(order + 1)])
    alpha = a @ a.T
    beta = a @ (yy / ee)
    return np.linalg.solve(alpha, beta)


def robustpoly1d(x, y, order: int, thresh: float, eps: float, igoodbad=None) -> tuple[np.ndarray, np.ndarray]:
    """Spextool ``ROBUSTPOLY1D``: iterative sigma-clipped polynomial fit.

    Returns ``(coeff, ogoodbad)``; ``igoodbad`` (1 = use) selects the starting points.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if igoodbad is None:
        gb = np.ones(x.size, dtype=np.int64)
    else:
        gb = np.asarray(igoodbad).astype(np.int64).copy()
    gb[~(np.isfinite(x) & np.isfinite(y))] = 2
    z = np.flatnonzero(gb == 1)
    xx, yy = x[z], y[z]
    coeff = poly_fit1d(xx, yy, order)
    test = yy - poly(xx, coeff)
    mean, _, sig = moments(test)
    good = np.flatnonzero(np.abs((test - mean) / sig) <= thresh)
    ittr = 1
    if good.size != z.size:
        while True:
            ittr += 1
            sig_old = sig
            coeff = poly_fit1d(xx[good], yy[good], order)
            test = yy[good] - poly(xx[good], coeff)
            mean, _, sig = moments(test)
            test = yy - poly(xx, coeff)
            if (sig_old - sig) / sig_old < eps:
                break
            good = np.flatnonzero(np.abs((test - mean) / sig) <= thresh)
            if ittr == 10:
                break
    ogb = gb.copy()
    sub = np.zeros(z.size, dtype=np.int64)
    sub[good] = 1
    ogb[z] = sub
    return coeff, ogb


# ---------------------------------------------------------------------------
# mpfitpeak (Markwardt) -- Gaussian / Lorentzian peak fits
# ---------------------------------------------------------------------------
def _peak_model(x, p, kind: str, smax: float):
    wid = max(abs(p[2]), 1e-20)
    u = ((x - p[1]) / wid) ** 2
    f = p[3] if len(p) >= 4 else 0.0
    if len(p) >= 5:
        f = f + p[4] * x
    if kind == "gaussian":
        mask = u < smax ** 2
        return f + p[0] * mask * np.exp(-0.5 * u * mask)
    return f + p[0] / (u + 1.0)


def mpfitpeak_estimates(x, y) -> np.ndarray:
    """The automatic starting values of Markwardt ``MPFITPEAK`` (``[peak, cent, width, av]``)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    nx = x.size
    s = np.argsort(x, kind="stable")
    xs, ys = x[s], y[s]
    maxx, minx = xs.max(), xs.min()
    maxy, miny = ys.max(), ys.min()
    dx = 0.5 * np.concatenate([[xs[1] - xs[0]], xs[2:] - xs[:-2], [xs[nx - 1] - xs[nx - 2]]])
    totarea = np.sum(dx * ys)
    av = totarea / (maxx - minx)
    wh1 = y >= av
    sd1 = np.sum(x[wh1] ** 2) / wh1.sum() - (np.sum(x[wh1]) / wh1.sum()) ** 2
    wh2 = y <= av
    sd2 = np.sum(x[wh2] ** 2) / wh2.sum() - (np.sum(x[wh2]) / wh2.sum()) ** 2
    if sd1 < sd2:
        cent = x[np.flatnonzero(y == maxy)[0]]
        peak = maxy - av
    else:
        cent = x[np.flatnonzero(y == miny)[0]]
        peak = miny - av
    peakarea = totarea - np.sum(dx * np.minimum(ys, av))
    if peak == 0:
        peak = 0.5 * peakarea
    width = peakarea / (2 * abs(peak))
    if width == 0 or not np.isfinite(width):
        width = np.median(dx)
    return np.array([peak, cent, width, av])


def mpfitpeak(x, y, nterms: int = 4, kind: str = "gaussian", estimates=None,
              float32: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Markwardt ``MPFITPEAK(x, y, a, NTERMS=, /GAUSSIAN|/LORENTZIAN[, ESTIMATES=])``.

    Unweighted least squares from the MPFITPEAK starting values, solved with
    ``scipy.optimize.least_squares`` (Levenberg-Marquardt, tight tolerances) in place of
    MPFIT. Returns ``(a, yfit)`` with ``a[2] = |a[2]|``. ``float32`` selects the Gaussian
    underflow cut used for float input (13 sigma; 26 for double).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    est = mpfitpeak_estimates(x, y) if estimates is None else np.asarray(estimates, dtype=np.float64)
    p0 = np.zeros(max(nterms, est.size))
    p0[: est.size] = est
    p0 = p0[:nterms]
    smax = 13.0 if float32 else 26.0
    scale = np.where(p0 != 0, np.abs(p0), 1.0)

    def resid(q):
        return _peak_model(x, q * scale, kind, smax) - y

    sol = least_squares(resid, p0 / scale, method="lm", xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=20000)
    a = sol.x * scale
    a[2] = abs(a[2])
    return a, _peak_model(x, a, kind, smax)


# ---------------------------------------------------------------------------
# Extinction (astrolib ccm_unred via Spextool redden)
# ---------------------------------------------------------------------------
def ccm_unred(wave_ang, flux, ebv: float, r_v: float = 3.1) -> np.ndarray:
    """astrolib ``CCM_UNRED`` (Cardelli, Clayton & Mathis 1989 with O'Donnell 1994 optical).

    Valid for 0.3-10 inverse microns (the IR and optical/NIR segments are all FIRE uses).
    A negative ``ebv`` reddens.
    """
    x = 10000.0 / np.asarray(wave_ang, dtype=np.float64)
    a = np.zeros_like(x)
    b = np.zeros_like(x)
    ir = (x > 0.3) & (x < 1.1)
    a[ir] = 0.574 * x[ir] ** 1.61
    b[ir] = -0.527 * x[ir] ** 1.61
    opt = (x >= 1.1) & (x < 3.3)
    yy = x[opt] - 1.82
    c1 = [1.0, 0.104, -0.609, 0.701, 1.137, -1.718, -0.827, 1.647, -0.505]
    c2 = [0.0, 1.952, 2.908, -3.989, -7.985, 11.102, 5.491, -10.805, 3.347]
    a[opt] = poly(yy, c1)
    b[opt] = poly(yy, c2)
    a_v = r_v * ebv
    a_lambda = a_v * (a + b / r_v)
    return np.asarray(flux, dtype=np.float64) * 10.0 ** (0.4 * a_lambda)


def redden(wave_um, flux, ebmv: float, r_v: float | None = None) -> np.ndarray:
    """Spextool ``REDDEN``: redden ``flux`` (wavelength in microns) by ``E(B-V)`` (CCM for 0.3-3.3 um).

    The 3.3-13 um Rieke & Lebofsky branch is not needed for FIRE and raises.
    """
    wave_um = np.asarray(wave_um, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)
    rv = 3.1 if not r_v else r_v
    out = flux.copy()
    zc = (wave_um > 0.3) & (wave_um < 3.3)
    if np.any((wave_um >= 3.3) & (wave_um < 13.0)):
        raise NotImplementedError("redden: Rieke & Lebofsky (3.3-13 um) branch not ported")
    if zc.any():
        out[zc] = ccm_unred(wave_um[zc] * 1e4, flux[zc], -1.0 * ebmv, r_v=rv)
    return out


# ---------------------------------------------------------------------------
# IDL SPLINE (spline under tension)
# ---------------------------------------------------------------------------
def idl_spline(x, y, t, sigma: float = 1.0) -> np.ndarray:
    """IDL library ``SPLINE(x, y, t, sigma)``: Cline's interpolating spline under tension.

    End slopes come from the 3-point quadratic through each end (as in ``spline.pro``).
    ``x`` must be increasing.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    t = np.atleast_1d(np.asarray(t, dtype=np.float64))
    sigma = max(sigma, 0.001)
    n = min(x.size, y.size)
    nm1 = n - 1
    yp = np.zeros(2 * n)
    delx1 = x[1] - x[0]
    dx1 = (y[1] - y[0]) / delx1
    if n == 2:
        slpp1 = slppn = dx1
    else:
        delx2 = x[2] - x[1]
        delx12 = x[2] - x[0]
        c1 = -(delx12 + delx1) / delx12 / delx1
        c2 = delx12 / delx1 / delx2
        c3 = -delx1 / delx12 / delx2
        slpp1 = c1 * y[0] + c2 * y[1] + c3 * y[2]
        deln = x[nm1] - x[nm1 - 1]
        delnm1 = x[nm1 - 1] - x[nm1 - 2]
        delnn = x[nm1] - x[nm1 - 2]
        c1 = (delnn + deln) / delnn / deln
        c2 = -delnn / deln / delnm1
        c3 = deln / delnn / delnm1
        slppn = c3 * y[nm1 - 2] + c2 * y[nm1 - 1] + c1 * y[nm1]
    sigmap = sigma * nm1 / (x[nm1] - x[0])
    dels = sigmap * delx1
    exps = np.exp(dels)
    sinhs = 0.5 * (exps - 1.0 / exps)
    sinhin = 1.0 / (delx1 * sinhs)
    diag1 = sinhin * (dels * 0.5 * (exps + 1.0 / exps) - sinhs)
    diagin = 1.0 / diag1
    yp[0] = diagin * (dx1 - slpp1)
    spdiag = sinhin * (sinhs - dels)
    yp[n] = diagin * spdiag
    dx2 = dx1
    for i in range(1, nm1):
        delx2 = x[i + 1] - x[i]
        dx2 = (y[i + 1] - y[i]) / delx2
        dels = sigmap * delx2
        exps = np.exp(dels)
        sinhs = 0.5 * (exps - 1.0 / exps)
        sinhin = 1.0 / (delx2 * sinhs)
        diag2 = sinhin * (dels * (0.5 * (exps + 1.0 / exps)) - sinhs)
        diagin = 1.0 / (diag1 + diag2 - spdiag * yp[n + i - 1])
        yp[i] = diagin * (dx2 - dx1 - spdiag * yp[i - 1])
        spdiag = sinhin * (sinhs - dels)
        yp[i + n] = diagin * spdiag
        dx1 = dx2
        diag1 = diag2
    diagin = 1.0 / (diag1 - spdiag * yp[n + nm1 - 1])
    yp[nm1] = diagin * (slppn - dx2 - spdiag * yp[nm1 - 1])
    for i in range(n - 2, -1, -1):
        yp[i] = yp[i] - yp[i + n] * yp[i + 1]
    # evaluation
    subs = np.clip(np.searchsorted(x[:n], t, side="left"), 1, nm1)   # x[subs-1] < t <= x[subs]
    s = x[nm1] - x[0]
    sigmap = sigma * nm1 / s
    del1 = t - x[subs - 1]
    del2 = x[subs] - t
    dels = x[subs] - x[subs - 1]
    exps1 = np.exp(sigmap * del1)
    sinhd1 = 0.5 * (exps1 - 1.0 / exps1)
    exps = np.exp(sigmap * del2)
    sinhd2 = 0.5 * (exps - 1.0 / exps)
    exps = exps1 * exps
    sinhs = 0.5 * (exps - 1.0 / exps)
    return ((yp[subs] * sinhd1 + yp[subs - 1] * sinhd2) / sinhs
            + ((y[subs] - yp[subs]) * del1 + (y[subs - 1] - yp[subs - 1]) * del2) / dels)


__all__ = [
    "F32", "tabinv", "findidx", "linterp", "interpol", "interpolv", "interpspec", "convol", "moments", "poly",
    "poly_fit1d", "robustpoly1d", "mpfitpeak", "mpfitpeak_estimates", "ccm_unred", "redden", "idl_spline",
]
