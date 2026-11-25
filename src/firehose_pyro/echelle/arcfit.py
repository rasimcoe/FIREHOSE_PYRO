"""Fitting and centroiding primitives used by the FIRE wavelength calibration.

These are small, exact ports of the xidl / idlutils / IDL-library routines that
``Arcs/f_fitpixarc.pro`` and ``Arcs/fire_thar_tweak.pro`` call. They are kept
close to the IDL control flow (including float32 intermediate rounding where it
changes results), because line identification is a cascade of discrete
decisions and small differences propagate.

=======================  =============================================
IDL routine               Python
=======================  =============================================
``fitstrct`` (xidl)       :class:`FitStr`
``x_fit`` (xidl)          :func:`x_fit`
``x_fitrej`` (xidl)       :func:`x_fitrej`
``x_calcfit`` (xidl)      :func:`x_calcfit`
``djs_reject`` (idlutils) :func:`djs_reject`
``f_centspln`` (FIREHOSE) :func:`centspln` (+ ``x_golden``, ``x_fndspln``)
``c_correlate`` (IDL)     :func:`c_correlate`
``gaussfit``/``curvefit`` :func:`gaussfit`, :func:`curvefit_gauss`
``median(x, 3)`` (IDL)    :func:`median3`
``bspline_iterfit``       :func:`bspline_iterfit` (PypeIt B-spline with IDL breakpoints)
``bspline_valu``          :meth:`IdlBSpline.value`
``smooth`` (IDL)          :func:`idl_smooth`
=======================  =============================================

Only ``pypeit_adapter`` is imported for PypeIt functionality (rule 1).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.interpolate import CubicSpline

from firehose_pyro import pypeit_adapter as pa

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# fitstrct / x_fit / x_fitrej / x_calcfit
# ---------------------------------------------------------------------------
@dataclass
class FitStr:
    """xidl ``fitstrct``: a 1D function fit with its x normalization.

    ``nord`` follows the xidl convention: for ``POLY`` it is the polynomial
    degree (``nord+1`` coefficients); for ``CHEBY``/``LEGEND`` it is the
    number of coefficients. ``nrm = [center, range]`` maps x to
    ``2*(x - nrm[0])/nrm[1]``.
    """

    func: str = "POLY"
    nord: int = 0
    nrm: np.ndarray = field(default_factory=lambda: np.zeros(2))
    lsig: float = 0.0
    hsig: float = 0.0
    niter: int = 0
    minpt: int = 0
    maxrej: int = 0
    flg_rej: int = 0
    rms: float = 0.0
    ffit: np.ndarray | None = None

    def copy(self, **changes) -> FitStr:
        out = replace(self, nrm=np.array(self.nrm, dtype=np.float64),
                      ffit=None if self.ffit is None else np.array(self.ffit, dtype=np.float64))
        for k, v in changes.items():
            setattr(out, k, v)
        return out

    @property
    def valid(self) -> bool:
        return self.ffit is not None and len(self.ffit) > 0


def _basis(func: str, x: np.ndarray, nord: int) -> np.ndarray:
    """Design matrix (npts, ncoeff) for xidl function names."""
    x = np.asarray(x, dtype=np.float64)
    func = func.strip().upper()
    if func == "POLY":
        return np.vander(x, nord + 1, increasing=True)
    n = max(int(nord), 1)
    out = np.empty((x.size, n))
    out[:, 0] = 1.0
    if n > 1:
        out[:, 1] = x
    for k in range(2, n):
        if func == "CHEBY":       # idlutils fchebyshev
            out[:, k] = 2.0 * x * out[:, k - 1] - out[:, k - 2]
        elif func == "LEGEND":    # idlutils flegendre
            out[:, k] = ((2.0 * k - 1.0) * x * out[:, k - 1] - (k - 1.0) * out[:, k - 2]) / k
        else:
            raise ValueError(f"unsupported fit function {func!r}")
    return out


def _evaluate(func: str, xnrm, ffit: np.ndarray, nord: int) -> np.ndarray:
    func = func.strip().upper()
    xnrm = np.asarray(xnrm, dtype=np.float64)
    ffit = np.asarray(ffit, dtype=np.float64)
    if func == "POLY":
        if ffit.size == 1:
            return np.full(xnrm.shape, ffit[0])
        return np.polynomial.polynomial.polyval(xnrm, ffit)
    return (_basis(func, xnrm.ravel(), len(ffit)) @ ffit).reshape(xnrm.shape)


def x_calcfit(xval, fitstr: FitStr) -> np.ndarray:
    """Port of xidl ``FIT/x_calcfit.pro`` (``FITSTR=`` form).

    Returns float64 if ``xval`` is float64, float32 otherwise (as IDL).
    """
    xval = np.asarray(xval)
    nrm = np.asarray(fitstr.nrm, dtype=np.float64)
    if nrm[1] != 0 or nrm[0] != 0:   # IDL: keyword_set(NRM)
        xnrm = 2.0 * (xval.astype(np.float64) - nrm[0]) / nrm[1]
    else:
        xnrm = xval.astype(np.float64)
    val = np.reshape(_evaluate(fitstr.func, np.ravel(xnrm), fitstr.ffit, fitstr.nord), xval.shape)
    return val if xval.dtype == np.float64 else val.astype(np.float32)


def x_fit(xnrm: np.ndarray, ydat: np.ndarray, fitstr: FitStr, msk=None, ivar=None) -> np.ndarray | None:
    """Port of xidl ``FIT/x_fit.pro`` with ``/NONRM`` (x already normalized).

    Updates ``fitstr.ffit`` in place and returns the fit evaluated at all
    ``xnrm`` (or None where IDL returns -1). Supports POLY, CHEBY and LEGEND,
    the functions used by FIRE arc fits; weights are not used (FIRE never
    passes ``SIG``), except that ``ivar <= 0`` points are dropped as in IDL.
    """
    func = fitstr.func.strip().upper()
    nord = int(fitstr.nord)
    igood = np.arange(xnrm.size)
    if msk is not None:
        igood = np.nonzero(np.asarray(msk) != 0)[0]
    if ivar is not None:
        igood = igood[np.asarray(ivar)[igood] > 0]
    xfit, yfit = xnrm[igood], np.asarray(ydat, dtype=np.float64)[igood]
    A = _basis(func, xfit, nord)
    if xfit.size == 0:
        return None
    # IDL: poly_fit(/double) / svdfit(/double); svdfit flags singular values below TOL=1e-5 (relative).
    u, s, vt = np.linalg.svd(A, full_matrices=False)
    if s.size == 0 or s[0] == 0:
        return None
    singular = int(np.sum(s < 1e-5 * s[0]))
    if func == "CHEBY" and msk is not None and singular != 0:
        log.debug("x_fit: svdfit singular (%d); order too high?", singular)
        return None
    if func == "POLY" and A.shape[0] < A.shape[1]:
        return None    # poly_fit status != 0
    sinv = np.where(s > (1e-5 * s[0] if func == "CHEBY" else 0.0), 1.0 / np.where(s > 0, s, 1.0), 0.0)
    ffit = vt.T @ (sinv * (u.T @ yfit))
    fitstr.ffit = ffit
    return _evaluate(func, xnrm, ffit, nord)


def djs_reject(ydata, ymodel, outmask=None, inmask=None, sigma=None, invvar=None, upper=None, lower=None,
               maxrej=None, sticky=False) -> tuple[np.ndarray, bool]:
    """Port of idlutils ``djs_reject`` (1D, no GROUPDIM/GROUPSIZE/MAXDEV/GROW).

    Returns ``(outmask, qdone)``; ``outmask`` is True for good points.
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


@dataclass
class FitRejResult:
    fit: np.ndarray          # model at all input x
    fitstr: FitStr
    rejpt: np.ndarray        # indices (into input) of rejected points
    gdpt: np.ndarray         # indices of points kept


def x_fitrej(xdat, ydat, fitstr: FitStr, ivar=None) -> FitRejResult | None:
    """Port of xidl ``FIT/x_fitrej.pro`` (``FITSTR=`` form, no SIG/REG/MSK).

    The normalization ``nrm`` is computed in the precision of ``xdat`` (IDL
    computes ``0.5*(min+max)`` in float32 for float input). Returns None where
    IDL returns -1. ``fitstr`` is not modified; the result carries a copy.
    """
    xdat = np.asarray(xdat)
    ydat = np.asarray(ydat, dtype=np.float64)
    fs = fitstr.copy()
    if xdat.size == 0:
        return None
    t = xdat.dtype.type if xdat.dtype in (np.float32, np.float64) else np.float64
    mnx, mxx = t(xdat.min()), t(xdat.max())
    fs.nrm = np.array([t(0.5) * (mnx + mxx), mxx - mnx], dtype=np.float64)
    if fs.nrm[1] == 0:
        return None
    xnrm = 2.0 * (xdat.astype(np.float64) - fs.nrm[0]) / fs.nrm[1]
    igood = np.arange(xdat.size)
    ivarfit = None if ivar is None else np.asarray(ivar, dtype=np.float64)
    invvarfit = None
    if ivarfit is not None:
        with np.errstate(divide="ignore"):
            invvarfit = 1.0 / ivarfit     # sic: x_fitrej passes 1/ivar to djs_reject as INVVAR
    fit = x_fit(xnrm, ydat, fs, ivar=ivarfit)
    if fit is None:
        return None
    outmask = None
    it = 0
    while it < fs.niter:
        tmpmax = min(xnrm.size - fs.minpt, fs.maxrej)
        if tmpmax <= 0:
            outmask = np.ones(xnrm.size, dtype=bool)
            break
        outmask, qdone = djs_reject(ydat, fit, outmask=outmask, upper=fs.hsig, lower=fs.lsig,
                                    maxrej=tmpmax, sticky=True, invvar=invvarfit)
        if qdone or outmask.sum() <= fs.minpt:
            break
        it += 1
        fit = x_fit(xnrm, ydat, fs, msk=outmask, ivar=ivarfit)
        if fit is None or np.size(fit) == 1:
            return None
    if outmask is None:          # niter == 0
        outmask = np.ones(xnrm.size, dtype=bool)
    allfit = x_calcfit(xdat, fs)
    gd = np.nonzero(outmask)[0]
    fs.rms = float(np.sqrt(np.sum((fit[gd] - ydat[gd]) ** 2) / (gd.size - 1.0))) if gd.size > 1 else 0.0
    return FitRejResult(np.asarray(allfit, dtype=np.float64), fs, igood[~outmask], igood[outmask])


# ---------------------------------------------------------------------------
# Centroiding: f_centspln (+ x_golden, x_fndspln)
# ---------------------------------------------------------------------------
def _golden(func, a, b, c, tol=1e-5):
    """Port of xidl ``General/x_golden.pro`` (golden-section minimization)."""
    r, cg = 0.61803399, 1.0 - 0.61803399
    x0, x3 = float(a), float(c)
    if abs(c - b) > abs(b - a):
        x1, x2 = float(b), b + cg * (c - b)
    else:
        x2, x1 = float(b), b - cg * (b - a)
    f1, f2 = func(x1), func(x2)
    while abs(x3 - x0) > tol * (abs(x1) + abs(x2)):
        if f2 < f1:
            x0, x1, x2 = x1, x2, r * x2 + cg * x3
            f1, f2 = f2, func(x2)
        else:
            x3, x2, x1 = x2, x1, r * x1 + cg * x0
            f2, f1 = f1, func(x1)
    return x1 if f1 < f2 else x2


def _fndspln(sx, sy, val, spl, ipx=0, neg=False, toler=1e-4, niter=50):
    """Port of xidl ``FIT/x_fndspln.pro``: bisection for spline(x) == val.

    Note (IDL behavior kept): with ``/NEG`` the *first* bracketing interval at
    or left of ``ipx`` is used, not the one nearest the peak.
    """
    n = sx.size
    if ipx + 1 > n:
        return float(n)
    prod = (sy - val) * (np.roll(sy, -1) - val)
    a = np.nonzero(prod <= 0)[0]
    if a.size == 0:
        return -1.0
    gda = a[a <= ipx] if neg else a[a >= ipx]
    if gda.size == 0:
        return -1.0
    q = gda[0]
    if q == n - 1:
        x1, val1, x2 = sx[q - 1], sy[q - 1], sx[q]
    else:
        x1, val1, x2 = sx[q], sy[q], sx[q + 1]
    x1, x2 = float(x1), float(x2)
    diff, it, xcen = 1e5, 1, 0.0
    while abs(diff) > toler and it < niter:
        xcen = (x1 + x2) / 2.0
        cval = float(spl(xcen))
        diff = (cval - val) / val
        if (val - val1) * (val - cval) <= 0:
            x2 = xcen
        else:
            x1, val1 = xcen, cval
        it += 1
    return xcen


def centspln(xval: np.ndarray, yval: np.ndarray, fracpk: float = 0.3333) -> float:
    """Port of ``Utils/f_centspln.pro``: spline-based line center.

    Finds the spline maximum (golden section), then the left/right points at
    ``fracpk`` of the peak above the (clipped) minimum, and returns their
    midpoint. Returns -1 on failure and ``xval[imx]`` if the maximum is at an
    edge, as IDL does.
    """
    xval = np.asarray(xval, dtype=np.float64)
    yval = np.asarray(yval, dtype=np.float64)
    nval = yval.size
    imx = int(np.argmax(yval))
    if yval[imx] < 0:
        return -1.0
    mn = max(float(yval.min()), 0.0)
    if imx == 0 or imx == nval - 1:
        return float(xval[imx])
    spl_y = -yval
    spl = CubicSpline(xval, spl_y, bc_type="natural")   # IDL spl_init (natural spline)

    def f(x):
        return float(spl(x))

    spmx = _golden(f, xval[imx - 1], xval[imx], xval[imx + 1])
    mxval = f(spmx)
    val = -mn + (mxval + mn) * fracpk
    left = _fndspln(xval, spl_y, val, spl, ipx=imx, neg=True)
    right = _fndspln(xval, spl_y, val, spl, ipx=imx)
    if min(left, right) == -1:
        return -1.0
    return (left + right) / 2.0


# ---------------------------------------------------------------------------
# IDL library helpers
# ---------------------------------------------------------------------------
def idl_median(a) -> float:
    """IDL ``median(a)`` without ``/EVEN`` (upper middle value for even n)."""
    s = np.sort(np.ravel(a))
    return float(s[s.size // 2])


def median3(a: np.ndarray) -> np.ndarray:
    """IDL ``median(a, 3)``: running median of width 3, end points unchanged."""
    out = np.array(a, copy=True)
    if a.size >= 3:
        out[1:-1] = np.median(np.stack([a[:-2], a[1:-1], a[2:]]), axis=0)
    return out


def idl_smooth(a: np.ndarray, width: int) -> np.ndarray:
    """IDL ``smooth(a, width)`` (boxcar, odd width, end points unchanged), in float64."""
    a = np.asarray(a, dtype=np.float64)
    w = int(width)
    if w % 2 == 0:
        w += 1
    if w < 2 or a.size < w:
        return a.copy()
    h = w // 2
    c = np.concatenate([[0.0], np.cumsum(a)])
    out = a.copy()
    out[h:a.size - h] = (c[w:] - c[:-w]) / w
    return out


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
# B-splines (idlutils bspline_iterfit / bspline_valu)
# ---------------------------------------------------------------------------
def bspline_bkpts(x: np.ndarray, bkspace: float, nord: int = 4) -> np.ndarray:
    """Port of idlutils ``bspline_bkpts`` (``BKSPACE=`` form), incl. its float32 breakpoints."""
    x = np.asarray(x)
    xmin, xmax = x.min(), x.max()
    rng = np.float32(xmax - xmin)
    ratio = float(rng / np.float32(bkspace))
    if abs(ratio - round(ratio)) < 1e-4 * max(ratio, 1.0):
        # The number of breakpoints (and so every knot position) flips if the data range moves
        # by a hair; seen in golden arc 3042 (order 25), where it changes sv_aspec by a few %.
        log.debug("bspline_bkpts: range/bkspace = %.6f is at an integer boundary", ratio)
    nb = max(int(rng / np.float32(bkspace)) + 1, 2)
    tmp = np.float64(rng / np.float32(nb - 1))
    bkpt = (np.arange(nb, dtype=np.float32) * tmp + np.float64(xmin)).astype(np.float32)
    if xmin < bkpt.min():
        bkpt[np.argmin(bkpt)] = xmin
    if xmax > bkpt.max():
        bkpt[np.argmax(bkpt)] = xmax
    bk = bkpt.astype(np.float64)
    space = np.float64(bkpt[1] - bkpt[0]) if bkpt.size > 1 else 1.0
    i = np.arange(1, nord)
    return np.concatenate([bk[0] - space * i[::-1], bk, bk[-1] + space * i])


class IdlBSpline:
    """Thin wrapper over the PypeIt B-spline holding an idlutils-style set."""

    def __init__(self, bspl):
        self._bspl = bspl

    @classmethod
    def from_sset(cls, fullbkpt, coeff, bkmask=None, nord: int = 4) -> IdlBSpline:
        """Build from an idlutils ``bsplineset`` structure (e.g. ``FIRE_OH_BsplineSset.fits``)."""
        full = np.asarray(fullbkpt, dtype=np.float64).ravel()
        b = pa.BSpline(knots=pa.Knots(full=full), nord=int(nord))
        b.bkpt_gpm = (np.ones(full.size, bool) if bkmask is None else np.asarray(bkmask).ravel() != 0)
        b.coeff = np.asarray(coeff, dtype=np.float64).ravel()
        b.icoeff = np.zeros_like(b.coeff)
        return cls(b)

    def value(self, x) -> np.ndarray:
        """idlutils ``bspline_valu`` (end pieces extrapolate; no masking of the result)."""
        x = np.asarray(x, dtype=np.float64)
        y, _ = self._bspl.value(np.ravel(x))
        return np.reshape(y, x.shape)


def bspline_iterfit(x, y, bkspace: float, upper: float = 5.0, lower: float = 5.0, maxiter: int = 10,
                    nord: int = 4) -> IdlBSpline:
    """idlutils ``bspline_iterfit(x, y, bkspace=, upper=, lower=)`` without ``invvar``.

    As in IDL, the weights are ``1/variance(y)`` for every point, so the
    rejection thresholds are in units of the *data* standard deviation, and
    the breakpoints come from :func:`bspline_bkpts`. The fit itself uses the
    PypeIt B-spline (``pypeit_adapter.iterative_bspline_fit``).
    """
    x = np.asarray(x)
    y = np.asarray(y)
    srt = np.argsort(x, kind="stable")
    xs = x[srt].astype(np.float64)
    ys = y[srt].astype(np.float64)
    var = np.var(ys, ddof=1) if ys.size > 1 else 0.0
    if var == 0:
        var = 1.0
    ivar = np.full(ys.shape, np.float64(np.float32(1.0 / var)))
    full = bspline_bkpts(x, bkspace, nord)
    with _quiet_pypeit():
        bspl, _, _, _, status = pa.iterative_bspline_fit(
            xs, ys, ivar=ivar, nord=nord, upper=upper, lower=lower, maxiter=maxiter,
            kwargs_knots=dict(full=full))
    if bspl is None:
        raise RuntimeError("bspline_iterfit: no valid data points")
    if status not in (0, 1):
        log.warning("bspline_iterfit exit status %d", status)
    return IdlBSpline(bspl)


class _quiet_pypeit:
    """Silence PypeIt's per-iteration INFO logging during B-spline fits."""

    def __enter__(self):
        self._loggers = [logging.getLogger(n) for n in ("pypeit", "pypeit.core.fitting")]
        self._levels = [lg.level for lg in self._loggers]
        for lg in self._loggers:
            lg.setLevel(logging.WARNING)
        return self

    def __exit__(self, *exc):
        for lg, lev in zip(self._loggers, self._levels, strict=True):
            lg.setLevel(lev)
        return False
