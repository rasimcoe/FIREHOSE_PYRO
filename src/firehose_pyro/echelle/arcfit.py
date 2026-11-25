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
``f_centspln`` (FIREHOSE) :func:`centspln`
=======================  =============================================

The generic helpers used here (``djs_reject``, ``x_centspln``, ``c_correlate``,
``gaussfit``/``curvefit``, ``median(x, 3)``, ``smooth``, ``bspline_iterfit``/
``bspline_valu``) live in :mod:`firehose_pyro.echelle._idl_numerics` and are
re-exported under their old names (``djs_reject``, ``c_correlate``, ``gaussfit``,
``curvefit_gauss``, ``median3``, ``idl_smooth``, ``idl_median``,
``bspline_bkpts``, ``bspline_iterfit``, ``IdlBSpline``).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

import numpy as np

from firehose_pyro.echelle import _idl_numerics as idl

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


djs_reject = idl.djs_reject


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
# Centroiding: f_centspln
# ---------------------------------------------------------------------------
def centspln(xval: np.ndarray, yval: np.ndarray, fracpk: float = 0.3333) -> float:
    """Port of ``Utils/f_centspln.pro``: spline-based line center.

    Identical to xidl ``x_centspln`` (:func:`firehose_pyro.echelle._idl_numerics.x_centspln`:
    golden-section spline maximum, then the midpoint of the ``fracpk`` crossings), except
    that a negative peak returns -1 instead of stopping. Returns ``xval[imx]`` if the
    maximum is at an edge, as IDL does.
    """
    yval = np.asarray(yval, dtype=np.float64)
    if yval.size == 0 or yval.max() < 0:
        return -1.0
    return float(idl.x_centspln(xval, yval, fracpk))


# ---------------------------------------------------------------------------
# IDL library helpers and B-splines (shared implementations in _idl_numerics)
# ---------------------------------------------------------------------------
def idl_median(a) -> float:
    """IDL ``median(a)`` without ``/EVEN`` (upper middle value for even n)."""
    return float(idl.idl_median(a))


def median3(a: np.ndarray) -> np.ndarray:
    """IDL ``median(a, 3)``: running median of width 3, end points unchanged."""
    return idl.idl_median_filter(a, 3)


idl_smooth = idl.idl_smooth
c_correlate = idl.c_correlate
gaussfit = idl.gaussfit
curvefit_gauss = idl.curvefit_gauss
IdlBSpline = idl.BsplineSet


def bspline_bkpts(x: np.ndarray, bkspace: float, nord: int = 4) -> np.ndarray:
    """idlutils ``bspline_bkpts`` (``BKSPACE=`` form), incl. its float32 breakpoints."""
    x = np.asarray(x)
    rng = x.max() - x.min()
    ratio = float(rng / np.float32(bkspace))
    if abs(ratio - round(ratio)) < 1e-4 * max(ratio, 1.0):
        # The number of breakpoints (and so every knot position) flips if the data range moves
        # by a hair (golden arc 3042, order 25: reproduced only with the range in the dtype of x, as IDL).
        log.debug("bspline_bkpts: range/bkspace = %.6f is at an integer boundary", ratio)
    return idl.bspline_bkpts(x, nord=nord, bkspace=bkspace)


def bspline_iterfit(x, y, bkspace: float, upper: float = 5.0, lower: float = 5.0, maxiter: int = 10,
                    nord: int = 4) -> IdlBSpline:
    """idlutils ``bspline_iterfit(x, y, bkspace=, upper=, lower=)`` without ``invvar``; returns the set.

    As in IDL, the weights are ``1/variance(y)`` for every point, so the rejection
    thresholds are in units of the *data* standard deviation
    (:func:`firehose_pyro.echelle._idl_numerics.bspline_iterfit`).
    """
    sset, _, _ = idl.bspline_iterfit(x, y, nord=nord, bkspace=bkspace, upper=upper, lower=lower, maxiter=maxiter)
    if sset is None:
        raise RuntimeError("bspline_iterfit: no valid data points")
    return sset
