"""idlutils / xidl numerics needed by the extraction stage (private to ``echelle.extract*``).

These complement :mod:`firehose_pyro.echelle._idl_numerics` with what the
object-profile / local-sky / optimal-extraction code needs and that module does
not have (or has only in a 1-D, ``npoly = 1`` form):

* the general idlutils B-spline machinery (``create_bsplineset`` with ``npoly``,
  ``bspline_action`` with ``x2``, ``bspline_valu``, ``bspline_workit``,
  ``bspline_maskpoints``) and the two drivers built on it: ``bspline_iterfit``
  (with ``bkpt=``, float ``everyn=``, ``/groupbadpix``, ``maxrej``) and xidl
  ``bspline_longslit`` (a fit with a per-pixel profile basis);
* ``djs_reject`` with ``/groupbadpix`` and ``maxrej``;
* idlspec2d/xidl ``extract_asymbox2`` / ``extract_boxcar``;
* ``djs_median(..., boundary='reflect')``, ``djs_maskinterp``, ``dierfc``,
  ``gaussint``, IDL ``interpolate`` (bilinear), ``smooth``, ``median``;
* IDL ``curvefit``/``gaussfit`` (3 terms).

Axis convention: 2D images are numpy ``[y, x]`` (IDL ``[x, y]``). The flat
(C-order) index of a numpy ``[y, x]`` array equals the IDL linear subscript, so
IDL ``where`` results translate to ``np.flatnonzero`` directly.

Precision: IDL stores B-spline coefficients and breakpoints as float32
(``fltarr``/``float()``); this is reproduced. Normal equations are float64 as in
IDL. Sums that IDL does in float32 (``total`` without ``/double``) are done in
float32 where it matters (``extract_asymbox2``).
"""
from __future__ import annotations

import numpy as np
from scipy.special import erf

from firehose_pyro.echelle._idl_numerics import djs_iterstat, idl_median, interpol_linear  # noqa: F401

F32 = np.float32


# ---------------------------------------------------------------------------
# IDL built-ins
# ---------------------------------------------------------------------------
def idl_round(x):
    """IDL ``ROUND``: half away from zero, returns int64."""
    x = np.asarray(x, dtype=np.float64)
    return (np.sign(x) * np.floor(np.abs(x) + 0.5)).astype(np.int64)


def idl_smooth(a: np.ndarray, width: int) -> np.ndarray:
    """IDL ``SMOOTH(a, w)`` (1-D, no edge keyword): boxcar mean, the outer ``w//2`` points unchanged."""
    a = np.asarray(a)
    w = int(width)
    if w % 2 == 0:
        w += 1
    if w <= 1 or a.size < w:
        return a.copy()
    h = w // 2
    out = a.copy()
    c = np.cumsum(np.concatenate(([0.0], a.astype(np.float64))))
    out[h:a.size - h] = ((c[w:] - c[:-w]) / w).astype(a.dtype)
    return out


def median_even(a) -> float:
    """IDL ``MEDIAN(a, /EVEN)`` (= numpy median)."""
    return float(np.median(np.ravel(a)))


def idl_median_filter(a: np.ndarray, width: int) -> np.ndarray:
    """IDL ``MEDIAN(a, w, /EVEN)`` for 1-D ``a``: the outer ``w//2`` points are left unchanged.

    For even ``w`` the window of point ``i`` is ``i - w/2 .. i + w/2 - 1`` and the
    result is the mean of the two middle values (as verified for the flat stage).
    """
    a = np.asarray(a)
    n = a.size
    w = int(width)
    if w <= 1 or n < w:
        return a.copy()
    h = w // 2
    out = a.copy()
    if w % 2:
        win = np.lib.stride_tricks.sliding_window_view(a, w)
        out[h:n - h] = np.median(win, axis=1).astype(a.dtype)
    else:
        win = np.sort(np.lib.stride_tricks.sliding_window_view(a, w), axis=1)
        med = (win[:, h - 1].astype(np.float64) + win[:, h]) / 2.0
        # window starting at j covers j..j+w-1 and belongs to point j + w/2
        out[h:h + med.size] = med.astype(a.dtype)[: n - h]
        out[n - h:] = a[n - h:]
    return out


def djs_median_reflect(a: np.ndarray, width: int) -> np.ndarray:
    """idlutils ``djs_median(a, width=w, boundary='reflect')`` for a 1-D vector.

    Pads ``ceil(w/2)`` values: the reversed first values on the left, the last
    values *in their original order* on the right (the 1-D branch of djs_median).
    """
    a = np.asarray(a)
    n = a.size
    w = int(width)
    if w <= 1 or n == 1:
        return a.copy()
    pad = int(np.ceil(w / 2.0))
    big = np.concatenate([a[:pad][::-1], a, a[n - pad:]])
    return idl_median_filter(big, w)[pad:pad + n]


def gaussint(x):
    """idlutils ``gaussint``: integral of the unit normal from -inf to ``x``."""
    return 0.5 * (1.0 + erf(np.asarray(x, dtype=np.float64) / np.sqrt(2.0)))


def dierfc(y):
    """Port of idlutils ``dierfc``: inverse complementary error function."""
    y = np.atleast_1d(np.asarray(y, dtype=np.float64))
    above = (y > 1).astype(np.float64)
    z = y + above * 2.0 * (1.0 - y)
    inf = z == 0
    z = z + inf
    w = 0.916461398268964 - np.log(z)
    u = np.sqrt(w)
    s = (np.log(u) + 0.488826640273108) / w
    t = 1 / (u + 0.231729200323405)
    x = u * (1 - s * (s * 0.124610454613712 + 0.5)) - \
        ((((-0.0728846765585675 * t + 0.269999308670029) * t + 0.150689047360223) * t + 0.116065025341614) * t
         + 0.499999303439796) * t
    t = 3.97886080735226 / (x + 3.97886080735226)
    u = t - 0.5
    s = (((((((((0.00112648096188977922 * u + 1.05739299623423047e-4) * u - 0.00351287146129100025) * u
               - 7.71708358954120939e-4) * u + 0.00685649426074558612) * u + 0.00339721910367775861) * u
            - 0.011274916933250487) * u - 0.0118598117047771104) * u + 0.0142961988697898018) * u
         + 0.0346494207789099922) * u + 0.00220995927012179067
    s = ((((((((((((s * u - 0.0743424357241784861) * u - 0.105872177941595488) * u + 0.0147297938331485121) * u
                 + 0.316847638520135944) * u + 0.713657635868730364) * u + 1.05375024970847138) * u
              + 1.21448730779995237) * u + 1.16374581931560831) * u + 0.956464974744799006) * u
           + 0.686265948274097816) * u + 0.434397492331430115) * u + 0.244044510593190935) * t \
        - z * np.exp(x * x - 0.120782237635245222)
    x = x + s * (x * s + 1)
    ans = x - 2.0 * above * x
    ans[inf] = (1.0 - 2.0 * above[inf]) * np.inf
    return ans


def djs_maskinterp1(yval: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """idlutils ``djs_maskinterp`` (1-D, no ``xval``): linear interpolation over masked points."""
    yval = np.asarray(yval)
    mask = np.asarray(mask) != 0
    ibad = np.flatnonzero(mask)
    igood = np.flatnonzero(~mask)
    if ibad.size == 0 or igood.size == 0:
        return yval.copy()
    if igood.size == 1:
        return np.full_like(yval, yval[igood[0]])
    ynew = yval.copy()
    ynew[ibad] = interpol_linear(yval[igood], igood, ibad)
    return ynew


def idl_interpolate_bilinear(img: np.ndarray, x, y) -> np.ndarray:
    """IDL ``INTERPOLATE(img, x, y)`` (bilinear; numpy ``img[y, x]``; positions clamped to the edges)."""
    ny, nx = img.shape
    x = np.clip(np.asarray(x, dtype=np.float64), 0, nx - 1)
    y = np.clip(np.asarray(y, dtype=np.float64), 0, ny - 1)
    x0 = np.minimum(np.floor(x).astype(np.int64), nx - 2)
    y0 = np.minimum(np.floor(y).astype(np.int64), ny - 2)
    dx, dy = x - x0, y - y0
    return (img[y0, x0] * (1 - dx) * (1 - dy) + img[y0, x0 + 1] * dx * (1 - dy)
            + img[y0 + 1, x0] * (1 - dx) * dy + img[y0 + 1, x0 + 1] * dx * dy)


def flegendre(x, m: int) -> np.ndarray:
    """IDL ``flegendre(x, m)``: Legendre polynomials P_0..P_{m-1}, shape ``(n, m)``, in the dtype of ``x``."""
    x = np.atleast_1d(np.asarray(x))
    dt = x.dtype if x.dtype in (np.float32, np.float64) else np.float64
    x = x.astype(dt, copy=False)
    out = np.empty((x.size, m), dtype=dt)
    out[:, 0] = 1
    if m > 1:
        out[:, 1] = x
    for k in range(2, m):
        out[:, k] = ((2 * k - 1) * x * out[:, k - 1] - (k - 1) * out[:, k - 2]) / dt.type(k)
    return out


# ---------------------------------------------------------------------------
# IDL curvefit / gaussfit (NTERMS=3)
# ---------------------------------------------------------------------------
def _gauss_funct(x, a):
    z = (x - a[1]) / a[2]
    ez = np.exp(-z**2 / 2.0)
    pder = np.stack([ez, a[0] * ez * z / a[2], a[0] * ez * z**2 / a[2]], axis=1)
    return a[0] * ez, pder


def gaussfit3(x, y, estimates=None) -> np.ndarray:
    """IDL ``gaussfit(x, y, a, ESTIMATES=, NTERMS=3)``: Bevington/Marquardt ``curvefit`` (tol 1e-3, 20 iters).

    Same algorithm as ``echelle.arcfit.curvefit_gauss`` (verified there against IDL).
    Returns ``a = [height, center, sigma]``.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if estimates is None:            # gaussfit.pro starting values (NTERMS=3), as in echelle.arcfit.gaussfit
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
    a = np.asarray(estimates, dtype=np.float64).copy()
    nfree = y.size - a.size
    flam = 0.001
    diag = np.diag_indices(a.size)
    for _ in range(20):
        yfit, pder = _gauss_funct(x, a)
        beta = (y - yfit) @ pder
        alpha = pder.T @ pder
        chisq1 = np.sum((y - yfit) ** 2) / nfree
        if chisq1 < np.sum(np.abs(y)) / 1e7 / nfree:
            break
        d = np.diag(alpha)
        if np.any(~np.isfinite(d)) or np.any(d < np.finfo(np.float32).tiny):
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
                return a
        flam /= 10.0
        a = b
        if (chisq1 - chisq) / chisq1 <= 1e-3:
            break
    return a


# ---------------------------------------------------------------------------
# extract_asymbox2 / extract_boxcar
# ---------------------------------------------------------------------------
def extract_asymbox2(image: np.ndarray, left, right, ycen=None) -> np.ndarray:
    """Port of xidl ``Spec/Extraction/extract_asymbox2.pro`` (1-D traces).

    ``image`` is numpy ``[y, x]``; ``left``/``right`` give, for each row ``ycen``
    (default ``0..n-1``), the fractional column limits. Pixel ``x`` covers
    ``x-0.5 .. x+0.5``. The sum over the window is accumulated in the image
    dtype (float32 for float images, as IDL ``total``).
    """
    image = np.asarray(image)
    if image.dtype == bool or np.issubdtype(image.dtype, np.integer):
        image = image.astype(F32)
    left = np.asarray(left)
    right = np.asarray(right)
    npix = left.size
    ny, nx = image.shape
    ycen = np.arange(npix, dtype=F32) if ycen is None else np.asarray(ycen)
    maxwindow = float(np.max(right - left))
    if maxwindow <= 0:
        return np.zeros(npix, dtype=left.dtype)
    tempx = int(maxwindow + 3)
    dt = np.result_type(image.dtype, F32)
    yi = np.clip(np.trunc(ycen), 0, ny - 1).astype(np.int64)
    yok = (ycen >= 0) & (ycen <= ny - 1)
    acc = np.zeros(npix, dtype=dt)
    lf = left.astype(np.float64)
    for j in range(tempx):
        spot = j + lf - 1.0
        fullspot = np.clip(idl_round(spot + 1) - 1, 0, nx - 1)
        fracleft = np.clip((fullspot - left).astype(left.dtype), -0.5, 0.5)
        fracright = np.clip((right - fullspot).astype(right.dtype), -0.5, 0.5)
        weight = np.clip(fracleft + fracright, 0, 1) * ((spot >= -0.5) & (spot < nx - 0.5)) * yok
        acc += (weight.astype(dt) * image[yi, fullspot]).astype(dt)
    return acc


def extract_boxcar(image: np.ndarray, xcen, ycen, radius) -> np.ndarray:
    """idlspec2d ``extract_boxcar``: ``extract_asymbox2(image, xcen-radius, xcen+radius, ycen)``."""
    xcen = np.asarray(xcen)
    return extract_asymbox2(image, xcen - radius, xcen + radius, ycen)


# ---------------------------------------------------------------------------
# djs_reject (invvar form) with maxrej / groupbadpix
# ---------------------------------------------------------------------------
def djs_reject(ydata, ymodel, invvar, outmask, inmask=None, upper=None, lower=None, maxrej=None,
               groupbadpix=False, sticky=False):
    """Port of idlutils ``djs_reject`` (``INVVAR=`` form). Returns ``(qdone, newmask)``.

    ``inmask=None`` is IDL's "keyword not set" (e.g. ``inmask=0``). With
    ``groupbadpix`` each run of consecutive bad points is a group from which at
    most ``maxrej`` (the worst) are rejected.
    """
    ydiff = np.asarray(ydata, dtype=np.float64) - ymodel
    sq = np.sqrt(np.asarray(invvar, dtype=np.float64))
    outmask = np.asarray(outmask).astype(bool)
    badness = np.zeros(ydiff.size)
    if lower:
        q = ydiff * sq < -lower
        badness += np.maximum(-ydiff * sq, 0) * q
    if upper:
        q = ydiff * sq > upper
        badness += np.maximum(ydiff * sq, 0) * q
    if inmask is not None:
        badness *= inmask
    if sticky:
        badness *= outmask
    if maxrej:
        if groupbadpix:
            good = badness == 0
            starts = np.flatnonzero(np.concatenate(([True], good[:-1])) & ~good)
            ends = np.flatnonzero(~good & np.concatenate((good[1:], [True])))
            groups = zip(starts, ends, strict=True)
        else:
            groups = [(0, badness.size - 1)]
        for i1, i2 in groups:
            jj = np.arange(i1, i2 + 1)
            nii = jj.size
            if np.count_nonzero(badness[jj]) > maxrej:
                isort = np.argsort(badness[jj], kind="stable")
                badness[jj[isort[: nii - maxrej]]] = 0
    newmask = badness == 0
    if inmask is not None:
        newmask &= np.asarray(inmask).astype(bool)
    if sticky:
        newmask &= outmask
    return bool(np.all(newmask == outmask)), newmask


# ---------------------------------------------------------------------------
# idlutils B-splines (general npoly)
# ---------------------------------------------------------------------------
class Bspline:
    """idlutils ``create_bsplineset`` structure.

    ``coeff`` is ``(ncoeff, npoly)`` float32: the C-order flattening equals IDL's
    ``coeff[npoly, ncoeff]`` storage, which is how ``bspline_valu`` indexes it.
    ``npoly = 0`` marks the 1-D structure (no ``npoly`` tag in IDL).
    """

    def __init__(self, fullbkpt, nord: int = 4, npoly: int = 0):
        fb = np.asarray(fullbkpt)
        self.fullbkpt = fb if fb.dtype in (np.float32, np.float64) else fb.astype(np.float64)
        self.nord = int(nord)
        self.npoly = int(npoly)
        self.bkmask = np.ones(self.fullbkpt.size, dtype=bool)
        self.coeff = np.zeros((self.fullbkpt.size - self.nord, max(self.npoly, 1)), dtype=F32)
        self.xmin = 0.0
        self.xmax = 1.0
        self.funcname = "legendre"

    def copy(self) -> Bspline:
        new = Bspline(self.fullbkpt.copy(), self.nord, self.npoly)
        new.bkmask = self.bkmask.copy()
        new.coeff = self.coeff.copy()
        new.xmin, new.xmax, new.funcname = self.xmin, self.xmax, self.funcname
        return new


def bspline_bkpts(x, nord: int = 4, bkpt=None, bkspace=None, nbkpts=None, everyn=None, bkspread: float = 1.0):
    """Port of idlutils ``bspline_bkpts``. Returns ``(fullbkpt, bkpt)`` (both float32).

    ``bkpt`` is returned too because IDL writes the (float, end-adjusted) break
    points back into the caller's variable. ``everyn`` may be a float (IDL does
    the arithmetic in float32 and truncates the subscripts).
    """
    x = np.asarray(x)
    nx = x.size
    xmin, xmax = x.min(), x.max()
    if bkpt is None:
        rng = xmax - xmin
        if bkspace is not None:
            nb = max(int(rng / F32(bkspace)) + 1, 2)
            temp = float(rng / F32(nb - 1))
            bkpt = np.arange(nb, dtype=F32) * temp + xmin
        elif nbkpts is not None:
            nb = max(int(nbkpts), 2)
            temp = float(rng / F32(nb - 1))
            bkpt = np.arange(nb, dtype=F32) * temp + xmin
        elif everyn is not None:
            if float(everyn) == int(everyn):
                nb = max(nx // int(everyn), 1)
                xspot = np.array([0]) if nb == 1 else np.arange(nb) * (nx // (nb - 1))
            else:
                nbf = max(F32(nx) / F32(everyn), F32(1))
                nb = int(nbf)
                if nbf == 1:
                    xspot = np.array([0])
                else:
                    xspot = np.trunc(np.arange(nb, dtype=F32) * (F32(nx) / (nbf - F32(1)))).astype(np.int64)
            bkpt = x[np.clip(xspot, 0, nx - 1)]        # IDL clips out-of-range subscript arrays
        else:
            raise ValueError("No information for bkpts")
    bkpt = np.array(bkpt, dtype=F32)
    if xmin < bkpt.min():
        bkpt[np.argmin(bkpt)] = xmin
    if xmax > bkpt.max():
        bkpt[np.argmax(bkpt)] = xmax
    space = F32(bkspread) if bkpt.size == 1 else (bkpt[1] - bkpt[0]) * F32(bkspread)
    i = np.arange(1, nord, dtype=F32)
    full = np.concatenate((bkpt[0] - space * i[::-1], bkpt, bkpt[-1] + space * i)).astype(F32)
    return full, bkpt


def _intrv(x, gb, nord):
    n = gb.size - nord
    return np.clip(np.searchsorted(gb, x, side="left") - 1, nord - 1, n - 1)


def _bsplvn(bkpt, nord, x, ileft):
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


def bspline_action(x, sset: Bspline, x2=None):
    """Port of idlutils ``bspline_action``. Returns ``(action, indx)`` or ``(None, None)`` (IDL -2).

    ``action`` is ``(nx, nord*npoly)`` with column ``k*npoly + p``;
    ``indx`` is the left-interval index of every point (IDL ``intrv``), from
    which IDL's ``lower``/``upper`` arrays follow (points of interval
    ``i = indx - nord + 1``).
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    nord = sset.nord
    gb = sset.fullbkpt[sset.bkmask].astype(np.float64)
    if gb.size < 2 * nord:
        return None, None
    indx = _intrv(x, gb, nord)
    bf1 = _bsplvn(gb, nord, x, indx)
    if x2 is None or sset.npoly == 0:
        return bf1, indx
    npoly = sset.npoly
    x2 = np.asarray(x2).ravel()
    x2norm = 2.0 * (x2 - sset.xmin) / (sset.xmax - sset.xmin) - 1.0
    temppoly = flegendre(x2norm, npoly).astype(np.float64)
    action = np.empty((x.size, nord * npoly))
    for ii in range(nord):
        for jj in range(npoly):
            action[:, ii * npoly + jj] = bf1[:, ii] * temppoly[:, jj]
    return action, indx


def _valu_from_action(action, indx, sset: Bspline, npoly: int):
    nord = sset.nord
    coeffbk = np.flatnonzero(sset.bkmask[nord:])
    gflat = sset.coeff[coeffbk, :npoly].astype(np.float64).ravel()
    i = indx - nord + 1
    bw = npoly * nord
    return np.einsum("ij,ij->i", action[:, :bw], gflat[(i * npoly)[:, None] + np.arange(bw)[None, :]])


def bspline_valu(x, sset: Bspline, x2=None) -> np.ndarray:
    """Port of idlutils ``bspline_valu`` (``npoly`` used only when ``x2`` is given, as in IDL)."""
    x = np.asarray(x, dtype=np.float64)
    shape = x.shape
    use_x2 = x2 is not None and sset.npoly > 0
    npoly = sset.npoly if use_x2 else 1
    action, indx = bspline_action(x.ravel(), sset, x2=x2 if use_x2 else None)
    if action is None:
        return np.zeros(shape)
    return _valu_from_action(action, indx, sset, npoly).reshape(shape)


def _cholesky_band(lower: np.ndarray, mininf: float):
    bw = lower.shape[0]
    n = lower.shape[1] - bw
    neg = np.flatnonzero(lower[0, :n] <= mininf)
    if neg.size:
        return neg
    kn = bw - 1
    for j in range(n):
        with np.errstate(invalid="ignore", divide="ignore"):
            lower[0, j] = np.sqrt(lower[0, j])
            lower[1:, j] /= lower[0, j]
        xx = lower[1:, j]
        if not np.all(np.isfinite(xx)):
            return np.array([j])
        for i in range(kn):
            lower[: kn - i, j + 1 + i] -= xx[i:] * xx[i]
    return None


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


def _normal_band(itop: np.ndarray, a1: np.ndarray, a2: np.ndarray, yw: np.ndarray, bw: int, nfull: int):
    """Banded normal equations of ``bspline_workit``: ``alpha[m, j] = sum a2[:,k] a1[:,k+m]`` over the points
    with ``itop + k = j``, ``beta[j] = sum a2[:,k] yw`` (lower band storage, ``bw`` rows, ``nfull + bw`` columns).

    Every point touches the ``bw`` consecutive unknowns starting at its ``itop``, so the points are grouped
    by ``itop`` and each group contributes one small ``bw x bw`` matrix product (instead of ``bw (bw+1)/2``
    weighted histograms over all points); same sums, different order of addition.
    """
    alpha = np.zeros((bw, nfull + bw))
    beta = np.zeros(nfull + bw)
    if itop.size == 0:
        return alpha, beta
    order = np.argsort(itop, kind="stable")
    it = itop[order]
    starts = np.concatenate([[0], np.flatnonzero(np.diff(it)) + 1])
    ends = np.concatenate([starts[1:], [it.size]])
    base = it[starts]
    a1s, a2s, ys = a1[order], a2[order], yw[order]
    ng = starts.size
    mats = np.empty((ng, bw, bw))
    vecs = np.empty((ng, bw))
    for g in range(ng):
        s, e = starts[g], ends[g]
        g2 = a2s[s:e]
        mats[g] = g2.T @ a1s[s:e]
        vecs[g] = g2.T @ ys[s:e]
    cols = base[:, None] + np.arange(bw)[None, :]
    np.add.at(beta, cols, vecs)
    for m in range(bw):
        km = np.arange(bw - m)
        np.add.at(alpha[m], cols[:, : bw - m], mats[:, km, km + m])
    return alpha, beta


def _band_solve(alpha: np.ndarray, beta: np.ndarray, mininf: float):
    """``cholesky_band`` + ``cholesky_solve`` of idlutils on the first ``n = ncol - bw`` unknowns, with LAPACK
    (``pbtrf``/``pbtrs``). Returns the solution (length ``ncol``; the padding is left as is), or
    ``('fail', errb)`` with IDL's failure positions (non-positive diagonal before factoring, or the first
    non-finite column of the factor, found with the reference loop)."""
    from scipy.linalg import LinAlgError, cho_solve_banded, cholesky_banded
    bw = alpha.shape[0]
    n = alpha.shape[1] - bw
    neg = np.flatnonzero(alpha[0, :n] <= mininf)
    if neg.size:
        return ("fail", neg)
    try:
        cb = cholesky_banded(alpha[:, :n], lower=True, check_finite=False)
    except (LinAlgError, ValueError):
        errb = _cholesky_band(alpha.copy(), mininf)
        return ("fail", errb if errb is not None else np.array([0]))
    if not np.all(np.isfinite(cb)):
        errb = _cholesky_band(alpha.copy(), mininf)
        return ("fail", errb if errb is not None else np.array([0]))
    out = beta.copy()
    out[:n] = cho_solve_banded((cb, True), beta[:n], check_finite=False)
    return out


def bspline_maskpoints(sset: Bspline, errb, npoly: int = 1) -> int:
    """Port of idlutils ``bspline_maskpoints``: returns -1 (masked some) or -2 (give up)."""
    npoly = max(npoly, 1)
    goodbk = np.flatnonzero(sset.bkmask)
    nbkpt = goodbk.size
    nord = sset.nord
    if nbkpt <= 2 * nord:
        return -2
    errb = np.atleast_1d(errb)
    hmm = np.unique(errb // npoly)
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


def bspline_workit(ydata, invvar, action, indx, sset: Bspline, use_sqrt: bool = True):
    """Port of idlutils ``bspline_workit`` / the core of ``bspline_fit``. Returns ``(error, yfit)``.

    ``action`` must have been computed with the current ``sset.bkmask``.
    """
    nord = sset.nord
    npoly = max(sset.npoly, 1)
    goodbk = np.flatnonzero(sset.bkmask[nord:])
    nn = goodbk.size
    if nn < nord:
        return -2, np.zeros(np.size(ydata))
    nfull = nn * npoly
    bw = npoly * nord
    ydata = np.asarray(ydata, dtype=np.float64)
    invvar = np.asarray(invvar, dtype=np.float64)
    if use_sqrt:
        a2 = action * np.sqrt(invvar)[:, None]
        a1 = a2
        yw = ydata * np.sqrt(invvar)
    else:
        a2 = action * invvar[:, None]
        a1 = action
        yw = ydata
    itop = (indx - nord + 1) * npoly
    alpha, beta = _normal_band(itop, a1[:, :bw], a2[:, :bw], yw, bw, nfull)
    min_influence = 1.0e-10 * np.sum(invvar) / nfull
    beta = _band_solve(alpha, beta, min_influence)
    if isinstance(beta, tuple):                     # Cholesky failed at these (IDL errb) positions
        yfit = _valu_from_action(action, indx, sset, npoly)
        return bspline_maskpoints(sset, beta[1], npoly), yfit
    coeff = np.zeros_like(sset.coeff)
    coeff[goodbk, :npoly] = beta[:nfull].reshape(nn, npoly).astype(F32)
    sset.coeff = coeff
    return 0, _valu_from_action(action, indx, sset, npoly)


def bspline_iterfit(xdata, ydata, invvar=None, nord: int = 4, bkpt=None, bkspace=None, nbkpts=None, everyn=None,
                    upper: float = 5.0, lower: float = 5.0, maxiter: int = 10, maxrej=None, groupbadpix=False):
    """Port of idlutils ``bspline_iterfit`` (1-D; the version in ``ext/idlutils``).

    Returns ``(sset, yfit, outmask, bkpt_out)`` with ``yfit``/``outmask`` in input
    order. ``sset`` is ``None`` when IDL returns 0 (no valid points). As in IDL,
    an early return (all break points dropped) leaves ``yfit = 0`` and
    ``outmask = 1``. ``/RELATIVE`` is silently ignored by this idlutils
    version (it falls through ``_EXTRA``), so it is not offered here.
    """
    xdata = np.ravel(np.asarray(xdata, dtype=np.float64))
    ydata = np.ravel(np.asarray(ydata, dtype=np.float64))
    nx = xdata.size
    if invvar is None:
        var = np.var(ydata, ddof=1) if nx > 1 else 0.0
        invvar = np.full(nx, 1.0 / (var if var != 0 else 1.0))
    invvar = np.ravel(np.asarray(invvar, dtype=np.float64))
    outmask = np.ones(nx, dtype=bool)
    yfit = np.zeros(nx)
    xsort = np.argsort(xdata, kind="stable")
    maskwork = (invvar > 0)[xsort]
    these = np.flatnonzero(maskwork)
    if these.size == 0:
        return None, yfit, outmask, bkpt
    fullbkpt, bkpt_out = bspline_bkpts(xdata[xsort[these]], nord=nord, bkpt=bkpt, bkspace=bkspace, nbkpts=nbkpts,
                                       everyn=everyn)
    sset = Bspline(fullbkpt, nord)
    if these.size < nord:
        return sset, yfit, outmask, bkpt_out
    xw, yw, iw = xdata[xsort], ydata[xsort], invvar[xsort]
    iiter, error, qdone = 0, 0, False
    yfw = np.zeros(nx)
    while (error != 0 or not qdone) and iiter <= maxiter:
        if maskwork.sum() <= 1 or not sset.bkmask.any():
            sset.coeff[:] = 0
            iiter = maxiter + 1
        else:
            action, indx = bspline_action(xw, sset)
            if action is None:
                error = -2
            else:
                error, yfw = bspline_workit(yw, iw * maskwork, action, indx, sset, use_sqrt=False)
        iiter += 1
        inmask = maskwork.copy()
        if error == -2:
            return sset, yfit, outmask, bkpt_out
        if error == 0:
            qdone, maskwork = djs_reject(yw, yfw, iw, maskwork, inmask=inmask, upper=upper, lower=lower,
                                         maxrej=maxrej, groupbadpix=groupbadpix)
    outmask[xsort] = maskwork
    yfit[xsort] = yfw
    return sset, yfit, outmask, bkpt_out


class LongslitResult:
    """Output of :func:`bspline_longslit`: ``sset``, ``yfit``, ``outmask``, ``reduced_chi`` (``sset`` None on IDL 0)."""

    def __init__(self, sset, yfit, outmask, reduced_chi):
        self.sset, self.yfit, self.outmask, self.reduced_chi = sset, yfit, outmask, reduced_chi


def bspline_longslit(xdata, ydata, invvar, profile_basis, fullbkpt=None, bkpt=None, nord: int = 4,
                     maxiter: int = 25, upper: float = 5.0, lower: float = 5.0, inmask=None, relative=None,
                     maxrej=None, groupbadpix=False) -> LongslitResult:
    """Port of xidl ``Spec/Longslit/pro/Flat/bspline_longslit.pro``.

    ``xdata`` must be sorted. ``profile_basis`` is ``(nx, npoly)``. IDL quirks
    kept: ``maskwork = (invvar > 0) * inmask`` uses IDL's truncation to the
    shorter array when ``inmask`` is longer than the data (as
    ``fire_localskysub`` passes it), and the first ``djs_reject`` call has no
    ``inmask``, so the initial mask only affects the first fit.
    """
    xdata = np.asarray(xdata, dtype=np.float64)
    ydata = np.asarray(ydata, dtype=np.float64)
    invvar = np.asarray(invvar, dtype=np.float64)
    pb = np.asarray(profile_basis, dtype=np.float64)
    if pb.ndim == 1:
        pb = pb[:, None]
    nx = xdata.size
    npoly = pb.shape[1]
    yfit = np.zeros(nx)
    maskwork = invvar > 0
    if inmask is not None:
        m = np.asarray(inmask).astype(bool)
        n = min(m.size, nx)
        maskwork = maskwork[:n] & m[:n]
        if n < nx:   # IDL: the product has the length of the shorter operand
            raise ValueError("bspline_longslit: inmask shorter than the data")
    these = np.flatnonzero(maskwork)
    if fullbkpt is None:
        fullbkpt, _ = bspline_bkpts(xdata[these], nord=nord, bkpt=bkpt)
    sset = Bspline(fullbkpt, nord, npoly=npoly)
    sset.funcname = "Bspline longslit special"
    if these.size < nord:
        return LongslitResult(sset, yfit, None, 0.0)
    iiter, error, qdone, tempin = 0, -1, False, None
    reduced_chi = 0.0
    action = indx = None
    while (error != 0 or not qdone) and iiter <= maxiter:
        ngood = int(maskwork.sum())
        goodbk = np.flatnonzero(sset.bkmask)
        if ngood <= 1 or goodbk.size == 0:
            sset.coeff[:] = 0
            iiter = maxiter + 1
        else:
            if error != 0:
                bf1, indx = bspline_action(xdata, sset)
                if bf1 is None:
                    return LongslitResult(None, yfit, None, reduced_chi)
                action = np.empty((nx, npoly * nord))
                for k in range(nord):
                    for p in range(npoly):
                        action[:, k * npoly + p] = pb[:, p] * bf1[:, k]
            if not np.all(np.isfinite(action)):
                return LongslitResult(None, yfit, None, reduced_chi)
            error, yfit = bspline_workit(ydata, invvar * maskwork, action, indx, sset, use_sqrt=True)
        iiter += 1
        if error == -2:
            return LongslitResult(sset, yfit, None, reduced_chi)
        if error == 0:
            chi_array = (ydata - yfit) * np.sqrt(invvar * maskwork)
            reduced_chi = np.sum(chi_array**2) / (ngood - npoly * (goodbk.size + nord) - 1)
            relative_factor = 1.0
            if relative is not None and np.size(relative) > 0:
                nrel = np.size(relative)
                if nrel == 1:
                    relative_factor = np.sqrt(reduced_chi)
                else:
                    this_chi2 = np.sum(chi_array[relative] ** 2) / (nrel - (goodbk.size + nord) - 1)
                    relative_factor = np.sqrt(this_chi2)
                relative_factor = max(relative_factor, 1.0)
            qdone, maskwork = djs_reject(ydata, yfit, invvar, maskwork, inmask=tempin,
                                         upper=upper * relative_factor, lower=lower * relative_factor,
                                         maxrej=maxrej, groupbadpix=groupbadpix)
            tempin = maskwork.copy()
    return LongslitResult(sset, yfit, maskwork, reduced_chi)
