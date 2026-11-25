"""idlutils trace sets: Legendre fits of one coordinate against another, many traces at once.

Ports of idlutils ``pro/trace/xy2traceset.pro``, ``traceset2xy.pro`` and
``func_fit.pro`` (plus IDL's ``flegendre``). PypeIt 3.0 has no ``TraceSet``
class, so this is a small container with the same layout as the IDL structure,
because downstream FIREHOSE stages read the trace sets from the ``Orders_*.fits``
files.

Axis order: IDL stores ``coeff[ncoeff, ntrace]`` and evaluates to ``[nx, ntrace]``
arrays; here ``coeff`` is ``(ntrace, ncoeff)`` and evaluated arrays are
``(ntrace, n)`` (one row per trace). For FIRE order edges the independent
variable ("x" in idlutils) is the detector row (spectral direction, numpy
axis 0) and the fitted value is the spatial column.

Rejection uses ``djs_reject`` from PypeIt (through the adapter), which is a
line-by-line port of the idlutils routine. The linear solve is a weighted
least-squares fit in float64 (IDL: ``svdc``/``svsol`` on float32 normal equations
unless the inputs are double), so coefficients agree with IDL to float32 level.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from astropy.io import fits

from firehose_pyro.pypeit_adapter import djs_reject


def flegendre(x, m: int) -> np.ndarray:
    """Legendre polynomials P_0..P_{m-1} at ``x``; returns ``(m, x.size)`` (IDL ``flegendre`` is ``[nx, m]``).

    The basis is computed in the dtype of ``x`` (float32 in, float32 out), as IDL does.
    """
    x = np.atleast_1d(np.asarray(x))
    dt = x.dtype if x.dtype in (np.float32, np.float64) else np.float64
    x = x.astype(dt, copy=False)
    p = np.empty((m, x.size), dtype=dt)
    p[0] = 1
    if m >= 2:
        p[1] = x
    for j in range(2, m):
        p[j] = ((2 * j - 1) * x * p[j - 1] - (j - 1) * p[j - 2]) / dt.type(j)
    return p


@dataclass
class TraceSet:
    """idlutils trace set (``{func, xmin, xmax, coeff}``, plus FIREHOSE's ``dims`` tag).

    ``coeff`` is ``(ntrace, ncoeff)``. ``dims`` is the IDL image size ``[nx, ny]``
    (spatial, spectral) that FIREHOSE appends with ``struct_addtags``.
    """
    coeff: np.ndarray
    xmin: float
    xmax: float
    func: str = "legendre"
    dims: tuple[int, int] = field(default=(2048, 2048))

    def __post_init__(self):
        self.coeff = np.atleast_2d(np.asarray(self.coeff, dtype=np.float64))

    @property
    def ntrace(self) -> int:
        return self.coeff.shape[0]

    @property
    def ncoeff(self) -> int:
        return self.coeff.shape[1]

    def copy(self) -> TraceSet:
        return TraceSet(self.coeff.copy(), self.xmin, self.xmax, self.func, tuple(self.dims))

    def xpos(self) -> np.ndarray:
        """Default abscissae: ``xmin .. xmax`` (IDL ``djs_laxisgen + xmin``), float32 like IDL."""
        nx = int(self.xmax - self.xmin + 1)
        return np.arange(nx, dtype=np.float32) + np.float32(self.xmin)

    def eval(self, xpos=None) -> np.ndarray:
        """Port of ``traceset2xy``: returns ``ypos`` with shape ``(ntrace, n)``.

        ``xpos`` may be 1-D (shared by all traces) or ``(ntrace, n)``. As in IDL,
        the normalized abscissa and the Legendre basis are computed in the
        dtype of ``xpos`` (float32 by default) and multiplied by the float64
        coefficients; the result is stored in the dtype of ``xpos`` (IDL:
        ``ypos = xpos*0.0``), so the default output is float32. That rounding
        decides which pixel ``round()`` picks at half-pixel edges in the order mask.
        """
        if self.func != "legendre":
            raise NotImplementedError(f"traceset function {self.func!r}")
        if xpos is None:
            xpos = self.xpos()
        xpos = np.asarray(xpos)
        dt = xpos.dtype if xpos.dtype in (np.float32, np.float64) else np.float64
        xmid = dt.type(0.5) * (dt.type(self.xmin) + dt.type(self.xmax))
        xrange = dt.type(self.xmax) - dt.type(self.xmin)
        out = np.empty((self.ntrace, xpos.shape[-1]), dtype=dt)
        for i in range(self.ntrace):
            xi = xpos if xpos.ndim == 1 else xpos[i]
            xvec = (dt.type(2.0) * (xi.astype(dt) - xmid) / xrange).astype(dt)
            out[i] = self.coeff[i] @ flegendre(xvec, self.ncoeff).astype(np.float64)
        return out


def func_fit(x, y, ncoeff: int, invvar=None) -> tuple[np.ndarray, np.ndarray]:
    """Port of idlutils ``func_fit`` (Legendre, no fixed coefficients): weighted linear least squares.

    Returns ``(coeff, yfit)``.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.ones_like(y) if invvar is None else np.clip(np.asarray(invvar, dtype=np.float64), 0, None)
    res = np.zeros(ncoeff)
    good = w > 0
    ngood = int(good.sum())
    if ngood == 0:
        return res, np.zeros_like(y)
    if ngood == 1:
        res[0] = y[good][0]
        return res, np.full_like(y, y[good][0])
    ncfit = min(ncoeff, ngood)
    leg = flegendre(x, ncfit)                          # (ncfit, n)
    alpha = (leg * w) @ leg.T
    beta = (leg * w) @ y
    res[:ncfit] = np.linalg.lstsq(alpha, beta, rcond=None)[0]
    return res, res[:ncfit] @ leg


def xy2traceset(xpos, ypos, ncoeff: int = 3, invvar=None, maxdev=None, maxiter: int = 10,
                xmin=None, xmax=None, dims=(2048, 2048)) -> tuple[TraceSet, np.ndarray, np.ndarray]:
    """Port of idlutils ``xy2traceset`` (``func='legendre'``).

    ``xpos``/``ypos``/``invvar`` are ``(ntrace, n)`` (or 1-D for one trace).
    Iterates fit + ``djs_reject`` (non-sticky, ``maxdev`` only, as FIREHOSE calls it)
    up to ``maxiter + 1`` times, exactly like the IDL loop. When ``invvar`` is
    given and ``maxdev`` is not, no point is ever rejected (``djs_reject`` has
    nothing to test), so this is a single weighted fit.

    Returns ``(tset, yfit, outmask)``.
    """
    xpos = np.atleast_2d(np.asarray(xpos, dtype=np.float64))
    ypos = np.atleast_2d(np.asarray(ypos, dtype=np.float64))
    ntrace, n = ypos.shape
    if xpos.shape != ypos.shape:
        xpos = np.broadcast_to(xpos, ypos.shape)
    xmin = float(xpos.min()) if xmin is None else float(xmin)
    xmax = float(xpos.max()) if xmax is None else float(xmax)
    xmid = 0.5 * (xmin + xmax)
    xrange = xmax - xmin
    ivar = np.ones_like(ypos) if invvar is None else np.atleast_2d(np.asarray(invvar, dtype=np.float64))

    coeff = np.zeros((ntrace, ncoeff))
    yfit = np.zeros_like(ypos)
    outmask = np.zeros(ypos.shape, dtype=bool)
    for it in range(ntrace):
        xnorm = 2.0 * (xpos[it] - xmid) / xrange
        tempivar = ivar[it]
        thismask = tempivar > 0
        iiter, qdone = 0, False
        while not qdone and iiter <= maxiter:
            res, ycur = func_fit(xnorm, ypos[it], ncoeff, invvar=tempivar * thismask)
            if maxdev is None:
                qdone = True                  # djs_reject: no criteria -> mask unchanged
                thismask = tempivar > 0 if iiter == 0 else thismask
            else:
                thismask, qdone = djs_reject(ypos[it], ycur, outmask=thismask, invvar=tempivar, maxdev=maxdev)
            iiter += 1
        coeff[it] = res
        yfit[it] = ycur
        outmask[it] = thismask
    return TraceSet(coeff, xmin, xmax, "legendre", tuple(dims)), yfit, outmask


# --------------------------------------------------------------------------- I/O
def traceset_table(tsets: list[TraceSet]) -> fits.BinTableHDU:
    """``mwrfits`` layout of an array of trace sets: FUNC 8A, XMIN E, XMAX E, COEFF nD (dim ncoeff,ntrace), DIMS 2J."""
    ntrace, ncoeff = tsets[0].coeff.shape
    cols = [
        fits.Column("FUNC", "8A", array=np.array([t.func for t in tsets])),
        fits.Column("XMIN", "E", array=np.array([t.xmin for t in tsets], dtype=np.float32)),
        fits.Column("XMAX", "E", array=np.array([t.xmax for t in tsets], dtype=np.float32)),
        fits.Column("COEFF", f"{ncoeff * ntrace}D", dim=f"({ncoeff}, {ntrace})",
                    array=np.stack([t.coeff for t in tsets])),
        fits.Column("DIMS", "2J", array=np.array([t.dims for t in tsets], dtype=np.int32)),
    ]
    return fits.BinTableHDU.from_columns(cols)


def tracesets_from_table(data) -> list[TraceSet]:
    """Inverse of :func:`traceset_table` (works on the IDL-written files too)."""
    out = []
    names = [n.upper() for n in data.columns.names]
    for row in data:
        dims = tuple(int(v) for v in row["DIMS"]) if "DIMS" in names else (2048, 2048)
        coeff = np.array(row["COEFF"], dtype=np.float64)
        out.append(TraceSet(coeff.reshape(-1, coeff.shape[-1]), float(row["XMIN"]), float(row["XMAX"]),
                            str(row["FUNC"]).strip(), dims))
    return out
