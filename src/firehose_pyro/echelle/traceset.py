"""idlutils trace sets: Legendre fits of one coordinate against another, many traces at once.

Ports of idlutils ``pro/trace/xy2traceset.pro``, ``traceset2xy.pro`` and
``func_fit.pro`` (plus IDL's ``flegendre``). PypeIt 3.0 has no ``TraceSet``
class, so this is a small container with the same layout as the IDL structure,
because downstream FIREHOSE stages read the trace sets from the ``Orders_*.fits``
files.

This module is also the single home of the FIREHOSE order-geometry files:

* :class:`SlitSet`: the two-row ``tset_slits`` structure (left and right order
  edges) of ``Flat/Orders_XXXX.fits`` extension 1, as written by
  ``Flat/fire_findslits.pro``; :func:`read_orders` / :func:`write_orders`.
* :class:`OrderStruct`: the ``ordr_str`` table of ``Flat/OStr_fire_XXXX.fits``
  (``fire_traceorders``); :meth:`SlitSet.from_ostr` rebuilds the padded,
  pre-illumination-tweak edges from it.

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

import os
from dataclasses import dataclass, field, replace

import numpy as np
from astropy.io import fits

from firehose_pyro.pypeit_adapter import djs_reject


def flegendre(x, m: int) -> np.ndarray:
    """Legendre polynomials P_0..P_{m-1} at ``x``; returns ``(m, x.size)`` (IDL ``flegendre`` is ``[nx, m]``).

    The basis is computed in the dtype of ``x`` (float32 in, float32 out), as IDL does.
    Same recurrence as :func:`firehose_pyro.echelle._idl_numerics.flegendre` (which returns ``x.shape + (m,)``).
    """
    from firehose_pyro.echelle._idl_numerics import flegendre as _fleg
    x = np.atleast_1d(np.asarray(x)).ravel()
    dt = x.dtype if x.dtype in (np.float32, np.float64) else np.float64
    return _fleg(x.astype(dt, copy=False), m, dtype=dt).T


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


# --------------------------------------------------------------------------- tset_slits
@dataclass
class SlitSet:
    """The two-sided slit trace set ``tset_slits`` (IDL 2-element ``{func, xmin, xmax, coeff, dims}`` array).

    ``coeff[side, slit, k]`` is IDL ``tset_slits[side].COEFF[k, slit]`` (side 0 = left edge,
    slit ``i`` = order ``31 - i``). ``dims`` is the IDL image size ``[nx, ny]``. The trace
    variable is the spectral row (numpy axis 0); the value is the spatial column.

    A ``SlitSet`` behaves like the ``(left, right)`` tuple of :class:`TraceSet` used by
    :mod:`firehose_pyro.echelle.ordermask` and :mod:`firehose_pyro.echelle.drift`:
    ``left, right = slits`` and ``slits[0]`` work. All evaluation goes through
    :meth:`TraceSet.eval` (IDL ``traceset2xy``: float32 abscissa/basis, float32 result).
    """
    coeff: np.ndarray
    xmin: float = 0.0
    xmax: float = 2047.0
    func: str = "legendre"
    dims: tuple[int, int] = (2048, 2048)

    def __post_init__(self):
        c = np.asarray(self.coeff, dtype=np.float64)
        if c.ndim == 2:
            c = c[:, None, :]
        if c.ndim != 3 or c.shape[0] != 2:
            raise ValueError(f"SlitSet coeff must be (2, nslit, ncoeff), not {c.shape}")
        self.coeff = c
        self.dims = tuple(int(v) for v in self.dims)

    @classmethod
    def from_pair(cls, left: TraceSet, right: TraceSet) -> SlitSet:
        return cls(np.stack([left.coeff, right.coeff]), left.xmin, left.xmax, left.func, tuple(left.dims))

    @property
    def nslit(self) -> int:
        return self.coeff.shape[1]

    ntrace = nslit

    @property
    def ncoeff(self) -> int:
        return self.coeff.shape[2]

    def side(self, i: int) -> TraceSet:
        return TraceSet(self.coeff[i].copy(), self.xmin, self.xmax, self.func, self.dims)

    @property
    def left(self) -> TraceSet:
        return self.side(0)

    @property
    def right(self) -> TraceSet:
        return self.side(1)

    def __len__(self) -> int:
        return 2

    def __getitem__(self, i: int) -> TraceSet:
        return self.side(range(2)[i])

    def __iter__(self):
        yield self.side(0)
        yield self.side(1)

    def copy(self) -> SlitSet:
        return replace(self, coeff=self.coeff.copy())

    def shifted(self, left: float | np.ndarray = 0.0, right: float | np.ndarray = 0.0) -> SlitSet:
        """Copy with ``left``/``right`` added to the constant coefficient of each side (padding/trimming)."""
        c = self.coeff.copy()
        c[0, :, 0] += left
        c[1, :, 0] += right
        return replace(self, coeff=c)

    def edges(self) -> tuple[np.ndarray, np.ndarray]:
        """``traceset2xy`` of both sides at rows ``xmin..xmax``: ``(left, right)``, each float32 ``(ny, nslit)``."""
        return self.side(0).eval().T, self.side(1).eval().T

    def table(self) -> fits.BinTableHDU:
        return traceset_table([self.side(0), self.side(1)])

    @classmethod
    def from_table(cls, data) -> SlitSet:
        ts = tracesets_from_table(data)
        return cls.from_pair(ts[0], ts[1])

    @classmethod
    def read(cls, path: str | os.PathLike, ext: int = 1) -> SlitSet:
        """``xmrdfits(ordrfil, 1)``: ``tset_slits`` from ``Flat/Orders_XXXX.fits`` (IDL- or Python-written)."""
        with fits.open(path, memmap=False) as h:
            return cls.from_table(h[ext].data)

    @classmethod
    def from_ostr(cls, path: str | os.PathLike, left_pad: float = 4.0, right_pad: float = 2.0) -> SlitSet:
        """Rebuild the *pre-illumination-tweak* ``tset_slits`` from ``Flat/OStr_fire_XXXX.fits``.

        ``fire_traceorders`` stores the unpadded edge coefficients in the order
        structure (``LHC``/``RHC``, float32) and writes ``tset_slits`` padded by
        ``left_pad``/``right_pad`` (defaults 4 and 2 px, constant term only).
        ``fire_makeflat`` builds the piximg from that file, and only afterwards
        ``fire_superfast_superflat(/TWEAK)`` overwrites ``Orders_XXXX.fits`` with
        illumination-tweaked edges. So the golden ``piximg_flats_*`` were made
        with these edges, not with the ``Orders`` file now on disk (verified
        from the piximg footprint for all three Jan 2019 nights).
        """
        o = OrderStruct.read(path)
        c = np.stack([o.lhc[:, :5], o.rhc[:, :5]]).astype(np.float64)
        c[0, :, 0] -= left_pad
        c[1, :, 0] += right_pad
        return cls(c)


def as_slitset(tset_slits) -> SlitSet:
    """Accept a :class:`SlitSet` or a ``(left, right)`` pair of :class:`TraceSet`."""
    if isinstance(tset_slits, SlitSet):
        return tset_slits
    left, right = tset_slits
    return SlitSet.from_pair(left, right)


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


# --------------------------------------------------------------------------- order structure (OStr)
@dataclass
class OrderStruct:
    """``ordr_str`` rows written by ``fire_traceorders`` (one per order, order 31 first).

    Array columns keep the IDL lengths: LHEDG/RHEDG/ARC_M 2048, PROFILE0/1 251, LHC/RHC 6.
    """
    order: np.ndarray
    lhedg: np.ndarray
    rhedg: np.ndarray
    lhc: np.ndarray
    rhc: np.ndarray
    flg_anly: np.ndarray = field(default=None)
    xcen: np.ndarray = field(default=None)
    ycen: np.ndarray = field(default=None)
    ymin: np.ndarray = field(default=None)
    ymax: np.ndarray = field(default=None)
    lcen: np.ndarray = field(default=None)
    arc_m: np.ndarray = field(default=None)
    profile0: np.ndarray = field(default=None)
    profile1: np.ndarray = field(default=None)

    def __post_init__(self):
        n = len(self.order)
        ny = self.lhedg.shape[1]
        defaults = dict(flg_anly=np.zeros(n, np.int16), xcen=np.zeros(n, np.float32),
                        ycen=np.full(n, 1024.0, np.float32), ymin=np.zeros(n, np.int32),
                        ymax=np.full(n, 2048, np.int32), lcen=np.zeros(n, np.int32),
                        arc_m=np.zeros((n, ny), np.float32), profile0=np.zeros((n, 251), np.float32),
                        profile1=np.zeros((n, 251), np.float32))
        for k, v in defaults.items():
            if getattr(self, k) is None:
                setattr(self, k, v)

    _COLS = (("ORDER", "I", "order"), ("FLG_ANLY", "I", "flg_anly"), ("XCEN", "E", "xcen"),
             ("YCEN", "E", "ycen"), ("YMIN", "J", "ymin"), ("YMAX", "J", "ymax"), ("LCEN", "J", "lcen"),
             ("LHEDG", None, "lhedg"), ("RHEDG", None, "rhedg"), ("ARC_M", None, "arc_m"),
             ("PROFILE0", None, "profile0"), ("PROFILE1", None, "profile1"), ("LHC", None, "lhc"),
             ("RHC", None, "rhc"))

    def write(self, path: str | os.PathLike, overwrite: bool = True) -> None:
        """Write with the ``mwrfits`` layout of ``OStr_fire_*.fits`` (empty primary + one table)."""
        cols = []
        for name, fmt, attr in self._COLS:
            arr = np.asarray(getattr(self, attr))
            if fmt is None:
                fmt = f"{arr.shape[1]}E"
                arr = arr.astype(np.float32)
            cols.append(fits.Column(name, fmt, array=arr))
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)]).writeto(path, overwrite=overwrite)

    @classmethod
    def read(cls, path: str | os.PathLike) -> OrderStruct:
        with fits.open(path, memmap=False) as h:
            d = h[1].data
            kw = {attr: np.array(d[name]) for name, _f, attr in cls._COLS}
        return cls(**kw)


# --------------------------------------------------------------------------- Orders file
def write_orders(path: str | os.PathLike, omask: np.ndarray, tset_slits,
                 header: fits.Header | None = None, flats=None, pretweak=None) -> None:
    """Write ``Orders_*.fits``: ext0 int16 order mask, ext1 the 2-row trace-set table (``mwrfits`` layout).

    ``fire_findslits`` also adds FLATS/NFLATS cards to the primary header. ``pretweak`` (not
    IDL; PUNCHLIST 15/7): the edges *before* the flat-stage illumination tweak, stored as an
    extra table ``PRETWEAK`` (ext 2) so a re-run of the flats tweaks from the same edges
    instead of tweaking the tweaked ones. IDL readers only look at ext 0/1.
    """
    hdr = fits.Header() if header is None else header.copy()
    for k in ("SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "EXTEND", "BZERO", "BSCALE"):
        hdr.remove(k, ignore_missing=True, remove_all=True)
    if flats:
        hdr["FLATS"] = ",".join(os.path.basename(f) for f in flats)
        hdr["NFLATS"] = len(flats)
    hdus = [fits.PrimaryHDU(np.asarray(omask, dtype=np.int16), header=hdr), traceset_table(list(tset_slits))]
    if pretweak is not None:
        pre = traceset_table(list(pretweak))
        pre.name = "PRETWEAK"
        hdus.append(pre)
        hdus[0].header["TWEAKED"] = (True, "ext1 flat-tweaked edges; ext2 pre-tweak")
    fits.HDUList(hdus).writeto(path, overwrite=True)


def read_orders_pretweak(path: str | os.PathLike) -> SlitSet:
    """Edges to start the flats from: ext ``PRETWEAK`` if the file has one (written by this
    port), else ext 1 (traced, or an IDL file whose tweak can't be undone)."""
    with fits.open(path, memmap=False) as h:
        ext = "PRETWEAK" if "PRETWEAK" in h else 1
        return SlitSet.from_table(h[ext].data)


def read_orders(path: str | os.PathLike) -> tuple[np.ndarray, SlitSet]:
    """Read ``Orders_*.fits`` (IDL- or Python-written): ``(ordermask (ny, nx) int16, tset_slits)``.

    The :class:`SlitSet` unpacks as ``(left, right)`` trace sets.
    """
    with fits.open(path, memmap=False) as h:
        omask = np.asarray(h[0].data, dtype=np.int16)
        slits = SlitSet.from_table(h[1].data)
    return omask, slits
