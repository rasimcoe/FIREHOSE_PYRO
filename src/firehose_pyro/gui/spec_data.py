"""Data model, loaders and numerics of the 1D spectrum viewer (no Qt; see :mod:`.spec_viewer`).

Inputs understood by :func:`load_spectrum`:

* FSpec ``<obj>_F.fits`` / ``_E.fits`` (``Flux/fire_1dspec.pro``): a 1-D float image with
  ``CRVAL1``/``CDELT1``/``CRPIX1``; ``DC-FLAG = 1`` means log10-linear wavelengths. The error
  file is found from ``_F`` -> ``_E`` or the ``SIGFILE`` keyword. One "order".
* ``Obj_####.fits`` object structures (:mod:`firehose_pyro.echelle.objstruct`): one order per
  row, flux column ``FLUX``/``SIG`` (after the telluric step), ``FX``/``VAR`` (optimal) or
  ``BOX_FX``/``BOX_VAR`` (boxcar); ``SKY`` on ``SKY_WV`` is the sky overlay.
* Spextool images ``Tel_####_####_tellspec.fits`` / ``Tel_####_####.fits``
  (``fire_xtellcor_writefile``): ``spec[iorder, {wave um, flux, error}, ipix]``; microns are
  converted to Angstrom.
* any other FITS: a 1-D image with a linear/log WCS (or none: x = pixel), a 2-D image
  (one order per row), or a table with wave/flux[/error] columns.
* arrays: ``(wave, flux[, err])`` or ``flux`` alone.

Wavelengths are vacuum Angstrom as written by FIREHOSE.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.io import fits

C_KMS = 299792.458

# Rest wavelengths (vacuum, Angstrom) offered for the redshift/velocity readout.
LINES: list[tuple[str, float]] = [
    ("Lya", 1215.670), ("NV", 1240.81), ("SiIV", 1393.76), ("CIV", 1549.06), ("CIII]", 1908.73),
    ("MgII 2796", 2796.35), ("MgII 2803", 2803.53), ("MgII", 2799.4), ("[OII]", 3728.48),
    ("Hd", 4102.89), ("Hg", 4341.69), ("Hb", 4862.68), ("[OIII] 4960", 4960.30), ("[OIII]", 5008.24),
    ("HeI 5877", 5877.25), ("[OI]", 6302.05), ("Ha", 6564.61), ("[NII]", 6585.27), ("[SII] 6718", 6718.29),
    ("[SII] 6733", 6732.67), ("[SIII]", 9533.2), ("Pad", 10052.1), ("HeI 10833", 10833.3), ("Pag", 10941.1),
    ("[FeII] 12570", 12570.2), ("Pab", 12821.6), ("[FeII] 16440", 16440.0), ("Paa", 18756.1),
    ("H2 1-0 S(1)", 21218.3), ("Brg", 21661.2),
]

#: Absorption-line systems marked at the cursor (viewer keys m / c / f). Vacuum rest wavelengths
#: (Morton 2003). ``anchor`` is the line assumed to sit under the cursor.
ABS_SYSTEMS: dict[str, dict] = {
    "MgII": {"anchor": 2796.354, "lines": [("MgII 2796", 2796.354), ("MgII 2803", 2803.531)]},
    "CIV": {"anchor": 1548.204, "lines": [("CIV 1548", 1548.204), ("CIV 1550", 1550.781)]},
    "FeII": {"anchor": 2382.765, "lines": [("FeII 2344", 2344.214), ("FeII 2374", 2374.461),
                                           ("FeII 2382", 2382.765), ("FeII 2586", 2586.650),
                                           ("FeII 2600", 2600.173)]},
}

OBJ_COLUMNS = {   # flux column -> (wave column, error column, error is variance)
    "FLUX": ("WAVE", "SIG", False),
    "FX": ("WAVE", "VAR", True),
    "BOX_FX": ("BOX_WV", "BOX_VAR", True),
}


@dataclass
class Order:
    """One spectrum segment: ``wave`` ascending, finite and > 0; ``pix`` = index in the file's array."""

    wave: np.ndarray
    flux: np.ndarray
    err: np.ndarray | None = None
    sky: np.ndarray | None = None
    label: str = ""
    number: int | None = None
    pix: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.wave = np.asarray(self.wave, dtype=np.float64)
        self.flux = np.asarray(self.flux, dtype=np.float64)
        if self.pix is None:
            self.pix = np.arange(self.wave.size)
        if self.err is not None:
            self.err = np.asarray(self.err, dtype=np.float64)
        if self.sky is not None:
            self.sky = np.asarray(self.sky, dtype=np.float64)

    @property
    def xrange(self) -> tuple[float, float]:
        return (float(self.wave[0]), float(self.wave[-1])) if self.wave.size else (0.0, 1.0)


@dataclass
class SpecData:
    """A loaded spectrum: one or more :class:`Order` s plus where they came from."""

    orders: list[Order]
    title: str = ""
    path: str | None = None
    kind: str = "arrays"
    column: str | None = None                       # objstruct flux column in use
    columns: tuple[str, ...] = ()                   # objstruct flux columns available
    meta: dict = field(default_factory=dict)

    @property
    def norders(self) -> int:
        return len(self.orders)

    @property
    def xrange(self) -> tuple[float, float]:
        lo = [o.wave[0] for o in self.orders if o.wave.size]
        hi = [o.wave[-1] for o in self.orders if o.wave.size]
        return (float(min(lo)), float(max(hi))) if lo else (0.0, 1.0)


# ------------------------------------------------------------------ construction helpers
def make_order(wave, flux, err=None, sky=None, label: str = "", number: int | None = None,
               sky_wave=None) -> Order:
    """Keep pixels with finite, positive wavelength; sort by wavelength; err <= 0 -> NaN.

    ``sky`` on its own grid ``sky_wave`` (objstruct ``SKY_WV``) is interpolated onto ``wave``.
    """
    wave = np.asarray(wave, dtype=np.float64).ravel()
    flux = np.asarray(flux, dtype=np.float64).ravel()
    n = min(wave.size, flux.size)
    wave, flux = wave[:n], flux[:n]
    pix = np.arange(n)
    good = np.isfinite(wave) & (wave > 0)
    e = None if err is None else np.asarray(err, dtype=np.float64).ravel()[:n]
    s = None if sky is None else np.asarray(sky, dtype=np.float64).ravel()[:n]
    if s is not None and sky_wave is not None:
        sw = np.asarray(sky_wave, dtype=np.float64).ravel()[:n]
        ok = np.isfinite(sw) & (sw > 0)
        if ok.sum() > 1:
            k = np.argsort(sw[ok])
            s = np.interp(wave, sw[ok][k], s[ok][k], left=np.nan, right=np.nan)
    wave, flux, pix = wave[good], flux[good], pix[good]
    if e is not None:
        e = e[good]
        e = np.where(np.isfinite(e) & (e > 0), e, np.nan)
        # FIREHOSE marks "no data" as flux 0 with error 0 (objstruct FLUX/SIG outside the telluric
        # range) or flux = error = 1e-30 (FSpec gaps): show those pixels as gaps, not as a line at zero
        flux = np.where((np.abs(flux) <= 1e-29) & np.isnan(e), np.nan, flux)
    if s is not None:
        s = s[good]
    if wave.size > 1 and np.any(np.diff(wave) < 0):
        k = np.argsort(wave, kind="stable")
        wave, flux, pix = wave[k], flux[k], pix[k]
        e = None if e is None else e[k]
        s = None if s is None else s[k]
    return Order(wave, flux, e, s, label, number, pix)


def wcs_wave(hdr: fits.Header, n: int) -> np.ndarray:
    """Wavelengths of a 1-D image: ``CRVAL1 + (i+1-CRPIX1)*CDELT1`` (or ``CD1_1``), 10** if ``DC-FLAG=1``.

    No ``CRVAL1`` -> pixel numbers.
    """
    if "CRVAL1" not in hdr:
        return np.arange(n, dtype=np.float64)
    crval = float(hdr["CRVAL1"])
    cdelt = float(hdr.get("CDELT1", hdr.get("CD1_1", 1.0)))
    crpix = float(hdr.get("CRPIX1", 1.0))
    w = crval + (np.arange(n) + 1.0 - crpix) * cdelt
    if int(hdr.get("DC-FLAG", 0)) == 1 or str(hdr.get("CTYPE1", "")).upper().startswith("LOG"):
        w = 10.0 ** w
    return w


def _microns_to_aa(wave: np.ndarray) -> np.ndarray:
    good = wave[np.isfinite(wave) & (wave > 0)]
    return wave * 1e4 if good.size and np.nanmax(good) < 30.0 else wave


# ------------------------------------------------------------------ loaders
def error_file_for(path: str | Path, hdr: fits.Header | None = None) -> Path | None:
    """FSpec error file: ``SIGFILE`` keyword (relative to the flux file) or ``_F.fits`` -> ``_E.fits``."""
    path = Path(path)
    cands = []
    if hdr is not None and str(hdr.get("SIGFILE", "")).strip():
        s = Path(str(hdr["SIGFILE"]).strip())
        cands += [s if s.is_absolute() else path.parent / s.name]
    stem = path.name
    for a, b in (("_F.fits", "_E.fits"), ("_F.fits.gz", "_E.fits.gz")):
        if stem.endswith(a):
            cands.append(path.with_name(stem[: -len(a)] + b))
    for c in cands:
        if c.is_file() and c.resolve() != path.resolve():
            return c
    return None


def load_fspec(path: str | Path, err_path: str | Path | None = None) -> SpecData:
    """FSpec ``<obj>_F.fits`` (+ ``_E.fits``) from ``fire_1dspec``; also any 1-D image with a WCS."""
    path = Path(path)
    with fits.open(path, memmap=False) as h:
        flux = np.asarray(h[0].data, dtype=np.float64).ravel()
        hdr = h[0].header.copy()
    wave = wcs_wave(hdr, flux.size)
    err = None
    epath = Path(err_path) if err_path else error_file_for(path, hdr)
    if epath is not None and epath.is_file():
        with fits.open(epath, memmap=False) as h:
            err = np.asarray(h[0].data, dtype=np.float64).ravel()
        if err.size != flux.size:
            err = None
    if err is not None:
        err = np.where(err > 1e-29, err, np.nan)     # fire_1dspec writes 1e-30 for "no data"
    title = str(hdr.get("OBJECT", "")).strip() or path.name
    kind = "fspec" if "CRVAL1" in hdr else "fits1d"
    o = make_order(wave, flux, err, label=path.name)
    return SpecData([o], title=f"{title}  ({path.name})", path=str(path), kind=kind,
                    meta={"header": hdr, "err_path": str(epath) if err is not None else None})


def default_obj_column(obj: np.ndarray) -> str:
    """``FLUX`` once the telluric step has filled it, else optimal ``FX``, else boxcar."""
    names = obj.dtype.names
    if "FLUX" in names and np.any(np.asarray(obj["FLUX"]) != 0):
        return "FLUX"
    if "FX" in names and np.any(np.asarray(obj["FX"]) != 0):
        return "FX"
    return "BOX_FX" if "BOX_FX" in names else "FX"


def objstruct_orders(obj: np.ndarray, column: str) -> list[Order]:
    """One :class:`Order` per objstruct row for flux ``column`` (see ``OBJ_COLUMNS``)."""
    wcol, ecol, is_var = OBJ_COLUMNS[column]
    names = obj.dtype.names
    out = []
    for row in obj:
        npix = int(row["NPIX"]) if "NPIX" in names and int(row["NPIX"]) > 0 else None
        sl = slice(0, npix)
        err = None
        if ecol in names:
            e = np.asarray(row[ecol], dtype=np.float64)[sl]
            err = np.sqrt(np.where(e > 0, e, np.nan)) if is_var else e
        sky = np.asarray(row["SKY"], dtype=np.float64)[sl] if "SKY" in names else None
        skyw = np.asarray(row["SKY_WV"], dtype=np.float64)[sl] if "SKY_WV" in names else None
        idx = int(row["ORDER"]) if "ORDER" in names else len(out)
        number = int(row["SLITID"]) if "SLITID" in names and int(row["SLITID"]) > 0 else 31 - idx
        oid = str(row["OBJ_ID"]).strip() if "OBJ_ID" in names else ""
        label = f"order {number} (index {idx})" + (f" obj {oid}" if oid else "")
        out.append(make_order(np.asarray(row[wcol])[sl], np.asarray(row[column])[sl], err, sky, label, number,
                              sky_wave=skyw if skyw is not None and np.any(skyw > 0) else None))
    return out


def load_objstruct(path: str | Path, column: str | None = None) -> SpecData:
    """``Obj_####.fits`` (``objstruct.read``); ``column`` one of ``FLUX``, ``FX``, ``BOX_FX``."""
    from firehose_pyro.echelle import objstruct
    path = Path(path)
    obj, hdr = objstruct.read(path)
    cols = tuple(c for c in OBJ_COLUMNS if c in obj.dtype.names)
    column = column or default_obj_column(obj)
    title = str(hdr.get("OBJECT", "")).strip()
    return SpecData(objstruct_orders(obj, column), title=f"{title}  ({path.name})" if title else path.name,
                    path=str(path), kind="objstruct", column=column, columns=cols,
                    meta={"header": hdr, "obj": obj})


def spextool_orders(spec: np.ndarray, orders=None) -> list[Order]:
    """``spec[iorder, {wave, flux, error}, ipix]`` -> orders (wave in um converted to Angstrom)."""
    spec = np.asarray(spec, dtype=np.float64)
    out = []
    for i in range(spec.shape[0]):
        num = int(orders[i]) if orders is not None else None
        err = spec[i, 2] if spec.shape[1] > 2 else None
        out.append(make_order(_microns_to_aa(spec[i, 0]), spec[i, 1], err,
                              label=f"order {num} (index {i})" if num is not None else f"row {i}", number=num))
    return out


def load_tellspec(path: str | Path) -> SpecData:
    """Spextool echelle image (``Tel_*_tellspec.fits``, ``Tel_*.fits``): orders ``STOP .. START``."""
    path = Path(path)
    with fits.open(path, memmap=False) as h:
        spec = np.asarray(h[0].data, dtype=np.float64)
        hdr = h[0].header.copy()
    orders = None
    if "START" in hdr and "STOP" in hdr:
        start, stop = int(hdr["START"]), int(hdr["STOP"])
        if stop - start + 1 == spec.shape[0]:
            orders = stop - np.arange(spec.shape[0])
    title = str(hdr.get("OBJECT", "")).strip()
    return SpecData(spextool_orders(spec, orders), title=f"{title}  ({path.name})" if title else path.name,
                    path=str(path), kind="tellspec", meta={"header": hdr})


def _find_col(names, cands) -> str | None:
    up = {n.upper(): n for n in names}
    for c in cands:
        if c in up:
            return up[c]
    return None


def load_fits(path: str | Path, err_path: str | Path | None = None, column: str | None = None) -> SpecData:
    """Dispatch on the FITS layout (see the module docstring)."""
    path = Path(path)
    with fits.open(path, memmap=False) as h:
        hdus = [(hdu.header.copy(), hdu.data, getattr(hdu, "columns", None)) for hdu in h]
    # tables first: objstruct, or generic wave/flux columns
    for hdr, data, cols in hdus:
        if cols is None or data is None:
            continue
        names = [c.name for c in cols]
        if "WAVE" in names and "FX" in names and "ORDER" in names:
            return load_objstruct(path, column=column)
        w = _find_col(names, ("WAVE", "WAVELENGTH", "LAMBDA", "LAM", "WAV"))
        f = _find_col(names, ("FLUX", "FX", "SPEC", "COUNTS", "F"))
        if w and f:
            e = _find_col(names, ("ERR", "ERROR", "SIG", "SIGMA", "FLUX_ERR", "E"))
            ww, ff = np.asarray(data[w], dtype=np.float64), np.asarray(data[f], dtype=np.float64)
            ee = None if e is None else np.asarray(data[e], dtype=np.float64)
            if ww.ndim == 2:     # one row per order
                orders = [make_order(ww[i], ff[i], None if ee is None else ee[i], label=f"row {i}")
                          for i in range(ww.shape[0])]
            else:
                orders = [make_order(ww, ff, ee, label=path.name)]
            return SpecData(orders, title=path.name, path=str(path), kind="table", meta={"header": hdr})
    for hdr, data, _ in hdus:
        if data is None or not hasattr(data, "ndim"):
            continue
        if data.ndim == 1:
            return load_fspec(path, err_path)
        if data.ndim == 3 and data.shape[1] in (2, 3, 4):
            return load_tellspec(path)
        if data.ndim == 2:
            d = np.asarray(data, dtype=np.float64)
            orders = [make_order(wcs_wave(hdr, d.shape[1]), d[i], label=f"row {i}") for i in range(d.shape[0])]
            return SpecData(orders, title=path.name, path=str(path), kind="fits2d", meta={"header": hdr})
    raise ValueError(f"{path}: no 1-D spectrum found")


def looks_like_spectrum(path: str | Path) -> bool:
    """Cheap header test: a 1-D image, a Spextool ``(norders, 2-4, npix)`` image, or a table with
    wave/flux columns (raw 2-D FIRE frames are not spectra)."""
    try:
        with fits.open(path, memmap=True) as h:
            for hdu in h:
                hdr = hdu.header
                cols = getattr(hdu, "columns", None)
                if cols is not None:
                    names = [c.name for c in cols]
                    if _find_col(names, ("WAVE", "WAVELENGTH", "LAMBDA", "LAM", "WAV")) and \
                            _find_col(names, ("FLUX", "FX", "SPEC", "COUNTS", "F")):
                        return True
                    continue
                n = int(hdr.get("NAXIS", 0))
                if n == 1:
                    return True
                if n == 3 and int(hdr.get("NAXIS2", 0)) in (2, 3, 4):
                    return True
    except (OSError, ValueError):
        return False
    return False


def from_arrays(*arrays, title: str = "", err=None, sky=None) -> SpecData:
    """``(flux)``, ``(wave, flux)`` or ``(wave, flux, err)``; 2-D arrays are one order per row."""
    arrays = [np.asarray(a, dtype=np.float64) for a in arrays]
    if len(arrays) == 1:
        flux = arrays[0]
        wave = np.broadcast_to(np.arange(flux.shape[-1], dtype=np.float64), flux.shape)
    elif len(arrays) in (2, 3):
        wave, flux = arrays[0], arrays[1]
        if len(arrays) == 3:
            err = arrays[2]
    else:
        raise ValueError("expected flux, (wave, flux) or (wave, flux, err)")
    if wave.shape != flux.shape:
        wave = np.broadcast_to(wave, flux.shape)
    if flux.ndim == 1:
        orders = [make_order(wave, flux, err, sky, label=title or "spectrum")]
    else:
        e = None if err is None else np.broadcast_to(np.asarray(err, dtype=np.float64), flux.shape)
        s = None if sky is None else np.broadcast_to(np.asarray(sky, dtype=np.float64), flux.shape)
        orders = [make_order(wave[i], flux[i], None if e is None else e[i], None if s is None else s[i],
                             label=f"row {i}") for i in range(flux.shape[0])]
    return SpecData(orders, title=title, kind="arrays")


def load_spectrum(src, err=None, column: str | None = None, title: str | None = None) -> SpecData:
    """Anything the viewer accepts -> :class:`SpecData` (path, ``SpecData``, ``Order``, arrays or tuple)."""
    if isinstance(src, SpecData):
        sd = src
    elif isinstance(src, Order):
        sd = SpecData([src], title=src.label)
    elif isinstance(src, (str, os.PathLike)):
        p = Path(src)
        sd = load_fits(p, err_path=err if isinstance(err, (str, os.PathLike)) else None, column=column)
    elif isinstance(src, (tuple, list)) and src and not np.isscalar(src[0]):
        sd = from_arrays(*src, err=None if isinstance(err, (str, os.PathLike)) else err)
    else:
        sd = from_arrays(src, err=None if isinstance(err, (str, os.PathLike)) else err)
    if title:
        sd.title = title
    return sd


# ------------------------------------------------------------------ numerics
def smooth(y: np.ndarray, width: int) -> np.ndarray:
    """IDL ``smooth(y, width, /NAN)``: centred boxcar ignoring NaNs; the ``width//2`` edge pixels unchanged."""
    y = np.asarray(y, dtype=np.float64)
    width = int(width)
    if width < 2 or y.size < width:
        return y.copy()
    if width % 2 == 0:
        width += 1
    good = np.isfinite(y)
    k = np.ones(width)
    s = np.convolve(np.where(good, y, 0.0), k, mode="same")
    c = np.convolve(good.astype(float), k, mode="same")
    out = y.copy()
    h = width // 2
    with np.errstate(invalid="ignore", divide="ignore"):
        mid = s[h:-h] / c[h:-h]
    out[h:-h] = np.where(c[h:-h] > 0, mid, np.nan)
    return out


def data_span(order: Order) -> tuple[float, float]:
    """Wavelength range of the pixels with finite, non-zero flux (FIREHOSE pads unfilled pixels with 0,
    e.g. objstruct ``FLUX`` outside the telluric-corrected range); the whole order if none."""
    nz = np.flatnonzero(np.isfinite(order.flux) & (np.abs(order.flux) > 1e-29))
    if nz.size < 2:
        return order.xrange
    return float(order.wave[nz[0]]), float(order.wave[nz[-1]])


def visible_slice(wave: np.ndarray, x0: float, x1: float) -> slice:
    """Index range of ``wave`` (ascending) covering [x0, x1] plus one pixel either side."""
    i0 = int(np.searchsorted(wave, x0, side="left")) - 1
    i1 = int(np.searchsorted(wave, x1, side="right")) + 1
    return slice(max(i0, 0), min(i1, wave.size))


def decimate(x: np.ndarray, y: np.ndarray, npix: int) -> tuple[np.ndarray, np.ndarray]:
    """Min/max decimation to about ``2*npix`` points when ``len(x) > 4*npix`` (keeps spikes visible)."""
    n = x.size
    if npix <= 0 or n <= 4 * npix:
        return x, y
    bs = int(np.ceil(n / npix))
    nb = n // bs
    m = nb * bs
    yb = y[:m].reshape(nb, bs)
    finite = np.isfinite(yb)
    allbad = ~finite.any(axis=1)
    imin = np.argmin(np.where(finite, yb, np.inf), axis=1)
    imax = np.argmax(np.where(finite, yb, -np.inf), axis=1)
    lo = np.minimum(imin, imax)
    hi = np.maximum(imin, imax)
    base = np.arange(nb) * bs
    idx = np.empty(2 * nb, dtype=np.int64)
    idx[0::2] = base + lo
    idx[1::2] = base + hi
    yo = y[idx].copy()
    yo[np.repeat(allbad, 2)] = np.nan
    xo = x[idx]
    if m < n:      # tail
        xo = np.concatenate([xo, x[m:]])
        yo = np.concatenate([yo, y[m:]])
    return xo, yo


def robust_limits(y: np.ndarray, lo: float = 0.5, hi: float = 99.5, pad: float = 0.05,
                  err: np.ndarray | None = None, errcut: float = 5.0) -> tuple[float, float] | None:
    """y-range from the ``lo``-``hi`` percentiles of the finite values, padded by ``pad`` of the span.

    With ``err``, pixels whose error exceeds ``errcut`` x the median error (order edges, telluric
    gaps) are left out first, unless that would leave fewer than 20 pixels.
    """
    y = np.asarray(y, dtype=np.float64)
    if err is not None and err.shape == y.shape:
        e = np.asarray(err, dtype=np.float64)
        ok = np.isfinite(e) & np.isfinite(y)
        if ok.sum() > 20:
            med = np.median(e[ok])
            keep = ok & (e <= errcut * med)
            if keep.sum() > 20:
                y = y[keep]
    y = y[np.isfinite(y)]
    if y.size == 0:
        return None
    a, b = np.percentile(y, [lo, hi]) if y.size > 20 else (y.min(), y.max())
    if b <= a:
        d = abs(a) * 0.1 or 1.0
        return float(a - d), float(b + d)
    d = (b - a) * pad
    return float(a - d), float(b + d)


def iterstat(y: np.ndarray, sigrej: float = 4.0, maxiter: int = 10) -> tuple[float, float, float, int]:
    """Port of the idlutils ``djs_iterstat`` idea (no idlutils import): iterative ``sigrej`` clipping about
    the median. Returns (mean, median, sigma, n kept)."""
    y = np.asarray(y, dtype=np.float64)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return np.nan, np.nan, np.nan, 0
    keep = np.ones(y.size, bool)
    for _ in range(maxiter):
        med = np.median(y[keep])
        sig = np.std(y[keep], ddof=1) if keep.sum() > 1 else 0.0
        new = np.abs(y - med) <= sigrej * sig if sig > 0 else keep
        if np.array_equal(new, keep):
            break
        keep = new
    yk = y[keep]
    return float(yk.mean()), float(np.median(yk)), float(yk.std(ddof=1)) if yk.size > 1 else 0.0, int(yk.size)


def redshift_from(obs: float, rest: float) -> float:
    return obs / rest - 1.0


def velocity(obs: float, rest: float, z: float) -> float:
    """Velocity (km/s) of wavelength ``obs`` relative to line ``rest`` at redshift ``z``:
    ``c (obs / (rest (1+z)) - 1)``."""
    return C_KMS * (obs / (rest * (1.0 + z)) - 1.0)


def nearest_pixel(order: Order, x: float) -> int | None:
    """Index into ``order.wave`` of the pixel nearest to ``x`` (None outside the order)."""
    w = order.wave
    if w.size == 0 or x < w[0] - (w[-1] - w[0]) * 0.01 or x > w[-1] + (w[-1] - w[0]) * 0.01:
        return None
    i = int(np.clip(np.searchsorted(w, x), 1, w.size - 1)) if w.size > 1 else 0
    if w.size > 1 and abs(w[i - 1] - x) <= abs(w[i] - x):
        i -= 1
    return i
