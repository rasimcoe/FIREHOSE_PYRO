"""FIRE echelle object structure (``Object/Obj_####.fits``): layout, constructor and FITS I/O.

Port of ``Extract/objstrct__define.pro`` (the FIRE ``{objstrct}``, forced by
``Extract/use_fire_objstrct``) plus the tags that ``fire_findobj`` appends from
xidl ``long_obj_create`` (in ``Spec/Longslit/pro/Extract/long_objfind.pro``) with
``struct_addtags``. One row per (object, order); ``fire_findobj`` fills
``ORDER`` (order *index* 0..20, physical order ``31 - ORDER``), ``OBJ_ID``
(``'a'``, ``'b'``, ...), ``XCEN``/``YCEN``, ``APER``, ``TRACE`` and the
``long_obj_create`` tags; ``fire_echextobj`` fills the rest and rewrites
``OBJID``, ``SLITID`` (= physical order), ``FWHM``, ``MASKWIDTH``, ``APER``.

Layout of the 55 columns as written by IDL ``mwrfits`` for the Jan 2019 run (the
``long_obj_create`` that ran had ``HAND_MINX``/``HAND_MAXX`` but not the newer
``HAND_SUB``). Strings are written with the width of the longest value (IDL's
blank ``' '`` gives ``1A``).

Axis order: vector columns are per row, e.g. ``TRACE[irow, iy]`` is the spatial
column of the trace at detector row ``iy`` (IDL ``trace[iy]``).

This module is deliberately self-contained (numpy + astropy only) so the
extraction stage can share it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

NTRACE = 2048      # fltarr(2048) for TRACE / FIN_TRC
NSPEC = 3000       # fltarr(3000) for the 1-D spectra

# (name, numpy dtype, vector length or 0 for scalar); 'U' = string. Order = objstrct__define.pro.
OBJSTRCT_COLUMNS: list[tuple[str, str, int]] = [
    ("FIELD", "U", 0), ("ORDER", "i4", 0), ("OBJ_ID", "U", 0), ("FLG_ANLY", "i2", 0), ("EXP", "f8", 0),
    ("XCEN", "i4", 0), ("YCEN", "f4", 0), ("SKYRMS", "f4", 0), ("SPATIAL_FWHM", "f4", 0),
    ("TRACE", "f4", NTRACE), ("FIN_TRC", "f4", NTRACE), ("FLG_APER", "i2", 0), ("APER", "f4", 2),
    ("GAUSS_SIG", "f8", 0), ("NROW", "i4", 0), ("BOX_FWHM", "f4", 5), ("BOX_WV", "f8", NSPEC),
    ("BOX_FX", "f4", NSPEC), ("BOX_VAR", "f4", NSPEC), ("FLG_SKY", "i2", 0), ("SKY", "f4", NSPEC),
    ("SKY_CTS", "f4", NSPEC), ("SKY_WV", "f8", NSPEC), ("SKYSHIFT", "f8", 0), ("FLG_OPTIMAL", "i2", 0),
    ("NPIX", "i4", 0), ("WAVE", "f8", NSPEC), ("FX", "f4", NSPEC), ("VAR", "f4", NSPEC), ("NOVAR", "f4", NSPEC),
    ("FLG_FLUX", "i2", 0), ("FLUX", "f4", NSPEC), ("SIG", "f4", NSPEC), ("NOSIG", "f4", NSPEC),
    ("DATE", "f8", 0), ("IMG_FIL", "U", 0), ("ARC_FIL", "U", 0), ("UT", "U", 0),
]


def long_obj_columns(ny: int = NTRACE, hand_sub: bool = False) -> list[tuple[str, str, int]]:
    """Tags of xidl ``long_obj_create`` (``HAND_SUB`` only in the newer xidl, not in the Jan 2019 files)."""
    cols = [("OBJID", "i4", 0), ("SLITID", "i4", 0), ("XFRACPOS", "f4", 0), ("PEAKFLUX", "f4", 0),
            ("MASKWIDTH", "f4", 0), ("FWHM", "f4", 0), ("FLX_SHFT_WAV", "f4", 0), ("FLX_SHFT_SPA", "f4", 0),
            ("FWHMFIT", "f4", ny), ("XPOS", "f4", ny), ("YPOS", "f4", ny), ("HAND_AP", "i4", 0),
            ("HAND_X", "f4", 0), ("HAND_Y", "f4", 0), ("HAND_MINX", "f4", 0), ("HAND_MAXX", "f4", 0),
            ("HAND_FWHM", "f4", 0)]
    if hand_sub:
        cols.append(("HAND_SUB", "i4", 0))
    return cols


def _dtype(cols, strlen: int = 16) -> np.dtype:
    out = []
    for name, dt, n in cols:
        dt = f"U{strlen}" if dt == "U" else dt
        out.append((name, dt, (n,)) if n else (name, dt))
    return np.dtype(out)


OBJ_DTYPE = _dtype(OBJSTRCT_COLUMNS + long_obj_columns())


def long_obj_create(nobj: int, slitid: int = 0, ny: int = NTRACE, hand_sub: bool = True) -> np.ndarray:
    """Port of xidl ``long_obj_create``: ``nobj`` zeroed rows, ``YPOS = findgen(ny)``, optional ``SLITID``."""
    arr = np.zeros(nobj, dtype=_dtype(long_obj_columns(ny, hand_sub)))
    arr["YPOS"] = np.arange(ny, dtype=np.float32)
    if slitid:
        arr["SLITID"] = slitid
    return arr


def empty(nrow: int) -> np.ndarray:
    """``replicate({objstrct} + long_obj_create tags, nrow)`` with blank strings, as ``fire_findobj`` makes it."""
    arr = np.zeros(nrow, dtype=OBJ_DTYPE)
    for name, dt, _ in OBJSTRCT_COLUMNS:
        if dt == "U":
            arr[name] = " "
    arr["YPOS"] = np.arange(NTRACE, dtype=np.float32)
    return arr


def write(path: str | Path, obj: np.ndarray, header: fits.Header | None = None, overwrite: bool = True) -> None:
    """Write like ``mwrfits, objstr, file, hdr, /create``: empty primary HDU + one binary table.

    ``header`` cards (e.g. the science header plus HISTORY) go into the table header, as IDL does.
    """
    cols = []
    for name in obj.dtype.names:
        v = obj[name]
        if v.dtype.kind == "U":
            width = max(1, max((len(s) for s in v), default=1))
            cols.append(fits.Column(name, f"{width}A", array=np.char.ljust(v.astype(str), width)))
            continue
        code = {"i2": "I", "i4": "J", "i8": "K", "f4": "E", "f8": "D", "u1": "B"}[v.dtype.str[1:]]
        n = int(np.prod(v.shape[1:])) if v.ndim > 1 else 1
        cols.append(fits.Column(name, f"{n}{code}" if n > 1 or v.ndim > 1 else code, array=v))
    tab = fits.BinTableHDU.from_columns(cols)
    if header is not None:
        for card in header.cards:
            if card.keyword in ("", "SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "EXTEND", "XTENSION",
                                "PCOUNT", "GCOUNT", "TFIELDS") or card.keyword.startswith(("TTYPE", "TFORM", "TDIM")):
                continue
            tab.header.append(card)
    fits.HDUList([fits.PrimaryHDU(), tab]).writeto(path, overwrite=overwrite)


def read(path: str | Path) -> tuple[np.ndarray, fits.Header]:
    """Read an IDL (or :func:`write`) object file into a structured array with this module's column names.

    Columns missing from the file stay zero/blank; extra columns are dropped. Strings are stripped.
    Returns ``(obj, table_header)``.
    """
    with fits.open(path, memmap=False) as h:
        d = h[1].data
        hdr = h[1].header.copy()
        names = {n.upper(): n for n in d.columns.names}
        obj = empty(len(d))
        for name in obj.dtype.names:
            if name not in names:
                continue
            v = np.asarray(d[names[name]])
            if obj.dtype[name].kind == "U":
                obj[name] = np.char.strip(v.astype(str))
            else:
                obj[name] = v.reshape(obj[name].shape)
    return obj, hdr
