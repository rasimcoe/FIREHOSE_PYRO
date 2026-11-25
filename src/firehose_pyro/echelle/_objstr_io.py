"""Reader/writer for the IDL object structure files ``Object/Obj_####.fits`` (extraction stage, private).

The structure is ``Extract/objstrct__define.pro`` (``objstrct``) plus the tags
that ``fire_findobj`` appends with ``struct_addtags`` (OBJID ... HAND_FWHM). The
column layout below is exactly what ``mwrfits`` wrote for the Jan 2019
reduction. This module is deliberately self-contained so the coordinator can
merge it with the findobj stage's ``echelle/objstruct.py``.

In memory an object structure is an :class:`ObjTable`: an ordered dict of
column name -> numpy array with one row per (object, order); array columns are
``(nrow, n)``. :meth:`ObjTable.row` gives a mutable per-row view.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
from astropy.io import fits

# (name, FITS TFORM) in mwrfits order; 'A' columns get their width from the data.
OBJSTRCT_COLUMNS = [
    ("FIELD", "A"), ("ORDER", "J"), ("OBJ_ID", "A"), ("FLG_ANLY", "I"), ("EXP", "D"), ("XCEN", "J"),
    ("YCEN", "E"), ("SKYRMS", "E"), ("SPATIAL_FWHM", "E"), ("TRACE", "2048E"), ("FIN_TRC", "2048E"),
    ("FLG_APER", "I"), ("APER", "2E"), ("GAUSS_SIG", "D"), ("NROW", "J"), ("BOX_FWHM", "5E"),
    ("BOX_WV", "3000D"), ("BOX_FX", "3000E"), ("BOX_VAR", "3000E"), ("FLG_SKY", "I"), ("SKY", "3000E"),
    ("SKY_CTS", "3000E"), ("SKY_WV", "3000D"), ("SKYSHIFT", "D"), ("FLG_OPTIMAL", "I"), ("NPIX", "J"),
    ("WAVE", "3000D"), ("FX", "3000E"), ("VAR", "3000E"), ("NOVAR", "3000E"), ("FLG_FLUX", "I"),
    ("FLUX", "3000E"), ("SIG", "3000E"), ("NOSIG", "3000E"), ("DATE", "D"), ("IMG_FIL", "A"), ("ARC_FIL", "A"),
    ("UT", "A"), ("OBJID", "J"), ("SLITID", "J"), ("XFRACPOS", "E"), ("PEAKFLUX", "E"), ("MASKWIDTH", "E"),
    ("FWHM", "E"), ("FLX_SHFT_WAV", "E"), ("FLX_SHFT_SPA", "E"), ("FWHMFIT", "2048E"), ("XPOS", "2048E"),
    ("YPOS", "2048E"), ("HAND_AP", "J"), ("HAND_X", "E"), ("HAND_Y", "E"), ("HAND_MINX", "E"),
    ("HAND_MAXX", "E"), ("HAND_FWHM", "E"),
]
_DTYPES = {"J": np.int32, "I": np.int16, "D": np.float64, "E": np.float32}
_STRUCTURAL = {"SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "EXTEND", "XTENSION", "PCOUNT", "GCOUNT",
               "TFIELDS", "END"}


class ObjRow:
    """Mutable view of one row of an :class:`ObjTable` (``row['XPOS']`` is a view for array columns)."""

    def __init__(self, table: ObjTable, index: int):
        self._t, self._i = table, index

    def __getitem__(self, name):
        return self._t[name][self._i]

    def __setitem__(self, name, value):
        self._t[name][self._i] = value


class ObjTable(OrderedDict):
    """Object structure: column name -> numpy array (first axis = row)."""

    @property
    def nrow(self) -> int:
        return len(next(iter(self.values())))

    def row(self, i: int) -> ObjRow:
        return ObjRow(self, i)

    def copy(self) -> ObjTable:
        return ObjTable((k, v.copy()) for k, v in self.items())


def read_objstr(path) -> ObjTable:
    """Read ``Obj_####.fits`` (ext 1) into an :class:`ObjTable` (native byte order, copies)."""
    with fits.open(path) as h:
        data = h[1].data
        out = ObjTable()
        for name in data.columns.names:
            col = np.asarray(data[name])
            if col.dtype.kind in "SU":
                out[name.upper()] = np.char.rstrip(col.astype(str))
            else:
                out[name.upper()] = col.astype(col.dtype.newbyteorder("=")).copy()
        return out


def write_objstr(table: ObjTable, path, header: fits.Header | None = None, overwrite: bool = True) -> None:
    """Write an :class:`ObjTable` as ``mwrfits`` does: dummy primary, binary table with ``header`` cards.

    Columns follow :data:`OBJSTRCT_COLUMNS` order (extra columns appended).
    """
    fmts = dict(OBJSTRCT_COLUMNS)
    names = [n for n, _ in OBJSTRCT_COLUMNS if n in table] + [n for n in table if n not in fmts]
    cols = []
    for name in names:
        arr = np.asarray(table[name])
        fmt = fmts.get(name)
        if arr.dtype.kind in "SU" or fmt == "A":
            s = np.array([str(v) if str(v) != "" else " " for v in arr])
            width = max(1, max(len(v) for v in s))
            cols.append(fits.Column(name=name, format=f"{width}A", array=s))
            continue
        if fmt is None:
            code = {np.dtype(np.int32): "J", np.dtype(np.int16): "I", np.dtype(np.float32): "E"}.get(arr.dtype, "D")
            fmt = (f"{arr.shape[1]}{code}" if arr.ndim == 2 else code)
        base = fmt.lstrip("0123456789")
        cols.append(fits.Column(name=name, format=fmt, array=arr.astype(_DTYPES[base])))
    hdu = fits.BinTableHDU.from_columns(cols)
    if header is not None:
        for card in header.cards:
            if card.keyword in _STRUCTURAL or card.keyword.startswith(("NAXIS", "TTYPE", "TFORM", "TDIM")):
                continue
            hdu.header.append(card, end=True)
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=overwrite)
