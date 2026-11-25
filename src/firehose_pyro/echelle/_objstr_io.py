"""Thin adapter from the extraction stage to :mod:`firehose_pyro.echelle.objstruct` (``Obj_####.fits``).

The object structure is the structured array of ``objstruct`` (``OBJ_DTYPE``,
one row per (object, order)). :class:`ObjRow` is a mutable per-row view used by
the local-sky code.
"""
from __future__ import annotations

import numpy as np

from firehose_pyro.echelle import objstruct


class ObjRow:
    """Mutable view of one row (``row['XPOS']`` is a view for vector columns)."""

    def __init__(self, table: np.ndarray, index: int):
        self._t, self._i = table, index

    def __getitem__(self, name):
        return self._t[name][self._i]

    def __setitem__(self, name, value):
        self._t[name][self._i] = value


def read_objstr(path) -> np.ndarray:
    """Read ``Obj_####.fits`` (``objstruct.read``) and return the structured array."""
    return objstruct.read(path)[0]


def write_objstr(table: np.ndarray, path, header=None, overwrite: bool = True) -> None:
    """Write ``Obj_####.fits`` in the IDL ``mwrfits`` layout (``objstruct.write``)."""
    objstruct.write(path, table, header=header, overwrite=overwrite)
