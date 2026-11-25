"""FIRE raw-file and reduction-product naming conventions.

Ports of:
    Utils/fire_get_fitnum.pro        (fire_get_fitnum)
    Utils/list_to_names.pro          (list_to_names)
    Utils/names_to_list.pro          (names_to_list)
    Utils/fire_nums_to_filenames.pro (fire_nums_to_filenames)
    Utils/fire_range_from_name.pro   (fire_range_from_name)
    Utils/fire_get_file_names.pro    (fire_get_file_names)
    Utils/is_fits.pro, is_empty.pro

Raw frames are named ``fire_NNNN.fits`` (4-digit, zero padded). In
``firestrct``, lists of frames (arcs, flats, tellurics, ...) are stored as
``;``-separated file numbers, e.g. ``"0019;0020;0021"``.

Deviation from IDL: ``product_filename`` does not create directories as a side
effect. The product writers create them.
"""
from __future__ import annotations

import os
import re
from collections.abc import Sequence
from enum import Enum

DEFAULT_RAWPATH = "../Raw/"


def is_empty(s) -> bool:
    """True for None, or a string of only whitespace (IDL ``is_empty``)."""
    return s is None or (isinstance(s, str) and s.strip() == "")


def is_fits(name: str, gz: bool = False) -> bool:
    """IDL ``is_fits``: name matches ``*.fits`` (or ``*.fits.gz`` with gz=True), case-insensitive."""
    if not isinstance(name, str):
        return False
    return name.strip().lower().endswith(".fits.gz" if gz else ".fits")


def fitnum(path: str) -> str:
    """File number string of a FIRE file: ``/a/b/fire_0063.fits`` -> ``'0063'``.

    Returns the second ``_``-separated token of the basename before the first
    ``.``, exactly as IDL ``fire_get_fitnum``. Returns ``'-1'`` for empty input.
    """
    if is_empty(path):
        return "-1"
    base = path.strip().split("/")[-1].split(".")[0]
    parts = [p for p in base.split("_") if p]
    return parts[1] if len(parts) > 1 else "-1"


def nums_to_filenames(nums, path: str | None = None, nopath: bool = False) -> list[str]:
    """``[63, 64]`` -> ``['../Raw/fire_0063.fits', '../Raw/fire_0064.fits']``."""
    if nopath:
        prefix = ""
    elif not path:  # IDL keyword_set: '' counts as unset
        prefix = DEFAULT_RAWPATH
    else:
        prefix = path
    if isinstance(nums, (int, str)):
        nums = [nums]
    return [f"{prefix}fire_{int(n):04d}.fits" for n in nums]


def list_to_names(value: str, path: str | None = None, nopath: bool = False) -> list[str]:
    """Expand a firestrct file list (``'0063;0064'``) into raw file names.

    A value that is already a FITS file name is returned as a one-element list
    (with ``path`` prepended if given). An empty value returns ``[]``.
    """
    if is_empty(value):
        return []
    value = value.strip()
    if is_fits(value):
        return [(path or "") + value]
    nums = [s for s in value.split(";") if s.strip()]
    return nums_to_filenames([int(n) for n in nums], path=path, nopath=nopath)


def names_to_list(files: Sequence[str] | str) -> str:
    """``['fire_0063.fits', 'fire_0064.fits']`` -> ``'0063;0064'``."""
    if isinstance(files, str):
        files = [files]
    return ";".join(fitnum(f) for f in files)


def range_from_name(name: str) -> tuple[int, int]:
    """File-number range encoded in a product name.

    ``Flat/Pixflat_0019to0023.fits`` -> ``(19, 23)``;
    ``Flat/Illumflat_0.60_0040.fits`` -> ``(40, 40)``.
    """
    tokens = [t for t in re.split(r"[_.]", name) if t]
    token = tokens[-2]
    if "to" in token:
        lo, hi = token.split("to")
        return int(lo), int(hi)
    return int(token), int(token)


class Product(Enum):
    """Reduction products whose names derive from raw file numbers (fire_get_file_names)."""
    PIXFLAT = ("Flat/Pixflat_", ".fits")
    ORDERS = ("Flat/Orders_", ".fits")
    ILLUMFLAT = ("Flat/Illumflat_", ".fits")      # + slit width, see product_filename
    PIXIMG = ("Flat/piximg_flats_", ".fits")
    ORDR_STR = ("Flat/OStr_fire_", ".fits")
    ARC = ("Arcs/Arc", ".fits")
    ARCIMG = ("Arcs/ArcImg", ".fits.gz")
    ARC1D_QA = ("Arcs/Arc1d_qa", ".fits.ps.gz")
    ARC2D = ("Arcs/Arc2d", ".fits")
    ARC_SOL = ("Arcs/Arc_sol_", ".fits")
    ECHEXT = ("Final/f", ".fits")
    OBJSTR = ("Object/Obj_", ".fits")


def product_filename(product: Product, files: Sequence[str], slit_width: float | None = None) -> str:
    """Name of a reduction product built from raw ``files`` (IDL ``fire_get_file_names``).

    The number range uses the zero-padded file-number strings of the min and
    max frame, as IDL did, e.g. ``Flat/Pixflat_0019to0023.fits``. For
    ``ILLUMFLAT``, ``slit_width`` (arcsec, from the first flat's ``SLIT``
    header card) is inserted as ``F4.2``: ``Flat/Illumflat_0.60_0019to0023.fits``.
    """
    nums = [fitnum(f) for f in files if not is_empty(f)]
    if not nums:
        raise ValueError("no input files to derive a product name from")
    lo = min(nums, key=int)
    hi = max(nums, key=int)
    prefix, suffix = product.value
    if product is Product.ILLUMFLAT:
        if slit_width is None:
            raise ValueError("ILLUMFLAT names need the slit width")
        prefix += f"{slit_width:4.2f}_"
    rng = lo if int(lo) == int(hi) else f"{lo}to{hi}"
    return f"{prefix}{rng}{suffix}"


def join_path(directory: str, name: str) -> str:
    """Join like IDL string concatenation of a directory ending in '/', tolerating a missing '/'."""
    if not directory:
        return name
    return directory if not name else os.path.join(directory, name)
