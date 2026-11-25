"""The ``firestrct`` observation table: one record per raw exposure.

Ports of:
    Utils/firestrct__define.pro          (field definitions)
    Utils/firestrct_set_defaults.pro     (defaults)
    Utils/firestrct_fix_empty_strings.pro
    Utils/fire_get.pro, fire_set.pro, fire_getset_alter_keys.pro
    Utils/fire_get_scis.pro / fire_get_tells.pro / fire_get_skies.pro
    Utils/firestrct_fill_filenames.pro
and the ``mwrfits``/``mrdfits`` file format the IDL GUI used to save and load it.

Python conventions (deviations from IDL, all deliberate):
* Strings are stored stripped; ``''`` means empty. IDL stored ``' '`` (single
  space) to dodge an mrdfits bug, and ``write_firestrct`` restores that on disk.
* ``FireRecord.get`` returns native types. IDL ``fire_get`` returned every
  value through ``strtrim``, i.e. as a string.
* The header is kept as an ``astropy.io.fits.Header`` (IDL: ``strarr(500)``).
"""
from __future__ import annotations

import copy
import fnmatch
import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass, field, fields

import numpy as np
from astropy.io import fits

from firehose_pyro.io import headers as H
from firehose_pyro.io.naming import (
    DEFAULT_RAWPATH,
    Product,
    is_empty,
    is_fits,
    list_to_names,
    names_to_list,
    product_filename,
)

log = logging.getLogger(__name__)

NHDR = 500  # header cards stored per record, as in IDL strarr(500)


@dataclass
class FireRecord:
    """One raw exposure. Field order and names match ``firestrct__define.pro``."""

    use: int = 1
    rawpath: str = ""
    fitsfile: str = ""
    hdr: fits.Header | None = None
    exptype: str = ""
    object: str = ""
    airmass: float = -1.0
    slit: str = ""
    exptime: float = 0.0
    jd: float = 0.0              # REDUCED Julian date (JD - 2400000)
    ra_deg: float = 999.0
    dec_deg: float = 999.0
    obj_id: int = -1
    # calibration file names
    illumflatfile: str = ""
    pixflatfile: str = ""
    piximgfile: str = ""
    orderfile: str = ""
    ordr_str_file: str = ""
    # science-object arc files
    oh_cal: int = 0              # 1: wavelength-calibrate on OH sky lines; 0: ThAr
    arcfits: str = ""
    arcfile: str = ""
    arcimgfits: str = ""
    arc1dgz: str = ""
    arc2d: str = ""
    arc_sol: str = ""
    echextfile: str = ""
    objstrfile: str = ""
    skymodfile: str = ""
    # instrument / wavelength calibration lists (';'-separated file numbers)
    num_arcs: int = 0
    arcs: str = ""
    num_flats: int = 0
    flats: str = ""
    num_illums: int = 0
    illums: str = ""
    posslit: str = ""
    run: str = ""
    # telluric information
    tellname: str = ""
    num_tfiles: int = 0
    tfiles: str = ""
    num_tarcs: int = 0
    tarcs: str = ""
    num_tflats: int = 0
    tflats: str = ""
    tbmags: str = "NaN"
    tvmags: str = "NaN"
    # telluric arc files
    tarcfits: str = ""
    tarcimgfits: str = ""
    tarc1dgz: str = ""
    tarc2d: str = ""
    tarc_sol: str = ""
    techextfile: str = ""
    tobjstrfile: str = ""
    objtracefile: str = ""
    comments: str = ""
    magcat_comments: str = ""
    warning: str = ""
    # columns found in a legacy file that this version doesn't define (kept on round trip)
    extra: dict = field(default_factory=dict, repr=False, compare=False)

    # ------------------------------------------------------------------ helpers
    def copy(self) -> FireRecord:
        return copy.deepcopy(self)

    def append_warning(self, msg: str) -> None:
        """IDL ``fire_append_warning``: ';'-join warnings."""
        if is_empty(msg):
            return
        self.warning = msg.strip() if is_empty(self.warning) else f"{self.warning.strip()};{msg.strip()}"

    def header(self) -> fits.Header | None:
        """Stored header; if none is stored, read it from the raw file (not stored)."""
        if self.hdr is not None:
            return self.hdr
        path = os.path.join(self.get("rawpath"), self.fitsfile)
        return H.read_header(path) if os.path.exists(path) else None

    # ---------------------------------------------------------------- fire_get
    def get(self, name: str, *, std: int = 0, oh: bool = False, thar: bool = False,
            wavecalfile: bool = False, onearc: bool = False,
            donotcalc: bool = False, donotset: bool = False):
        """Value of a field, computing and storing defaults the way IDL ``fire_get`` did.

        * List fields (``arcs, flats, illums, tfiles, tarcs, tflats``) return a
          list of raw file paths (rawpath prepended).
        * ``std=N`` (1-based) switches science fields to their telluric
          counterparts (``fitsfile``→``tfiles[N-1]``, ``arcfits``→``tarcfits``, ...).
        * ``wavecalfile=True`` with ``oh``/``thar`` returns the frame(s) the
          wavelength solution is built from: the science frame itself (OH) or
          its arc(s) (ThAr).
        * Header fields (``exptype, object, airmass, slit, exptime, jd, ra_deg,
          dec_deg, fitsfile``) still at their defaults are read from the header.
        * Product file names (``pixflatfile, orderfile, arcfits, objstrfile, ...``)
          that are not yet set are derived from the frame numbers.

        Computed values are stored on the record unless ``donotcalc``/``donotset``.
        """
        name = name.lower()
        if wavecalfile:
            if oh:
                name = "fitsfile"
            elif thar:
                name = "arcs"
            else:
                raise ValueError("wavecalfile=True needs oh=True or thar=True")
        if std:
            name = _STD_SWAP.get(name, name)

        val = getattr(self, name)

        if name in LIST_FIELDS:
            val = list_to_names(val, path=self.get("rawpath") or None)
            if name == "tfiles" and std:
                if std > len(val):
                    raise IndexError(f"std={std} exceeds the {len(val)} telluric files")
                val = val[std - 1]
            elif name in ("arcs", "tarcs") and onearc:
                val = val[:1]
        if donotcalc:
            return val

        new = _UNSET
        if name in _HEADER_FIELDS:
            new = self._from_header(name, val)
        elif name in _PRODUCT_FIELDS:
            new = self._derived_filename(name, val, std=std, oh=oh, thar=thar, onearc=onearc)
            if name in ("techextfile", "tobjstrfile") or (std and name in ("echextfile", "objstrfile")):
                donotset = True
        elif name == "rawpath" and is_empty(val):
            if os.path.isdir(DEFAULT_RAWPATH):
                new = DEFAULT_RAWPATH

        if new is not _UNSET:
            if not donotset:
                self.set(name, new)
            val = new
        return val

    def _from_header(self, name: str, old):
        """IDL ``grab_header_info``: read a default-valued field from the header."""
        unset = {
            "fitsfile": not is_fits(old), "exptype": is_empty(old), "object": is_empty(old),
            "airmass": old == -1.0, "slit": is_empty(old), "exptime": old == 0.0,
            "jd": old == 0.0, "ra_deg": old == 999.0, "dec_deg": old == 999.0,
        }[name]
        if not unset:
            return _UNSET
        hdr = self.header()
        if hdr is None:
            return _UNSET
        if name == "jd":
            return H.header_jd(hdr, reduced=True)
        card = {"fitsfile": "FILE", "ra_deg": "RA", "dec_deg": "DEC"}.get(name, name.upper())
        v = H.sxpar(hdr, card)
        if name == "fitsfile" and not isinstance(v, str):
            return _UNSET
        if name in ("ra_deg", "dec_deg"):
            return H.coord_degrees(v, hours=False) if v != 0 else 0.0
        return v

    def _derived_filename(self, name: str, old, *, std, oh, thar, onearc):
        """IDL ``grab_file_name`` + ``fire_get_file_names``."""
        if is_fits(old) or is_fits(old, gz=True):
            return _UNSET
        product = _PRODUCT_FIELDS[name]
        if name == "illumflatfile":
            files = self.get("illums")
        elif name in ("pixflatfile", "piximgfile", "orderfile", "ordr_str_file"):
            files = self.get("flats")
        elif name in ("arcfits", "arcimgfits", "tarcfits", "tarcimgfits"):
            files = self.get("x", wavecalfile=True, oh=oh, thar=thar, std=std, onearc=onearc)
        elif name in ("echextfile", "objstrfile"):
            files = self.get("fitsfile", std=std)
        else:  # techextfile, tobjstrfile
            files = self.get("tfiles", std=std)
        if isinstance(files, str):
            files = [files]
        files = [f for f in files if not is_empty(f)]
        if not files:
            log.warning("fire_get: cannot derive %s for %s: source frames not set", name, self.fitsfile)
            return _UNSET
        slit = None
        if product is Product.ILLUMFLAT:
            h = H.read_header(files[0])
            if h is None:
                return _UNSET
            slit = float(str(H.sxpar(h, "SLIT")).split("_")[0])
        return product_filename(product, files, slit_width=slit)

    # ---------------------------------------------------------------- fire_set
    def set(self, name: str, value, *, std: int = 0) -> None:
        """Set a field (IDL ``fire_set``). List fields accept a list of file names."""
        name = name.lower()
        if std:
            name = _STD_SWAP.get(name, name)
        if name in LIST_FIELDS and not isinstance(value, str):
            value = names_to_list(list(value)) if len(value) else ""
        setattr(self, name, _coerce(name, value))


class FireStruct:
    """Ordered collection of FireRecords (the IDL ``firestrct`` array)."""

    def __init__(self, records: list[FireRecord] | None = None):
        self.records: list[FireRecord] = list(records or [])

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterator[FireRecord]:
        return iter(self.records)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return FireStruct(self.records[i])
        return self.records[i]

    def append(self, rec: FireRecord) -> None:
        self.records.append(rec)

    def column(self, name: str) -> list:
        return [getattr(r, name) for r in self.records]

    def indices(self, exptype: str) -> list[int]:
        """Indices of records whose exptype equals ``exptype`` (case-insensitive)."""
        want = exptype.strip().upper()
        return [i for i, r in enumerate(self.records) if r.exptype.strip().upper() == want]

    def scis(self) -> list[int]:
        return self.indices("SCIENCE")

    def tells(self) -> list[int]:
        return self.indices("TELL")

    def skies(self) -> list[int]:
        return self.indices("SKY")

    def find(self, fitsfile: str) -> list[int]:
        """Indices whose fitsfile matches (shell wildcards allowed, case-sensitive like IDL strmatch)."""
        return [i for i, r in enumerate(self.records) if fnmatch.fnmatchcase(r.fitsfile.strip(), fitsfile)]

    def fill_objstr_filenames(self, must_exist: bool = False) -> None:
        """IDL ``firestrct_fill_filenames, /OBJSTRFILE``."""
        for i in self.scis():
            rec = self.records[i]
            name = rec.get("objstrfile", donotset=must_exist)
            if must_exist and os.path.isfile(name):
                rec.set("objstrfile", name)

    def write(self, path: str) -> None:
        write_firestrct(self, path)

    @classmethod
    def read(cls, path: str) -> FireStruct:
        return read_firestrct(path)


# ---------------------------------------------------------------------------
# field metadata

_UNSET = object()
FIELD_NAMES: list[str] = [f.name for f in fields(FireRecord) if f.name != "extra"]
_TYPES = {f.name: f.type for f in fields(FireRecord)}
INT_FIELDS = {n for n in FIELD_NAMES if _TYPES[n] == "int"}
FLOAT_FIELDS = {n for n in FIELD_NAMES if _TYPES[n] == "float"}
STR_FIELDS = {n for n in FIELD_NAMES if _TYPES[n] == "str"}
LIST_FIELDS = {"arcs", "flats", "illums", "tfiles", "tarcs", "tflats"}

_STD_SWAP = {"fitsfile": "tfiles", "arcs": "tarcs", "arcfits": "tarcfits", "arcimgfits": "tarcimgfits",
             "echextfile": "techextfile", "objstrfile": "tobjstrfile"}
_HEADER_FIELDS = {"fitsfile", "exptype", "object", "airmass", "slit", "exptime", "jd", "ra_deg", "dec_deg"}
_PRODUCT_FIELDS = {
    "illumflatfile": Product.ILLUMFLAT, "pixflatfile": Product.PIXFLAT, "orderfile": Product.ORDERS,
    "ordr_str_file": Product.ORDR_STR, "piximgfile": Product.PIXIMG,
    "arcfits": Product.ARC, "arcimgfits": Product.ARCIMG, "tarcfits": Product.ARC,
    "tarcimgfits": Product.ARCIMG, "echextfile": Product.ECHEXT, "objstrfile": Product.OBJSTR,
    "techextfile": Product.ECHEXT, "tobjstrfile": Product.OBJSTR,
}


def _coerce(name: str, value):
    """Convert to the field's type, as IDL does on struct assignment."""
    if name in INT_FIELDS:
        return int(float(value)) if isinstance(value, str) else int(value)
    if name in FLOAT_FIELDS:
        return float(value)
    if name in STR_FIELDS:
        if isinstance(value, (float, np.floating)):
            return "NaN" if np.isnan(value) else repr(float(value))
        return str(value).strip()
    return value


# ---------------------------------------------------------------------------
# legacy FITS I/O (mwrfits / mrdfits compatible)

def _hdr_to_cards(hdr: fits.Header | None) -> list[str]:
    cards = [] if hdr is None else [c.image for c in hdr.cards] + ["END".ljust(80)]
    if len(cards) > NHDR:
        log.warning("header has %d cards; keeping the first %d (IDL strarr(%d))", len(cards), NHDR, NHDR)
        cards = cards[: NHDR - 1] + ["END".ljust(80)]
    return cards + [""] * (NHDR - len(cards))


def _cards_to_hdr(cards) -> fits.Header | None:
    lines = []
    for c in cards:
        c = c.decode("ascii", "replace") if isinstance(c, bytes) else str(c)
        if c.strip() == "":
            continue
        lines.append(c.ljust(80)[:80])
        if c.startswith("END") and c[3:].strip() == "":
            break
    if not lines:
        return None
    if not lines[-1].startswith("END"):
        lines.append("END".ljust(80))
    return fits.Header.fromstring("".join(lines))


def write_firestrct(fs: FireStruct, path: str) -> None:
    """Write in the layout IDL ``mwrfits, fire, file, /create`` produced (readable by IDL xmrdfits)."""
    n = len(fs)
    cols = []
    for name in FIELD_NAMES:
        vals = fs.column(name)
        if name == "hdr":
            arr = np.array([_hdr_to_cards(h) for h in vals], dtype="S80").reshape(n, NHDR)
            cols.append(fits.Column(name="HDR", format=f"{80 * NHDR}A", dim=f"(80,{NHDR})", array=arr))
        elif name in INT_FIELDS:
            cols.append(fits.Column(name=name.upper(), format="I", array=np.array(vals, dtype=np.int16)))
        elif name in FLOAT_FIELDS:
            cols.append(fits.Column(name=name.upper(), format="D", array=np.array(vals, dtype=np.float64)))
        else:
            strs = [(v if not is_empty(v) else " ") for v in vals]  # firestrct_fix_empty_strings
            width = max(1, *(len(s) for s in strs)) if strs else 1
            cols.append(fits.Column(name=name.upper(), format=f"{width}A", array=np.array(strs, dtype=f"S{width}")))
    extra_names = sorted({k for r in fs for k in r.extra})
    for k in extra_names:
        vals = [r.extra.get(k) for r in fs]
        cols.append(fits.Column(name=k.upper(), format=_fits_format(vals), array=np.array(vals)))
    hdu = fits.BinTableHDU.from_columns(cols)
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)


def _fits_format(vals) -> str:
    a = np.array(vals)
    if a.dtype.kind in "iu":
        return "K"
    if a.dtype.kind == "f":
        return "D"
    width = max(1, *(len(str(v)) for v in vals))
    return f"{width}A"


def read_firestrct(path: str) -> FireStruct:
    """Read a firestrct.fits written by IDL FIREHOSE (or by ``write_firestrct``).

    Fields missing from the file get defaults. Unknown columns are kept in
    ``record.extra`` and written back unchanged.
    """
    with fits.open(path, memmap=False) as hdul:
        data = hdul[1].data
        names = {c.lower(): c for c in data.columns.names}
        recs = []
        for row in data:
            rec = FireRecord()
            for lname, col in names.items():
                v = row[col]
                if lname == "hdr":
                    rec.hdr = _cards_to_hdr(np.atleast_1d(v))
                elif lname in INT_FIELDS or lname in FLOAT_FIELDS or lname in STR_FIELDS:
                    if isinstance(v, bytes):
                        v = v.decode("ascii", "replace")
                    setattr(rec, lname, _coerce(lname, v))
                else:
                    rec.extra[lname] = v.item() if hasattr(v, "item") else v
            recs.append(rec)
    return FireStruct(recs)
