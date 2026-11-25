"""Magellan telescope-operator catalogs (observing catalog, telluric list).

Ports of:
    Utils/fire_read_cat.pro      (fire_read_cat)
    Utils/fire_match_mag_cat.pro (fire_match_mag_cat)
    Utils/firemagcat__define.pro (record layout)

Catalog lines have 16 whitespace-separated fields::

    REF NAME RA DEC EPOCH PM_RA PM_DEC INSTR_ROT_OFF INSTR_ROT_MODE
    RA_GP1 DEC_GP1 EPOCH_GP1 RA_GP2 DEC_GP2 EPOCH_GP2 COMMENTS

Everything after ``#`` is ignored. Deviation from IDL: the last field
(COMMENTS) takes the *rest of the line*, so comments containing spaces are
kept whole. IDL ``read_ascii`` split on every space.
"""
from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from astropy import units as u
from astropy.coordinates import FK5, SkyCoord
from astropy.time import Time

from firehose_pyro.io.headers import calc_angle, str2deg
from firehose_pyro.paths import data_path

log = logging.getLogger(__name__)

_FIELDS = ["ref", "name", "ra", "dec", "epoch", "pm_ra", "pm_dec", "instr_rot_off", "instr_rot_mode",
           "ra_gp1", "dec_gp1", "epoch_gp1", "ra_gp2", "dec_gp2", "epoch_gp2", "comments"]
_FLOATS = {"epoch", "pm_ra", "pm_dec", "instr_rot_off", "epoch_gp1", "epoch_gp2"}


@dataclass
class CatalogEntry:
    ref: int
    name: str
    ra: str
    dec: str
    epoch: float
    pm_ra: float
    pm_dec: float
    instr_rot_off: float
    instr_rot_mode: str
    ra_gp1: str
    dec_gp1: str
    epoch_gp1: float
    ra_gp2: str
    dec_gp2: str
    epoch_gp2: float
    comments: str
    ra_deg: float = 0.0   # derived; precessed to the observing epoch if requested
    dec_deg: float = 0.0


def default_telluric_catalog() -> str:
    return str(data_path("catalog/FIRE_tellurics.cat"))


def _parse_line(line: str) -> CatalogEntry | None:
    line = line.split("#", 1)[0].strip()
    if not line:
        return None
    parts = line.split(None, len(_FIELDS) - 1)
    if len(parts) < 4:
        log.warning("skipping catalog line with too few fields: %r", line)
        return None
    vals = {}
    for i, name in enumerate(_FIELDS):
        raw = parts[i].strip() if i < len(parts) else ""
        if name == "ref":
            try:
                vals[name] = int(raw)
            except ValueError:
                vals[name] = 0
        elif name in _FLOATS:
            try:
                vals[name] = float(raw)
            except ValueError:
                vals[name] = float("nan")
        else:
            vals[name] = raw
    return CatalogEntry(**vals)


def read_catalog(catalogs: Sequence[str] | str, path: str | None = None,
                 curr_epoch: float | None = None, nodeg: bool = False) -> list[CatalogEntry]:
    """Read one or more catalogs into a single list (IDL ``fire_read_cat``).

    ``curr_epoch`` (Julian year): precess each entry from its catalog epoch,
    as IDL ``PRECESS`` (FK5) did. Missing catalogs are skipped with a warning.
    """
    if isinstance(catalogs, str):
        catalogs = [catalogs]
    out: list[CatalogEntry] = []
    for cat in catalogs:
        fname = os.path.join(path, cat) if path else cat
        if not os.path.isfile(fname):
            log.warning("catalog %s does not exist; skipping it", fname)
            continue
        with open(fname, errors="replace") as f:
            entries = [e for e in (_parse_line(ln) for ln in f) if e is not None]
        if not nodeg:
            for e in entries:
                e.ra_deg = str2deg(e.ra, hours=True)
                e.dec_deg = str2deg(e.dec)
            if curr_epoch is not None:
                _precess(entries, curr_epoch)
        out.extend(entries)
    return out


def _precess(entries: list[CatalogEntry], curr_epoch: float) -> None:
    epochs = np.array([e.epoch for e in entries])
    ra = np.array([e.ra_deg for e in entries])
    dec = np.array([e.dec_deg for e in entries])
    target = FK5(equinox=Time(curr_epoch, format="jyear"))
    for ep in np.unique(epochs[np.isfinite(epochs)]):
        sel = epochs == ep
        c = SkyCoord(ra[sel] * u.deg, dec[sel] * u.deg, frame=FK5(equinox=Time(ep, format="jyear")))
        p = c.transform_to(target)
        ra[sel], dec[sel] = p.ra.deg, p.dec.deg
    for e, r, d in zip(entries, ra, dec, strict=True):
        e.ra_deg, e.dec_deg = float(r), float(d)


@dataclass
class CatalogMatch:
    index: int        # first entry within matchcut, or -1 (IDL return value)
    min_index: int    # closest entry overall (IDL MIN_IND)
    min_angle: float  # its separation in degrees (IDL MIN_ANG)


def match_catalog(ra: float, dec: float, catalog: Sequence[CatalogEntry],
                  matchcut: float = 0.5 / 60.0) -> CatalogMatch:
    """Match a pointing to a catalog (IDL ``fire_match_mag_cat``).

    Like IDL, returns the *first* entry (in catalog order) within ``matchcut``
    degrees, not necessarily the closest one.
    """
    if not catalog:
        return CatalogMatch(-1, -1, 99999.9)
    angs = calc_angle(ra, dec, [e.ra_deg for e in catalog], [e.dec_deg for e in catalog])
    within = np.flatnonzero(angs < matchcut)
    if within.size:
        first = int(within[0])
        # IDL stopped scanning at the first match, so MIN_IND/MIN_ANG cover entries up to it
        k = int(np.argmin(angs[: first + 1]))
        return CatalogMatch(first, k, float(angs[k]))
    k = int(np.argmin(angs))
    return CatalogMatch(-1, k, float(angs[k]))
