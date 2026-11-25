"""FITS-header and astrometry helpers.

Ports of:
    Utils/fire_get_jd.pro     (fire_get_jd)
    Utils/fire_str2deg.pro    (fire_str2deg)
    Utils/fire_calc_angle.pro (fire_calc_angle) + fire_calc_vec.pro
    Utils/fire_read_mags.pro  (fire_read_mags)
    Utils/fire_mode.pro       (fire_mode)
    idlutils/astrolib sxpar semantics (missing keyword -> 0)
"""
from __future__ import annotations

import logging
import math
import warnings
from collections import Counter
from collections.abc import Iterable

import erfa
import numpy as np
from astropy.io import fits

log = logging.getLogger(__name__)

# reduced JD = JD - 2400000 (the convention firestrct.jd uses)
JD_OFFSET = 2400000.0


def sxpar(hdr: fits.Header | None, key: str):
    """Header value, or integer 0 if the keyword is missing (IDL ``sxpar``).

    Strings are returned with trailing blanks removed.
    """
    if hdr is None or key not in hdr:
        return 0
    val = hdr[key]
    return val.rstrip() if isinstance(val, str) else val


def read_header(path: str) -> fits.Header | None:
    """Primary header of a FITS file, or None if unreadable (IDL ``headfits``)."""
    try:
        with warnings.catch_warnings():
            # FIRE's acquisition software omits the final 2880-byte padding block;
            # the data are complete, so astropy's "may have been truncated" is noise.
            warnings.filterwarnings("ignore", message="File may have been truncated")
            return fits.getheader(path, 0)
    except (OSError, ValueError) as e:
        log.warning("could not read header of %s: %s", path, e)
        return None


def _juldate(y, mo, d, h, mi, s) -> float:
    """Reduced JD (JD - 2400000) of a UT calendar date (astrolib ``juldate``)."""
    djm0, djm = erfa.cal2jd(int(y), int(mo), int(d))
    return float(djm0 + djm - JD_OFFSET + (h + mi / 60.0 + s / 3600.0) / 24.0)


def header_jd(hdr: fits.Header, reduced: bool = False, modified: bool = False) -> float:
    """Julian date of an exposure (IDL ``fire_get_jd``).

    Precedence, as in IDL: ``ACQTIME`` (numeric), then ``UT-DATE`` + ``UT-TIME``,
    then ``ACQTIME1`` (``'YYYY-MM-DD-hh:mm:ss'``).

    Returns the full JD by default, the reduced JD (JD - 2400000) with
    ``reduced=True``, or MJD with ``modified=True``. Returns -1 (IDL's
    failure value) if no date is found.

    Deviation: IDL assumes a numeric ``ACQTIME`` is a full JD. PypeIt reads
    the same card as an MJD. Values below 2,400,000 are therefore taken to be
    MJD and converted. **TODO: confirm against a real FIRE header.**
    """
    acqtime = sxpar(hdr, "ACQTIME")
    utdate = sxpar(hdr, "UT-DATE")
    uttime = sxpar(hdr, "UT-TIME")
    acqtime1 = sxpar(hdr, "ACQTIME1")
    if isinstance(acqtime, float):
        jd_red = acqtime - JD_OFFSET if acqtime > JD_OFFSET else acqtime + 0.5
    elif isinstance(utdate, str) and isinstance(uttime, str):
        y, mo, d = (float(x) for x in utdate.split("-")[:3])
        h, mi, s = (float(x) for x in uttime.split(":")[:3])
        jd_red = _juldate(y, mo, d, h, mi, s)
    elif isinstance(acqtime1, str):
        parts = acqtime1.split("-")
        y, mo, d = (float(x) for x in parts[:3])
        h, mi, s = (float(x) for x in parts[3].split(":")[:3])
        jd_red = _juldate(y, mo, d, h, mi, s)
    else:
        log.warning("could not determine the Julian date from the header")
        return -1.0
    if modified:
        return jd_red - 0.5
    if reduced:
        return jd_red
    return jd_red + JD_OFFSET


def str2deg(value: str, hours: bool = False) -> float:
    """``'dd:mm:ss.s'`` (or ``'hh:mm:ss.s'`` with hours=True) -> degrees (IDL ``fire_str2deg``)."""
    parts = [float(p) for p in value.strip().split(":")]
    parts += [0.0] * (3 - len(parts))
    d, m, s = parts[:3]
    if d < 0.0 or value.strip().startswith("-"):
        out = d - m / 60.0 - s / 3600.0
    else:
        out = d + m / 60.0 + s / 3600.0
    return 15.0 * out if hours else out


def coord_degrees(value, hours: bool) -> float:
    """Header RA/DEC as degrees: numeric values pass through, sexagesimal strings are converted.

    IDL did ``double(sxpar(hdr, 'RA'))``, which only works for numeric cards.
    The string fallback is an addition. TODO: confirm which form FIRE headers use.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        v = value.strip()
        if ":" in v:
            return str2deg(v, hours=hours)
        try:
            return float(v)
        except ValueError:
            pass
    return 0.0


def calc_angle(ra1: float, dec1: float, ra2, dec2) -> np.ndarray:
    """Angular separation(s) in degrees (IDL ``fire_calc_angle``; inputs in degrees)."""
    r = math.pi / 180.0
    v1 = np.array([math.cos(dec1 * r) * math.cos(ra1 * r), math.cos(dec1 * r) * math.sin(ra1 * r),
                   math.sin(dec1 * r)])
    ra2 = np.atleast_1d(np.asarray(ra2, dtype=float)) * r
    dec2 = np.atleast_1d(np.asarray(dec2, dtype=float)) * r
    dot = v1[0] * np.cos(dec2) * np.cos(ra2) + v1[1] * np.cos(dec2) * np.sin(ra2) + v1[2] * np.sin(dec2)
    return np.degrees(np.arccos(np.minimum(dot, 1.0)))


def read_mag(comment: str, band: str) -> float:
    """Magnitude ``band`` from a catalog comment like ``'Tell;V=8.41;B=8.43'`` (IDL ``fire_read_mags``).

    NaN if absent, ambiguous, or ``'?'``.
    """
    if comment is None or comment.strip() == "":
        return float("nan")
    hits = [p for p in comment.split(";") if p.startswith(band + "=")]
    if len(hits) != 1:
        return float("nan")
    val = hits[0][len(band) + 1:]
    if val == "?":
        return float("nan")
    try:
        return float(val)
    except ValueError:
        return float("nan")


def mode(values: Iterable):
    """Most common value; ties go to the smallest value (IDL ``fire_mode``)."""
    counts = Counter(values)
    top = max(counts.values())
    return min(v for v, c in counts.items() if c == top)
