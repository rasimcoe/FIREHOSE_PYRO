"""Synthetic FIRE raw frames for tests.

Headers carry only the keywords the IDL fire_mkstrct/fire_get code reads.
Values follow what that code expects (e.g. numeric RA/DEC in degrees,
LAMP/MIRROR/GRISM strings). TODO: check them against a real FIRE header.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import FK5, SkyCoord
from astropy.io import fits
from astropy.time import Time

# HD224820 from the packaged FIRE_tellurics.cat (J2000)
TELL_RA, TELL_DEC = "00:00:55.3", "-30:03:51.0"
SCI_RA, SCI_DEC = 10.0, -20.0          # degrees
NIGHT = "2014-10-05"


@dataclass
class Frame:
    num: int
    lamp: str
    mirror: str
    obj: str
    exptime: float
    ut: str                 # hh:mm:ss
    slit: str = "0.60_arcsec"
    ra: float = SCI_RA
    dec: float = SCI_DEC
    airmass: float = 1.1
    grism: str = "Echelle"
    exptype: str = "Science"


def tell_coords_of_date(jd: float) -> tuple[float, float]:
    """Catalog telluric position precessed to the observing epoch (what fire_mkstrct compares with)."""
    c = SkyCoord(TELL_RA, TELL_DEC, unit=(u.hourangle, u.deg), frame=FK5(equinox="J2000"))
    epoch = (jd - 2451545.0) / 365.25 + 2000.0
    p = c.transform_to(FK5(equinox=Time(epoch, format="jyear")))
    return p.ra.deg, p.dec.deg


def standard_night() -> list[Frame]:
    jd0 = Time(f"{NIGHT}T23:00:00", scale="utc").jd
    tra, tdec = tell_coords_of_date(jd0)
    return [
        Frame(10, "QuartzH", "Mirror", "flat", 5, "22:00:00", exptype="Flat"),
        Frame(11, "QuartzH", "Mirror", "flat", 5, "22:01:00", exptype="Flat"),
        Frame(12, "ThAr", "Mirror", "arc", 10, "22:10:00", exptype="Arc"),
        Frame(13, "Off", "Clear", "HD224820", 1, "23:00:00", ra=tra, dec=tdec, airmass=1.05, exptype="Telluric"),
        Frame(14, "Off", "Clear", "HD224820", 1, "23:01:00", ra=tra, dec=tdec, airmass=1.05, exptype="Telluric"),
        Frame(15, "Off", "Clear", "J0040-2000", 600, "23:10:00", airmass=1.1),
        Frame(16, "Off", "Clear", "J0040-2000", 600, "23:21:00", airmass=1.12),
        Frame(17, "ThAr", "Mirror", "arc", 10, "23:32:00", exptype="Arc"),
        Frame(18, "ThAr", "Mirror", "arc", 10, "23:33:00", exptype="Arc"),
        Frame(19, "Off", "Clear", "J0040-2000", 120, "23:40:00", airmass=1.13),
        Frame(20, "Off", "Mirror", "oops", 1, "23:45:00"),                     # junk: mirror in, no lamp
        Frame(21, "QuartzH", "Mirror", "flat", 5, "23:50:00", slit="1.00_arcsec", exptype="Flat"),
        Frame(22, "Off", "Clear", "J0040-2000", 600, "23:55:00", slit="1.00_arcsec"),
    ]


def write_night(rawdir: Path, frames: list[Frame] | None = None) -> list[Frame]:
    rawdir.mkdir(parents=True, exist_ok=True)
    frames = frames or standard_night()
    for f in frames:
        h = fits.Header()
        h["FILE"] = f"fire_{f.num:04d}.fits"
        h["EXPTYPE"] = f.exptype
        h["OBJECT"] = f.obj
        h["LAMP"] = f.lamp
        h["MIRROR"] = f.mirror
        h["GRISM"] = f.grism
        h["SLIT"] = f.slit
        h["RA"] = f.ra
        h["DEC"] = f.dec
        h["AIRMASS"] = f.airmass
        h["EXPTIME"] = float(f.exptime)
        h["UT-DATE"] = NIGHT
        h["UT-TIME"] = f.ut
        h["NIGHT"] = "05Oct2014"
        h["SLITPOS"] = "A"
        fits.PrimaryHDU(np.zeros((4, 4), dtype=np.int16), header=h).writeto(rawdir / h["FILE"], overwrite=True)
    return frames
