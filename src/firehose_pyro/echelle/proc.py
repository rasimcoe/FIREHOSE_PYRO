"""Basic FIRE frame processing (IDL ``Proc/fire_proc.pro``, ``fire_oscan.pro``, ``fire_badpixfix.pro``).

Orientation: IDL applies ``transpose(reverse(img, 1))`` to every raw frame, so
processed images have orders running along numpy axis 0 (rows = spectral
direction, columns = spatial). In numpy terms that is ``np.rot90(raw)``.

Outputs are float32, like the IDL arrays.

Known IDL behavior kept (flagged for the owner): ``fire_oscan`` intends to
replace a header gain of 1.2 with 1.34 ("written incorrectly in some
headers"), but compares a double to the float32 literal ``1.2``, which is never
true. Every IDL reduction therefore used the header gain. ``fix_gain=True`` applies
the intended correction; the owner confirmed the gain is 1.34 (2026-11-28), and the
pipeline turns it on by default (``PipelinePrefs.fix_gain``; off with ``--idl2019``).
The function default here stays False so calibration stages match IDL.
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from functools import cache

import numpy as np
from astropy.io import fits

from firehose_pyro.paths import data_path

log = logging.getLogger(__name__)

NPIX = 2048
ADDERR = 0.01          # fire_proc default fractional error floor
FLAT_MINVAL = 0.5      # fire_proc: divideflat minval
DEFAULT_RNOISE = 18.0  # e-, single Fowler pair (fire_oscan)


def orient(raw: np.ndarray) -> np.ndarray:
    """IDL ``transpose(reverse(a, 1))`` expressed on a numpy [y, x] array."""
    return np.ascontiguousarray(np.rot90(raw))


def read_raw(path: str) -> tuple[np.ndarray, fits.Header]:
    """Primary image (BSCALE/BZERO applied) and header (IDL ``xmrdfits(/fscale)``)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="File may have been truncated")
        with fits.open(path, memmap=False) as h:
            return np.asarray(h[0].data, dtype=np.float32), h[0].header.copy()


def gain_and_rnoise(hdr: fits.Header, fix_gain: bool = False) -> tuple[float, float]:
    """Gain (e-/DN) and read noise (e-) from the header, as in ``fire_oscan``.

    ``fix_gain``: apply the 1.2 -> 1.34 correction that IDL intended but never executed.
    """
    gain = float(str(hdr.get("GAIN", "1.0")).split()[0])
    if fix_gain and gain == 1.2:
        gain = 1.34                                  # "Written incorrectly in some headers"
    rdmode = str(hdr.get("READMODE", ""))
    if "Fowler" in rdmode:
        rnoise = DEFAULT_RNOISE / np.sqrt(np.float32(rdmode.split()[1]))
    elif "SUTR" in rdmode:
        nramp = float(hdr.get("NRAMP", 2))
        rnoise = DEFAULT_RNOISE * np.sqrt(12.0 * (nramp - 1) / (nramp * (nramp + 1))) / 2.0
    else:
        # IDL leaves rnoise undefined here and crashes; we fall back to one Fowler pair.
        log.warning("unknown READMODE %r; assuming read noise %.1f e-", rdmode, DEFAULT_RNOISE)
        rnoise = DEFAULT_RNOISE
    return gain, float(np.float32(rnoise))


def oscan(image: np.ndarray, hdr: fits.Header, fix_gain: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """``fire_oscan``: convert to electrons, reorient, and build the raw inverse variance.

    The H2RG frames arrive already reference-pixel corrected, so no overscan is subtracted.
    """
    gain, rnoise = gain_and_rnoise(hdr, fix_gain)
    temp = (image[:NPIX, :NPIX].astype(np.float64)) * gain
    flux = temp.astype(np.float32)
    ivar = (1.0 / (np.abs(temp - np.sqrt(2.0) * rnoise) + rnoise**2)).astype(np.float32)
    return orient(flux), orient(ivar)


def divideflat(flux: np.ndarray, flat: np.ndarray, ivar: np.ndarray | None = None,
               minval: float = 0.0) -> None:
    """idlutils ``divideflat``, in place: divide where flat > minval, zero elsewhere."""
    good = flat > minval
    flux[good] /= flat[good]
    flux[~good] = 0.0
    if ivar is not None:
        ivar[good] *= flat[good] ** 2
        ivar[~good] = 0.0


@cache
def badpix_mask() -> np.ndarray:
    """Packaged bad-pixel mask (1 = good), in processed orientation."""
    m = fits.getdata(data_path("calib/fire_badpix.fits.gz"))
    m.flags.writeable = True
    out = orient(np.asarray(m, dtype=np.float32))
    out.flags.writeable = False
    return out


def badpixfix(img: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """``fire_badpixfix``: replace bad pixels with the mean of their 4 neighbors.

    As in IDL, neighbors are taken *after* zeroing bad pixels, and edges wrap
    (``shift``).
    """
    mask = badpix_mask() if mask is None else mask
    cleaned = (img * mask).astype(np.float32)
    interp = (np.roll(cleaned, 1, axis=1) + np.roll(cleaned, -1, axis=1)
              + np.roll(cleaned, -1, axis=0) + np.roll(cleaned, 1, axis=0)) / np.float32(4.0)
    bad = mask == 0
    cleaned[bad] = interp[bad]
    return cleaned


@dataclass
class Frame:
    flux: np.ndarray
    ivar: np.ndarray
    hdr: fits.Header


def _load_image(path_or_array) -> np.ndarray:
    if isinstance(path_or_array, np.ndarray):
        return path_or_array
    return np.asarray(fits.getdata(path_or_array, 0), dtype=np.float32)


def proc(filename: str, pixflat=None, illumflat=None, maskbadpix: bool = False,
         adderr: float = ADDERR, bias=None, fix_gain: bool = False) -> Frame:
    """``fire_proc``: electrons, inverse variance, optional bias/pixel flat/illum flat/bad pixels.

    ``pixflat``, ``illumflat`` and ``bias`` may be file names or arrays (processed orientation).
    """
    image, hdr = read_raw(filename)
    flux, ivar = oscan(image, hdr, fix_gain)
    if adderr > 0:
        gmask = (ivar > 0).astype(np.float32)
        ivar = (gmask / (1.0 / (ivar + (1 - gmask)) + adderr**2 * np.abs(flux) ** 2)).astype(np.float32)
    if bias is not None:
        flux = flux - _load_image(bias)
    if pixflat is not None:
        divideflat(flux, _load_image(pixflat), ivar, minval=FLAT_MINVAL)
    if illumflat is not None:
        ill = _load_image(illumflat)
        gd = (ill > 0.7) & (ill < 1.3)
        flux[gd] /= ill[gd]
        ivar[gd] *= ill[gd] ** 2
    if maskbadpix:
        flux = badpixfix(flux)
    return Frame(flux, ivar, hdr)
