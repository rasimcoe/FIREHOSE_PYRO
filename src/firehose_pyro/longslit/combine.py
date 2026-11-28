"""Combining prism spectra: port of ``LowDispersion/fire_coadd_ld.pro`` (``fire_combspec_ld`` calls it).

``fire_coadd_ld`` reads each exposure's extraction structure (``Final`` ext 5 / ``ObjStr``), takes the
optimal (or boxcar) flux, inverse variance, sky-plus-read-noise inverse variance and sky on each
exposure's own wavelengths, and combines them with xidl ``long_combspec``
(:func:`firehose_pyro.combine.longcombspec.fire_long_combspec` with a 2-D ``loglam`` and no reference
exposure). Output (``mwrfits`` layout): ext 0 flux, ext 1 sigma, ext 2 wavelength (A), ext 3 sky+RN
sigma, ext 4 (S/N)^2 weights, ext 5 per-exposure scale factors.

Deviations: IDL scales each exposure to the reference with a polynomial flux ratio and allows a
cross-correlation shift; here the scaling is a single median ratio (``/MEDSCALE``) and there is no
shift (all exposures share one arc solution). The ``EXPTIME_AVG`` header card is the true mean
exposure time (IDL writes 0: ``exptime[j] = 0`` in its loop).
"""
from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from astropy.io import fits

from firehose_pyro.combine.longcombspec import CombResult, fire_long_combspec

F32 = np.float32


@dataclass
class Coadd:
    wave: np.ndarray            # Angstrom
    flux: np.ndarray
    ivar: np.ndarray
    nivar: np.ndarray
    sky: np.ndarray
    comb: CombResult
    header: fits.Header
    exptimes: np.ndarray


def read_extraction(path: str | os.PathLike) -> tuple[dict, fits.Header]:
    """The extraction structure of a ``Final/F_####`` (ext 5) or ``Object/ObjStr_####`` (ext 1) file."""
    with fits.open(path, memmap=False) as h:
        ext = 5 if len(h) > 5 else 1
        d = h[ext].data
        hdr = h[0].header.copy()
        return {n: np.asarray(d[n][0]) for n in d.columns.names}, hdr


def fire_coadd_ld(files: Sequence[str | os.PathLike], box: bool = False,
                  outfile: str | os.PathLike | None = None) -> Coadd:
    """Combine the extractions in ``files`` (one object each). ``box``: use the boxcar extraction."""
    recs, hdrs = zip(*(read_extraction(f) for f in files), strict=True)
    key = "BOX" if box else "OPT"
    wave = np.array([r[f"WAVE_{key}"] for r in recs], dtype=np.float64)
    flip = wave[0, 10] > wave[0, -11]
    take = (lambda a: a[:, ::-1]) if flip else (lambda a: a)
    loglam = take(np.log10(np.maximum(wave, 1.0)))
    flux = take(np.array([r[f"FLUX_{key}"] for r in recs], dtype=np.float64))
    ivar = take(np.array([r[f"IVAR_{key}"] for r in recs], dtype=np.float64))
    nivar = take(np.array([r[f"NIVAR_{key}"] for r in recs], dtype=np.float64))
    sky = take(np.array([r[f"SKY_{key}"] for r in recs], dtype=np.float64))
    comb = fire_long_combspec(flux, ivar, loglam, insky=sky, innivar=nivar, iref=None, medscale=True)
    exptimes = np.array([float(h.get("EXPTIME", 0.0)) for h in hdrs])
    hdr = hdrs[0].copy()
    hdr["NEXP"] = len(files)
    hdr["EXPTAVG"] = (float(exptimes.mean()), "mean exposure time (s) (IDL EXPTIME_AVG)")
    for i, f in enumerate(files):
        hdr[f"COADD{i + 1:02d}"] = os.path.basename(str(f))
    res = Coadd(10.0 ** comb.newloglam, comb.newflux, comb.newivar, comb.newnivar, comb.newsky, comb, hdr, exptimes)
    if outfile is not None:
        write_coadd(outfile, res)
    return res


def write_coadd(path, c: Coadd) -> None:
    h = c.header.copy()
    for k in ("SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "EXTEND", "BZERO", "BSCALE"):
        h.remove(k, ignore_missing=True, remove_all=True)
    sig = np.where(c.ivar > 0, 1.0 / np.sqrt(np.where(c.ivar > 0, c.ivar, 1.0)), -1.0)
    nsig = np.where(c.ivar > 0, 1.0 / np.sqrt(np.where(c.nivar > 0, c.nivar, np.inf)), -1.0)
    sn2 = c.comb.sn2_weights if c.comb.sn2_weights is not None else np.zeros((1, c.flux.size))
    ymult = c.comb.ymult if c.comb.ymult is not None else np.ones(1)
    fits.HDUList([fits.PrimaryHDU(c.flux.astype(F32), header=h), fits.ImageHDU(sig), fits.ImageHDU(c.wave),
                  fits.ImageHDU(nsig), fits.ImageHDU(sn2), fits.ImageHDU(ymult)]).writeto(path, overwrite=True)


def read_coadd(path) -> tuple[np.ndarray, np.ndarray, np.ndarray, fits.Header]:
    """``(wave A, flux, sigma, header)`` of a :func:`write_coadd` file."""
    with fits.open(path, memmap=False) as h:
        return (np.asarray(h[2].data, float), np.asarray(h[0].data, float), np.asarray(h[1].data, float),
                h[0].header.copy())
