"""Object finding and global sky for the FIRE prism: port of ``LowDispersion/fire_findobj_ld.pro``.

GUI "Find Object" (``firehose_ld.pro`` ``do_findobj``: ``/nohelio /trcchk /noshift``, optional "Sky"
frame, ``interactive`` from the object-finding preference):

1. ``fire_proc`` the science frame with the pixel flat (``/maskbadpix``), LD orientation; the optional
   sky frame likewise;
2. ``long_reduce_params`` has no FIRE (``TELESCOP = 'Baade'``) branch, so the LowRedux "unknown"
   defaults apply: B-spline spacing ``bsp = 0.7``, ``box_rad = 7``, no flexure shift, no sky-line tracing;
3. ``long_objfind`` on the frame (first pass, one object per slit) -> sky mask;
4. global sky: ``long_skysub`` (B-spline in the pixel image), or the sky frame itself (A-B);
5. cosmic rays: ``psf_reject_cr`` on sky-subtracted frame (PSF sigma from the arc-line FWHM);
6. ``long_objfind`` on the sky-subtracted frame (second pass), global sky again with the new mask;
7. ``Final/F_####.fits``: sci, ivar, sky, 0, 0 (later filled by extraction), object structure.

Deviations (fixed by default; ``fix_idl_bugs=False`` reproduces IDL):

* (h) The pixel flat is written by ``fire_superflat_work`` in LD orientation but ``fire_proc`` divides it
  into the frame in its own (rotated) orientation, so IDL applied the flat rotated by 90 degrees (no
  error: both are 2048x2048). Fixed: the flat is rotated to ``fire_proc``'s orientation.
* (c) With a sky frame, IDL subtracts it but keeps only the science frame's inverse variance. Fixed:
  ``1/ivar = 1/ivar_sci + 1/ivar_sky``.
* (e) More than one object on the slit makes IDL ``stop``. Fixed: the brightest (``PEAKFLUX``) is kept,
  with a warning.

Not ported: the ``xatv_xy`` hand-placed apertures (``interactive`` = User Specify / User Initial Guess)
and the ``bfile`` crude pass; they come with the LD window (ds9 clicks).
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import numpy as np
from astropy.io import fits

from firehose_pyro.echelle.findobj import long_objfind
from firehose_pyro.echelle.ordermask import slits2mask, slits2x
from firehose_pyro.echelle.proc import proc
from firehose_pyro.echelle.sky import skysub
from firehose_pyro.echelle.tilts import TiltSet, wpix2image
from firehose_pyro.echelle.traceset import SlitSet
from firehose_pyro.longslit.crreject import psf_reject_cr
from firehose_pyro.longslit.slits import ld_orient

log = logging.getLogger(__name__)
F32 = np.float32

#: ``long_reduce_params`` "unknown telescope" values that reach the LD code.
REDUCE_PARAMS = dict(bsp=0.7, box_rad=7)


@dataclass
class FindObjResult:
    sciimg: np.ndarray
    sciivar: np.ndarray
    skyimage: np.ndarray
    objstruct: np.ndarray | None
    slitmask: np.ndarray
    piximg: np.ndarray
    crmask: np.ndarray
    header: fits.Header


def _proc_ld(path, pixflat, fix_idl_bugs: bool):
    flat = None
    if pixflat is not None:
        flat = np.ascontiguousarray(np.rot90(pixflat)) if fix_idl_bugs else np.asarray(pixflat)   # deviation (h)
    fr = proc(str(path), pixflat=flat, maskbadpix=True)
    return ld_orient(fr.flux).astype(F32), ld_orient(fr.ivar).astype(F32), fr.hdr


def fire_findobj_ld(scifile: str | os.PathLike, slits: SlitSet, tset2d: TiltSet, pixflat: np.ndarray | None = None,
                    fwhm_arc: float = 0.0, skyfile: str | os.PathLike | None = None, maxobj: int = 1,
                    reduxthresh: float = 0.0, nozap: bool = False, fix_idl_bugs: bool = True,
                    outfile: str | os.PathLike | None = None) -> FindObjResult:
    """Find the object and model the global sky on one science frame (see module docstring)."""
    sciimg, sciivar, hdr = _proc_ld(scifile, pixflat, fix_idl_bugs)
    skyimg = None
    if skyfile:
        skyimg, skyivar, _ = _proc_ld(skyfile, pixflat, fix_idl_bugs)
        if fix_idl_bugs:                                               # deviation (c)
            both = (sciivar > 0) & (skyivar > 0)
            comb = np.zeros_like(sciivar)
            comb[both] = 1.0 / (1.0 / sciivar[both] + 1.0 / skyivar[both])
            sciivar = comb.astype(F32)
    ximg, edgmask = slits2x(slits)
    slitmask = (slits2mask(slits) * ((ximg > 0.0) & (ximg < 1.0))).astype(np.int16)
    piximg = wpix2image(tset2d, slits)
    bsp = REDUCE_PARAMS["bsp"]

    first = long_objfind(sciimg, slits, invvar=sciivar, nperslit=maxobj, peakthresh=reduxthresh, masks=True)
    if skyimg is not None:
        skyimage = skyimg
    else:
        skyimage = skysub(sciimg, sciivar, piximg, slitmask, first.skymask, edgmask, bsp=bsp)

    crmask = np.zeros(sciimg.shape, dtype=bool)
    if not nozap:
        sigma_psf = (fwhm_arc if fwhm_arc > 0 else 3.0) / 2.35482
        psfvals = [np.exp(-1.0 / (2 * sigma_psf ** 2)), np.exp(-2.0 / (2 * sigma_psf ** 2))]
        diff = sciimg - skyimage
        crmask = psf_reject_cr(diff, sciivar, psfvals, satmask=diff > 8e4)
        sciivar = (sciivar * (~crmask)).astype(F32)
        log.info("fire_findobj_ld: %d cosmic-ray pixels", int(crmask.sum()))

    second = long_objfind(sciimg - skyimage, slits, invvar=sciivar, nperslit=maxobj, peakthresh=reduxthresh,
                          masks=True)
    obj = second.objstruct
    if skyimg is not None:
        skyimage = skyimg
    else:
        skymask = second.skymask if second.skymask is not None else first.skymask
        skyimage = skysub(sciimg, sciivar, piximg, slitmask, skymask, edgmask, bsp=bsp)
    if obj is not None and len(obj) > 1:
        if not fix_idl_bugs:
            raise RuntimeError("fire_findobj_ld: more than one object found (IDL stops here)")
        k = int(np.argmax(obj["PEAKFLUX"]))
        log.warning("fire_findobj_ld: %d objects found; keeping the brightest (x = %.1f)", len(obj),
                    float(np.median(obj["XPOS"][k])))
        obj = obj[k:k + 1]
    if obj is None or len(obj) == 0:
        log.warning("fire_findobj_ld: no objects found in this frame")
    res = FindObjResult(sciimg, sciivar, skyimage.astype(F32), obj, slitmask, piximg, crmask, hdr)
    if outfile is not None:
        write_final(outfile, res)
    return res


def write_final(path: str | os.PathLike, res: FindObjResult) -> None:
    """``Final/F_####.fits`` as ``fire_findobj_ld`` writes it (uncompressed; IDL gzips it)."""
    inslit = (res.slitmask > 0).astype(F32)
    hdr = res.header.copy()
    for k in ("SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "EXTEND", "BZERO", "BSCALE"):
        hdr.remove(k, ignore_missing=True, remove_all=True)
    zeros = np.zeros_like(res.sciimg, dtype=F32)
    hdus = [fits.PrimaryHDU(res.sciimg.astype(F32), header=hdr), fits.ImageHDU(res.sciivar * inslit),
            fits.ImageHDU(res.skyimage * inslit), fits.ImageHDU(zeros), fits.ImageHDU(zeros)]
    if res.objstruct is not None and len(res.objstruct):
        hdus.append(fits.BinTableHDU(np.asarray(res.objstruct), name="OBJSTRUCT"))
    else:
        hdus.append(fits.BinTableHDU.from_columns([fits.Column("JUNK", "E", array=np.zeros(1, F32))]))
    fits.HDUList(hdus).writeto(path, overwrite=True)
