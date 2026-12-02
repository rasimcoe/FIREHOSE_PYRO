"""End-to-end echelle calibration of one night: orders, slit tilts, flats, wavelength solutions.

Sequencing follows the IDL GUI and pipeline:

1. **Orders** (``firehose.pro`` flats tab -> ``Flat/fire_findslits.pro``): trace the order
   edges on the trace flat; writes ``Flat/Orders_NNNN.fits`` (padded edges + ``/FSR`` order
   mask) and ``Flat/OStr_fire_NNNN.fits``.
2. **Slit tilts** (``Flat/fire_makeflat.pro``, first step): ``fire_makescipix`` on the
   un-flattened ``fire_proc`` of the "Slit Tilt File" (a ThAr, e.g. ``fire_3002``) with the
   edges just traced; writes ``Flat/piximg_flats_<flats>.fits``.
3. **Flats** (rest of ``fire_makeflat``): illumination flat
   (``fire_superfast_superflat(/SKYFLAT, /TWEAK)``), which *rewrites the Orders file* with
   the illumination-tweaked edges and the matching ``/FSR`` mask; then the pixel flat from
   the tweaked edges. Writes ``Flat/Illumflat_<slit>_<illums>.fits`` and
   ``Flat/Pixflat_<flats>.fits``.
4. **Wavelength solutions** (``Utils/fire_pipe.pro`` -> ``Arcs/fire_arc2.pro``), one per
   science exposure and per telluric arc, from the raw frame and the (tweaked) Orders file:
   ``fire_proc(/MASKBADPIX)`` -> ``fire_ordermask`` -> ``fire_makescipix`` on the frame
   itself (``/ThAr`` if its ``LAMP`` card says ThAr/Ar) -> ``f_fitpixarc`` -> ArcImg. Science
   frames are calibrated on their own OH lines when the FireStruct has ``OH_CAL`` set (and
   ``oh_from_struct=True``), otherwise on their ThAr arc followed by ``fire_thar_tweak``
   against the science frame's OH lines. Telluric arcs (``TARCS``) get no tweak. Writes
   ``Arcs/ArcNNNN.fits`` (processed frame + ivar), ``Arcs/Arc_sol_NNNN.fits`` (FITS version of
   the IDL ``.idl`` save file) and ``Arcs/ArcImgNNNN.fits.gz`` (log10 wavelength).

Products keep the IDL names (``firehose_pyro.io.naming.product_filename``), so later stages
can be pointed at the output directory as at an IDL ``redux`` directory.

Settings that differ between the reference source (GitHub 650b720) and the IDL code that
reduced the Jan 2019 data; the defaults are the 2019 values (owner decision 2026-11-27,
PUNCHLIST 5 and 14):

* ``archive_shift``: column shift of the archived wavelength map in ``fire_ordermask(/FSR)``:
  34 in the source; the 2019 products need 44. Default ``'auto'`` measures it (44 on all 2019
  nights).
* ``tweak_level``: illumination-profile threshold of the ``/TWEAK`` edge rewrite: 0.9 in the
  source; the 2019 products need 0.8 (default).
* ``fix_idl_bugs`` (default True): slit tilts with the ``long_wpix2image`` and stale-``ncoeff``
  bugs fixed and ``f_fitpixarc`` without the -999 median entry (PUNCHLIST 9, 10, 19); False
  reproduces IDL.
* ``oh_from_struct``: ``fire_pipe`` @ 650b720 forces ThAr calibration for every exposure
  (``scistruct.OH_cal = 0 ; Temporary hack!``); the 2019 run used each science frame's own
  OH lines (``OH_CAL = 1`` in its FireStruct). ``True`` (default, owner decision 2026-11-26);
  ``False`` reproduces the source.

The ``Arcs/`` step only needs the Orders file, so it can be run on its own
(``steps=('arcs',)``) against an existing reduction directory.
"""
from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.io import fits

from firehose_pyro.echelle import flat as F
from firehose_pyro.echelle import tilts, wavecal
from firehose_pyro.echelle.ordermask import ordermask, row_cuts_from_kwarg
from firehose_pyro.echelle.proc import proc
from firehose_pyro.echelle.trace import findslits
from firehose_pyro.echelle.traceset import SlitSet, read_orders, read_orders_pretweak, write_orders
from firehose_pyro.io.firestrct import FireStruct, read_firestrct
from firehose_pyro.io.mkstrct import MIN_TIME_FOR_OH
from firehose_pyro.io.naming import Product, is_empty, list_to_names, names_to_list, product_filename

log = logging.getLogger(__name__)

ORDERS = 31 - np.arange(21)
STEPS = ("trace", "tilts", "flats", "arcs")


@dataclass
class ArcJob:
    """One ``fire_arc2`` run: ``name`` is the frame number used in the product names."""
    name: str
    arcraw: str                    # raw frame the solution is built from
    lamp: str                      # 'OH' or 'ThAr'
    tweak_with: str | None = None  # science frame for fire_thar_tweak (ThAr arcs of science frames)


@dataclass
class ArcProduct:
    name: str
    lamp: str
    arcfits: Path
    arcsol: Path
    arcimg: Path
    solution: wavecal.ArcSolution
    ohcorr: float | None = None


@dataclass
class CalibResult:
    outdir: Path
    orderfile: Path | None = None
    ostrfile: Path | None = None
    piximgfile: Path | None = None
    pixflatfile: Path | None = None
    illumflatfile: Path | None = None
    archive_shift: int | None = None
    tweaks: np.ndarray | None = None
    arcs: dict[str, ArcProduct] = field(default_factory=dict)


def _raw(rawdir: str | os.PathLike, names: Sequence[str] | str) -> list[str]:
    if isinstance(names, str):
        names = list_to_names(names)
    return [str(Path(rawdir) / os.path.basename(n)) for n in names if not is_empty(n)]


def _num(path: str) -> str:
    return os.path.basename(str(path)).split("_")[-1].split(".")[0]


def _ostr_file(outdir: Path, traceflat: str, orderfile: Path) -> Path:
    """``Flat/OStr_fire_*.fits`` beside the Orders file.

    The GUI's "Make Flat Field" passes the Order Mask as ``traceflat``; when the orders were traced on
    several flats its name holds a range (``Orders_0002to0011.fits``), which is not a frame number.
    """
    if "to" in _num(traceflat) or "to" in _num(orderfile):
        return orderfile.with_name(orderfile.name.replace("Orders_", "OStr_fire_"))
    return outdir / product_filename(Product.ORDR_STR, [traceflat])


def _slit_width(path: str) -> float:
    return float(str(fits.getheader(path).get("SLIT", "0.60")).split("_")[0])


def _lamp(path: str) -> str:
    return str(fits.getheader(path).get("LAMP", "")).strip()


def use_oh(rec, oh_from_struct: bool = True, min_time_for_oh: float = MIN_TIME_FOR_OH) -> bool:
    """Whether a science record is wavelength-calibrated on its own OH lines (else its ThAr arc).

    ``OH_CAL = 1`` in the FireStruct, ``oh_from_struct`` (False reproduces the IDL source's ThAr-everywhere
    hack) and ``EXPTIME >= min_time_for_oh`` (500 s; owner decision 2026-12-01). The run-time limit
    makes structs written with IDL's 300 s cut (or by v1.0-1.1.2) follow the new one; 0 lets the
    struct decide alone, as in IDL.
    """
    if not oh_from_struct or int(rec.oh_cal) != 1:
        return False
    return float(rec.exptime) >= float(min_time_for_oh)


def arc_jobs(fs: FireStruct, rawdir: str | os.PathLike, frames: Sequence[str] | None = None,
             oh_from_struct: bool = True, min_time_for_oh: float = MIN_TIME_FOR_OH) -> list[ArcJob]:
    """The ``fire_arc2`` runs ``fire_pipe`` makes for the science records of ``fs``.

    ``frames``: restrict to these science frames (file names or numbers). For each science
    record in struct order: its own OH solution (:func:`use_oh`) or its
    ThAr arc (``ARCS``, last one) with ``fire_thar_tweak``; then its telluric arc
    (``TARCS[0]``). A product made earlier in the night is not remade (``fire_pipe`` without
    ``/CLOBBER``), so a ThAr arc shared by several science frames is tweaked with the first.
    """
    want = None if frames is None else {_num(f) for f in frames}
    jobs: dict[str, ArcJob] = {}
    for rec in fs:
        if rec.exptype.strip().upper() != "SCIENCE" or not rec.use:
            continue
        sci = _raw(rawdir, [rec.fitsfile])[0]
        if want is not None and _num(sci) not in want:
            continue
        if use_oh(rec, oh_from_struct, min_time_for_oh):
            jobs.setdefault(_num(sci), ArcJob(_num(sci), sci, "OH"))
        else:
            arcs = _raw(rawdir, rec.arcs)
            if arcs:
                a = arcs[-1]
                jobs.setdefault(_num(a), ArcJob(_num(a), a, "ThAr", tweak_with=sci))
        tarcs = _raw(rawdir, rec.tarcs)
        if tarcs:
            jobs.setdefault(_num(tarcs[0]), ArcJob(_num(tarcs[0]), tarcs[0], "ThAr"))
    return list(jobs.values())


def run_arc(job: ArcJob, slits: SlitSet, omask_fsr: np.ndarray, outdir: Path, chk: Callable | None = None,
            fix_idl_bugs: bool = True) -> ArcProduct:
    """``fire_arc2`` (+ ``fire_thar_tweak``) for one job; writes the ``Arcs/`` products.

    ``fix_idl_bugs``: tilts and template-shift bugs fixed (default) or reproduced (False).
    """
    frame = proc(job.arcraw, maskbadpix=True)
    orderimg = ordermask(slits)
    lampcard = str(frame.hdr.get("LAMP", "")).strip()
    log.info("fire_arc2: %s (%s), fitting the pixel image", job.name, job.lamp)
    piximg = tilts.makescipix(frame.flux, slits, arc2=frame.flux, thar=lampcard in ("ThAr", "Ar"), chk=chk,
                              fix_wpix2image_bug=fix_idl_bugs, fix_global_ncoeff=fix_idl_bugs).piximg
    slit = wavecal.slit_width(frame.hdr)
    logwave, sol = wavecal.fire_arc2(frame.flux, piximg, orderimg, ORDERS, job.lamp, slit=slit,
                                     fix_idl_bugs=fix_idl_bugs)
    arcfits = outdir / product_filename(Product.ARC, [job.arcraw])
    arcsol = outdir / product_filename(Product.ARC_SOL, [job.arcraw])
    arcimg = outdir / product_filename(Product.ARCIMG, [job.arcraw])
    fits.HDUList([fits.PrimaryHDU(frame.flux.astype(np.float32), header=frame.hdr),
                  fits.ImageHDU(frame.ivar.astype(np.float32))]).writeto(arcfits, overwrite=True)
    sol.write(arcsol, overwrite=True)
    ohcorr = None
    hdr = fits.Header()
    if job.tweak_with is not None:
        sky = proc(job.tweak_with).flux
        tw = wavecal.thar_tweak(logwave, sky, omask_fsr)
        if tw.medshift is not None:
            logwave, ohcorr = tw.logwave, float(tw.medshift)
            hdr["OHCORR"] = (ohcorr, "OH correction to ThAr solution (km/s)")
    fits.PrimaryHDU(logwave, header=hdr).writeto(arcimg, overwrite=True)
    return ArcProduct(job.name, job.lamp, arcfits, arcsol, arcimg, sol, ohcorr)


@row_cuts_from_kwarg
def calibrate_night(firestrct: FireStruct | str | os.PathLike, rawdir: str | os.PathLike,
                    outdir: str | os.PathLike, traceflat: str, tilt_arc: str,
                    pixflats: Sequence[str] | None = None, illumflats: Sequence[str] | None = None,
                    science: Sequence[str] | None = None, steps: Sequence[str] = STEPS,
                    archive_shift: int | str = "auto", tweak_level: float = F.TWEAK_LEVEL,
                    oh_from_struct: bool = True, orderfile: str | os.PathLike | None = None,
                    chk: Callable | None = None, flat_chk: Callable | None = None,
                    fix_idl_bugs: bool = True, row_cuts: str = "auto",
                    min_time_for_oh: float = MIN_TIME_FOR_OH) -> CalibResult:
    """Calibrate one night from raw frames; products go to ``outdir/Flat`` and ``outdir/Arcs``.

    ``row_cuts``: order 29–31 row cuts of the non-FSR order masks (``'auto'`` default,
    ``'idl'`` = Jan 2019; :func:`firehose_pyro.echelle.ordermask.use_row_cuts`).

    Parameters
    ----------
    firestrct
        The night's FireStruct (or its file). Science records give the flats (``FLATS``,
        ``ILLUMS``, unless ``pixflats``/``illumflats`` are given) and the arcs.
    rawdir
        Directory of the raw ``fire_NNNN.fits`` frames (overrides ``RAWPATH``).
    traceflat, tilt_arc
        The trace flat and the slit-tilt (ThAr) frame, as chosen in the GUI flats tab.
    science
        Restrict the wavelength step to these science frames (default: all science records
        whose frame is in the flats' night, i.e. shares the trace flat's first digit).
    steps
        Subset of ``('trace', 'tilts', 'flats', 'arcs')``; skipped steps read their products
        from ``outdir`` (or ``orderfile`` for the Orders file).
    min_time_for_oh
        Shortest science exposure calibrated on OH lines (:func:`use_oh`; 500 s, 0 = the struct decides).
    archive_shift, tweak_level, oh_from_struct, fix_idl_bugs
        See the module docstring (defaults ``'auto'``, 0.8, True, True; Jan 2019 IDL: ``'auto'``, 0.8,
        True, False).
    chk
        Slit-tilt check hook ``chk(stage, **info)`` for ``fire_makescipix``/``fire_wavepix``.
    flat_chk
        Flat check hook ``chk(event, payload)`` for ``fire_makeflat`` (IDL ``/CHK``: the
        illumination and pixel flats and each pixel-flat frame are ``'display'`` events).
    """
    outdir = Path(outdir)
    (outdir / "Flat").mkdir(parents=True, exist_ok=True)
    (outdir / "Arcs").mkdir(parents=True, exist_ok=True)
    fs = firestrct if isinstance(firestrct, FireStruct) else read_firestrct(str(firestrct))
    traceflat = _raw(rawdir, [traceflat])[0]
    tilt_arc = _raw(rawdir, [tilt_arc])[0]
    night = _num(traceflat)[0]
    scirecs = [r for r in fs if r.exptype.strip().upper() == "SCIENCE" and _num(r.fitsfile).startswith(night)]
    if pixflats is None and scirecs:
        pixflats = _raw(rawdir, scirecs[0].flats)
    if illumflats is None and scirecs:
        illumflats = _raw(rawdir, scirecs[0].illums)
    pixflats = _raw(rawdir, pixflats or [])
    illumflats = _raw(rawdir, illumflats or [])
    res = CalibResult(outdir)
    res.orderfile = Path(orderfile) if orderfile else outdir / product_filename(Product.ORDERS, [traceflat])
    res.ostrfile = _ostr_file(outdir, traceflat, res.orderfile)
    if pixflats:
        res.piximgfile = outdir / product_filename(Product.PIXIMG, pixflats)
        res.pixflatfile = outdir / product_filename(Product.PIXFLAT, pixflats)
    if illumflats:
        res.illumflatfile = outdir / product_filename(Product.ILLUMFLAT, illumflats,
                                                      slit_width=_slit_width(illumflats[0]))

    # 1. orders (fire_findslits)
    if "trace" in steps:
        log.info("calibrate: tracing orders on %s", traceflat)
        tr = findslits(traceflat, orderfile=res.orderfile, ordr_str_file=res.ostrfile, archive_shift=archive_shift,
                       chk=None)
        res.archive_shift = tr.archive_shift
        slits = SlitSet.from_pair(*tr.tset_slits)
    else:
        # edges before any earlier flat tweak, so re-running the flats doesn't tweak twice (PUNCHLIST 15)
        slits = read_orders_pretweak(res.orderfile)
        res.archive_shift = fits.getheader(res.orderfile).get("ARCSHIFT")
    ashift = res.archive_shift if res.archive_shift is not None else archive_shift

    # 2. slit tilts for the flats (fire_makeflat -> fire_makescipix on the slit-tilt frame)
    piximg = None
    if "tilts" in steps:
        log.info("calibrate: slit tilts from %s", tilt_arc)
        arcimg = proc(tilt_arc).flux
        piximg = tilts.makescipix(arcimg, slits, arc2=arcimg, chk=chk, fix_wpix2image_bug=fix_idl_bugs,
                                  fix_global_ncoeff=fix_idl_bugs).piximg
        hdu = fits.PrimaryHDU(piximg)
        hdu.header["FLATS"] = names_to_list(pixflats) if pixflats else ""
        hdu.header["NFLATS"] = len(pixflats)
        hdu.writeto(res.piximgfile, overwrite=True)
    elif res.piximgfile is not None and res.piximgfile.exists():
        piximg = F.read_piximg(res.piximgfile)

    # 3. flats (fire_makeflat), incl. the Orders rewrite by the illumination tweak
    if "flats" in steps:
        if piximg is None:
            raise RuntimeError("flats need the pixel image (run the 'tilts' step)")
        log.info("calibrate: flats (%d pixel, %d illumination frames)", len(pixflats), len(illumflats))
        mf = F.makeflat(pixflats or None, illumflats or None, slits, piximg, archive_shift=ashift,
                        tweak_level=tweak_level, chk=flat_chk)
        if mf.pixflat is not None:
            F.write_flat(res.pixflatfile, mf.pixflat, pixflats, overwrite=True)
        if mf.illumflat is not None:
            F.write_flat(res.illumflatfile, mf.illumflat, illumflats, overwrite=True)
        if mf.tset_tweaked is not None:
            pretweak = slits
            hdr = fits.getheader(res.orderfile) if res.orderfile.exists() else None   # keep ARCSHIFT, FLATS
            slits = mf.tset_tweaked
            res.tweaks = mf.illum_result.tweaks
            write_orders(res.orderfile, ordermask(slits, fsr=True, archive_shift=ashift), slits, header=hdr,
                         pretweak=pretweak)

    # 4. wavelength solutions (fire_pipe -> fire_arc2 [+ fire_thar_tweak])
    if "arcs" in steps:
        omask_fsr, slits = read_orders(res.orderfile)
        sci = science if science is not None else [r.fitsfile for r in scirecs]
        for job in arc_jobs(fs, rawdir, sci, oh_from_struct=oh_from_struct, min_time_for_oh=min_time_for_oh):
            res.arcs[job.name] = run_arc(job, slits, omask_fsr, outdir, chk=chk, fix_idl_bugs=fix_idl_bugs)
    return res
