"""Headless driver of the combine step: port of ``Flux/fire_guicombine.pro``.

``firehose.pro`` ('go_combine', ~line 1018) calls ``fire_guicombine, fire, targs=targs,
ORDERS=multispec_out`` with the targets picked in the Combine tab list. For each target:

1. every ``firestrct`` row with ``OBJECT == target`` and ``EXPTYPE == 'SCIENCE'`` is a
   candidate, in ``firestrct`` order; its ``OBJSTRFILE`` (``Object/Obj_####.fits``) is read;
2. a file whose ``FLUX`` column is all zero has not been telluric corrected and is
   skipped (the telluric step writes ``FLUX``/``SIG``/``NOSIG`` back into the science
   ``Obj_####.fits``; the ``Obj_####_####.fits`` files are the combined telluric-star
   spectra and never enter here);
3. the kept files are concatenated, ``EXPTIME`` = sum of the files' ``EXPTIME``; the header
   is the first kept file's table header;
4. :func:`~firehose_pyro.combine.echcombspec.fire_combspec`, then
   :func:`~firehose_pyro.combine.onedspec.fire_1dspec` (``/ZERO``) to
   ``FSpec/<target>_F.fits`` / ``_E.fits``, and with ``orders=True``
   :func:`~firehose_pyro.combine.onedspec.fire_multispec`.

``fire_esi_echcombspec`` writes ``snr_array.fits`` into the *current directory* for every
target with more than one exposure, so after a multi-target run it holds the last such
target's values. Here it goes to ``snr_dir`` (default: the output directory).

The GUI choices are parameters: ``targets`` (the list selection), ``orders`` (the "Write out
individual orders" button). ``select_files`` is an optional callback
``(target, [objstr paths]) -> [objstr paths]`` for overriding which exposures are combined
(IDL has no such step; default keeps them all). No Qt here.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.io import fits

from firehose_pyro.combine import _fitsio as F
from firehose_pyro.combine.echcombspec import FSpec, fire_combspec
from firehose_pyro.combine.onedspec import Spec1D, fire_1dspec, fire_multispec
from firehose_pyro.echelle import objstruct

log = logging.getLogger(__name__)


@dataclass
class TargetResult:
    target: str
    used: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    fspec: FSpec | None = None
    spec: Spec1D | None = None
    outfile: Path | None = None
    sigfile: Path | None = None


def candidate_files(fire, target: str) -> list[str]:
    """``where(fire.object EQ target AND strupcase(exptype) EQ 'SCIENCE')`` -> ``OBJSTRFILE`` list."""
    out = []
    for rec in fire:
        if rec.object == target and rec.exptype.strip().upper() == "SCIENCE":
            out.append(rec.objstrfile)
    return out


def combine_target(objfiles: Iterable[str | Path], target: str, out_dir: str | Path, orders: bool = False,
                   user_weights=None, fix_overlap_sigma: bool = True) -> TargetResult:
    """Steps 2-4 of ``fire_guicombine`` for one target, given its candidate object files."""
    res = TargetResult(target)
    allobj, header, total_exptime = [], None, 0.0
    for f in objfiles:
        f = Path(f)
        if not f.is_file():
            continue
        obj, hdr = objstruct.read(f)
        if not (obj["FLUX"] != 0).any():
            log.warning("fire_guicombine: %s is not telluric/flux corrected, skipping", f)
            res.skipped.append(str(f))
            continue
        res.used.append(str(f))
        allobj.append(obj)
        if header is None:
            header = hdr
        total_exptime += float(hdr["EXPTIME"])
    if not allobj:
        log.error("fire_guicombine: no telluric-corrected files for %s", target)
        return res
    header = F.sxaddpar(F.sxdelpar(F.header_cards(header), "EXPTIME"), "EXPTIME", total_exptime)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res.outfile = out_dir / f"{target.strip()}_F.fits"
    res.sigfile = out_dir / f"{target.strip()}_E.fits"
    res.fspec = fire_combspec(np.concatenate(allobj), user_weights=user_weights)
    res.spec = fire_1dspec(res.fspec, res.outfile, res.sigfile, hdr=header, zero=True,
                           fix_overlap_sigma=fix_overlap_sigma)
    if orders:
        fire_multispec(res.fspec, res.outfile, res.sigfile, hdr=header)
    return res


def write_snr_array(snr_out: np.ndarray, path: str | Path) -> None:
    """``mwrfits, snr_out, 'snr_array.fits', /create`` (IDL ``fltarr(nexp, 21)`` = numpy ``[21, nexp]``)."""
    fits.PrimaryHDU(np.asarray(snr_out, dtype=np.float32)).writeto(path, overwrite=True)


def fire_guicombine(fire, targets: Iterable[str], redux_dir: str | Path, out_dir: str | Path | None = None,
                    orders: bool = False, snr_dir: str | Path | None = None,
                    select_files: Callable[[str, list[str]], list[str]] | None = None,
                    fix_overlap_sigma: bool = True) -> list[TargetResult]:
    """Port of ``Flux/fire_guicombine.pro``.

    ``fire``: a :class:`firehose_pyro.io.firestrct.FireStruct` (or any iterable of records with
    ``object``, ``exptype``, ``objstrfile``). Relative ``objstrfile`` paths are resolved
    against ``redux_dir``; outputs go to ``out_dir`` (default ``redux_dir/FSpec``).
    ``fix_overlap_sigma`` (default True): correct overlap sigma in ``fire_1dspec`` (False = IDL
    bug, PUNCHLIST 40).
    """
    redux_dir = Path(redux_dir)
    out_dir = Path(out_dir) if out_dir is not None else redux_dir / "FSpec"
    snr_dir = Path(snr_dir) if snr_dir is not None else out_dir
    results = []
    for targ in targets:
        files = candidate_files(fire, targ)
        if not files:
            log.error("fire_guicombine: no files found for object %s", targ)
            break   # IDL returns here
        if select_files is not None:
            files = select_files(targ, files)
        res = combine_target([redux_dir / f for f in files], targ, out_dir, orders=orders,
                             fix_overlap_sigma=fix_overlap_sigma)
        if res.fspec is not None and res.fspec.nexp > 1 and res.fspec.snr_out.sum() > 0:
            snr_dir.mkdir(parents=True, exist_ok=True)
            write_snr_array(res.fspec.snr_out, snr_dir / "snr_array.fits")
        log.info("Object %s: %d combined (%s), %d not combined (%s)", targ, len(res.used),
                 ", ".join(Path(f).stem for f in res.used), len(res.skipped),
                 ", ".join(Path(f).stem for f in res.skipped))
        results.append(res)
    return results
