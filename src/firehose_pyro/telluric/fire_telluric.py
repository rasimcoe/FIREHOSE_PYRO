"""FIREHOSE telluric driver (the "Telluric" tab of ``firehose.pro``).

Port of ``Flux/fire_telluric.pro`` (``fire_telluric``, ``fire_telluric_filenames``,
``fire_telluric_combine``; the display/event routines become the ``choose_tellurics``
callback) and ``Flux/fire_stdcombine.pro`` (``fire_stdcombine``).

Flow for one science object structure ``Object/Obj_####.fits``:

1. its tellurics are the ``TOBJSTRFILE`` of each ``TFILES`` entry of the firestrct row;
   with several, the user picks exposures (IDL widget; here ``choose_tellurics``, default:
   all) and they are combined by :func:`fire_stdcombine` into ``Object/Obj_####_####.fits``
   (these are the 9 ``Obj_####_####.fits`` files of a reduction: combined A0 V spectra);
2. the names are ``Tel_####_####_tellspec.fits`` (telluric spectrum) and ``Tel_####_####.fits``
   (the *first* science frame corrected with it);
3. if the ``_tellspec`` file exists (and not ``clobber``) the science frame is corrected with
   it (``fire_xtellcor_finish``, shifts from the file); otherwise ``fire_xtellcor`` runs with
   ``B = TBMAGS``, ``V = TVMAGS`` of the row.

In both cases the science ``Obj_####.fits`` gets ``FLUX``/``SIG``/``NOSIG`` (and ``SKY`` is
multiplied by the correction). IDL rewrites the file in place; here everything goes to
``outdir``.

IDL quirk in ``fire_stdcombine`` (reproduced; see :func:`fire_stdcombine`): the combined
structure is a copy of the *last* exposure (its WAVE and VAR, not rescaled).

Deviations: IDL bugs fixed by default (owner decision 2026-11-27);
``fire_telluric(fix_idl_bugs=False)`` (the GUI with ``--idl2019``) reproduces them all:

* (PUNCHLIST 47) the mask passed to ``djs_avsigclip`` in ``fire_stdcombine`` uses 1 = good while
  ``djs_avsigclip``'s ``inmask`` means 1 = bad (``fix_mask``);
* (48, 49b, 49c, 52) the xtellcor fixes listed in :mod:`firehose_pyro.telluric.xtellcor`.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from firehose_pyro.echelle import objstruct
from firehose_pyro.echelle._idl_numerics import bspline_iterfit, bspline_valu, djs_avsigclip, djs_iterstat, idl_smooth
from firehose_pyro.telluric import io as tio
from firehose_pyro.telluric import xtellcor as xt

log = logging.getLogger(__name__)
F32 = np.float32


def telluric_filenames(telluric: str) -> tuple[str, str]:
    """``fire_telluric_filenames``: ``Obj_2030_2031.fits`` -> (``Tel_2030_2031_tellspec.fits``, ``Tel_2030_2031``)."""
    base = Path(telluric).name
    out = "Tel" + base[3:]
    stem = out.split(".")[0]
    return stem + "_tellspec.fits", stem


def _frame_numbers(path: str) -> list[str]:
    return re.findall(r"\d{4}", Path(path).stem)


def fire_stdcombine(objfiles, sigrej: float = 3.0, outfil: str | Path | None = None, outdir: str | Path = "Object",
                    fix_mask: bool = True) -> tuple[Path, np.ndarray]:
    """Port of ``fire_stdcombine``: combine several exposures of one A0 V star.

    Each later exposure is divided by a B-spline (30 breakpoints, all orders together) fit to
    its flux ratio to the first; per order, pixels deviating by more than ``sigrej`` sigma
    (after removing a 21-pixel running mean of the difference) are flagged and the stack is
    averaged with ``djs_avsigclip``. Output: ``Obj_<n1>_<n2>.fits`` with the first file's header.

    IDL quirks: the output rows are the *last* exposure's (WAVE, VAR... of that file);
    ``mask`` (1 = good) is passed as ``inmask`` (1 = bad), so un-flagged pixels are all
    "masked" (plain mean) and flagged pixels keep only the flagged values. ``fix_mask=True``
    (default, PUNCHLIST 47) inverts the mask (the evident intent); False reproduces IDL.
    Empty ``where`` results flag pixel 0 (IDL clips
    the ``-1`` subscript).
    Returns ``(path, combined_structure)``.
    """
    objfiles = [str(f) for f in objfiles]
    nfiles = len(objfiles)
    if nfiles == 1:
        return Path(objfiles[0]), objstruct.read(objfiles[0])[0]
    stack = []
    master_hdr = None
    ref = None
    tmp = None
    for i, f in enumerate(objfiles):
        tmp, hdr = objstruct.read(f)
        if i == 0:
            ref = tmp
            master_hdr = hdr
            stack.append(tmp.copy())
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.clip(tmp["FX"].astype(F32) / ref["FX"].astype(F32), 0, 10)
        ratio = np.nan_to_num(ratio, nan=0.0)
        wv = tmp["WAVE"].ravel()
        srt = np.argsort(wv, kind="stable")
        wv_sort = wv[srt]
        ratio_filt = ratio.ravel()[srt]
        gd = ratio_filt > 0
        sset, _, _ = bspline_iterfit(wv_sort[gd], ratio_filt[gd].astype(F32), nbkpts=30)
        tmp = tmp.copy()
        fit = bspline_valu(tmp["WAVE"].ravel(), sset).reshape(tmp["WAVE"].shape)
        tmp["FX"] = (tmp["FX"] / fit).astype(F32)
        stack.append(tmp)
    combined = tmp.copy()
    norder = len(ref)
    npix = ref["FX"].shape[1]
    for iord in range(norder):
        fxarr = np.zeros((nfiles, npix), dtype=F32)
        mask = np.ones((nfiles, npix), dtype=F32)
        for ifil in range(nfiles):
            fxarr[ifil] = stack[ifil]["FX"][iord]
            if ifil > 0:
                diff = (fxarr[ifil] - fxarr[0]).astype(F32)
                diff = diff - idl_smooth(diff, 20)
                _, _, sig = djs_iterstat(diff[diff != 0])
                hi = np.flatnonzero(diff > sigrej * sig)
                lo = np.flatnonzero(diff < -sigrej * sig)
                mask[ifil, hi if hi.size else [0]] = 0
                mask[0, lo if lo.size else [0]] = 0
        bad = mask == 0 if fix_mask else mask != 0         # IDL: inmask=mask with 1 = good
        combined["FX"][iord] = djs_avsigclip(fxarr, axis=0, inmask=bad)
    if outfil is None:
        nums = [Path(f).stem.split("_")[-1] for f in objfiles]
        outfil = Path(outdir) / ("Obj_" + "_".join(nums) + ".fits")
    objstruct.write(outfil, combined, master_hdr)
    return Path(outfil), combined


@dataclass
class TelluricRun:
    telluric: str
    tellspec_file: Path
    corrected_obj: Path | None
    result: object = None
    cancelled: bool = False


def fire_telluric(fire, objstrfile: str, reduxdir: str | Path, outdir: str | Path, clobber: bool = False,
                  choose_tellurics: Callable | None = None, kernel_choice: xt.KernelChoice | None = None,
                  shifts=None, auto_shift: bool = False, rawpath: str | Path | None = None,
                  interactive=None, quick: bool = False, name: str | None = None, fix_idl_bugs: bool = True,
                  **xtellcor_kwargs) -> TelluricRun:
    """Headless ``fire_telluric`` for one science object structure (e.g. ``Obj_2026.fits``).

    ``fire``: :class:`firehose_pyro.io.firestrct.FireStruct`. ``reduxdir``: reduction directory
    holding ``Object/`` (inputs). ``outdir``: where products go (combined telluric,
    ``Tel_*``, corrected ``Obj_*``); existing ``Tel_*_tellspec.fits`` are looked up in
    ``outdir``. ``choose_tellurics(list_of_objfiles) -> list`` replaces the IDL selection
    widget (default: all exposures, which are then combined). ``kernel_choice``: needed
    when the telluric spectrum has to be built; if ``None`` and an existing ``_tellspec`` (being
    rebuilt with ``clobber``) records one (``KC*`` keywords, :data:`xtellcor.CHOICE_KEYWORDS`),
    that choice and its recorded xscalelines edits are used.

    ``interactive``: optional object standing in for the IDL widgets (the Qt panels of
    :mod:`firehose_pyro.gui.telluric_panels`; no Qt here). Any of these methods is used if present:

    * ``choose_tellurics(telobjs) -> list | None`` (``fire_telluric`` selection widget);
    * ``xtellcor(std=, obj=, bmag=, vmag=, kernel_choice=, scale_edit=, shifts=, stdfile=, objfile=,
      name=, outname=) -> XtellcorResult | None`` (the ``fire_xtellcor`` panel, steps 1-5);
    * ``finish_shifts(tellspec_file=, obj=, shifts=, objfile=, name=) -> shifts | None``
      (``fire_xtellcor_finish`` panel: per-order shifts before correcting).

    ``None`` from any of them means the user cancelled: nothing is written and the returned
    run has ``cancelled=True``. ``quick`` (IDL ``/QUICK``, cleared by ``clobber``): no selection
    widget (all exposures; IDL took the newest matching file) and no finish panel (the stored
    shifts are applied). ``name``: object name for panel titles.

    ``fix_idl_bugs`` (default True): the stdcombine mask, mirror-order scale curve, allshift
    windows, SKY re-multiplication and ``SHIFTnn`` labels are fixed (module docstring); False
    reproduces IDL. Explicit ``fix_scale_order``/``allshift_windows`` in ``xtellcor_kwargs`` win.
    """
    xtellcor_kwargs.setdefault("fix_scale_order", fix_idl_bugs)
    xtellcor_kwargs.setdefault("allshift_windows", fix_idl_bugs)
    reduxdir, outdir = Path(reduxdir), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if clobber:
        quick = False                   # IDL: "/Clobber eradicates /Quick!"
    if interactive is not None and choose_tellurics is None and not quick:
        choose_tellurics = getattr(interactive, "choose_tellurics", None)
    rec = next(r for r in fire if Path(str(r.objstrfile).strip()).name == Path(objstrfile).name)
    ntell = int(rec.num_tfiles) or len([t for t in str(rec.tfiles).split(";") if t.strip()])
    telobjs = [reduxdir / "Object" / Path(rec.get("tobjstrfile", std=k + 1, donotset=True)).name
               for k in range(ntell)]
    if ntell > 1:
        chosen = choose_tellurics(telobjs) if choose_tellurics else telobjs
        if chosen is None or len(chosen) == 0:
            return TelluricRun("", Path(), None, cancelled=True)
        if len(chosen) == 1:
            telluric = Path(chosen[0])
        else:
            telluric, _ = fire_stdcombine(chosen, sigrej=3, outdir=outdir, fix_mask=fix_idl_bugs)
    else:
        telluric = telobjs[0]
    bmag = float(str(rec.tbmags).split(";")[0])
    vmag = float(str(rec.tvmags).split(";")[0])
    tellfile, stem = telluric_filenames(str(telluric))
    tellcor = outdir / tellfile
    sci_in = reduxdir / "Object" / Path(objstrfile).name
    sci_out = outdir / Path(objstrfile).name
    obj = tio.readspec_jjb(sci_in)
    if tellcor.exists() and not clobber:
        finish_shifts = None if quick else getattr(interactive, "finish_shifts", None)
        if finish_shifts is not None:
            start = tio.fire_readspec(tellcor).shifts if shifts is None else shifts
            shifts = finish_shifts(tellspec_file=tellcor, obj=obj, shifts=np.asarray(start, dtype=np.float64),
                                   objfile=sci_in, name=name)
            if shifts is None:
                return TelluricRun(str(telluric), tellcor, None, cancelled=True)
        corspec, nn, tel = xt.finish(tellcor, obj, shifts=shifts)
        xt.write_finish(sci_in, corspec, nn, tel, sci_out, fix_sky=fix_idl_bugs)
        return TelluricRun(str(telluric), tellcor, sci_out)
    scale_edit = xtellcor_kwargs.pop("scale_edit", None)
    if tellcor.exists() and (kernel_choice is None or scale_edit is None):
        std_orders = tio.readspec_jjb(telluric).orders
        rec_choice, rec_edit = xt.recorded_choices(xt.read_header(tellcor), std_orders)
        if kernel_choice is None and rec_choice is not None:
            log.info("fire_telluric: using the kernel choice recorded in %s", tellcor.name)
            kernel_choice = rec_choice
            scale_edit = scale_edit or rec_edit
    std = tio.readspec_jjb(telluric)
    xt_panel = getattr(interactive, "xtellcor", None)
    if xt_panel is not None:
        res = xt_panel(std=std, obj=obj, bmag=bmag, vmag=vmag, kernel_choice=kernel_choice, scale_edit=scale_edit,
                       shifts=shifts, stdfile=Path(telluric), objfile=sci_in, name=name, outname=stem)
        if res is None:
            return TelluricRun(str(telluric), tellcor, None, cancelled=True)
    else:
        if kernel_choice is None:
            raise ValueError("fire_telluric: kernel_choice is needed to build a new telluric spectrum")
        res = xt.xtellcor(std, obj, bmag, vmag, kernel_choice, shifts=shifts, auto_shift=auto_shift,
                          scale_edit=scale_edit, **xtellcor_kwargs)
    raw = _raw_header(telluric, rawpath)
    grism = str(raw.get("GRISM", "")) if raw is not None else ""
    stdname = str(raw.get("OBJECT", std.hdr.get("OBJECT", ""))) if raw is not None else str(std.hdr.get("OBJECT", ""))
    xt.write_products(outdir, stem, res, Path(telluric).name, stdname, grism, bmag, vmag, sci_in, sci_out,
                      fix_sky=fix_idl_bugs, label_by_order=fix_idl_bugs)
    return TelluricRun(str(telluric), tellcor, sci_out, res)


def _raw_header(telluric, rawpath):
    """``fire_xtellcor_writefile``: header of ``raw/fire_<last number>.fits`` (GRISM, OBJECT)."""
    from astropy.io import fits
    num = Path(str(telluric)).stem.split("_")[-1]
    for d in [Path("raw"), Path(rawpath) if rawpath else None]:
        if d is None:
            continue
        p = d / f"fire_{num}.fits"
        if p.exists():
            return fits.getheader(p)
    return None
