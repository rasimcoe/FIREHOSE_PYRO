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

IDL quirk in ``fire_stdcombine`` (reproduced with ``fix_mask=False``; see :func:`fire_stdcombine`):
the combined structure is a copy of the *last* exposure (its WAVE and VAR, not rescaled).

Deviations: IDL bugs fixed by default (owner decision 2026-11-27);
``fire_telluric(fix_idl_bugs=False)`` (the GUI with ``--idl2019``) reproduces them all:

* (PUNCHLIST 47) ``fire_stdcombine``'s outlier rejection is replaced by a symmetric one
  (owner design 2026-12-01): each exposure is scaled by a constant to the brightest, and values
  more than ``sigrej`` local-noise units from the per-pixel median are dropped
  (:func:`_stdcombine_robust`). IDL passes its 1 = good mask where ``djs_avsigclip`` expects
  1 = bad, so it keeps the *higher* value at every flagged pixel (positive spikes); simply
  inverting the mask (the first fix, v1.0-1.1) drops the higher value instead and printed
  one-pixel dips into telluric-corrected spectra (``fix_mask``);
* (48, 49b, 49c, 52) the xtellcor fixes listed in :mod:`firehose_pyro.telluric.xtellcor`.
"""
from __future__ import annotations

import logging
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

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
                    fix_mask: bool = True, window: int = 51) -> tuple[Path, np.ndarray]:
    """Port of ``Flux/fire_stdcombine.pro`` (``fire_stdcombine``): combine several exposures of one A0 V star.

    Default (``fix_mask=True``, PUNCHLIST 47): :func:`_stdcombine_robust` -- constant scaling to the
    brightest exposure, rejection beyond ``sigrej`` times the local noise (``window`` pixels) from the
    per-pixel median, mean of the rest, variance propagated; the output carries the brightest
    exposure's rows and header. ``fix_mask=False`` reproduces IDL, described below.

    IDL: each later exposure is divided by a B-spline (30 breakpoints, all orders together) fit to
    its flux ratio to the first; per order, pixels deviating by more than ``sigrej`` sigma
    (after removing a 21-pixel running mean of the difference) are flagged and the stack is
    averaged with ``djs_avsigclip``. Output: ``Obj_<n1>_<n2>.fits`` with the first file's header.

    IDL quirks: the output rows are the *last* exposure's (WAVE, VAR... of that file);
    ``mask`` (1 = good) is passed as ``inmask`` (1 = bad), so un-flagged pixels are all
    "masked" (plain mean) and flagged pixels keep only the flagged values, i.e. the higher of the
    pair. Empty ``where`` results flag pixel 0 (IDL clips the ``-1`` subscript).
    Returns ``(path, combined_structure)``.
    """
    objfiles = [str(f) for f in objfiles]
    nfiles = len(objfiles)
    if nfiles == 1:
        return Path(objfiles[0]), objstruct.read(objfiles[0])[0]
    if outfil is None:
        nums = [Path(f).stem.split("_")[-1] for f in objfiles]
        outfil = Path(outdir) / ("Obj_" + "_".join(nums) + ".fits")
    if fix_mask:
        objs, hdrs = zip(*(objstruct.read(f) for f in objfiles), strict=True)
        combined, iref, info = _stdcombine_robust(list(objs), sigrej=sigrej, window=window)
        log.info("fire_stdcombine: scaled to %s (factors %s); rejected %d of %d values",
                 Path(objfiles[iref]).name, ", ".join(f"{s:.3f}" for s in info["scale"]),
                 info["nrej"], info["nval"])
        objstruct.write(outfil, combined, hdrs[iref])
        return Path(outfil), combined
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
        bad = mask != 0                                    # IDL: inmask=mask with 1 = good
        combined["FX"][iord] = djs_avsigclip(fxarr, axis=0, inmask=bad)
    objstruct.write(outfil, combined, master_hdr)
    return Path(outfil), combined


def _running_robust_sigma(absz: np.ndarray, window: int) -> np.ndarray:
    """Local noise scale: 1.4826 x the median of ``|z|`` over ``window`` pixels, pooled over the rows.

    ``absz`` is ``(nrow, npix)`` (e.g. one row per pair of exposures) with NaN where a value is missing.
    Pixels with too few values in their window fall back to the order's median; the result is >= 1e-6.
    """
    nexp, npix = absz.shape
    half = window // 2
    pad = np.pad(absz, ((0, 0), (half, half)), constant_values=np.nan)
    win = np.lib.stride_tricks.sliding_window_view(pad, window, axis=1)      # (nexp, npix, window)
    pooled = np.moveaxis(win, 0, 1).reshape(npix, nexp * window)
    count = np.sum(np.isfinite(pooled), axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(pooled, axis=1)
        glob = np.nanmedian(absz)
    if not np.isfinite(glob):
        glob = 1.0 / 1.4826
    med = np.where((count >= 10) & np.isfinite(med), med, glob)
    return np.maximum(1.4826 * med, 1e-6)


def _stdcombine_robust(objs: list, sigrej: float = 3.0, window: int = 51, minsn: float = 10.0):
    """Symmetric combination of telluric exposures (PUNCHLIST 47; owner design 2026-12-01).

    1. **Scale**: one constant per exposure, the median of ``FX_ref / FX_i`` over pixels with
       S/N > ``minsn`` in both, where ``ref`` is the exposure with the highest median flux
       (seeing and slit losses); ``FX`` is multiplied by it and ``VAR``/``NOVAR`` by its square.
    2. **Reject**, per order and pixel, from the scaled values:

       The noise is measured locally: the robust scatter (:func:`_running_robust_sigma`, ``window``
       pixels) of the pairwise differences ``|FX_i - FX_j| / sqrt(VAR_i + VAR_j)``, i.e. the
       ratio of the actual to the formal noise (1 when ``VAR`` is right). Pairwise differences
       are unbiased for any number of exposures; residuals from a 3-4 value median are not
       (they understate the noise and over-reject).

       * 3 or more exposures: values with ``|FX_i - median| / sqrt(VAR_i)`` above ``sigrej``
         times the local scale are dropped. If every value at a pixel is dropped, the one
         closest to the median is kept.
       * 2 exposures: the pair is flagged when its difference exceeds ``sigrej`` local-noise
         units; the exposure that departs more from its own neighbours (5-pixel running median,
         in units of its sigma) is dropped, but only if it departs by more than ``sigrej``
         local-noise units and the other one by less, or by less than a third as much (a
         one-pixel feature in one exposure only). Otherwise the two are averaged: where both
         depart (an absorption line whose depth changed between the exposures) dropping the
         deeper one would fill in the lines, and where neither does the choice would be
         arbitrary. With two values nothing can say for sure which is wrong, so a glitch inside
         a sharp line is averaged (halved), not removed; three or more exposures are needed for
         a reliable choice there.

    3. **Combine**: plain mean of the survivors (not inverse-variance weighted: the boxcar
       ``VAR`` contains the counts, which would bias a weighted mean low);
       ``VAR = sum(VAR_i) / n^2`` (same for ``NOVAR``).

    Pixels where an exposure has ``VAR <= 0`` (or non-finite values) are left out of every step.
    The output is a copy of the reference exposure's rows with ``FX``/``VAR``/``NOVAR`` replaced.
    Returns ``(combined, iref, info)`` with ``info = {'scale', 'nrej', 'nval'}``.
    """
    n = len(objs)
    fx = np.stack([np.asarray(o["FX"], dtype=np.float64) for o in objs])        # (n, norder, npix)
    var = np.stack([np.asarray(o["VAR"], dtype=np.float64) for o in objs])
    has_novar = "NOVAR" in objs[0].dtype.names
    novar = np.stack([np.asarray(o["NOVAR"], dtype=np.float64) for o in objs]) if has_novar else None
    good = np.isfinite(fx) & np.isfinite(var) & (var > 0)
    allgood = good.all(axis=0)

    level = np.array([np.median(fx[i][allgood]) if allgood.any() else np.median(fx[i][good[i]])
                      for i in range(n)])
    iref = int(np.argmax(level))
    scale = np.ones(n)
    for i in range(n):
        if i == iref:
            continue
        with np.errstate(all="ignore"):
            sn = allgood & (fx[i] / np.sqrt(np.where(good[i], var[i], 1)) > minsn) & \
                (fx[iref] / np.sqrt(np.where(good[iref], var[iref], 1)) > minsn)
        if sn.sum() >= 100:
            scale[i] = float(np.median(fx[iref][sn] / fx[i][sn]))
        elif level[i] > 0:
            scale[i] = float(level[iref] / level[i])
    fx = fx * scale[:, None, None]
    var = var * scale[:, None, None] ** 2
    if has_novar:
        novar = novar * scale[:, None, None] ** 2
    sig = np.sqrt(np.where(good, var, np.nan))
    fxg = np.where(good, fx, np.nan)

    keep = good.copy()
    norder = fx.shape[1]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    for q in range(norder):
        f, s, g = fxg[:, q], sig[:, q], good[:, q]
        ng = g.sum(axis=0)
        # local noise calibration: robust scatter of the pairwise differences in units of their formal sigma
        with np.errstate(all="ignore"):
            zpair = np.stack([np.abs(f[i] - f[j]) / np.sqrt(s[i] ** 2 + s[j] ** 2) for i, j in pairs])
        loc = _running_robust_sigma(zpair, window)
        if n == 2:
            both = g.all(axis=0)
            flag = both & (zpair[0] > sigrej * loc)
            if flag.any():
                dev = np.zeros((2, f.shape[1]))
                for i in range(2):
                    fi = np.where(g[i], f[i], 0.0)
                    nb = median_filter(fi, 5, mode="nearest")
                    with np.errstate(all="ignore"):
                        dev[i] = np.abs(fi - nb) / s[i]
                worse = np.where(dev[0] >= dev[1], 0, 1)
                worse_dev = np.maximum(dev[0], dev[1])
                other_dev = np.where(worse == 0, dev[1], dev[0])
                # only a feature that one exposure alone shows is a glitch; where both depart from their
                # neighbours (an absorption line whose depth differs between the exposures), or neither
                # does (a broader difference), average them
                flag &= (worse_dev > sigrej * loc) & ((other_dev < sigrej * loc) | (worse_dev > 3 * other_dev))
                for i in range(2):
                    keep[i, q] &= ~(flag & (worse == i))
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(f, axis=0)
            with np.errstate(all="ignore"):
                z = (f - med[None, :]) / s
                rej = g & (np.abs(z) > sigrej * loc[None, :])
            keep[:, q] &= ~rej
            none = (ng > 0) & ~keep[:, q].any(axis=0)
            if none.any():                           # everything rejected: fall back to the median
                closest = np.nanargmin(np.where(g[:, none], np.abs(f[:, none] - med[none]), np.inf), axis=0)
                keep[closest, q, np.flatnonzero(none)] = True

    nk = keep.sum(axis=0)
    with np.errstate(all="ignore"):
        cfx = np.where(nk > 0, np.sum(np.where(keep, fx, 0.0), axis=0) / nk, 0.0)
        cvar = np.where(nk > 0, np.sum(np.where(keep, var, 0.0), axis=0) / nk ** 2, 0.0)
        cnov = np.where(nk > 0, np.sum(np.where(keep, novar, 0.0), axis=0) / nk ** 2, 0.0) if has_novar else None
    combined = objs[iref].copy()
    combined["FX"] = cfx.astype(combined["FX"].dtype)
    combined["VAR"] = cvar.astype(combined["VAR"].dtype)
    if has_novar:
        combined["NOVAR"] = cnov.astype(combined["NOVAR"].dtype)
    wdiff = max(float(np.max(np.abs(np.asarray(o["WAVE"], dtype=np.float64) - combined["WAVE"]))) for o in objs)
    if wdiff > 1e-3:
        log.warning("fire_stdcombine: exposures are on different wavelength grids (max %.3g A); "
                    "combining pixel by pixel on the reference grid", wdiff)
    return combined, iref, dict(scale=scale, nrej=int(good.sum() - keep[good].sum()), nval=int(good.sum()))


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
