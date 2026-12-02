"""Build a firestrct from a directory of raw FIRE frames ("Generate Structure").

Port of Utils/fire_mkstrct.pro:
    fire_mkstrct, fire_guess_exptype, fire_exptype_match, fire_match_arcs,
    fire_match_tellurics, fire_calc_tell_weights, fire_assign_ids,
    fire_set_flat_tag, fire_match_flats

Only the non-interactive path is ported. The GUI never passed /INTERACTIVE,
and the interactive mode prompted on the IDL terminal.

Deviations from IDL (each also noted at the point in the code):
1. ``_set_flat_tag``: frames with no flat in their own slit region get the
   flat from the *nearest* region. IDL took ``MIN(flatregs - region)``, a
   signed difference, which always picked the earliest region.
2. ``build_firestrct`` raises if no flats exist and none were supplied. IDL
   called ``retall``.
3. ``OH_CAL``: science frames are wavelength-calibrated on their own OH lines from 500 s
   (:data:`MIN_TIME_FOR_OH`; IDL: 300 s). Shorter frames have too few OH lines for the slit-tilt
   fit (user report 2026-11-30: 300-307 s frames failed in several orders); owner decision
   2026-12-01. The pipeline applies the same limit at run time to structs made before.
"""
from __future__ import annotations

import glob
import logging
import os
from collections.abc import Sequence

import numpy as np

from firehose_pyro.io import firestrct_update
from firehose_pyro.io import headers as H
from firehose_pyro.io.catalog import CatalogEntry, default_telluric_catalog, match_catalog, read_catalog
from firehose_pyro.io.firestrct import FireRecord, FireStruct
from firehose_pyro.io.naming import fitnum, is_empty, is_fits, names_to_list, range_from_name

log = logging.getLogger(__name__)

MIN_TIME_FOR_OH = 500.0  # s; science frames at least this long are wavelength-calibrated on OH lines (IDL: 300)


# --------------------------------------------------------------------------- classification

def exptype_match(old: str, new: str) -> int:
    """IDL ``fire_exptype_match``: 1 if header and computed types agree, 0 if not, -1 for FireStarter.

    Only used for logging in the non-interactive path.
    """
    o, n = old.strip().upper(), new.strip().upper()
    if n == "FIRESTARTER":
        return -1
    if n == "ARC":
        return int(o in ("ARC", "ARCFILE", "THAR", "NENEAR", "AR", "FIRESTARTER"))
    if n == "FLAT":
        return int(o in ("FLAT", "FLATFILE", "PIXFLAT", "QUARTZH", "FIRESTARTER"))
    if n.startswith("JUNK"):
        return 0
    if n == "TELL":
        return int(o == "TELLURIC")
    if n == "DARK":
        return int(o == "TEST")
    if n == "LD":
        return 1
    return int(o == n)


def _pattern_match(name: str, patterns: Sequence[str] | None) -> bool:
    import fnmatch
    return any(fnmatch.fnmatch(name.upper(), p.upper()) for p in (patterns or []))


def guess_exptypes(fs: FireStruct, objcats: Sequence[str] | None = None, tellcats=True,
                   catpath: str | None = None, tellnames: Sequence[str] | None = None,
                   scinames: Sequence[str] | None = None) -> None:
    """Classify each exposure (IDL ``fire_guess_exptype``, non-interactive).

    Types: LD (prism mode), DARK, ARC, FLAT, JUNK, TEST, TELL, SCIENCE, or the
    raw object name for unrenamed 'FireStarter' frames. Catalog matches
    overwrite ``object`` with the catalog name and copy its comments.

    ``tellcats``: True for the packaged FIRE telluric list, a list of catalog
    files, or None/False for no telluric catalog.
    """
    if not len(fs):
        return
    epoch = ((fs[0].jd + H.JD_OFFSET) - 2451545.0) / 365.25 + 2000.0
    cat_objs: list[CatalogEntry] = []
    if objcats:
        cat_objs = read_catalog(objcats, path=catpath, curr_epoch=epoch)
        if not cat_objs:
            log.warning("none of the observing catalogs could be read; not using them")
    cat_tells: list[CatalogEntry] | None = None
    if tellcats:
        if tellcats is True:
            cat_tells = read_catalog(default_telluric_catalog(), curr_epoch=epoch)
        else:
            cat_tells = read_catalog(tellcats, path=catpath, curr_epoch=epoch)

    for r in fs:
        hdr = r.hdr
        if hdr is None:
            r.exptype = "unknown"
            r.append_warning("Bad_header")
            continue
        exptype = H.sxpar(hdr, "EXPTYPE")
        lamp = H.sxpar(hdr, "LAMP")
        mirror = H.sxpar(hdr, "MIRROR")
        grating = str(H.sxpar(hdr, "GRISM")).strip()
        obj = H.sxpar(hdr, "OBJECT")
        slit = H.sxpar(hdr, "SLIT")
        ra = H.coord_degrees(H.sxpar(hdr, "RA"), hours=False)
        dec = H.coord_degrees(H.sxpar(hdr, "DEC"), hours=False)
        exptype = exptype if isinstance(exptype, str) else str(exptype)
        file = r.fitsfile

        if not all(isinstance(v, str) for v in (obj, lamp, mirror)):
            r.append_warning("Bad_header")
            r.exptype = "unknown"
            continue

        def setg(guess: str, r=r, file=file, exptype=exptype) -> None:
            log.debug("%s: header exptype %s, computed %s (agree=%d)",
                      file, exptype, guess, exptype_match(exptype, guess))
            r.exptype = guess

        if grating != "Echelle":
            setg("LD")
            continue
        if slit == "DarkSlide":
            setg("DARK")
            continue
        if lamp in ("ThAr", "Ar"):
            if mirror == "Clear":
                log.warning("%s: ThAr/Ar lamp on but mirror is clear; data are junk", file)
                r.append_warning("ThAr or Ar lamp but no mirror")
                setg("JUNK")
            else:
                r.object = lamp
                setg("ARC")
            continue
        if lamp == "QuartzH":
            if mirror == "Clear":
                log.warning("%s: QuartzH lamp on but mirror is clear; data are junk", file)
                r.append_warning("QuartzH lamp, but no mirror")
                setg("JUNK")
            else:
                r.object = "QuartzH"
                setg("FLAT")
            continue
        if lamp != "Off":
            continue  # IDL left exptype untouched for any other lamp value
        if mirror == "Mirror":
            log.warning("%s: no lamps on, yet the mirror is in; not a real frame", file)
            r.append_warning("Mirror in, no lamps on")
            setg("JUNK")
            continue
        if "TEST" in obj.upper():
            setg("TEST")
            continue
        # telluric before science, in case user catalogs contain tellurics
        if cat_tells is not None:
            m = match_catalog(ra, dec, cat_tells)
            if m.index != -1:
                e = cat_tells[m.index]
                r.object, r.magcat_comments = e.name, e.comments
                r.set("tvmags", H.read_mag(e.comments, "V"))
                r.set("tbmags", H.read_mag(e.comments, "B"))
                setg("TELL")
                continue
        elif _pattern_match(obj, tellnames) or "HD" in obj.upper() or "HIP" in obj.upper():
            setg("TELL")
            continue
        if cat_objs:
            m = match_catalog(ra, dec, cat_objs)
            if m.index != -1:
                e = cat_objs[m.index]
                r.object, r.magcat_comments = e.name, e.comments
                setg("SCIENCE")
                continue
        elif _pattern_match(obj, scinames):
            setg("SCIENCE")
            continue
        if obj.upper() == "FIRESTARTER":
            guess = obj
        elif "FLAT" in obj.upper():
            guess = "FLAT"
        elif obj.upper() == "NENEAR":
            guess = "ARC"
        elif exptype.upper().startswith("TELL"):
            guess = "TELL"
        else:
            guess = "SCIENCE"
        setg(guess)


# --------------------------------------------------------------------------- matching

def _angles(fs: FireStruct, i: int, idx: Sequence[int]) -> np.ndarray:
    return H.calc_angle(fs[i].ra_deg, fs[i].dec_deg, [fs[j].ra_deg for j in idx], [fs[j].dec_deg for j in idx])


def match_arcs(fs: FireStruct, max_hours: float = 4.0, max_ang: float = 0.05) -> None:
    """Assign each science/telluric frame the best ThAr/Ar arc (IDL ``fire_match_arcs``).

    Candidates: arcs within ``max_hours`` and ``max_ang`` degrees. Among them,
    take the one closest in time. If other arcs were taken within 10 minutes of
    it, use the last one of that group.
    """
    obs = [i for i, r in enumerate(fs) if r.exptype.strip().upper() in ("SCIENCE", "TELL")]
    if not obs:
        log.warning("no science objects among these files; not matching arcs")
        return
    arcs = fs.indices("ARC")
    jd_arcs = np.array([fs[j].jd for j in arcs])
    for i in obs:
        r = fs[i]
        dt = np.abs(jd_arcs - r.jd)
        near = np.flatnonzero(dt <= max_hours / 24.0)
        if near.size == 0:
            log.info("no arcs within %g h of %s; arc unknown", max_hours, r.fitsfile)
            # IDL set ARCFITS (not ARCFILE) here; reproduced
            r.arcfits, r.num_arcs = "unknown", 0
            r.append_warning("No arcs taken")
            continue
        angs = _angles(fs, i, [arcs[k] for k in near])
        close = np.flatnonzero(angs <= max_ang)
        if close.size == 0:
            log.info("no arcs within %g deg of %s; arc unknown", max_ang, r.fitsfile)
            r.arcfile, r.num_arcs = "unknown", 0
            r.append_warning("No arcs taken")
            continue
        pick = close[0]
        if close.size > 1:
            dts = dt[near][close]
            best = close[np.argsort(dts, kind="stable")[0]]
            jd_c = jd_arcs[near][close]
            contenders = np.flatnonzero(np.abs(jd_c - jd_arcs[near][best]) < 10.0 / 1440.0)
            winner = contenders[np.argsort(jd_c[contenders], kind="stable")[-1]]
            pick = close[winner]
        best_arc = fs[arcs[near[pick]]]
        r.arcfile = best_arc.fitsfile
        r.arcs = names_to_list(r.arcfile)
        r.num_arcs = 1


def tell_weights(angs, am_diffs, hr_diffs, max_ang, max_am, max_hr) -> np.ndarray:
    """IDL ``fire_calc_tell_weights``: product of linear angle, airmass and time weights."""
    angs, am_diffs, hr_diffs = map(np.asarray, (angs, am_diffs, hr_diffs))
    w_ang = np.where(angs > max_ang, 0.0, (max_ang - angs) / max_ang)
    w_am = np.where(am_diffs > max_am, 0.0, (max_am - am_diffs) / max_am)
    w_hr = np.where(hr_diffs > max_hr, 0.0, (max_hr - np.maximum(hr_diffs, 1.0)) / max_hr)
    return w_ang * w_am * w_hr


def match_tellurics(fs: FireStruct, max_hours: float = 3.0, max_ang: float = 90.0,
                    max_am: float = 1.0, group_cut: float = 5.0 / 60.0) -> None:
    """Assign each science frame a telluric set (IDL ``fire_match_tellurics``).

    Tellurics are grouped into consecutive runs within ``group_cut`` degrees.
    The best single telluric (by ``tell_weights``) selects its whole group.
    """
    scis = fs.scis()
    if not scis:
        log.warning("no science objects among these files; not matching tellurics")
        return
    tells = fs.tells()
    if not tells:
        log.warning("no frames labeled as tellurics; not matching tellurics")
        return
    group = [0]
    for k in range(1, len(tells)):
        off = _angles(fs, tells[k], [tells[k - 1]])[0]
        group.append(group[-1] + (1 if off > group_cut else 0))
    group = np.array(group)
    jd_t = np.array([fs[j].jd for j in tells])
    for i in scis:
        r = fs[i]
        near = np.flatnonzero(np.abs(jd_t - r.jd) <= max_hours / 24.0)
        if near.size == 0:
            log.info("no tellurics within %g h of %s; telluric unknown", max_hours, r.fitsfile)
            r.tfiles = "unknown"
            continue
        cand = [tells[k] for k in near]
        w = tell_weights(_angles(fs, i, cand),
                         np.abs(r.airmass - np.array([fs[j].airmass for j in cand])),
                         np.abs(jd_t[near] - r.jd) * 24.0, max_ang, max_am, max_hours)
        best = int(np.flatnonzero(w == w.max())[0])
        if w[best] == 0.0:
            r.tfiles = "unknown"
            continue
        members = [tells[k] for k in np.flatnonzero(group == group[near[best]])]
        r.tfiles = names_to_list([fs[j].fitsfile for j in members])
        bt = fs[tells[near[best]]]
        r.tarcs = bt.arcs
        r.set("tvmags", H.read_mag(bt.magcat_comments, "V"))
        r.set("tbmags", H.read_mag(bt.magcat_comments, "B"))


def assign_ids(fs: FireStruct, max_ang: float = 5.0 / 60.0) -> None:
    """Give science frames within ``max_ang`` degrees of each other the same obj_id (IDL ``fire_assign_ids``)."""
    scis = fs.scis()
    next_id = 1
    for i in scis:
        if fs[i].obj_id != -1:
            continue
        angs = _angles(fs, i, scis)
        for k in np.flatnonzero(angs < max_ang):
            fs[scis[k]].obj_id = next_id
        next_id += 1


# --------------------------------------------------------------------------- flats

def flat_regions(fs: FireStruct) -> np.ndarray:
    """Region index per frame; a new region starts whenever the slit changes.

    As in IDL, 'DARK' and '0.75' slit values never start a new region, and
    unreadable slit values stay in the current one.
    """
    regions = np.zeros(len(fs), dtype=int)
    index, previous = 0, "Nonsense"
    for i, r in enumerate(fs):
        slit = r.slit.strip()
        if not (is_empty(slit) or slit.lower() == "unknown") and slit != previous \
                and slit.upper() != "DARK" and slit != "0.75":
            index += 1
            previous = slit
        regions[i] = index
    return regions


def _set_flat_tag(fs: FireStruct, flatfiles: Sequence[str] | None, flat_idx: list[int],
                  flatnums: np.ndarray, region: np.ndarray, attr: str) -> None:
    """Assign processed flat products to frames by slit region (IDL ``fire_set_flat_tag``)."""
    if not flatfiles:
        log.warning("%s files not given; not matching them", attr)
        return
    flatregs = []
    for ff in flatfiles:
        lo, hi = range_from_name(ff)
        if lo in flatnums:
            minspot = flat_idx[int(np.flatnonzero(flatnums == lo)[0])]
            maxspot = (flat_idx[int(np.flatnonzero(flatnums == hi)[0])] if hi in flatnums
                       else max(flat_idx[k] for k in np.flatnonzero(flatnums < hi)))
            if region[minspot] != region[maxspot]:
                raise ValueError(f"processed flat {ff} spans more than one slit region")
        else:
            # an illumination flat taken while pointing at a telluric
            log.warning("flat file %s (%d) not labeled as a flat; checking tellurics", ff, lo)
            cand = [i for i, r in enumerate(fs) if r.exptype.strip().upper() in ("FLAT", "TELL")]
            hits = [i for i in cand if int(fitnum(fs[i].fitsfile)) == lo]
            if not hits:
                log.warning("cannot place flat file %s; skipping it", ff)
                continue
            minspot = hits[0]
            fs[minspot].object, fs[minspot].exptype = "IllumFlat", "FLAT"
            fs[minspot].append_warning("Telluric in slit during this sky flat")
        reg = region[minspot]
        flatregs.append((reg, ff))
        for j in np.flatnonzero(region == reg):
            setattr(fs[j], attr, ff)
    if not flatregs:
        return
    regs = np.array([g for g, _ in flatregs])
    nbad = 0
    for j, r in enumerate(fs):
        if is_fits(getattr(r, attr)) or r.exptype == "LD":
            continue
        # Deviation: IDL used MIN(flatregs - region), a signed difference that
        # always chose the earliest region. Use the nearest region instead.
        best = int(np.argmin(np.abs(regs - region[j])))
        setattr(r, attr, flatregs[best][1])
        r.append_warning(f"Questionable match with {attr}")
        nbad += 1
    if nbad:
        log.warning("%d files matched with a %s taken after the slit was changed", nbad, attr)


def match_flats(fs: FireStruct, pixflats=None, illumflats=None, omasks=None, ostrs=None) -> None:
    """Assign processed flats, order masks, order structures and pixel images (IDL ``fire_match_flats``)."""
    region = flat_regions(fs)
    flat_idx = [i for i, r in enumerate(fs) if "FLAT" in r.exptype.upper()]
    if not flat_idx:
        if pixflats and illumflats and omasks and len(pixflats) == len(illumflats) == len(omasks) == 1:
            log.warning("no raw flat frames; assigning the supplied flats to all frames")
            for r in fs:
                r.pixflatfile, r.illumflatfile, r.orderfile = pixflats[0], illumflats[0], omasks[0]
        else:
            raise ValueError("no raw or processed flats found; make flats first")
    else:
        flatnums = np.array([int(fitnum(fs[i].fitsfile)) for i in flat_idx])
        _set_flat_tag(fs, pixflats, flat_idx, flatnums, region, "pixflatfile")
        _set_flat_tag(fs, illumflats, flat_idx, flatnums, region, "illumflatfile")
        _set_flat_tag(fs, omasks, flat_idx, flatnums, region, "orderfile")
    ostrs = list(ostrs or [])
    warned: set[str] = set()

    def warn_once(msg: str, name: str) -> None:
        if name not in warned:
            warned.add(name)
            log.warning(msg, name)

    for r in fs:
        if "Orders_" in r.orderfile and r.orderfile.count("Orders_") == 1:
            name = r.orderfile.replace("Orders_", "OStr_fire_")
            if name in ostrs:
                r.ordr_str_file = name
            else:
                warn_once("order structure file %s does not exist; leaving ordr_str_file empty", name)
                r.ordr_str_file = ""
        else:
            r.ordr_str_file = ""
        if "Pixflat_" in r.pixflatfile and r.pixflatfile.count("Pixflat_") == 1:
            name = r.pixflatfile.replace("Pixflat_", "piximg_flats_")
            if os.path.isfile(name):
                r.piximgfile = name
            else:
                warn_once("pixel image file %s does not exist; leaving piximgfile empty", name)
                r.piximgfile = ""
        else:
            r.piximgfile = ""


# --------------------------------------------------------------------------- driver

def read_raw_records(rawpath: str) -> FireStruct:
    """One record per ``fire*.fits`` in ``rawpath``, filled from its header."""
    path = rawpath.rstrip("/") + "/"
    files = sorted(glob.glob(os.path.join(path, "fire*.fits")))
    log.info("%d raw frames in %s", len(files), path)
    fs = FireStruct()
    for f in files:
        r = FireRecord(fitsfile=os.path.basename(f))
        hdr = H.read_header(f)
        if hdr is None:
            r.exptype = "ERROR"
            r.append_warning("Bad header")
            fs.append(r)
            continue
        r.rawpath, r.hdr = path, hdr
        r.run = str(H.sxpar(hdr, "NIGHT"))
        slitpos = H.sxpar(hdr, "SLITPOS")
        if slitpos in ("A", "B"):
            r.posslit = slitpos
        for name in ("exptime", "object", "ra_deg", "dec_deg", "airmass", "exptype", "jd"):
            r.get(name)
        slit = H.sxpar(hdr, "SLIT")
        if not isinstance(slit, str) or slit.strip() == "0":
            r.slit = "unknown"
        elif slit == "DarkSlide":
            r.slit = "DARK"
        else:
            r.slit = slit.split("_")[0]
        fs.append(r)
    return fs


def build_firestrct(rawpath: str, pixflats=None, illumflats=None, omasks=None, ostrs=None,
                    objcats: Sequence[str] | None = None, tellcats=True, catpath: str | None = None,
                    tellnames: Sequence[str] | None = None,
                    scinames: Sequence[str] | None = None) -> FireStruct:
    """Build the firestrct for a night (IDL ``fire_mkstrct`` as the GUI called it).

    ``pixflats``/``illumflats``/``omasks``/``ostrs``: processed products, as
    listed from the reduction directory's ``Flat/`` folder.
    """
    fs = read_raw_records(rawpath)
    guess_exptypes(fs, objcats=objcats, tellcats=tellcats, catpath=catpath,
                   tellnames=tellnames, scinames=scinames)
    match_arcs(fs)
    match_tellurics(fs)
    match_flats(fs, pixflats=pixflats, illumflats=illumflats, omasks=omasks, ostrs=ostrs)
    assign_ids(fs)
    for i in fs.scis():
        fs[i].oh_cal = 1 if fs[i].exptime >= MIN_TIME_FOR_OH else 0
    fs.fill_objstr_filenames()
    firestrct_update.update_flat_arc_info(fs)
    firestrct_update.update_tell_info(fs)
    return fs


def list_flat_products(reduxdir: str) -> dict[str, list[str]]:
    """Processed flat products in ``<reduxdir>/Flat``, as the GUI listed them for fire_mkstrct."""
    d = os.path.join(reduxdir, "Flat")
    pat = {"pixflats": "Pixflat*", "illumflats": "Illumflat*", "omasks": "Orders*", "ostrs": "OStr*"}
    return {k: sorted(glob.glob(os.path.join(d, p))) for k, p in pat.items()}
