"""Consistency passes run after building or editing a firestrct.

Ports of:
    Utils/update_firestrct_sci_info.pro      (update_firestrct_sci_info)
    Utils/update_firestrct_flat_arc_info.pro (update_firestrct_flat_arc_info)
    Utils/update_firestrct_tell_info.pro     (update_firestrct_tell_info)
"""
from __future__ import annotations

import logging
import os

from firehose_pyro.io import headers as H
from firehose_pyro.io.firestrct import FireStruct
from firehose_pyro.io.naming import is_empty, list_to_names

log = logging.getLogger(__name__)


def update_sci_info(fs: FireStruct) -> None:
    """Make obj_id and exptype agree: SCIENCE frames get ids > 0; others get -1.

    The exposure type is trusted over the id, as in IDL.
    """
    scis = set(fs.scis())
    if not scis:
        return
    pos = {i for i, r in enumerate(fs) if r.obj_id > 0}
    if pos == scis:
        return
    for i in sorted(pos - scis):
        r = fs[i]
        log.warning("%s has positive id %d but is labeled %s, not SCIENCE; setting id to -1",
                    r.fitsfile, r.obj_id, r.exptype)
        r.obj_id = -1
    for i in sorted(scis - pos):
        r = fs[i]
        msg = f"{r.fitsfile} has a negative id ({r.obj_id}) but is labeled SCIENCE!"
        obj = r.object.strip()
        if obj.upper() == "JUNK":
            msg += "  Object name is 'JUNK', so setting the id to -1."
            r.obj_id = -1
        else:
            same = [s.obj_id for s in fs if s.object.strip().upper() == obj.upper()]
            if same:
                new_id = H.mode(same)
                msg += f"  Assigning id {new_id}, the most common id among objects named {obj}."
                if new_id == -1:
                    msg += "  Since this id is -1, changing exptype to JUNK."
                    r.exptype = "JUNK"
            else:  # unreachable in practice (r itself matches); kept for parity with IDL
                new_id = max(s.obj_id for s in fs) + 1
                msg += f"  Assigning new id {new_id}."
            r.obj_id = new_id
        log.warning(msg)


def update_flat_arc_info(fs: FireStruct) -> None:
    """Fill flats/illums lists from processed flat headers (FLATS/NFLATS cards) and recount arcs."""
    idx = fs.scis() + fs.tells()
    if not idx:
        return
    for attr, list_attr, num_attr in (("pixflatfile", "flats", "num_flats"),
                                      ("illumflatfile", "illums", "num_illums")):
        for fname in sorted({getattr(fs[i], attr).strip() for i in idx}):
            if is_empty(fname):
                continue
            hdr = H.read_header(fname) if os.path.isfile(fname) else None
            if hdr is None:
                log.warning("cannot read processed flat %s", fname)
                continue
            members = [i for i in idx if getattr(fs[i], attr).strip().lower() == fname.lower()]
            for i in members:
                if "FLATS" in hdr:
                    setattr(fs[i], list_attr, str(hdr["FLATS"]).strip())
                if "NFLATS" in hdr:
                    setattr(fs[i], num_attr, int(hdr["NFLATS"]))
    for arcs in sorted({fs[i].arcs.strip() for i in idx}):
        if is_empty(arcs):
            continue
        n = len(list_to_names(arcs))
        for i in idx:
            if fs[i].arcs.strip().lower() == arcs.lower():
                fs[i].num_arcs = n


def update_tell_info(fs: FireStruct) -> None:
    """Validate each science frame's telluric list and copy the matched telluric's info."""
    for i in fs.scis():
        r = fs[i]
        if is_empty(r.tfiles) or r.tfiles.strip().lower() == "unknown":
            r.tfiles, r.tvmags, r.tbmags = "unknown", "NaN", "NaN"
            continue
        final: list[str] = []
        spots: list[int] = []
        for tfile in list_to_names(r.tfiles, nopath=True):
            hits = [j for j, t in enumerate(fs) if t.fitsfile.strip().lower() == tfile.lower()]
            if len(hits) != 1:
                log.warning("no unique match for telluric %s in firestrct (science file %s); ignoring it",
                            tfile, r.fitsfile)
                continue
            if fs[hits[0]].exptype.strip().upper() != "TELL":
                log.warning("matched file %s is labeled %s, not TELL (science file %s); ignoring it",
                            tfile, fs[hits[0]].exptype, r.fitsfile)
                continue
            final.append(tfile)
            spots.append(hits[0])
        if not final:
            log.warning("no telluric files matched to science frame %s (%s); consider editing the firestrct",
                        r.fitsfile, r.object)
            r.num_tfiles, r.tfiles, r.tvmags, r.tbmags, r.tellname = 0, "", "NaN", "NaN", ""
            continue
        r.set("num_tfiles", len(final))
        r.set("tfiles", final)
        best = fs[spots[-1]]
        r.set("tvmags", H.read_mag(best.magcat_comments, "V"))
        r.set("tbmags", H.read_mag(best.magcat_comments, "B"))
        r.tellname = best.object
        if is_empty(best.arcs):
            log.warning("no arc information stored for telluric %s (matched to %s)", best.fitsfile, r.fitsfile)
            r.num_tarcs = 0
        else:
            r.num_tarcs = len(list_to_names(best.arcs))
        r.tarcs = best.arcs
        if is_empty(best.flats):
            log.warning("no flat information stored for telluric %s (matched to %s)", best.fitsfile, r.fitsfile)
            r.num_tflats = 0
        else:
            r.num_tflats = len(list_to_names(best.flats))
        r.tflats = best.flats


def update_all(fs: FireStruct) -> None:
    """The three passes, in the order IDL ran them after an edit script."""
    update_sci_info(fs)
    update_flat_arc_info(fs)
    update_tell_info(fs)
