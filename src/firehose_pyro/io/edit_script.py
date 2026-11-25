"""User edit scripts for the firestrct (``*firestrct_script.txt``).

Port of Utils/run_firestrct_script.pro. Format (see Doc/help_firestrct_script.txt)::

    ### exptype illumflatfi tfiles comments      <- template: firestrct tag names
    0001 SCIENCE Illumflat_0.60_0019.fits 0003;0004 Bad_seeing
    35-38 FLAT ...                                <- range of file numbers
    fire_101* ...                                 <- wildcard (needs the fire_ prefix)

* Lines starting with ``#``, ``;`` or ``%`` are comments (``### `` starts a template).
* Template words may be unambiguous, case-insensitive prefixes of tag names.
  Unknown or ambiguous words are reported and that column is ignored.
  ``fitsfile`` in a template is ignored.
* The first column selects files: a number, ``a-b`` range, ``fire_NNNN[.fits]``
  name, or a wildcard pattern.
* ``ARCS``/``ARCFILE`` are kept consistent with each other, as in IDL.
* Values can't contain spaces.

After all edits, the consistency passes in ``firestrct_update`` run.
"""
from __future__ import annotations

import glob
import logging
import os
from dataclasses import dataclass, field

from firehose_pyro.io import firestrct_update
from firehose_pyro.io.firestrct import FIELD_NAMES, FireStruct
from firehose_pyro.io.naming import fitnum, is_fits, list_to_names, nums_to_filenames

log = logging.getLogger(__name__)

SKIP = None  # template column to ignore


@dataclass
class ScriptResult:
    changes: int = 0
    errors: list[str] = field(default_factory=list)

    def error(self, msg: str) -> None:
        log.warning(msg)
        self.errors.append(msg)


def parse_template(line: str, result: ScriptResult) -> list[str | None]:
    """``### object slit obj_id`` -> ``['object', 'slit', 'obj_id']`` (None for ignored columns)."""
    words = line.split()[1:]
    if not words:
        result.error(f"cannot form a template from line {line!r}")
    template: list[str | None] = []
    for w in words:
        matches = [t for t in FIELD_NAMES if t.startswith(w.lower())]
        exact = [t for t in matches if t == w.lower()]
        if exact:
            matches = exact
        if len(matches) == 1:
            template.append(SKIP if matches[0] == "fitsfile" else matches[0])
        elif not matches:
            result.error(f"firestrct has no tag {w!r}; ignoring this column")
            template.append(SKIP)
        else:
            result.error(f"ambiguous template entry {w!r} matches {matches}; ignoring this column")
            template.append(SKIP)
    return template


def _select(fs: FireStruct, spec: str, result: ScriptResult) -> list[int]:
    spec = spec.strip()
    if spec.lower().startswith("fire") and not is_fits(spec):
        spec += ".fits"
    if is_fits(spec):
        return fs.find(spec)
    parts = spec.split("-")
    try:
        nums = list(range(int(parts[0]), int(parts[1]) + 1)) if len(parts) == 2 else [int(spec)]
    except ValueError:
        result.error(f"cannot interpret file selection {spec!r}; ignoring this line")
        return []
    if len(parts) > 2 or 0 in (nums[0], nums[-1]):
        result.error(f"bad file selection {spec!r}; ignoring this line")
        return []
    out: list[int] = []
    for name in nums_to_filenames(nums, nopath=True):
        hits = fs.find(name)
        if len(hits) > 1:
            result.error(f"multiple matches for {name}; ignoring this line")
            return []
        out += hits
    if not out:
        result.error(f"no files matched {spec!r}; ignoring this line")
    return out


def apply_line(fs: FireStruct, template: list[str | None], line: str, result: ScriptResult) -> None:
    entries = line.split()
    if len(entries) < len(template) + 1:
        result.error(f"not enough columns in line {line!r}")
        return
    idx = _select(fs, entries[0], result)
    if not idx:
        return
    for tag, value in zip(template, entries[1:], strict=False):
        if tag is SKIP:
            continue
        if tag == "arcs":
            if is_fits(value):
                log.warning("FITS name given for ARCS; assuming ARCFILE was meant")
                arcfile, arcs, full = value, fitnum(value), None
            else:
                arcs = value
                names = list_to_names(value, nopath=True)
                if len(names) != 1:
                    result.error("only one matched arc allowed per file; skipping this change")
                    continue
                arcfile = names[0]
                full = list_to_names(value, path=fs[idx[0]].rawpath or None)[0]
            if full is not None and not os.path.isfile(full):
                result.error(f"arc file {full} does not exist; skipping this change")
                continue
            for i in idx:
                fs[i].arcs, fs[i].arcfile = arcs, arcfile
        elif tag == "arcfile":
            arcfile = value if is_fits(value) else nums_to_filenames([int(value)], nopath=True)[0]
            for i in idx:
                fs[i].arcfile, fs[i].arcs = arcfile, fitnum(arcfile)
        else:
            for i in idx:
                try:
                    fs[i].set(tag, value)
                except ValueError:
                    result.error(f"cannot store {value!r} in {tag}; skipping")
                    break
        result.changes += 1


def run_script(fs: FireStruct, name: str | None = None, rawpath: str | None = None) -> ScriptResult:
    """Apply an edit script to ``fs`` in place, then run the consistency passes.

    Default script: ``firestrct_script.txt`` in the current directory, or the
    first ``*firestrct_script.txt`` in ``rawpath`` (as the IDL GUI did).
    """
    if name is None:
        if rawpath:
            found = sorted(glob.glob(os.path.join(rawpath, "*firestrct_script.txt")))
            name = found[0] if found else os.path.join(rawpath, "firestrct_script.txt")
        else:
            name = "firestrct_script.txt"
    result = ScriptResult()
    if not os.path.isfile(name):
        result.error(f"firestrct script {name} does not exist; structure not edited")
        return result
    template: list[str | None] | None = None
    with open(name) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("### "):
                template = parse_template(line, result)
            elif line.startswith(("#", ";", "%")) or not line.strip():
                continue
            elif template is None:
                result.error(f"data line before any template: {line!r}")
            else:
                apply_line(fs, template, line, result)
    firestrct_update.update_all(fs)
    return result
