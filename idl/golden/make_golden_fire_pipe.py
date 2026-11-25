#!/usr/bin/env python
"""Generate an instrumented copy of the legacy ``Utils/fire_pipe.pro``.

The copy is identical to the original except that a ``fire_golden_dump`` call
is inserted after each pipeline stage. The inserted calls are no-ops unless
``FIRE_GOLDEN_DIR`` is set. Put ``idl/golden/pro`` ahead of the legacy
FIREHOSE directory on ``IDL_PATH``, and the GUI picks up this version
transparently.

Usage::

    python idl/golden/make_golden_fire_pipe.py /path/to/legacy/FIREHOSE

Writes ``idl/golden/pro/fire_pipe.pro``. The script fails loudly if any
expected stage is not found, e.g. after an upstream edit to fire_pipe.pro.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

# Each rule: regex matched against the first line of an IDL statement,
# expected number of matches, and a function that builds the dump call.
# 'frame' is the IDL variable holding the raw file being reduced.
RULES = [
    # --- calibration products read for the science frame ---
    (r"^\s*tset_slits\s*=\s*xmrdfits\(ordrfil,\s*1\)", 2,
     lambda f, m: f"fire_golden_dump, 'tset_slits', {f}, tset_slits, NAMES=['TSET_SLITS']"),
    (r"^\s*waveimg\s*=\s*xmrdfits\(t?wcimg\)", 2,
     lambda f, m: f"fire_golden_dump, 'waveimg', {f}, waveimg, NAMES=['WAVEIMG']"),
    # --- basic processing ---
    (r"^\s*fire_proc,\s*strtrim\(scifil,2\),\s*sciimg", 1,
     lambda f, m: f"fire_golden_dump, 'proc_sci', {f}, sciimg, sciivar, NAMES=['SCIIMG','SCIIVAR'], HDR=scihdr"),
    (r"^\s*fire_proc,\s*strtrim\(skyfil,2\),\s*skyimg", 1,
     lambda f, m: f"fire_golden_dump, 'proc_sky', {f}, skyimg, skyivar, NAMES=['SKYIMG','SKYIVAR']"),
    (r"^\s*fire_proc,\s*(wcfile|thar_fits|tarc),\s*(arcimg|tmparcimg|wcimg),\s*(\w+)", 4,
     lambda f, m: f"fire_golden_dump, 'proc_arc', {f}, {m[2]}, {m[3]}, NAMES=['ARCIMG','ARCIVAR']"),
    (r"^\s*fire_proc,\s*telfile,\s*sciimg", 1,
     lambda f, m: f"fire_golden_dump, 'proc_tel', {f}, sciimg, sciivar, NAMES=['SCIIMG','SCIIVAR'], HDR=scihdr"),
    (r"^\s*fire_proc,\s*strtrim\(refstarfile,2\),\s*refimg", 1,
     lambda f, m: f"fire_golden_dump, 'proc_ref', {f}, refimg, refivar, NAMES=['REFIMG','REFIVAR']"),
    # --- slit tilts / pixel image ---
    (r"^\s*piximg\s*=\s*fire_makescipix\(", 4,
     lambda f, m: f"fire_golden_dump, 'piximg', {f}, piximg, NAMES=['PIXIMG']"),
    (r"^\s*sky_piximg\s*=\s*fire_makescipix\(", 1,
     lambda f, m: f"fire_golden_dump, 'sky_piximg', {f}, sky_piximg, NAMES=['SKY_PIXIMG']"),
    # --- sky model ---
    (r"^\s*skyimage\s*=\s*fire_skymodel\(", 3,
     lambda f, m: f"fire_golden_dump, 'skymodel', {f}, skyimage, NAMES=['SKYIMAGE']"),
    (r"^\s*refsky\s*=\s*fire_skymodel\(", 1,
     lambda f, m: f"fire_golden_dump, 'refsky', {f}, refsky, NAMES=['REFSKY']"),
    # --- object finding (also save the image it was run on) ---
    (r"^\s*obj_strct\s*=\s*fire_findobj\(img_minsky=objfindimage", 1,
     lambda f, m: f"fire_golden_dump, 'findobj', {f}, obj_strct, objfindimage, NAMES=['OBJ_STRCT','IMG_MINSKY']"),
    (r"^\s*obj_strct\s*=\s*fire_findobj\(img_minsky=imgminsky", 1,
     lambda f, m: f"fire_golden_dump, 'findobj', {f}, obj_strct, imgminsky, NAMES=['OBJ_STRCT','IMG_MINSKY']"),
    # --- extraction (objstr is updated in place; outfil written by the routine) ---
    (r"^\s*result\s*=\s*fire_echextobj\(", 4,
     lambda f, m: f"fire_golden_dump, 'echextobj', {f}, obj_strct, outfil, objstrfil, NAMES=['OBJ_STRCT','OUTFIL','OBJSTRFIL']"),
]


def statement_end(lines: list[str], i: int) -> int:
    """Index of the last line of the IDL statement starting at line i."""
    j = i
    while True:
        code = lines[j].split(";", 1)[0].rstrip()
        if not code.endswith("$"):
            return j
        j += 1


def main(argv=None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if len(argv) != 1:
        print(__doc__)
        return 2
    src = Path(argv[0]) / "Utils" / "fire_pipe.pro"
    lines = src.read_text().splitlines()

    tel_loop = next(i for i, ln in enumerate(lines) if re.match(r"^\s*for\s+itel\s*=", ln))
    inserts: dict[int, str] = {}
    counts = [0] * len(RULES)
    for i, line in enumerate(lines):
        if line.lstrip().startswith(";"):
            continue
        for k, (pat, _, make) in enumerate(RULES):
            m = re.match(pat, line, re.IGNORECASE)
            if m:
                prev = lines[i - 1].split(";", 1)[0].rstrip()
                if prev.endswith("$"):
                    print(f"ERROR: line {i + 1} continues a previous statement; "
                          "inserting after it could break IDL syntax", file=sys.stderr)
                    return 1
                frame = "telfile" if i > tel_loop else "scifil"
                end = statement_end(lines, i)
                indent = re.match(r"^(\s*)", line).group(1)
                inserts[end] = indent + make(frame, m) + "   ;; GOLDEN"
                counts[k] += 1
                break

    bad = [(RULES[k][0], counts[k], RULES[k][1]) for k in range(len(RULES)) if counts[k] != RULES[k][1]]
    if bad:
        for pat, got, want in bad:
            print(f"ERROR: pattern {pat!r} matched {got} times, expected {want}", file=sys.stderr)
        return 1

    out = [";; GENERATED by FIREHOSE_PYRO idl/golden/make_golden_fire_pipe.py from legacy",
           ";; Utils/fire_pipe.pro.  Identical except for lines marked ';; GOLDEN'.",
           ";; Those lines do nothing unless FIRE_GOLDEN_DIR is set."]
    for i, line in enumerate(lines):
        out.append(line)
        if i in inserts:
            out.append(inserts[i])

    dst = Path(__file__).resolve().parent / "pro" / "fire_pipe.pro"
    dst.write_text("\n".join(out) + "\n")
    print(f"wrote {dst} with {len(inserts)} dump points")
    return 0


if __name__ == "__main__":
    sys.exit(main())
