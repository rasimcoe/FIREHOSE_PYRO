#!/usr/bin/env python
"""One-time conversion of legacy FIREHOSE (IDL) calibration assets.

IDL save files (``.sav`` / ``.idl``) are converted to multi-extension FITS:

* every saved variable becomes one extension, with ``EXTNAME`` set to the
  upper-cased IDL variable name;
* plain arrays become image HDUs;
* IDL structures become binary tables (one row per structure element);
* scalars are stored as keywords in the primary header.

Array axes follow numpy (C) order, i.e. **reversed** with respect to IDL. An
IDL ``fltarr(2048, 50)`` is read back as shape ``(50, 2048)``.

Text and FITS assets are copied unchanged. A ``MANIFEST.json`` records the
legacy path and SHA-256 of every source file, so each asset can be traced back
to the legacy repository.

Usage::

    python scripts/convert_idl_assets.py /path/to/legacy/FIREHOSE [--out src/firehose_pyro/data]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.io import readsav

# (legacy relative path, destination relative path)
# Echelle assets only; low-dispersion assets are added in Phase 7.
ASSETS: list[tuple[str, str]] = [
    # Detector / order / wavelength calibrations
    ("Calib/fire_badpix.fits.gz", "calib/fire_badpix.fits.gz"),
    ("Calib/FIRE_OH_BsplineSset.fits", "calib/FIRE_OH_BsplineSset.fits"),
    ("Calib/fire_wvmap_archive.fits.gz", "calib/fire_wvmap_archive.fits.gz"),
    ("Calib/fire_wvguess2.idl", "calib/fire_wvguess2.fits"),
    # Arc line lists and archived per-order wavelength guesses
    ("Arcs/FIRE_OH_R6000.lst", "arcs/FIRE_OH_R6000.lst"),
    ("Arcs/eso_thar_FIRE.lst", "arcs/eso_thar_FIRE.lst"),
    ("Arcs/OH_guess_v3.idl", "arcs/OH_guess_v3.fits"),      # fire_arc  (OH)
    ("Arcs/OH_guess_v5.idl", "arcs/OH_guess_v5.fits"),      # fire_arc2 (OH)
    ("Arcs/ThAr_guess_v5.idl", "arcs/ThAr_guess_v5.fits"),  # fire_arc  (ThAr)
    ("Arcs/ThAr_guess_v6.idl", "arcs/ThAr_guess_v6.fits"),  # fire_arc2 (ThAr)
    # Telluric correction (Spextool xtellcor)
    ("Spextool/data/lvega5.sav", "telluric/lvega5.fits"),
    ("Spextool/data/lvega99.sav", "telluric/lvega99.fits"),
    ("Spextool/data/atrans.sav", "telluric/atrans.fits"),
    ("Spextool/data/xputs.sav", "telluric/xputs.fits"),
    ("Spextool/data/HI.dat", "telluric/HI.dat"),
    ("Spextool/helpfiles/fire_xtellcor_helpfile.txt", "telluric/fire_xtellcor_helpfile.txt"),
    # Observing-catalog support
    ("Utils/FIRE_tellurics.cat", "catalog/FIRE_tellurics.cat"),
    ("Utils/magcat_template.sav", "catalog/magcat_template.fits"),
    # GUI
    ("Doc/fire_logo.bmp", "gui/fire_logo.bmp"),
    # Low-dispersion (prism) mode: archived NeNeAr arc for reidentification (fire_wstruct_ld REID_FILE) and
    # the line list the GUI passes (fire_wstruct_ld's default NeNeAr_fire.lst is not in the repo)
    ("LowDispersion/near_fed6.sav", "longslit/near_fed6.fits"),
    ("LowDispersion/NeAr_fire2.lst", "longslit/NeAr_fire2.lst"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _decode(x):
    return x.decode("ascii", errors="replace").rstrip() if isinstance(x, bytes) else x


def _column(values: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Turn one field of a readsav record array into a regular numpy column.

    Returns ``(column, lengths)``. ``lengths`` is ``None`` for regular fields.
    IDL pointer fields (e.g. xidl's ``fitstr.ffit``) are dereferenced by
    readsav into ragged arrays or ``None``. Those are flattened, padded with
    NaN to a common width, and ``lengths`` gives the number of valid elements
    per row (0 for a null pointer).
    """
    if values.dtype != object:
        return values, None
    items = list(values)
    if all(isinstance(v, (bytes, str)) for v in items):
        return np.array([_decode(v) for v in items]), None
    arrays = [v for v in items if isinstance(v, np.ndarray)]
    if arrays and all(isinstance(v, np.ndarray) for v in items):
        if arrays[0].dtype == object:  # array of strings (e.g. FIELDNAMES)
            return np.array([[_decode(s) for s in row] for row in items]), None
        if len({v.shape for v in items}) == 1:
            return np.stack(items), None
    if all(v is None or isinstance(v, np.ndarray) for v in items):  # ragged / pointer
        flat = [np.ravel(v) if v is not None else np.empty(0) for v in items]
        width = max(len(f) for f in flat) or 1
        out = np.full((len(flat), width), np.nan)
        for i, f in enumerate(flat):
            out[i, : len(f)] = f
        return out, np.array([len(f) for f in flat], dtype=np.int32)
    return np.array(items), None


def struct_to_table(rec: np.ndarray) -> Table:
    t = Table()
    for name in rec.dtype.names:
        col, lengths = _column(rec[name])
        t[name.lower()] = col
        if lengths is not None:
            t[name.lower() + "_n"] = lengths
            t[name.lower()].description = "IDL pointer field: NaN-padded, valid length in _n column"
    return t


def convert_sav(src: Path, dst: Path, provenance: dict) -> list[str]:
    data = readsav(str(src), python_dict=True)
    phdr = fits.Header()
    phdr["ORIGFILE"] = (provenance["legacy_path"], "legacy FIREHOSE file")
    phdr["ORIGSHA"] = provenance["sha256"]           # sha256 of legacy file
    phdr["LEGCOMMT"] = provenance["legacy_commit"]   # legacy repo commit
    phdr["AXORDER"] = ("numpy", "array axes reversed relative to IDL")
    hdus = [fits.PrimaryHDU(header=phdr)]
    names = []
    for var, val in data.items():
        extname = var.upper()
        if isinstance(val, np.ndarray) and val.dtype.names:
            hdus.append(fits.BinTableHDU(struct_to_table(val), name=extname))
        elif isinstance(val, np.ndarray):
            hdus.append(fits.ImageHDU(np.ascontiguousarray(val), name=extname))
        else:  # scalar
            phdr[extname[:8]] = (_decode(val.item() if hasattr(val, "item") else val),
                                 f"IDL scalar {var}")
        names.append(extname)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList(hdus).writeto(dst, overwrite=True)
    return names


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("legacy", type=Path, help="path to legacy FIREHOSE checkout")
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parents[1] / "src" / "firehose_pyro" / "data")
    args = ap.parse_args(argv)

    try:
        commit = subprocess.run(["git", "-C", str(args.legacy), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = "unknown"

    manifest = {"legacy_repo": "https://github.com/rasimcoe/FIREHOSE",
                "legacy_commit": commit, "assets": {}}
    for rel_src, rel_dst in ASSETS:
        src, dst = args.legacy / rel_src, args.out / rel_dst
        if not src.exists():
            print(f"MISSING  {rel_src}", file=sys.stderr)
            return 1
        prov = {"legacy_path": rel_src, "sha256": sha256(src), "legacy_commit": commit}
        if src.suffix in (".sav", ".idl"):
            prov["extensions"] = convert_sav(src, dst, prov)
            prov["action"] = "converted"
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            prov["action"] = "copied"
        manifest["assets"][rel_dst] = prov
        print(f"{prov['action']:9s} {rel_src} -> {rel_dst}")

    (args.out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
