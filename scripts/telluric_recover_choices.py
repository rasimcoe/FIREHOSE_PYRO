"""Recover the 2019 user's interactive telluric choices from the IDL products (golden bundle).

Writes ``tests/data/telluric_jan19_choices.json``: for each ``Tel_####_####_tellspec.fits``
the parsed header info (Vega velocity shift, B/V, kernel max/rms deviation), the science
frame that ``fire_xtellcor`` corrected first (matched by DAIRMASS), and for every science
frame corrected with it the per-order pixel shifts that reproduce its ``FLUX``
(:func:`firehose_pyro.validation.telluric_golden.recover_shifts`).

Usage: FIREHOSE_GOLDEN=... python scripts/telluric_recover_choices.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from firehose_pyro.io.firestrct import read_firestrct
from firehose_pyro.validation.telluric_golden import recover_shifts, redux_dir, tellspec_info


def main() -> int:
    redux = redux_dir()
    if redux is None:
        print("set FIREHOSE_GOLDEN", file=sys.stderr)
        return 1
    fs = read_firestrct(str(redux / "firestrct.fits"))
    out = {}
    for r in fs:
        if r.exptype.strip() != "SCIENCE":
            continue
        a, b = [t.strip() for t in str(r.tfiles).split(";")][:2]
        pair = f"{a}_{b}"
        tf = redux / "Object" / f"Tel_{pair}_tellspec.fits"
        if not tf.is_file():
            continue
        if pair not in out:
            info = tellspec_info(tf)
            out[pair] = {"info": info.__dict__, "xtellcor_frame": None, "frames": {}}
        name = Path(str(r.objstrfile).strip()).name
        sh, res = recover_shifts(tf, redux / "Object" / name)
        if np.all(np.isnan(sh)):
            continue
        dair = out[pair]["info"]["airmass"] - float(r.airmass)
        if abs(np.float32(dair) - np.float32(out[pair]["info"]["dairmass"])) < 1e-6:
            out[pair]["xtellcor_frame"] = name
        out[pair]["frames"][name] = {"shifts": [None if np.isnan(v) else round(float(v), 6) for v in sh],
                                     "residual": [None if np.isnan(v) else float(f"{v:.2e}") for v in res]}
        print(pair, name, np.round(sh, 4).tolist(), flush=True)
    path = Path(__file__).resolve().parents[1] / "tests" / "data" / "telluric_jan19_choices.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
