"""Run the headless FIREHOSE telluric driver on the Jan 2019 golden night (all 8 telluric pairs).

Writes to ``~/DATA/FIRE/jan19_pyro/work/telluric/``:

* ``Obj_####_####.fits`` -- combined A0 V spectra (``fire_stdcombine``);
* ``Tel_####_####_tellspec.fits`` / ``Tel_####_####.fits`` -- telluric spectrum and the first
  science frame corrected (``fire_xtellcor``), with the 2019 per-order shifts from the IDL header;
* ``Obj_####.fits`` -- every science frame corrected (later frames via ``fire_xtellcor_finish``
  with the shifts recovered from the IDL ``FLUX``, ``tests/data/telluric_jan19_choices.json``).

The kernel step uses one generic choice for all pairs (kernel order 26, Pa delta, the continuum
windows below, degree 6), not the unrecorded 2019 clicks, so the telluric spectra differ from IDL
at the ~1% level around lines; ``--idl-tellspec`` instead copies the IDL ``_tellspec`` files so the
science outputs reproduce IDL (the stage-isolation path of the golden tests).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from firehose_pyro.io.firestrct import read_firestrct
from firehose_pyro.telluric.fire_telluric import fire_telluric
from firehose_pyro.telluric.xtellcor import KernelChoice
from firehose_pyro.validation.telluric_golden import redux_dir

OUT = Path.home() / "DATA/FIRE/jan19_pyro/work/telluric"
CHOICE = KernelChoice(linereg=(0.9995, 1.0110), normreg=[(0.9865, 1.0071), (1.0109, 1.0262)], degree=6)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--idl-tellspec", action="store_true")
    ap.add_argument("--outdir", default=str(OUT))
    args = ap.parse_args()
    redux = redux_dir()
    if redux is None:
        print("set FIREHOSE_GOLDEN")
        return 1
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    fs = read_firestrct(str(redux / "firestrct.fits"))
    choices = json.loads((Path(__file__).resolve().parents[1] / "tests/data/telluric_jan19_choices.json").read_text())
    for pair, c in choices.items():
        if args.idl_tellspec:
            shutil.copy(redux / "Object" / f"Tel_{pair}_tellspec.fits", out / f"Tel_{pair}_tellspec.fits")
        else:
            (out / f"Tel_{pair}_tellspec.fits").unlink(missing_ok=True)
        first = c["xtellcor_frame"]
        order = [first] + [f for f in c["frames"] if f != first]
        for k, frame in enumerate(order):
            shifts = np.array([0.0 if v is None else v for v in c["frames"][frame]["shifts"]])
            if k == 0 and not args.idl_tellspec:
                from firehose_pyro.telluric import io as tio
                shifts = tio.fire_readspec(redux / "Object" / f"Tel_{pair}_tellspec.fits").shifts
            run = fire_telluric(fs, frame, redux, out, kernel_choice=CHOICE, shifts=shifts,
                                rawpath=redux.parent / "raw")
            print(pair, frame, "->", run.corrected_obj.name, "telluric", Path(run.telluric).name, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
