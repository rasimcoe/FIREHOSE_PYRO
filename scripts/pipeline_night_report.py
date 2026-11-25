"""Per-order comparison of a pipeline reduction with the IDL one, for every extracted frame.

Usage::

    python scripts/pipeline_night_report.py OURS_REDUX IDL_REDUX [--frames 3023-3055] [--out report.txt]

For each ``Object/Obj_####.fits`` present in both directories: per-order flux ratio, variance
ratio, |dFX|/sigma, and the wavelength-image difference (km/s) of the frame's ``ArcImg``
(the arc named in the FireStruct of ``OURS_REDUX/firestrct_out.fits`` if present, else the
frame itself). See :mod:`firehose_pyro.validation.pipeline_golden`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from firehose_pyro.validation.pipeline_golden import report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("ours")
    p.add_argument("idl")
    p.add_argument("--frames", nargs="+")
    p.add_argument("--out")
    a = p.parse_args(argv)
    text, _ = report(Path(a.ours), Path(a.idl), a.frames)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
