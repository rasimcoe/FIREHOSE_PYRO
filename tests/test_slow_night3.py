"""Full night 3 from raw frames (``calibrate_night`` + ``fire_pipe``), compared with every IDL product.

Slow (~1-2 h): runs only with ``FIREHOSE_SLOW=1`` and FIREHOSE_GOLDEN. Output goes to
``$FIREHOSE_WORK/pipeline/night3_full`` (default ``~/DATA/FIRE/jan19_pyro/work``); if that
directory already holds a finished run (``run_done`` marker) it is only re-compared, unless
``FIREHOSE_RERUN=1``. The per-order report is written next to it (``report.txt``).

Unlike ``test_golden_pipeline`` (stage isolation), errors compound here: our Orders, flats,
tilts and wavelength solutions feed the extraction. Bounds are the measured ones (Nov 2026),
see the module-level constants.
"""
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from firehose_pyro import cli
from firehose_pyro.validation import pipeline_golden as PG
from firehose_pyro.validation.golden import golden_root

pytestmark = [pytest.mark.golden, pytest.mark.slow]

SLOW = os.environ.get("FIREHOSE_SLOW") == "1"
ROOT = golden_root()
BUNDLE = ROOT / "jan19" if ROOT is not None else None
WORK = Path(os.environ.get("FIREHOSE_WORK", Path.home() / "DATA/FIRE/jan19_pyro/work")) / "pipeline" / "night3_full"
SCIENCE = ["3023", "3024", "3025", "3030", "3031", "3032", "3037", "3038", "3043", "3044", "3045", "3050", "3051",
           "3052"]
TELLURICS = ["3027", "3028", "3034", "3035", "3040", "3041", "3047", "3048", "3054", "3055"]
# measured end-to-end bounds (see the run's report.txt)
MAX_MEDIAN_FLUX_DEV = 0.02      # per frame: median over orders of |flux ratio - 1|
MAX_ORDER_FLUX_DEV = 0.10       # any order of any frame
MAX_MEDIAN_DV = 1.0             # km/s, per frame: median over orders of the median |dlambda| c / lambda

pytestmark.append(pytest.mark.skipif(not SLOW or BUNDLE is None or not (BUNDLE / "raw").exists(),
                                     reason="slow: set FIREHOSE_SLOW=1 and FIREHOSE_GOLDEN"))


@pytest.fixture(scope="module")
def night():
    done = WORK / "run_done"
    if os.environ.get("FIREHOSE_RERUN") == "1" or not done.is_file():
        if WORK.exists():
            shutil.rmtree(WORK)
        WORK.mkdir(parents=True)
        rc = cli.main([str(BUNDLE / "redux" / "firestrct.fits"), "--raw", str(BUNDLE / "raw"), "--redux", str(WORK),
                       "--frames", "3023-3055", "--calibrate", "--tilt-arc", "3002", "--idl2019", "--save-global-sky",
                       "--save-struct", str(WORK / "firestrct_out.fits"), "--log", str(WORK / "run.log")])
        assert rc == 0
        done.write_text("ok\n")
    text, stats = PG.report(WORK, BUNDLE / "redux", ["3023-3055"])
    (WORK / "report.txt").write_text(text + "\n")
    print(text)
    return stats


def test_all_frames_extracted(night):
    assert sorted(night) == sorted(SCIENCE + TELLURICS)


@pytest.mark.parametrize("frame", SCIENCE + TELLURICS)
def test_frame_agreement(night, frame):
    st = night[frame]
    dev = np.array([abs(s.flux_ratio - 1) for s in st])
    assert np.nanmedian(dev) < MAX_MEDIAN_FLUX_DEV, PG.format_table(frame, st)
    assert np.nanmax(dev) < MAX_ORDER_FLUX_DEV, PG.format_table(frame, st)
    dv = [s.dv50 for s in st if s.dv50 is not None]
    assert dv and np.median(dv) < MAX_MEDIAN_DV, PG.format_table(frame, st)
