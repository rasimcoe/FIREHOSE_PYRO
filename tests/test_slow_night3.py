"""Full night 3 from raw frames (``calibrate_night`` + ``fire_pipe``), compared with every IDL product.

Slow (~1.5 h): runs only with ``FIREHOSE_SLOW=1`` and FIREHOSE_GOLDEN. Output goes to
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
# Measured end-to-end (Nov 2026 run, report.txt), with ~10% margin:
# * tellurics (boxcar): per-order flux ratio within 7e-4 of 1 in every order of all 10 frames;
# * science (optimal): median over orders of |flux ratio - 1| 0.002-0.046 (3050: a uniform -5% in flux
#   *and* variance, because the mean profile FWHM from the S/N pre-pass is 5% narrower than IDL's for this
#   faint quasar); single orders up to 0.45 off where the profile-fit/default-FWHM choice flips on the
#   S/N threshold (3024 orders 22/16/15, 3037 order 27) or the object position differs (3050 order 27:
#   5 pix);
# * wavelengths: median per-order |dlambda| 0-0.33 km/s (0.33 km/s = float32 step of log10 lambda);
#   p95 up to 26 km/s in the poorly constrained orders (punch list 20).
TELL_MAX_ORDER_FLUX_DEV = 1e-3
MAX_MEDIAN_FLUX_DEV = 0.05      # per frame: median over orders of |flux ratio - 1|
MAX_ORDER_FLUX_DEV = 0.5        # any order of any frame
MAX_MEDIAN_DV = 0.5             # km/s, per frame: median over orders of the median |dlambda| c / lambda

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
    if frame in TELLURICS:
        assert np.nanmax(dev) < TELL_MAX_ORDER_FLUX_DEV, PG.format_table(frame, st)
    assert np.nanmedian(dev) < MAX_MEDIAN_FLUX_DEV, PG.format_table(frame, st)
    assert np.nanmax(dev) < MAX_ORDER_FLUX_DEV, PG.format_table(frame, st)
    dv = [s.dv50 for s in st if s.dv50 is not None]
    assert dv and np.median(dv) < MAX_MEDIAN_DV, PG.format_table(frame, st)
