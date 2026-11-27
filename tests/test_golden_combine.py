"""Combine-stage regression against the IDL ``FSpec/<obj>_F.fits`` / ``_E.fits`` and ``snr_array.fits``.

Inputs (stage isolation): the IDL telluric-corrected science object files
``Object/Obj_####.fits`` (``FLUX``/``SIG``/``NOSIG`` filled by ``fire_telluric``), selected as
``fire_guicombine`` does from ``firestrct.fits`` (OBJECT match, EXPTYPE SCIENCE, FLUX not all 0).

Measured (2026-11-25): DES0252-0503 (12 exposures, 3 nights), J0439+1634 (7; the four
night-1 frames 1029-1032 were never telluric corrected and are skipped, as IDL did) and
J1104+2134 (3) are **byte-identical** files (data and header). ``snr_array.fits`` (written
by the last multi-exposure target, J1104+2134) is identical.

P083+11 does not reproduce: its inputs Obj_2040/2041 were telluric-corrected again on
2019-05-29, after the FSpec was written (2019-01-09); their headers carry the telluric HISTORY
block twice. Against the Jan FSpec: |ratio-1| median 1.1e-3, p95 0.066; |diff|/sigma median
2.8e-3, p95 0.12; sigma ratio |r-1| median 4e-4. Checked loosely.
"""
import numpy as np
import pytest
from astropy.io import fits

from firehose_pyro.combine import fire_guicombine
from firehose_pyro.io.firestrct import FireStruct
from firehose_pyro.validation.golden import golden_root

pytestmark = pytest.mark.golden

EXACT = ["DES0252-0503", "J0439+1634", "J1104+2134"]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = golden_root()
    if root is None or not (root / "jan19" / "redux" / "FSpec").is_dir():
        pytest.skip("golden bundle with FSpec not available")
    r = root / "jan19" / "redux"
    out = tmp_path_factory.mktemp("combine")
    fire = FireStruct.read(str(r / "firestrct.fits"))
    # IDL order of the user's runs (file times): DES0252, J0439, P083, J1104 last (-> snr_array)
    res = fire_guicombine(fire, ["DES0252-0503", "J0439+1634", "P083+11", "J1104+2134"], r,
                          out_dir=out / "FSpec", snr_dir=out, fix_overlap_sigma=False)   # IDL bug (PUNCHLIST 40)
    return r, out, {x.target: x for x in res}


@pytest.mark.parametrize("target", EXACT)
def test_fspec_byte_identical(run, target):
    r, out, res = run
    for s in "FE":
        assert (out / "FSpec" / f"{target}_{s}.fits").read_bytes() == (r / "FSpec" / f"{target}_{s}.fits").read_bytes()


def test_file_selection(run):
    _, _, res = run
    n = {t: len(x.used) for t, x in res.items()}
    assert n == {"DES0252-0503": 12, "J0439+1634": 7, "P083+11": 2, "J1104+2134": 3}
    assert sorted(f[-13:-5] for f in res["J0439+1634"].skipped) == [f"Obj_{i}" for i in (1029, 1030, 1031, 1032)]


def test_snr_array(run):
    r, out, _ = run
    a = fits.getdata(out / "snr_array.fits")
    b = fits.getdata(r / "snr_array.fits")
    assert a.shape == b.shape == (21, 3)
    np.testing.assert_array_equal(a, b)


def test_p083_loose(run):
    r, out, _ = run
    f = fits.getdata(out / "FSpec" / "P083+11_F.fits").astype(float)
    g = fits.getdata(r / "FSpec" / "P083+11_F.fits").astype(float)
    e = fits.getdata(out / "FSpec" / "P083+11_E.fits").astype(float)
    ge = fits.getdata(r / "FSpec" / "P083+11_E.fits").astype(float)
    assert f.shape == g.shape == (26553,)
    m = np.abs(g) > 1e-29
    assert np.array_equal(f == 0, g == 0)
    rat = np.abs(f[m] / g[m] - 1)
    dsig = np.abs(f[m] - g[m]) / ge[m]
    assert np.median(rat) < 3e-3 and np.percentile(rat, 95) < 0.1
    assert np.median(dsig) < 1e-2 and np.percentile(dsig, 95) < 0.2
    assert np.median(np.abs(e[m] / ge[m] - 1)) < 2e-3
