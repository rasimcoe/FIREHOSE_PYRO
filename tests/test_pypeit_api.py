"""Guard against PypeIt API drift.

If this fails after a PypeIt upgrade, update ``pypeit_adapter.py``. Then
re-run the golden regression tests, because behavior may have changed even
where the signatures did not.
"""
import inspect

import pypeit
import pytest

from firehose_pyro import pypeit_adapter as pa

# name -> parameters FIREHOSE code relies on
REQUIRED = {
    "robust_fit": ["xarray", "yarray", "order", "function", "maxiter", "lower", "upper"],
    "iterative_bspline_fit": ["x", "y", "ivar", "nord", "upper", "lower", "maxiter"],
    "moment1d": ["flux", "col", "width", "ivar", "weighting"],
    "fit_trace": ["flux", "trace_cen", "order", "ivar", "weighting", "fwhm"],
    "follow_centroid": ["flux", "start_row", "start_cen"],
    "detect_lines": ["censpec", "sigdetect", "fwhm"],
    "global_skysub": ["image", "ivar", "tilts", "thismask", "slit_left", "slit_righ", "bsp"],
    "local_skysub_extract": ["sciimg", "sciivar", "tilts", "waveimg", "global_sky", "thismask"],
    "objs_in_slit": ["image", "ivar", "thismask", "slit_left", "slit_righ"],
    "extract_optimal": ["imgminsky", "ivar", "mask", "waveimg", "skyimg", "thismask", "oprof"],
    "extract_boxcar": ["box_radius", "trace_spat", "imgminsky", "ivar", "mask", "waveimg", "skyimg"],
    "djs_reject": ["data", "model", "outmask", "inmask", "invvar", "lower", "upper", "maxdev"],
    "djs_maskinterp": ["yval", "mask"],
    "Knots": ["full", "spread"],
    "BSpline": ["knots", "nord"],
    "spheregroup": ["ra", "dec", "linklength"],
    "fast_running_median": ["seq", "window_size"],
    "lacosmic": ["sciframe"],
    "airtovac": ["wave"],
    "geomotion_correct": ["radec", "time", "longitude", "latitude", "elevation", "refframe"],
}


def test_tested_version():
    assert pypeit.__version__.split(".")[:2] == pa.PYPEIT_TESTED_VERSION.split(".")[:2]


@pytest.mark.parametrize("name,params", REQUIRED.items())
def test_signature(name, params):
    sig = inspect.signature(getattr(pa, name))
    missing = [p for p in params if p not in sig.parameters]
    assert not missing, f"{name} lost parameters {missing}; signature now {sig}"


def test_fire_spectrographs():
    ech = pa.MagellanFIREEchelleSpectrograph()
    lng = pa.MagellanFIRELONGSpectrograph()
    assert ech.name == "magellan_fire"
    assert lng.name == "magellan_fire_long"
    assert ech.pypeline == "Echelle"
