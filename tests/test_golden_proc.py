"""fire_proc regression against IDL ``Arcs/Arc####.fits`` (skipped unless FIREHOSE_GOLDEN is set).

For ThAr frames, ``fire_arc`` writes the plain ``fire_proc(/MASKBADPIX)`` output
(flux, then inverse variance) to ``Arcs/Arc####.fits`` with no further masking,
so it is an exact reference for frame processing.
"""
import numpy as np
import pytest
from astropy.io import fits

from firehose_pyro.echelle.proc import proc
from firehose_pyro.io.firestrct import FireStruct
from firehose_pyro.validation.golden import golden_root


def _cases(limit_per_bundle=3):
    root = golden_root()
    if root is None:
        return []
    out = []
    for b in sorted(p for p in root.iterdir() if (p / "redux" / "firestrct.fits").is_file()):
        arcs = [r.fitsfile for r in FireStruct.read(b / "redux" / "firestrct.fits") if r.exptype.strip() == "ARC"]
        found = [a for a in arcs if (b / "redux" / "Arcs" / f"Arc{a[5:9]}.fits").is_file()]
        out += [(b, a) for a in found[:limit_per_bundle]]
    return out


pytestmark = pytest.mark.golden


@pytest.mark.skipif(not _cases(), reason="no golden bundles with Arcs/ (set FIREHOSE_GOLDEN)")
@pytest.mark.parametrize("bundle,fitsfile", _cases(), ids=lambda x: getattr(x, "name", x))
def test_proc_matches_idl_arc(bundle, fitsfile):
    with fits.open(bundle / "redux" / "Arcs" / f"Arc{fitsfile[5:9]}.fits") as h:
        flux_idl, ivar_idl = h[0].data.astype(np.float32), h[1].data.astype(np.float32)
    f = proc(str(bundle / "raw" / fitsfile), maskbadpix=True)
    np.testing.assert_array_equal(f.flux, flux_idl)
    np.testing.assert_allclose(f.ivar, ivar_idl, rtol=1e-6, atol=0)
