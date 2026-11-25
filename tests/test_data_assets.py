"""Packaged calibration assets are present, intact and readable."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from firehose_pyro.paths import data_path, manifest

ROOT = Path(__file__).resolve().parents[1]


def test_every_manifest_asset_exists():
    for rel in manifest()["assets"]:
        assert data_path(rel).is_file(), rel


def test_copied_assets_match_legacy_checksums():
    for rel, prov in manifest()["assets"].items():
        if prov["action"] == "copied":
            digest = hashlib.sha256(data_path(rel).read_bytes()).hexdigest()
            assert digest == prov["sha256"], rel


@pytest.mark.parametrize("rel", ["arcs/OH_guess_v3.fits", "arcs/OH_guess_v5.fits",
                                 "arcs/ThAr_guess_v5.fits", "arcs/ThAr_guess_v6.fits"])
def test_arc_guess_files(rel):
    with fits.open(data_path(rel)) as h:
        assert h["SV_ASPEC"].data.shape == (50, 2048)  # IDL fltarr(2048, 50)
        assert len(h["GUESS_ORDR"].data) == 21          # FIRE has 21 echelle orders
        fit = h["ALL_ARCFIT"].data
        n = fit["ffit_n"]
        assert (n >= 0).all() and (n <= fit["ffit"].shape[1]).all()
        # padding is NaN exactly beyond the valid length
        for row, k in zip(fit["ffit"], n, strict=True):
            assert np.isfinite(row[:k]).all() and np.isnan(row[k:]).all()


def test_vega_model():
    with fits.open(data_path("telluric/lvega5.fits")) as h:
        w = h["WVIN"].data
        assert w.shape == h["FVIN"].data.shape == h["FCVIN"].data.shape
        assert np.all(np.diff(w) > 0)


def test_missing_data_raises():
    with pytest.raises(FileNotFoundError):
        data_path("no/such/file.fits")


@pytest.mark.legacy
def test_conversion_roundtrip(legacy_dir):
    """Every converted save file matches scipy.io.readsav of the legacy original."""
    from scipy.io import readsav

    sys.path.insert(0, str(ROOT / "scripts"))
    from convert_idl_assets import struct_to_table

    for rel, prov in manifest()["assets"].items():
        if prov["action"] != "converted":
            continue
        legacy = readsav(str(legacy_dir / prov["legacy_path"]), python_dict=True)
        with fits.open(data_path(rel)) as h:
            for var, val in legacy.items():
                hdu = h[var.upper()]
                if isinstance(val, np.ndarray) and val.dtype.names:
                    expect = struct_to_table(val)
                    for col in expect.colnames:
                        a, b = np.asarray(expect[col]), np.asarray(hdu.data[col])
                        if a.dtype.kind in "fc":
                            np.testing.assert_array_equal(a, b, err_msg=f"{rel}:{var}.{col}")
                        else:
                            assert (a == b).all(), f"{rel}:{var}.{col}"
                elif isinstance(val, np.ndarray):
                    np.testing.assert_array_equal(val, hdu.data, err_msg=f"{rel}:{var}")
