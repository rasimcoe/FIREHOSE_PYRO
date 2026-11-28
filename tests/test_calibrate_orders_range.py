"""GUI "Make Flat Field" with an Order Mask traced on several flats (Orders_0002to0011.fits): user report, 1.1.0."""
import os
import shutil
from pathlib import Path

import pytest

from firehose_pyro.echelle.calibrate import _ostr_file, calibrate_night
from firehose_pyro.io.firestrct import FireStruct


def test_ostr_name_for_range_orders(tmp_path):
    orders = tmp_path / "Flat" / "Orders_0002to0011.fits"
    assert _ostr_file(tmp_path, str(orders), orders) == tmp_path / "Flat" / "OStr_fire_0002to0011.fits"
    single = tmp_path / "Flat" / "Orders_0002.fits"
    assert _ostr_file(tmp_path, "/raw/fire_0002.fits", single) == tmp_path / "Flat" / "OStr_fire_0002.fits"


def test_calibrate_accepts_range_order_mask(tmp_path):
    src = Path(os.environ.get("FIREHOSE_GOLDEN", "/nonexistent")) / "jan19" / "redux" / "Flat" / "Orders_3010.fits"
    if not src.exists():
        pytest.skip("needs FIREHOSE_GOLDEN (an Orders file)")
    orders = tmp_path / "Flat" / "Orders_3005to3010.fits"
    orders.parent.mkdir()
    shutil.copy(src, orders)
    res = calibrate_night(FireStruct(), tmp_path, tmp_path, traceflat=str(orders), tilt_arc="fire_3000.fits",
                          steps=(), orderfile=str(orders))
    assert res.orderfile == orders and res.ostrfile.name == "OStr_fire_3005to3010.fits"
