import math

import numpy as np
import pytest
from astropy.io import fits

from firehose_pyro.io import headers as H
from firehose_pyro.io.naming import (
    Product,
    fitnum,
    is_empty,
    is_fits,
    list_to_names,
    names_to_list,
    nums_to_filenames,
    product_filename,
    range_from_name,
)


def test_fitnum():
    assert fitnum("/a/b/fire_0063.fits") == "0063"
    assert fitnum("fire_0063.fits.gz") == "0063"
    assert fitnum("") == "-1"


def test_list_roundtrip():
    assert list_to_names("0063;0064", path="/raw/") == ["/raw/fire_0063.fits", "/raw/fire_0064.fits"]
    assert list_to_names("0063", nopath=True) == ["fire_0063.fits"]
    assert list_to_names("63") == ["../Raw/fire_0063.fits"]          # IDL default path
    assert list_to_names("fire_0007.fits", path="/r/") == ["/r/fire_0007.fits"]
    assert list_to_names(" ") == []
    assert names_to_list(["/x/fire_0063.fits", "fire_0064.fits"]) == "0063;0064"
    assert nums_to_filenames([5], path="") == ["../Raw/fire_0005.fits"]  # '' is unset in IDL


def test_predicates():
    assert is_empty("   ") and is_empty(None) and not is_empty(" a ")
    assert is_fits("X.FITS") and not is_fits("x.fits.gz") and is_fits("x.fits.gz", gz=True)


@pytest.mark.parametrize("name,rng", [
    ("Flat/Pixflat_0019to0023.fits", (19, 23)),
    ("/r/Flat/Illumflat_0.60_0040.fits", (40, 40)),
    ("Flat/Illumflat_1.00_0019to0116.fits", (19, 116)),
])
def test_range_from_name(name, rng):
    assert range_from_name(name) == rng


def test_product_filenames_keep_padding():
    flats = ["../Raw/fire_0023.fits", "../Raw/fire_0019.fits"]
    assert product_filename(Product.PIXFLAT, flats) == "Flat/Pixflat_0019to0023.fits"
    assert product_filename(Product.ORDERS, flats[:1]) == "Flat/Orders_0023.fits"
    assert product_filename(Product.ILLUMFLAT, flats, slit_width=0.6) == "Flat/Illumflat_0.60_0019to0023.fits"
    assert product_filename(Product.ARCIMG, ["fire_0165.fits"]) == "Arcs/ArcImg0165.fits.gz"
    assert product_filename(Product.OBJSTR, ["fire_0165.fits"]) == "Object/Obj_0165.fits"
    assert product_filename(Product.ECHEXT, ["fire_0165.fits"]) == "Final/f0165.fits"


def test_jd_precedence_and_forms():
    h = fits.Header({"UT-DATE": "2010-01-01", "UT-TIME": "12:00:00"})
    assert H.header_jd(h) == pytest.approx(2455198.0, abs=1e-8)
    assert H.header_jd(h, reduced=True) == pytest.approx(55198.0, abs=1e-8)
    assert H.header_jd(h, modified=True) == pytest.approx(55197.5, abs=1e-8)
    h["ACQTIME"] = 2455198.25                       # numeric ACQTIME wins (full JD, as IDL assumed)
    assert H.header_jd(h, reduced=True) == pytest.approx(55198.25)
    h["ACQTIME"] = 55197.75                         # MJD form (PypeIt's reading of the card)
    assert H.header_jd(h, reduced=True) == pytest.approx(55198.25)
    h2 = fits.Header({"ACQTIME1": "2010-01-01-12:00:00"})
    assert H.header_jd(h2) == pytest.approx(2455198.0)
    assert H.header_jd(fits.Header()) == -1.0


def test_str2deg():
    assert H.str2deg("01:30:00", hours=True) == pytest.approx(22.5)
    assert H.str2deg("-30:30:00") == pytest.approx(-30.5)
    assert H.str2deg("-00:30:00") == pytest.approx(-0.5)     # sign carried by '-' even when degrees are 0
    assert H.coord_degrees(12.5, hours=False) == 12.5
    assert H.coord_degrees("-00:30:00", hours=False) == pytest.approx(-0.5)


def test_calc_angle():
    assert H.calc_angle(0, 0, [0, 90], [1, 0]) == pytest.approx([1.0, 90.0])
    assert np.isfinite(H.calc_angle(10, 10, 10, 10)[0])     # clamped, no NaN at zero separation


def test_read_mag_and_mode():
    c = "Tell;da=1.00;dphi=0.00;V=8.41;B=?;score=1.00"
    assert H.read_mag(c, "V") == 8.41
    assert math.isnan(H.read_mag(c, "B")) and math.isnan(H.read_mag("", "V"))
    assert H.mode([3, 1, 3, 1, 2]) == 1                      # tie -> smallest, like IDL fire_mode
    assert H.sxpar(fits.Header(), "MISSING") == 0
