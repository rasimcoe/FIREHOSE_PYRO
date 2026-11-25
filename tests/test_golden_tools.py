"""Golden-data tooling: dump reader and the IDL fire_pipe instrumenter."""
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

from firehose_pyro.validation.golden import find_dumps, read_dump

ROOT = Path(__file__).resolve().parents[1]


def _fake_idl_dump(path: Path):
    """Mimic the layout mwrfits produces from fire_golden_dump."""
    info = Table({"TAG": ["skymodel"], "FRAME": ["fire_0101"], "DATE": ["now"],
                  "IDL_VERSION": ["8.8"], "FIRE_DIR": ["/x"], "NAMES": ["SKYIMAGE"]})
    hdr = fits.Header({"OBJECT": "QSO", "EXPTIME": 600.0})
    cards = Table({"VALUE": [c.image for c in hdr.cards]})
    img = np.arange(12, dtype=np.float32).reshape(3, 4)
    fits.HDUList([
        fits.PrimaryHDU(),
        fits.BinTableHDU(info, name="GOLDINFO"),
        fits.BinTableHDU(cards, name="RAWHDR"),
        fits.ImageHDU(img, name="SKYIMAGE"),
    ]).writeto(path)
    return img


def test_read_dump(tmp_path):
    d = tmp_path / "dumps" / "fire_0101"
    d.mkdir(parents=True)
    img = _fake_idl_dump(d / "skymodel.fits")
    _fake_idl_dump(d / "skymodel_1.fits")
    dump = read_dump(d / "skymodel.fits")
    assert dump.tag == "skymodel" and dump.frame == "fire_0101"
    assert dump.header["OBJECT"] == "QSO" and dump.header["EXPTIME"] == 600.0
    np.testing.assert_array_equal(dump["skyimage"], img)
    assert [p.name for p in find_dumps(tmp_path, "skymodel")] == ["skymodel.fits", "skymodel_1.fits"]


def test_instrumented_fire_pipe_is_current(legacy_dir, tmp_path, monkeypatch):
    """The committed idl/golden/pro/fire_pipe.pro matches a fresh regeneration."""
    sys.path.insert(0, str(ROOT / "idl" / "golden"))
    import make_golden_fire_pipe as gen

    committed = (ROOT / "idl" / "golden" / "pro" / "fire_pipe.pro").read_text()
    assert gen.main([str(legacy_dir)]) == 0
    regenerated = (ROOT / "idl" / "golden" / "pro" / "fire_pipe.pro").read_text()
    assert regenerated == committed
    # only GOLDEN lines and the 3-line banner differ from the legacy file
    legacy = (legacy_dir / "Utils" / "fire_pipe.pro").read_text().splitlines()
    stripped = [ln for ln in committed.splitlines()[3:] if not ln.endswith(";; GOLDEN")]
    assert stripped == legacy
