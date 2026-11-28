"""Low-dispersion GUI window (firehose_ld port) and its headless driver, offscreen."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PyQt6")
from PyQt6.QtWidgets import QApplication  # noqa: E402

from firehose_pyro.gui.ld_window import LDPrefsDialog, LDWindow  # noqa: E402
from firehose_pyro.longslit import pipeline as P  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_setup_names_follow_idl(tmp_path):
    s = P.LDSetup(rawdir="/raw", reduxdir=str(tmp_path), object="fire_0016.fits", arc="fire_0015.fits",
                  blueflats=["fire_0001.fits"], redflats=["fire_0008.fits", "fire_0009.fits"])
    assert s.slitfile() == tmp_path / "Flat" / "Slit_0008.fits"
    assert s.pixflatfile() == tmp_path / "Flat" / "PixFlat_0008.fits"
    assert s.arcfile() == tmp_path / "Arcs" / "ArcImg_0015.fits"
    assert s.finalfile() == tmp_path / "Final" / "F_0016.fits"
    assert s.spexfile() == tmp_path / "Object" / "Spec_0016.fits"
    assert P.split_list("a.fits, b.fits;c.fits  d.fits") == ["a.fits", "b.fits", "c.fits", "d.fits"]


def test_missing_inputs_raise(tmp_path):
    s = P.LDSetup(rawdir=str(tmp_path), reduxdir=str(tmp_path), arc="fire_0015.fits", redflats=["fire_0008.fits"])
    with pytest.raises(FileNotFoundError, match="slit file"):
        P.solve_arc(s, P.LDPrefs())
    with pytest.raises(ValueError, match="red flat"):
        P.trace_slit(P.LDSetup())


def test_window_layout_and_setup(app, tmp_path):
    w = LDWindow(rawdir="/data/Raw/", reduxdir=str(tmp_path) + "/")
    try:
        assert w.windowTitle() == "FIREHOSE Low-Dispersion"
        labels = [w.buttons[k].text() for k in ("trace", "arc", "flat", "findobj", "extract", "combine", "telluric")]
        assert labels == ["Trace Slit", "Solve Arc", "Make Flat", "Find Object", "Extract", "Combine", "Telluric"]
        menus = [a.text() for a in w.menuBar().actions()]
        assert menus == ["File", "Options", "Help"]
        w.fields["object"].setText("/data/Raw/fire_0016.fits")
        w.fields["arc"].setText("fire_0015.fits")
        w.fields["bflat"].setText("fire_0001.fits, fire_0002.fits")
        w.fields["rflat"].setText("fire_0008.fits fire_0009.fits")
        s = w.setup()
        assert s.object == "fire_0016.fits" and s.rawdir == "/data/Raw/"
        assert s.blueflats == ["fire_0001.fits", "fire_0002.fits"]
        assert s.redflats == ["fire_0008.fits", "fire_0009.fits"]
    finally:
        w.close()


def test_failed_step_reports_in_status(app, tmp_path):
    w = LDWindow(rawdir=str(tmp_path) + "/", reduxdir=str(tmp_path) + "/")
    try:
        w.fields["arc"].setText("fire_0015.fits")
        w.fields["rflat"].setText("fire_0008.fits")
        job = w.run_job("Solve Arc", lambda: P.solve_arc(w.setup(), w.prefs))
        assert job is not None
        job.wait(10000)
        app.processEvents()
        app.processEvents()
        assert "ERROR" in w.status.text() and "slit file" in w.status.text()
        assert all(b.isEnabled() for b in w.buttons.values())
    finally:
        w.close()


def test_prefs_dialog_round_trip(app):
    p = P.LDPrefs()
    d = LDPrefsDialog(p)
    assert d.arc.currentText() == "User Reidentify" and d.splitrow.value() == 1150
    d.arc.setCurrentIndex(0)
    d.splitrow.setValue(1200)
    d.flatmax.setValue(3.0)
    d.extrap.setCurrentIndex(1)
    d.apply()
    assert p.arcmode == 0 and p.splitrow == 1200 and p.flat_max_wave is None and p.wave_extrapolate == "none"
