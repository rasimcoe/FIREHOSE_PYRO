"""1D spectrum viewer (gui/spec_viewer.py, gui/spec_data.py): offscreen Qt, plain QTest.

Synthetic tests of the numerics and every key binding; golden tests open each IDL product type
(FSpec, Obj, Tel) and time a full FSpec redraw.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6")

from astropy.io import fits  # noqa: E402
from PyQt6.QtCore import QPoint, Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from firehose_pyro.gui import spec_data as SD  # noqa: E402
from firehose_pyro.gui import spec_viewer as SV  # noqa: E402
from firehose_pyro.validation.golden import golden_root  # noqa: E402


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    yield a


def _redux() -> Path | None:
    root = golden_root()
    p = root / "jan19" / "redux" if root else None
    return p if p is not None and p.is_dir() else None


def _synthetic(norder=3, n=3000):
    """Orders of a fake echelle spectrum: continuum 1 + an emission line, error 0.1, sky."""
    waves, fluxes, errs = [], [], []
    for k in range(norder):
        w = 10000.0 + 600.0 * k + np.arange(n) * 0.25
        f = 1.0 + 3.0 * np.exp(-0.5 * ((w - (10200.0 + 600 * k)) / 1.0) ** 2)
        waves.append(w)
        fluxes.append(f)
        errs.append(np.full(n, 0.1))
    return np.array(waves), np.array(fluxes), np.array(errs)


@pytest.fixture
def viewer(app):
    w, f, e = _synthetic()
    v = SV.SpectrumViewer((w, f, e))
    v.resize(1000, 500)
    v.show()
    QApplication.processEvents()
    v.draw_now()
    yield v
    v.close()
    v.deleteLater()


# ------------------------------------------------------------------ numerics
def test_smooth_matches_idl_boxcar():
    y = np.arange(10, dtype=float)
    y[4] = np.nan
    s = SD.smooth(y, 3)
    assert s[0] == 0 and s[9] == 9                      # edges unchanged (IDL smooth without /EDGE)
    assert s[1] == pytest.approx(1.0) and s[4] == pytest.approx(4.0)   # NaN skipped: (3+5)/2
    assert s[5] == pytest.approx(5.5)                   # (NaN, 5, 6)
    assert np.array_equal(SD.smooth(y, 1), y, equal_nan=True)


def test_decimate_keeps_extremes():
    x = np.arange(100000, dtype=float)
    y = np.sin(x / 50.0)
    y[54321] = 50.0
    y[777] = -40.0
    xo, yo = SD.decimate(x, y, 500)
    assert 900 <= xo.size <= 1100
    assert yo.max() == 50.0 and yo.min() == -40.0
    assert np.all(np.diff(xo) >= 0)
    xs, ys = SD.decimate(x[:1000], y[:1000], 500)       # small: unchanged
    assert xs.size == 1000


def test_wcs_and_fspec_loader(tmp_path):
    n = 500
    flux = np.linspace(1, 2, n).astype(np.float32)
    hdr = fits.Header({"CRVAL1": 4.0, "CDELT1": 1e-5, "CRPIX1": 1, "DC-FLAG": 1, "OBJECT": "TEST"})
    fits.PrimaryHDU(flux, hdr).writeto(tmp_path / "T_F.fits")
    err = np.full(n, 0.5, np.float32)
    err[:3] = 1e-30
    fits.PrimaryHDU(err, hdr).writeto(tmp_path / "T_E.fits")
    sd = SD.load_spectrum(str(tmp_path / "T_F.fits"))
    o = sd.orders[0]
    assert sd.kind == "fspec" and sd.norders == 1 and "TEST" in sd.title
    assert o.wave[0] == pytest.approx(1e4) and o.wave[-1] == pytest.approx(10 ** (4 + 499e-5))
    assert np.isnan(o.err[:3]).all() and o.err[3] == 0.5
    assert SD.looks_like_spectrum(tmp_path / "T_F.fits")
    fits.PrimaryHDU(np.zeros((20, 20), np.float32)).writeto(tmp_path / "img.fits")
    assert not SD.looks_like_spectrum(tmp_path / "img.fits")


def test_make_order_masks_and_sorts():
    o = SD.make_order([3.0, 0.0, 1.0, 2.0], [30, 99, 10, 20], err=[1, 1, -1, 2])
    assert list(o.wave) == [1, 2, 3] and list(o.flux) == [10, 20, 30]
    assert list(o.pix) == [2, 3, 0]
    assert np.isnan(o.err[0]) and o.err[1] == 2


def test_iterstat_velocity():
    rng = np.random.default_rng(1)
    y = rng.normal(5.0, 1.0, 5000)
    y[:10] = 1000.0
    mean, med, sig, n = SD.iterstat(y, 4.0)
    assert mean == pytest.approx(5.0, abs=0.05) and sig == pytest.approx(1.0, abs=0.05) and n < 4995
    assert SD.redshift_from(13128.0, 6564.0) == pytest.approx(1.0)
    assert SD.velocity(6564.61 * 2 * (1 + 100 / SD.C_KMS), 6564.61, 1.0) == pytest.approx(100.0)


# ------------------------------------------------------------------ viewer: synthetic
def test_open_spectrum_arrays_headless(app):
    w = SV.open_spectrum((np.arange(100.0) + 1, np.ones(100)), title="arr", show=False)
    assert w.viewer.data.title == "arr" and w.viewer.data.norders == 1
    assert w.viewer.xymnx[0] < 1.0 < 100.0 < w.viewer.xymnx[2]
    w.close()


def test_limit_keys(viewer):
    v = viewer
    x0, x1 = v.xymnx[0], v.xymnx[2]
    v.set_cursor(10100.0, 0.5)
    v.key("l")
    assert v.xymnx[0] == 10100.0
    v.set_cursor(10500.0, 3.0)
    v.key("r")
    v.key("t")
    assert v.xymnx[2] == 10500.0 and v.xymnx[3] == 3.0
    v.set_cursor(10300.0, 0.2)
    v.key("b")
    assert v.xymnx[1] == 0.2
    v.key("Z")
    v.key("T")
    assert v.xymnx[1] == 0.0 and v.xymnx[3] == 1.1
    v.key("w")
    assert v.xymnx[0] == x0 and v.xymnx[2] == x1
    v.set_cursor(x0 - 10, 1.0)
    v.key("r")                                          # would invert the range: ignored
    assert v.xymnx[2] == x1


def test_zoom_pan_keys(viewer):
    v = viewer
    v.set_limits(10100, 10300)
    v.set_cursor(10250.0, 1.0)
    v.key("i")                                          # x_speczoom: width/2 about the cursor
    assert v.xymnx[0] == pytest.approx(10200) and v.xymnx[2] == pytest.approx(10300)
    v.key("o")                                          # x2 about the cursor
    assert v.xymnx[0] == pytest.approx(10150) and v.xymnx[2] == pytest.approx(10350)
    v.set_limits(10100, 10200, ymin=-5, ymax=5)
    v.key("}")                                          # x_specpan /noy: x0 = x1 - 0.1 sz
    assert v.xymnx[0] == pytest.approx(10190) and v.xymnx[2] == pytest.approx(10290)
    assert v.xymnx[1] == -5 and v.xymnx[3] == 5
    v.key("{")
    assert v.xymnx[0] == pytest.approx(10100) and v.xymnx[2] == pytest.approx(10200)
    v.key("]")                                          # rescales y to the visible data (bottom kept <= 0)
    assert v.xymnx[0] == pytest.approx(10190)
    assert -0.1 < v.xymnx[1] <= 0.0 and 3.9 < v.xymnx[3] < 4.3
    v.key("[")
    assert v.xymnx[0] == pytest.approx(10100)


def test_zoom_box_and_stats(viewer):
    v = viewer
    v.set_cursor(10150.0, 0.5)
    v.key("z")
    assert v.pending is not None
    v.key("l")                                          # other keys wait for the second z
    assert "Expecting another" in v.message
    v.set_cursor(10250.0, 2.5)
    v.key("z")
    assert v.xymnx == [10150.0, 0.5, 10250.0, 2.5] and v.pending is None
    v.set_cursor(10010.0, 1)
    v.key("a")
    v.set_cursor(10100.0, 1)
    v.key("a")
    st = v.last_stats
    assert st["median"] == pytest.approx(1.0) and st["sigma"] == pytest.approx(0.0, abs=1e-9)
    assert st["n"] == 361 and "median" in v.message


def test_smooth_keys(viewer):
    v = viewer
    v.key("S")
    v.key("S")
    assert v.nsmooth == 2
    peak = v._flux(0).max()
    assert peak < 4.0                                   # line smeared by the 5-pixel boxcar
    v.key("U")
    assert v.nsmooth == 0 and v._flux(0).max() == pytest.approx(4.0)
    v.set_second((v.data.orders[0].wave, v.data.orders[0].flux * 2))
    v.key("s")
    assert v.nsmooth2 == 1 and v.l_second.get_visible()
    v.key("u")
    assert v.nsmooth2 == 0


def test_order_keys_overview_overlays(viewer):
    v = viewer
    assert v.data.norders == 3 and v.iorder == 0
    v.key(".")
    assert v.iorder == 1 and v.xymnx[0] == pytest.approx(10600 - 7.4975, abs=0.01)
    assert v.c_order.currentIndex() == 1
    v.key(",")
    v.key(",")
    assert v.iorder == 2                                # wraps
    QTest.keyClick(v.canvas, Qt.Key.Key_PageDown)
    assert v.iorder == 0
    v.key("A")
    assert v.overview and v.xymnx[0] < 10000 and v.xymnx[2] > 11800
    assert v.l_other.get_visible()                      # the other two orders
    v.key(".")
    assert v.overview and v.iorder == 1                 # overview keeps its limits
    v.key("A")
    assert not v.overview
    assert v.l_err.get_visible()
    v.key("e")
    assert not v.l_err.get_visible() and not v.k_over["err"].isChecked()
    v.set_telluric((v.data.orders[0].wave, np.linspace(0, 1, 3000)))
    assert v.ax2.get_visible() and v.l_tel.get_visible()
    v.key("x")
    assert not v.ax2.get_visible()


def test_readout_redshift_velocity(viewer):
    v = viewer
    v.set_line("Ha")
    v.set_cursor(10200.0, 2.0)
    r = v.readout
    assert "λ = 10200.000" in r and "pix 800" in r and "f = 4" in r and "± 0.1" in r
    assert f"z(Ha) = {10200 / 6564.61 - 1:.5f}" in r
    v.key("L")
    assert v.z == pytest.approx(10200 / 6564.61 - 1)
    assert v.e_z.text().startswith("0.5537")
    v.set_cursor(10200.0 * (1 + 50 / SD.C_KMS), 1.0)
    assert "v(Ha) = +50.0 km/s" in v.readout
    assert any(a.get_text() == "Ha" for a in v._line_artists if hasattr(a, "get_text"))
    v.set_cursor(10200.0, 1.0)
    v.key("*")
    assert v.z == pytest.approx(10200 / 2799.4 - 1)
    v.key(" ")
    assert v.message.startswith("Value: ")
    v.key("n")
    assert v.last_stats["snr"] == pytest.approx(10.0, rel=0.05)


def test_qt_key_and_mouse_events(viewer):
    """The Qt event path: QTest key clicks (case, brackets) and real mouse moves/clicks."""
    v = viewer
    v.canvas.setFocus()
    v.set_limits(10100, 10200)
    v.set_cursor(10150.0, 1.0)
    QTest.keyClick(v.canvas, "]")
    assert v.xymnx[0] == pytest.approx(10190)
    QTest.keyClick(v.canvas, "S")
    assert v.nsmooth == 1
    QTest.keyClick(v.canvas, "s")
    assert v.nsmooth2 == 0 and "2nd" in v.message   # lower case reached the viewer as 's'
    QTest.keyClick(v.canvas, "H")
    assert v.help_box is not None and v.help_box.isVisible()
    assert "x_splot" in v.help_edit.toPlainText()
    v.help_box.close()
    v.key("w")
    v.draw_now()
    # mouse: move to the middle of the axes, then left-click sets the left limit
    bb = v.ax.bbox
    ratio = v.canvas.device_pixel_ratio or 1
    mx, my = (bb.x0 + bb.x1) / 2 / ratio, v.canvas.height() - (bb.y0 + bb.y1) / 2 / ratio
    pos = QPoint(int(mx), int(my))
    QTest.mouseMove(v.canvas, pos)
    QApplication.processEvents()
    assert v.cursor is not None
    xc = v.cursor[0]
    assert v.xymnx[0] < xc < v.xymnx[2] and "λ =" in v.readout
    QTest.mouseClick(v.canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos)
    assert v.xymnx[0] == pytest.approx(xc, abs=1.0)


def test_histogram_toggle_and_save(viewer, tmp_path):
    v = viewer
    assert v.l_main.get_drawstyle() == "steps-mid"
    v.key("h")
    assert v.l_main.get_drawstyle() == "default"
    v.save_dialog = lambda: str(tmp_path / "plot.png")
    v.key("P")
    assert (tmp_path / "plot.png").stat().st_size > 1000


def test_quit_closes_window(app):
    w = SV.open_spectrum(np.ones(50))
    assert w.isVisible()
    w.viewer.key("q")
    assert not w.isVisible()


def test_block_until_closed(app):
    """IDL /block: open_spectrum returns only after the window closes ('q' pressed here)."""
    from PyQt6.QtCore import QTimer
    seen = {}

    def press_q():
        w = SV._windows[-1]
        seen["visible"] = w.isVisible()
        w.viewer.key("q")

    QTimer.singleShot(50, press_q)
    w = SV.open_spectrum(np.ones(50), block=True)
    assert seen["visible"] and not w.isVisible()
    assert w not in SV._windows


def test_cli_screenshot(app, tmp_path):
    w, f, e = _synthetic(1, 500)
    fits.PrimaryHDU(f[0].astype(np.float32), fits.Header({"CRVAL1": 10000.0, "CDELT1": 0.25})).writeto(
        tmp_path / "s.fits")
    out = tmp_path / "s.png"
    assert SV.main([str(tmp_path / "s.fits"), "--screenshot", str(out)]) == 0
    assert out.stat().st_size > 5000


def test_tellspec_layout_microns():
    spec = np.zeros((2, 3, 100))
    spec[:, 0] = np.linspace(1.0, 1.1, 100)
    spec[:, 1] = 1.0
    o = SD.spextool_orders(spec, [31, 30])
    assert o[0].wave[0] == pytest.approx(1e4) and o[1].number == 30


# ------------------------------------------------------------------ golden products
@pytest.mark.golden
def test_golden_fspec_all_and_redraw_time(app):
    red = _redux()
    if red is None:
        pytest.skip("golden bundle not available (set FIREHOSE_GOLDEN)")
    files = sorted((red / "FSpec").glob("*_F.fits"))
    assert len(files) == 4
    for f in files:
        win = SV.open_spectrum(str(f))
        v = win.viewer
        assert v.data.kind == "fspec" and v.data.norders == 1
        o = v.data.orders[0]
        assert o.wave.size == 26553 and o.err is not None
        assert 8000 < o.wave[0] < 8500 and 24000 < o.wave[-1] < 26000
        assert v.data.meta["err_path"].endswith("_E.fits")
        win.close()
    win = SV.open_spectrum(str(files[1]))
    win.resize(1200, 650)
    v = win.viewer
    QApplication.processEvents()
    v.draw_now()
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        v.reset()
        v.draw_now()
        times.append(time.perf_counter() - t0)
    full = float(np.median(times))
    v.set_limits(15000, 15500)
    t0 = time.perf_counter()
    v.key("]")
    v.draw_now()
    pan = time.perf_counter() - t0
    print(f"FSpec full redraw {full * 1e3:.1f} ms, pan redraw {pan * 1e3:.1f} ms")
    assert full < 0.5 and pan < 0.5
    # decimated: far fewer points handed to matplotlib than pixels in the spectrum
    v.reset()
    assert v.l_main.get_xdata().size < 6000
    win.close()


@pytest.mark.golden
def test_golden_objstruct_orders(app):
    red = _redux()
    if red is None:
        pytest.skip("golden bundle not available (set FIREHOSE_GOLDEN)")
    win = SV.open_spectrum(str(red / "Object" / "Obj_3050.fits"))
    v = win.viewer
    assert v.data.kind == "objstruct" and v.data.norders == 21 and v.data.column == "FLUX"
    assert [o.number for o in v.data.orders] == list(range(31, 10, -1))
    starts = []
    t0 = time.perf_counter()
    for _ in range(21):
        starts.append(v.xymnx[0])
        assert v.current.label.startswith(f"order {v.current.number} ")
        v.key(".")
        v.draw_now()
    per = (time.perf_counter() - t0) / 21
    print(f"Obj order step + draw {per * 1e3:.1f} ms")
    assert v.iorder == 0 and per < 0.5
    assert np.all(np.diff(starts) > 0)                  # order 31 (bluest) -> 11
    v.key("A")
    v.draw_now()
    assert v.overview and v.xymnx[0] < starts[0] and v.xymnx[2] > starts[-1]
    v.key("A")
    v.key("f")                                          # FLUX -> FX
    assert v.data.column == "FX" and "FX" in v.ax.get_ylabel()
    assert v.k_over["sky"].isEnabled()
    v.key("k")
    v.draw_now()
    assert v.l_sky.get_visible() and v.ax2.get_visible()
    win.close()
    # the combined telluric-star file has FLUX = 0 -> FX by default
    win = SV.open_spectrum(str(red / "Object" / "Obj_1034_1035.fits"), order_number=25)
    assert win.viewer.data.column == "FX" and win.viewer.current.number == 25
    win.close()


@pytest.mark.golden
def test_golden_tellspec_and_overlay(app):
    red = _redux()
    if red is None:
        pytest.skip("golden bundle not available (set FIREHOSE_GOLDEN)")
    tel = sorted((red / "Object").glob("Tel_*_tellspec.fits"))[0]
    win = SV.open_spectrum(str(tel))
    v = win.viewer
    assert v.data.kind == "tellspec" and v.data.norders == 21
    assert v.data.orders[0].number == 31 and 8000 < v.data.orders[0].wave[0] < 9000   # um -> Angstrom
    win.close()
    corspec = Path(str(tel).replace("_tellspec", ""))
    assert SV.open_spectrum(str(corspec), show=False).viewer.data.kind == "tellspec"
    win = SV.open_spectrum(str(red / "Object" / "Obj_3050.fits"), telluric=str(tel), order_number=20)
    v = win.viewer
    v.draw_now()
    assert v.l_tel.get_visible() and v.telluric.norders == 21
    x = v.l_tel.get_xdata()
    xf = x[np.isfinite(x)]
    assert xf.min() >= v.xymnx[0] - 5 and xf.max() <= v.xymnx[2] + 5     # same order only
    win.close()
    fspec = sorted((red / "FSpec").glob("*_F.fits"))[0]
    win = SV.open_spectrum(str(fspec), telluric=str(tel))            # merged: all telluric orders in view
    win.viewer.draw_now()
    assert np.isfinite(win.viewer.l_tel.get_xdata()).sum() > 3000
    win.close()


# ------------------------------------------------------------------ main window integration
@pytest.fixture
def mwin(app, tmp_path):
    from firehose_pyro.gui import main_window as MW
    w = MW.FirehoseWindow(rawdir=str(tmp_path) + "/", reduxdir=str(tmp_path) + "/")
    yield w
    for s in w.spectrum_windows:
        s.close()
    w.jobs.wait(10000)
    w.close()
    w.deleteLater()


def _write_fspec(path: Path, n=400):
    hdr = fits.Header({"CRVAL1": 4.0, "CDELT1": 1e-5, "CRPIX1": 1, "DC-FLAG": 1, "OBJECT": "QSO"})
    fits.PrimaryHDU(np.ones(n, np.float32), hdr).writeto(path)


def test_main_window_quicklook_and_combine_view(mwin, tmp_path):
    from firehose_pyro.gui import main_window as MW
    assert mwin.spectrum_viewer_hook is MW.default_spectrum_viewer
    (tmp_path / "FSpec").mkdir()
    f = tmp_path / "FSpec" / "QSO_F.fits"
    _write_fspec(f)
    mwin.qlfile.setText(str(f))
    mwin.on_go_ql()                                      # a 1D product: plotted
    assert len(mwin.spectrum_windows) == 1
    assert mwin.spectrum_windows[0].viewer.data.path == str(f)
    raw = tmp_path / "fire_0001.fits"
    fits.PrimaryHDU(np.zeros((16, 16), np.float32)).writeto(raw)
    mwin.qlfile.setText(str(raw))
    mwin.on_go_ql()                                      # a raw frame: IDL message
    assert "Quick look not yet implemented" in mwin.console.toPlainText()
    assert len(mwin.spectrum_windows) == 1
    from PyQt6.QtWidgets import QListWidgetItem
    mwin.on_combine_view(QListWidgetItem("GAL"))
    assert "GAL has not been combined yet" in mwin.console.toPlainText()
    mwin.on_combine_view(QListWidgetItem("QSO"))
    assert len(mwin.spectrum_windows) == 2


def test_main_window_shows_combine_results(mwin, tmp_path):
    from types import SimpleNamespace
    f = tmp_path / "QSO_F.fits"
    _write_fspec(f)
    mwin.show_combined([SimpleNamespace(outfile=f), SimpleNamespace(outfile=None)])
    assert len(mwin.spectrum_windows) == 1
    mwin.spectrum_viewer_hook = lambda src, **kw: (_ for _ in ()).throw(ValueError("boom"))
    mwin.show_spectrum(str(f))
    assert "cannot display" in mwin.console.toPlainText()


@pytest.mark.golden
def test_golden_main_window_view_objstr(mwin):
    from firehose_pyro.gui import main_window as MW
    red = _redux()
    if red is None or not (red / "firestrct.fits").is_file():
        pytest.skip("golden bundle not available (set FIREHOSE_GOLDEN)")
    mwin.reduxdir.setText(str(red) + "/")
    mwin.load_struct(str(red / "firestrct.fits"))
    tel = MW.tellspec_for(mwin.fs, "Object/Obj_3050.fits", str(red))
    assert tel is not None and tel.endswith("_tellspec.fits")
    w = mwin.view_objstr("Obj_3050.fits")
    assert w is not None and w.viewer.data.norders == 21
    assert w.viewer.telluric is not None and w.viewer.telluric.path == tel


def test_absorption_system_keys(viewer):
    from firehose_pyro.gui import spec_data as SD
    v = viewer
    x = 10100.0
    v.set_cursor(x, 1.0, blit=False)
    v.key("M")                                           # Mg II 2796 at the cursor
    ion, z = v.systems[-1]
    assert ion == "MgII" and abs(z - (x / 2796.354 - 1)) < 1e-12
    assert "MgII at z" in v.message and "2803" in v.message
    v.key("C")
    v.key("F")
    assert [s[0] for s in v.systems] == ["MgII", "CIV", "FeII"]
    assert abs(v.systems[1][1] - (x / 1548.204 - 1)) < 1e-12
    assert abs(v.systems[2][1] - (x / 2382.765 - 1)) < 1e-12
    # the Mg II 2803 marker is drawn where expected
    w2803 = 2803.531 * (1 + z)
    v.set_limits(xmin=x - 50, xmax=x + 100)
    xs = [a.get_xdata()[0] for a in v._line_artists if hasattr(a, "get_xdata")]
    assert any(abs(t - w2803) < 1e-6 for t in xs)
    v.set_cursor(x, 1.0, blit=False)
    v.key("d")                                           # all three sit at x: removes one
    assert len(v.systems) == 2
    v.key("D")
    assert v.systems == []
    assert set(SD.ABS_SYSTEMS) == {"MgII", "CIV", "FeII"}


def test_view_spectrum_buttons(mwin, tmp_path):
    (tmp_path / "FSpec").mkdir()
    f = tmp_path / "FSpec" / "QSO_F.fits"
    _write_fspec(f)
    seen = []
    mwin.pick_spectrum_file = lambda start: (seen.append(start), str(f))[1]
    mwin.on_view_spectrum_file()                         # Quicklook "View Spectrum"
    assert seen[-1].rstrip("/").endswith("FSpec") and len(mwin.spectrum_windows) == 1
    mwin.on_combine_view_selected()                      # nothing selected: file dialog in FSpec
    assert len(mwin.spectrum_windows) == 2
    mwin.w_combine_targets.addItems(["QSO", "GAL"])
    for i in range(2):
        mwin.w_combine_targets.item(i).setSelected(True)
    mwin.on_combine_view_selected()
    assert len(mwin.spectrum_windows) == 3
    assert "GAL has not been combined yet" in mwin.console.toPlainText()


def test_auto_y_bottom_never_above_zero(viewer):
    v = viewer                                           # continuum ~1, error 0.1: robust low end > 0
    assert v.xymnx[1] <= 0.0                             # home view
    v.autoscale_y()
    assert v.xymnx[1] <= 0.0
    v.pan()
    assert v.xymnx[1] <= 0.0
    v.step_order(1)
    assert v.xymnx[1] <= 0.0
    v.set_cursor(10300.0, 0.5, blit=False)
    v.key("b")                                           # explicit: allowed above zero
    assert v.xymnx[1] == 0.5


def test_systems_cleared_by_pan_kept_by_zoom(viewer):
    v = viewer
    v.set_cursor(10100.0, 1.0, blit=False)
    v.key("M")
    v.key("i")                                           # zoom: kept
    v.key("t")                                           # limit change: kept
    assert len(v.systems) == 1
    v.key("]")                                           # pan: cleared
    assert v.systems == []
    v.key("C")
    v.step_order(1)                                      # order change: cleared
    assert v.systems == []
    v.key("F")
    v.key("w")                                           # reset: cleared
    assert v.systems == []
