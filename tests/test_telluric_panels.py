"""Phase 6 xtellcor Qt panels (offscreen) and the KernelChoice / xscalelines header round trip.

Panel tests use the Jan 2019 golden bundle (skipped without FIREHOSE_GOLDEN). Panels are driven
through their slots in data coordinates (``key``, ``click``, ``press``/``drag``/``release``), which
is what the canvas mouse/key events call; a few tests send real QTest mouse/key events to check
that wiring. The headline check: the recovered 2019 xconkern clicks
(``tests/data/telluric_jan19_kernel_choices.json``) entered through the panels reproduce the
IDL ``Tel_*_tellspec.fits`` in all 21 orders.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("matplotlib")

from astropy.io import fits  # noqa: E402
from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from firehose_pyro.telluric import io as tio  # noqa: E402
from firehose_pyro.telluric import xtellcor as xt  # noqa: E402
from firehose_pyro.telluric.scalelines import ScaleLines  # noqa: E402
from firehose_pyro.validation.telluric_golden import redux_dir  # noqa: E402

DATA = Path(__file__).parent / "data"
KC = json.loads((DATA / "telluric_jan19_kernel_choices.json").read_text())
CHOICES = json.loads((DATA / "telluric_jan19_choices.json").read_text())
KC_PAIRS = sorted(k for k in KC if not k.startswith("_"))
REDUX = redux_dir()
needs_bundle = pytest.mark.skipif(REDUX is None, reason="no golden jan19 bundle (set FIREHOSE_GOLDEN)")


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    yield a


def _choice(c) -> xt.KernelChoice:
    return xt.KernelChoice(linereg=tuple(c["linereg"]), normreg=[tuple(r) for r in c["normreg"]],
                           degree=c["degree"], order=c["order"])


# ----------------------------------------------------------------- header round trip (no Qt, no data)
def test_kernel_choice_header_roundtrip():
    c = xt.KernelChoice(linereg=(1.011, 0.999), normreg=[(0.98, 0.99), (1.012, 1.021), (1.03, 1.031)], degree=4,
                        order=26, twf=8.0)
    hdr = c.to_header(fits.Header())
    assert hdr["KCORDER"] == 26 and hdr["KCDEGREE"] == 4 and hdr["KCNNORM"] == 3 and hdr["KCMETHOD"] == "Deconvolution"
    back = xt.KernelChoice.from_header(hdr)
    assert back.order == 26 and back.degree == 4 and back.twf == 8.0
    assert back.linereg == (0.999, 1.011)                      # stored sorted
    assert back.normreg == c.normreg                           # exact float round trip
    assert xt.KernelChoice.from_header(fits.Header()) is None  # IDL products: nothing recorded
    with pytest.raises(ValueError):
        xt.KernelChoice((1, 2), order=None).to_header(fits.Header())
    with pytest.raises(ValueError):
        xt.KernelChoice((1, 2), order=26, nflux=np.ones(3)).to_header(fits.Header())


def test_scalelines_header_roundtrip():
    cps = [np.array([[1.0, 1.1, 1.2], [0.8, 0.8, 0.8]]), np.array([[2.0, 2.05, 2.1], [0.8, 0.9123456789, 0.7]])]
    sl = ScaleLines(cps, [[], [(2.01, 2.02), (2.06, 2.07)]], 27.5)
    hdr = xt.scalelines_to_header(sl, [31, 30], 0.8, fits.Header())
    assert "XSCP31" not in hdr and "XSCP30" in hdr and "XSCUT30" in hdr and hdr["XSVSHIFT"] == 27.5
    default = ScaleLines([c.copy() for c in cps], [[], []], 10.0)
    default.cpoints[1][1] = 0.8
    back = xt.scalelines_from_header(hdr, [31, 30], default)
    assert np.array_equal(back.cpoints[1], cps[1]) and np.array_equal(back.cpoints[0], cps[0])
    assert back.cutreg == [[], [(2.01, 2.02), (2.06, 2.07)]] and back.vshift == 27.5
    choice, edit = xt.recorded_choices(hdr, [31, 30])
    assert choice is None and edit(default).vshift == 27.5


# ----------------------------------------------------------------- helpers
def _spectra(pair):
    info = CHOICES[pair]["info"]
    std = tio.readspec_jjb(REDUX / "Object" / f"Obj_{pair}.fits")
    obj = tio.readspec_jjb(REDUX / "Object" / CHOICES[pair]["xtellcor_frame"])
    return info, std, obj


def _enter_kernel_choice(dlg, c) -> None:
    """The 2019 clicks, as the user makes them: n + 2 clicks per region, degree, fit, window 2, s + 2 clicks."""
    dlg.key("n")
    for a, b in c["normreg"]:
        dlg.click("plot", a, 0.0)
        dlg.click("plot", b, 0.0)
    dlg.degree_dl.setCurrentIndex(c["degree"] - 1)
    dlg.fit_continuum()
    dlg.set_window(2)
    dlg.key("s")
    dlg.click("plot", c["linereg"][0], 0.0)
    dlg.click("plot", c["linereg"][1], 0.0)
    dlg.construct_kernel()


def _same(a, b) -> bool:
    """Equal to float precision (the corrections are ~1e-17, so no absolute tolerance)."""
    return bool(np.allclose(a, b, rtol=1e-9, atol=0, equal_nan=True))


def _stats(ours, idl, err):
    out = []
    for i in range(ours.shape[0]):
        ok = (idl[i] != 0) & np.isfinite(idl[i]) & np.isfinite(err[i]) & (err[i] > 0) & np.isfinite(ours[i])
        r = np.abs(ours[i][ok] / idl[i][ok] - 1)
        out.append((np.median(r), np.percentile(r, 95)))
    return np.array(out)


def _driver(c, vshift=None, shifts=None, log=None, choose_all=False):
    """``dialog_driver`` for XtellcorPanel: enter the kernel choice, keep the line scales, set shifts."""
    from firehose_pyro.gui.telluric_panels import (
        ChooseTelluricsDialog,
        FinishPanel,
        XconkernPanel,
        XfindshiftPanel,
        XscalelinesPanel,
        XtellcorPanel,
    )

    def drive(dlg):
        dlg.quiet_errors = True
        if log is not None:
            log.append(type(dlg).__name__)
        if isinstance(dlg, XconkernPanel):
            _enter_kernel_choice(dlg, c)
            dlg.on_accept()
        elif isinstance(dlg, XscalelinesPanel):
            if vshift is not None:
                dlg.vshift_fld.setText(f"{vshift}")
                dlg.on_vshift()
            dlg.accept()
        elif isinstance(dlg, XfindshiftPanel):
            if shifts is not None:
                dlg.shifts[:] = shifts
            dlg.accept()
        elif isinstance(dlg, XtellcorPanel):
            assert dlg.construct_kernel() and dlg.scale_lines() and dlg.construct_tellspec()
            assert dlg.get_shift() and dlg.write_file()
        elif isinstance(dlg, FinishPanel):
            if shifts is not None:
                dlg.shifts = np.array(shifts, dtype=float)
            dlg.correct()
        elif isinstance(dlg, ChooseTelluricsDialog):
            for k in range(dlg.list.count() if choose_all else 1):
                dlg.list.item(k).setSelected(True)
            dlg.on_continue()
        return dlg.result() == 1

    return drive


# ----------------------------------------------------------------- xconkern
@needs_bundle
def test_xconkern_panel_clicks_and_keys(app):
    """Regions by slot clicks reproduce the headless kernel; real QTest clicks/keys hit the same slots."""
    from firehose_pyro.gui.telluric_panels import XconkernPanel
    from firehose_pyro.gui.telluric_panels._plotbase import data_to_widget
    from firehose_pyro.telluric.vega import load_atrans, load_vega
    pair = "2030_2031"
    c = KC[pair]
    _, std, _ = _spectra(pair)
    vega = load_vega()
    j = int(np.flatnonzero(std.orders == 26)[0])
    dlg = XconkernPanel(std.spec[j, 0], std.spec[j, 1], vega, load_atrans(), order=26)
    dlg.quiet_errors = True
    dlg.on_accept()                                    # nothing built yet: refused
    assert not dlg.isVisible() and dlg.result() == 0 and "Complete all steps" in dlg.message.text()
    _enter_kernel_choice(dlg, c)
    ch = dlg.choice()
    assert ch.order == 26 and ch.degree == 6 and ch.normreg == [tuple(r) for r in c["normreg"]]
    assert ch.linereg == tuple(c["linereg"])
    kr, _ = xt.build_kernels(std, _choice(c), vega)
    assert dlg.kres.vshift == pytest.approx(kr.vshift, abs=1e-9)
    assert np.allclose(dlg.kres.kernel, kr.kernel) and dlg.kres.maxdev == pytest.approx(kr.maxdev)
    info = CHOICES[pair]["info"]
    assert dlg.kres.maxdev == pytest.approx(info["maxdev"], rel=0.01)

    # zoom keys: x + two clicks, w resets, i/o about the centre
    dlg.key("x")
    dlg.click("plot", 1.0, 0)
    dlg.click("plot", 1.01, 0)
    assert dlg.win1.xrange == [1.0, 1.01] and dlg.mode == "None"
    dlg.key("w")
    assert dlg.win1.xrange == dlg.win1.absxrange
    w0 = np.diff(dlg.win1.xrange)[0]
    dlg.key("i")
    assert np.diff(dlg.win1.xrange)[0] == pytest.approx(w0 / 2)
    dlg.key("o")
    assert np.diff(dlg.win1.xrange)[0] == pytest.approx(w0)

    # modify the line region: press on an edge, release elsewhere
    dlg.key("m")
    l0 = dlg.linereg[0]
    dlg.press("plot", l0, 0)
    dlg.release("plot", l0 - 0.001, 0)
    assert dlg.linereg[0] == pytest.approx(l0 - 0.001)

    # real Qt events: key 'n' on the canvas, then two mouse clicks define a continuum region
    dlg.set_window(1)
    dlg.resize(900, 760)
    dlg.show()
    app.processEvents()
    n_before = len(dlg.normreg)
    dlg.canvas1.setFocus()
    QTest.keyClick(dlg.canvas1, Qt.Key.Key_N)
    assert dlg.mode == "Norm"
    for x in (1.025, 1.03):
        QTest.mouseClick(dlg.canvas1, Qt.MouseButton.LeftButton, pos=data_to_widget(dlg.win1, x, 500.0))
    app.processEvents()
    assert len(dlg.normreg) == n_before + 1
    px = np.diff(dlg.win1.xrange)[0] / dlg.canvas1.width()
    assert np.allclose(dlg.normreg[-1], [1.025, 1.03], atol=3 * px)
    dlg.clear_normalization()
    assert dlg.normreg == [] and dlg.kres is None
    dlg.close()


@needs_bundle
def test_xconkern_prefill_from_choice(app):
    from firehose_pyro.gui.telluric_panels import XconkernPanel
    from firehose_pyro.telluric.vega import load_vega
    _, std, _ = _spectra("3027_3028")
    j = int(np.flatnonzero(std.orders == 26)[0])
    c = _choice(KC["3027_3028"])
    dlg = XconkernPanel(std.spec[j, 0], std.spec[j, 1], load_vega(), order=26, choice=c)
    assert dlg.kres is not None and dlg.choice().normreg == c.normreg
    assert dlg.kres.maxdev == pytest.approx(CHOICES["3027_3028"]["info"]["maxdev"], rel=0.01)


# ----------------------------------------------------------------- full panel chain vs IDL
@needs_bundle
@pytest.mark.parametrize("pair", KC_PAIRS)
def test_xtellcor_panel_reproduces_golden_tellspec(app, pair):
    """The 2019 kernel choice entered through xconkern + default xscalelines (Vshift typed to the IDL
    HISTORY value) + Construct Telluric Spectra reproduces IDL's ``_tellspec`` in all 21 orders
    (same bounds as ``test_full_xtellcor_chain``)."""
    from firehose_pyro.gui.telluric_panels import XtellcorPanel
    c = KC[pair]
    info, std, obj = _spectra(pair)
    shifts = [0.0 if v is None else v for v in CHOICES[pair]["frames"][CHOICES[pair]["xtellcor_frame"]]["shifts"]]
    log = []
    p = XtellcorPanel(REDUX / "Object" / f"Obj_{pair}.fits", REDUX / "Object" / CHOICES[pair]["xtellcor_frame"],
                      info["bmag"], info["vmag"], outname=f"Tel_{pair}")
    p.quiet_errors = True
    p.dialog_driver = _driver(c, vshift=info["vshift"], shifts=shifts, log=log)
    assert p.kernel_order() == 26 and p.cont == 1
    assert not p.scale_lines()                         # gated: "Previous steps not complete."
    assert "Previous steps" in p.message.text()
    assert p.construct_kernel() and p.scale_lines() and p.construct_tellspec()
    assert p.get_shift() and p.write_file()
    assert log == ["XconkernPanel", "XscalelinesPanel", "XfindshiftPanel"]
    res = p.xt_result
    assert res.kernel_choice.order == 26 and res.kernel_choice.normreg == [tuple(r) for r in c["normreg"]]
    assert res.vshift == pytest.approx(info["vshift"])
    tel = tio.fire_readspec(REDUX / "Object" / f"Tel_{pair}_tellspec.fits")
    s = _stats(res.tellspec[:, 1], tel.spec[:, 1], tel.spec[:, 2])
    assert np.all(s[:, 0] < c.get("tol_median", 3e-4)), s[:, 0]
    assert np.all(s[:, 1] < c.get("tol_p95", 1e-3)), s[:, 1]
    # the object corrected with the 2019 shifts = IDL Tel_####_####.fits (as test_tel_corrected_first_frame)
    idl = tio.fire_readspec(REDUX / "Object" / f"Tel_{pair}.fits").spec
    sc = _stats(res.corspec[:, 1], idl[:, 1], idl[:, 2])
    assert np.median(sc[:, 1]) < 2e-3, sc


@needs_bundle
def test_panel_vshift_without_override(app):
    """Without typing the HISTORY Vshift the panel uses our vegacorr velocity (0.1 km/s off for 2030_2031);
    the telluric spectra still agree with IDL to p95 < 3e-3 in every order."""
    from firehose_pyro.gui.telluric_panels import XtellcorPanel
    pair = "2030_2031"
    info, std, obj = _spectra(pair)
    p = XtellcorPanel(REDUX / "Object" / f"Obj_{pair}.fits", REDUX / "Object" / "Obj_2026.fits", info["bmag"],
                      info["vmag"], std=std, obj=obj)
    p.quiet_errors = True
    p.dialog_driver = _driver(KC[pair])
    assert p.construct_kernel() and p.scale_lines() and p.construct_tellspec()
    assert abs(p.sl.vshift - info["vshift"]) < 0.3
    tel = tio.fire_readspec(REDUX / "Object" / f"Tel_{pair}_tellspec.fits")
    s = _stats(p.tellspec[:, 1], tel.spec[:, 1], tel.spec[:, 2])
    assert np.all(s[:, 1] < 3e-3), s[:, 1]


@needs_bundle
def test_panel_idl_bug_defaults(app):
    """PUNCHLIST 52/48: "Use each order's own scale curve" is checked by default and unchecked with
    ``fix_idl_bugs=False`` (``--idl2019``), which the main window passes through TelluricInteractive."""
    from firehose_pyro.gui.telluric_panels import TelluricInteractive, XtellcorPanel
    pair = "2030_2031"
    info, std, obj = _spectra(pair)
    args = (REDUX / "Object" / f"Obj_{pair}.fits", REDUX / "Object" / "Obj_2026.fits", info["bmag"], info["vmag"])
    p = XtellcorPanel(*args, std=std, obj=obj)
    assert p.fix_scale_cb.isChecked() and p.fix_idl_bugs
    q = XtellcorPanel(*args, std=std, obj=obj, fix_idl_bugs=False)
    assert not q.fix_scale_cb.isChecked()
    assert TelluricInteractive().fix_idl_bugs and not TelluricInteractive(fix_idl_bugs=False).fix_idl_bugs


# ----------------------------------------------------------------- xscalelines
@needs_bundle
def test_xscalelines_drag_estimate_cut(app):
    from firehose_pyro.gui.telluric_panels import XscalelinesPanel
    from firehose_pyro.telluric.scalelines import xscalelines
    from firehose_pyro.telluric.vega import load_atrans, load_hlines, load_vega
    pair = "2030_2031"
    info, std, obj = _spectra(pair)
    vega = load_vega()
    kr, kernels = xt.build_kernels(std, _choice(KC[pair]), vega)
    hl, hn = load_hlines()
    dlg = XscalelinesPanel(std, obj, info["bmag"], info["vmag"], kernels, kr.scale, kr.vshift, vega, hl, hn,
                           load_atrans())
    # defaults = headless xscalelines defaults
    ref = xscalelines([std.spec[i, 0] for i in range(21)], hl, kr.scale, kr.vshift)
    assert all(np.array_equal(a, b) for a, b in zip(dlg.scalelines().cpoints, ref.cpoints, strict=True))
    j26 = int(np.flatnonzero(std.orders == 26)[0])
    dlg.update_order(j26)
    t0 = dlg.tellspec.copy()
    # drag the Pa delta control point up
    cp = dlg.cpoints[j26]
    k = int(np.argmin(np.abs(cp[0] - 1.0052)))
    dlg.press("scale", cp[0, k], cp[1, k])
    dlg.drag("scale", cp[0, k], 1.0)
    assert dlg.cpoints[j26][1, k] == 1.0 and _same(dlg.tellspec, t0)   # rebuilt on release only
    dlg.release("scale", cp[0, k], 1.0)
    assert not _same(dlg.tellspec, t0)
    assert dlg.scale_spin.value() == pytest.approx(1.0)
    # numeric edit, then Reset Control Points
    dlg.scale_spin.setValue(0.9)
    assert dlg.cpoints[j26][1, dlg.selcpt] == pytest.approx(0.9)
    dlg.reset_control_points()
    assert np.all(dlg.cpoints[j26][1] == kr.scale) and _same(dlg.tellspec, t0)
    # e: estimate across Pa delta changes only the point(s) inside
    dlg.key("e")
    dlg.click("spec", 0.998, 0)
    dlg.click("spec", 1.012, 0)
    new = dlg.cpoints[j26][1]
    inside = (dlg.cpoints[j26][0] > 0.998) & (dlg.cpoints[j26][0] < 1.012)
    assert inside.sum() == 1 and np.all(new[~inside] == kr.scale) and np.all(np.isfinite(new))
    assert new[inside][0] != kr.scale and not _same(dlg.tellspec, t0)
    dlg.reset_control_points()
    # f: cut region, u: undo
    dlg.key("f")
    dlg.click("spec", 1.010, 0)
    dlg.click("spec", 1.000, 0)
    assert dlg.cutreg[j26] == [(1.0, 1.01)]
    w = std.spec[j26, 0]
    z = (w > 1.001) & (w < 1.009)
    lin = np.polyval(np.polyfit(w[z], dlg.tellspec[z], 1), w[z])
    assert np.allclose(dlg.tellspec[z], lin, rtol=1e-5, atol=0)   # linear across the cut
    dlg.key("u")
    assert dlg.cutreg[j26] == [] and _same(dlg.tellspec, t0)
    # vshift field, spectrum type, min/max fields, zoom on the spectrum window
    dlg.vshift_fld.setText("30")
    dlg.on_vshift()
    assert dlg.scalelines().vshift == 30.0
    dlg.set_spectype("Object")
    assert dlg.spec[1].shape == (3000,)
    dlg.minmax["X Min"].setText("0.99")
    dlg.on_minmax("X Min")
    assert dlg.windows["scale"].xrange[0] == 0.99 == dlg.win_spec.xrange[0]
    dlg.key("z")
    dlg.click("spec", 1.0, 0.0)
    dlg.click("spec", 1.01, 1e-13)
    assert dlg.win_spec.xrange == [1.0, 1.01] and dlg.windows["scale"].xrange == [1.0, 1.01]
    dlg.key("w")
    assert dlg.win_spec.xrange == dlg.win_spec.absxrange


# ----------------------------------------------------------------- xfindshift
@needs_bundle
def test_xfindshift_controls_autofind_allshift(app):
    from firehose_pyro.gui.telluric_panels import XfindshiftPanel
    from firehose_pyro.telluric._numerics import interpspec
    from firehose_pyro.telluric.shift import allshift, autofind
    pair = "2030_2031"
    tel = tio.fire_readspec(REDUX / "Object" / f"Tel_{pair}_tellspec.fits")
    obj = tio.readspec_jjb(REDUX / "Object" / "Obj_2026.fits")
    dlg = XfindshiftPanel(obj, tel.spec, np.zeros(21), order_index=8)
    assert int(obj.orders[8]) == 23
    r0 = dlg.update_rms()
    dlg.slider.setValue(50)                           # +0.5 px, live
    assert dlg.shift == 0.5 and dlg.shift_spin.value() == 0.5 and dlg.shifts[8] == 0.5
    assert dlg.update_rms() != r0
    dlg.shift_spin.setValue(-0.25)
    assert dlg.shifts[8] == -0.25 and dlg.slider.value() == -25
    dlg.shift_fld.setText("0.1")
    dlg.on_shift_field()
    assert dlg.shifts[8] == pytest.approx(0.1)
    # Auto Find over a selected region = headless autofind
    dlg.key("s")
    dlg.click("spec", 1.11, 0)
    dlg.click("spec", 1.16, 0)
    assert dlg.srange == [1.11, 1.16]
    nf, _ = interpspec(tel.spec[8, 0], tel.spec[8, 1], obj.spec[8, 0], float32=True)
    want = autofind(obj.spec[8, 0], obj.spec[8, 1], nf, initshift=0.1, srange=(1.11, 1.16))
    assert dlg.auto_find() == pytest.approx(want) and dlg.shifts[8] == pytest.approx(want)
    # other order keeps its own shift
    dlg.set_order(16)
    assert dlg.shift == 0.0
    dlg.copy_to_all()
    assert np.all(dlg.shifts == 0.0)
    dlg.auto_fit_all()
    assert np.allclose(dlg.shifts, allshift(obj.spec, obj.orders, tel.spec, np.zeros(21)))
    # y zoom in the lower window only changes its y range
    yr = list(dlg.windows["spec"].yrange)
    dlg.key("y")
    dlg.click("resid", 1.1, -1e-16)
    dlg.click("resid", 1.1, 1e-16)
    assert dlg.windows["resid"].yrange == [-1e-16, 1e-16] and dlg.windows["spec"].yrange == yr


# ----------------------------------------------------------------- finish panel + driver integration
@needs_bundle
def test_finish_panel_through_fire_telluric(app, tmp_path):
    """fire_telluric finish path with the panels: the FinishPanel's shifts are applied (= IDL FLUX)."""
    import shutil

    from firehose_pyro.echelle import objstruct
    from firehose_pyro.gui.telluric_panels import TelluricInteractive
    from firehose_pyro.io.firestrct import read_firestrct
    from firehose_pyro.telluric.fire_telluric import fire_telluric
    pair, frame = "3027_3028", "Obj_3024.fits"
    shutil.copy(REDUX / "Object" / f"Tel_{pair}_tellspec.fits", tmp_path)
    fs = read_firestrct(str(REDUX / "firestrct.fits"))
    shifts = [0.0 if v is None else v for v in CHOICES[pair]["frames"][frame]["shifts"]]
    log = []
    hook = TelluricInteractive(dialog_driver=_driver(None, shifts=shifts, log=log, choose_all=True))
    run = fire_telluric(fs, frame, REDUX, tmp_path, interactive=hook, name="test")
    assert log == ["ChooseTelluricsDialog", "FinishPanel"] and not run.cancelled
    assert Path(run.telluric).name == f"Obj_{pair}.fits"       # both exposures chosen and combined
    ours, _ = objstruct.read(run.corrected_obj)
    g, _ = objstruct.read(REDUX / "Object" / frame)
    s = _stats(ours["FLUX"], g["FLUX"], g["SIG"])
    assert np.median(s[:, 0]) < 5e-5
    # cancelling (chooser or finish panel) writes nothing
    (tmp_path / frame).unlink()
    hook = TelluricInteractive(dialog_driver=lambda dlg: False)
    run = fire_telluric(fs, frame, REDUX, tmp_path, interactive=hook)
    assert run.cancelled and not (tmp_path / frame).exists()
    chooser_ok = _driver(None, choose_all=True)
    hook = TelluricInteractive(dialog_driver=lambda dlg: chooser_ok(dlg) if type(dlg).__name__.startswith("Choose")
                               else False)
    run = fire_telluric(fs, frame, REDUX, tmp_path, interactive=hook)
    assert run.cancelled and not (tmp_path / frame).exists()
    # quick: no panels at all (stored shifts)
    run = fire_telluric(fs, frame, REDUX, tmp_path, interactive=hook, quick=True)
    assert not run.cancelled and (tmp_path / frame).exists()


@needs_bundle
def test_build_through_fire_telluric_records_choices(app, tmp_path):
    """fire_telluric build path with the panels writes the KC*/XS* keywords; a headless rebuild
    (clobber, no kernel_choice) reads them back and reproduces the tellspec exactly."""
    from firehose_pyro.gui.telluric_panels import TelluricInteractive
    from firehose_pyro.io.firestrct import read_firestrct
    from firehose_pyro.telluric.fire_telluric import fire_telluric
    pair, frame = "2030_2031", "Obj_2026.fits"
    fs = read_firestrct(str(REDUX / "firestrct.fits"))
    hook = TelluricInteractive(dialog_driver=_driver(KC[pair], vshift=29.5))
    run = fire_telluric(fs, frame, REDUX, tmp_path, interactive=hook, rawpath=REDUX.parent / "raw")
    assert run.tellspec_file.name == "Tel_2030_tellspec.fits" and run.corrected_obj.exists()
    hdr = fits.getheader(run.tellspec_file)
    assert hdr["KCORDER"] == 26 and hdr["KCDEGREE"] == 6 and hdr["KCNNORM"] == 2
    assert hdr["KCLINE1"] == KC[pair]["linereg"][0] and hdr["XSVSHIFT"] == 29.5
    choice = xt.KernelChoice.from_header(hdr)
    assert choice.normreg == [tuple(r) for r in KC[pair]["normreg"]]
    first = fits.getdata(run.tellspec_file).copy()
    run2 = fire_telluric(fs, frame, REDUX, tmp_path, clobber=True, rawpath=REDUX.parent / "raw",
                         choose_tellurics=lambda t: t[:1])
    assert run2.tellspec_file == run.tellspec_file
    assert np.array_equal(fits.getdata(run2.tellspec_file), first, equal_nan=True)
    assert fits.getheader(run2.tellspec_file)["XSVSHIFT"] == 29.5


def test_main_window_installs_hook(app, tmp_path):
    from firehose_pyro.gui import main_window as MW
    from firehose_pyro.gui.telluric_panels import TelluricInteractive
    w = MW.FirehoseWindow(rawdir=str(tmp_path) + "/", reduxdir=str(tmp_path) + "/")
    assert isinstance(w.telluric_interactive_hook, TelluricInteractive)
    assert w.telluric_interactive_hook.bridge is w.bridge
    w.close()


@needs_bundle
def test_choose_tellurics_dialog(app):
    from firehose_pyro.gui.telluric_panels import ChooseTelluricsDialog
    files = [REDUX / "Object" / "Obj_2030.fits", REDUX / "Object" / "Obj_2031.fits"]
    d = ChooseTelluricsDialog(files)
    d.quiet_errors = True
    d.on_continue()
    assert d.result() == 0 and "No objects chosen" in d.message.text()
    d.list.item(1).setSelected(True)
    d.list.item(0).setSelected(True)
    d.view()
    assert d.viewer is not None
    d.on_continue()
    assert d.result() == 1 and d.selected() == [str(f) for f in files]


def test_robust_yrange_ignores_hot_pixels():
    import numpy as np

    from firehose_pyro.gui.telluric_panels._plotbase import robust_yrange
    rng = np.random.default_rng(1)
    flux = 100 + rng.normal(0, 5, 5000)
    flux[::500] = 1e6                                   # hot pixels
    flux[10] = np.nan
    lo, hi = robust_yrange(flux)
    assert lo < 0 and -0.1 * hi < lo
    assert 110 < hi < 140                               # 1.2 x 95th percentile, not the hot pixels
    assert robust_yrange([]) == [-0.05, 1.0]
