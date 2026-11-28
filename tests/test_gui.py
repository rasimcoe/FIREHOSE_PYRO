"""GUI tests (offscreen Qt, plain QApplication/QTest; no pytest-qt).

Covers: construction of every window and dialog, menus/hot keys, preferences -> PipelinePrefs,
the structure editor (golden firestrct round trip), the worker (responsiveness, log delivery,
cancel, GUI-thread bridge), the ds9/XPA command layer, and the Phase-4 hooks.
"""
from __future__ import annotations

import logging
import os
import sys
import time
import types
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6")

from PyQt6.QtCore import QCoreApplication, Qt, QThread, QTimer  # noqa: E402
from PyQt6.QtGui import QKeySequence  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from firehose_pyro.echelle.pipeline import PipelinePrefs  # noqa: E402
from firehose_pyro.gui import display as D  # noqa: E402
from firehose_pyro.gui import main_window as MW  # noqa: E402
from firehose_pyro.gui.log_console import STARS, LogConsole, QtLogHandler  # noqa: E402
from firehose_pyro.gui.prefs_dialog import GuiPrefs, PrefsDialog  # noqa: E402
from firehose_pyro.gui.strct_editor import (  # noqa: E402
    FireStructModel,
    PlayConsole,
    StructEditor,
    change_arc,
    change_name,
    change_objid,
    change_telluric,
    change_type,
)
from firehose_pyro.gui.worker import GuiBridge, Job, JobManager  # noqa: E402
from firehose_pyro.io.firestrct import FireRecord, FireStruct  # noqa: E402
from firehose_pyro.validation.golden import golden_root  # noqa: E402


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    yield a


def _golden_struct() -> Path | None:
    root = golden_root()
    p = root / "jan19" / "redux" / "firestrct.fits" if root else None
    return p if p is not None and p.is_file() else None


@pytest.fixture
def win(app, tmp_path):
    w = MW.FirehoseWindow(rawdir=str(tmp_path) + "/", reduxdir=str(tmp_path) + "/")
    w.ask_yes_no = lambda *a, **k: True
    yield w
    w.jobs.wait(10000)
    w.close()
    w.deleteLater()
    QCoreApplication.processEvents()


def _wait(pred, timeout=10.0):
    t0 = time.monotonic()
    while not pred():
        QCoreApplication.processEvents()
        if time.monotonic() - t0 > timeout:
            return False
        time.sleep(0.005)
    return True


def _synthetic_fs() -> FireStruct:
    recs = [FireRecord(fitsfile="fire_0001.fits", exptype="ARC", object="ThAr", arcs="0001"),
            FireRecord(fitsfile="fire_0002.fits", exptype="TELL", object="HIP1", arcs="0001", obj_id=-1),
            FireRecord(fitsfile="fire_0003.fits", exptype="SCIENCE", object="QSO", obj_id=1, tfiles="0002"),
            FireRecord(fitsfile="fire_0004.fits", exptype="SCIENCE", object="QSO", obj_id=1, tfiles="0002"),
            FireRecord(fitsfile="fire_0005.fits", exptype="SCIENCE", object="GAL", obj_id=2)]
    return FireStruct(recs)


# ----------------------------------------------------------------- construction / layout
def test_main_window_layout(win):
    assert win.windowTitle() == "FIREHOSE"
    assert [win.tabs.tabText(i) for i in range(win.tabs.count())] == MW.TAB_TITLES
    assert win.wlabel.text() == "Output from FIREHOSE"
    assert win.console.isReadOnly()
    assert win.console.toPlainText().startswith("Welcome, ")
    assert win.go_pipe_bt.size().width() == 350 and win.go_pipe_bt.size().height() == 150
    assert win.strctname.text() == "firestrct.fits"
    menus = [a.text() for a in win.menuBar().actions()]
    assert menus == ["File", "Options", "Display", "Help"]


def test_menu_items_and_shortcuts(win):
    want = {"load_struct": ("Load saved firestrct", "Ctrl+L"), "write_struct": ("Save firestrct", "Ctrl+S"),
            "quit": ("Quit", "Ctrl+Q"), "clear": ("Clear Output from FIREHOSE", "Ctrl+Shift+C"),
            "go_pipe": ("Extraction pipeline", "Ctrl+E"), "go_sensfunc": ("Telluric correction", "Ctrl+T"),
            "go_combine": ("Combine to 1D", "Ctrl+1"), "raw": ("Current Raw data directory", "Ctrl+D"),
            "firehose_label": ("Set Title...", ""), "play": ("Play with firestrct", ""),
            "pwd": ("Current working directory", ""), "show_objids": ("Object IDs", ""),
            "arcsdir": ("Arcs/", ""), "finaldir": ("Final/", ""), "flatdir": ("Flat/", ""),
            "objectdir": ("Object/", ""), "timesaved": ("Time firestrct last saved", ""),
            "about": ("About FIREHOSE", ""), "website": ("FIRE website", ""), "hot keys": ("Hot keys list", "")}
    for uval, (text, key) in want.items():
        a = win.actions[uval]
        assert a.text() == text
        assert a.shortcut() == QKeySequence(key)
    for t in MW.TAB_TITLES:
        assert win.actions[f"{t.lower()} help"].text() == t


def test_hot_keys_trigger_actions(win, app):
    """Real key presses (QTest) reach the menu actions, as the IDL accelerators did."""
    win.show()
    win.activateWindow()
    QCoreApplication.processEvents()
    C, S = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.ShiftModifier
    QTest.keyClick(win, Qt.Key.Key_C, C | S)
    assert win.console.toPlainText() == "All clear..."
    QTest.keyClick(win.strctname, Qt.Key.Key_D, C)                  # works with focus in a child widget
    assert win.console.toPlainText().endswith("Current raw data directory is " + win.raw_dir())
    keys = {"load_struct": Qt.Key.Key_L, "write_struct": Qt.Key.Key_S, "go_pipe": Qt.Key.Key_E,
            "go_sensfunc": Qt.Key.Key_T, "go_combine": Qt.Key.Key_1, "quit": Qt.Key.Key_Q}
    fired = []
    for uval in keys:
        win.actions[uval].triggered.connect(lambda _=False, u=uval: fired.append(u))
    win.ask_yes_no = lambda *a, **k: False          # don't actually quit
    for key in keys.values():
        QTest.keyClick(win, key, C)
        QCoreApplication.processEvents()
    assert fired == list(keys)
    assert "Action aborted by user.  Thanks for stickin' around." in win.console.toPlainText()


def test_messages_help_and_display_menu(win, tmp_path):
    (tmp_path / "Arcs").mkdir()
    (tmp_path / "Arcs" / "ArcImg0001.fits.gz").write_text("")
    win.actions["arcsdir"].trigger()
    win.actions["raw"].trigger()
    win.actions["hot keys"].trigger()
    win.actions["trace help"].trigger()
    txt = win.console.toPlainText()
    assert "Contents of Arcs/ directory" in txt and "ArcImg0001.fits.gz" in txt
    assert "Current raw data directory is " + str(tmp_path) in txt
    assert "Combine to 1D: Ctrl+1" in txt
    assert "fire_help: 'Trace' tab" in txt
    win.actions["timesaved"].trigger()
    assert "does not exist" in win.console.toPlainText()


def test_require_struct_sirens(win):
    win.on_go_pipe()
    win.on_write_struct()
    win.on_go_combine()
    txt = win.console.toPlainText()
    assert txt.count(STARS) >= 6
    assert "Cannot run pipeline because firestrct has not been created or loaded yet!" in txt


def test_input_validation(win, tmp_path):
    win.on_go_trace()
    win.on_go_flat()
    txt = win.console.toPlainText()
    assert "Forgot to input Trace Flat(s)" in txt
    assert "User has not input the Slit Tilt File" in txt
    win.reduxdir.setText(str(tmp_path / "nope"))
    win.reduxdir.setModified(True)
    win.on_reduxdir()
    assert "this directory does not exist" in win.console.toPlainText()


def test_structure_flat_lists(win, tmp_path):
    flat = tmp_path / "Flat"
    flat.mkdir()
    for n in ("Pixflat_0001to0003.fits", "Illumflat_0.60_0004.fits", "Orders_0005.fits", "OStr_fire_0005.fits"):
        (flat / n).write_text("")
    win.refresh_flat_lists()
    assert win.strctflats.item(0).text() == "Pixflat_0001to0003.fits"
    sel = win.flat_selection()
    assert sel["pixflats"] == [str(flat / "Pixflat_0001to0003.fits")]
    assert sel["ostrs"] == [str(flat / "OStr_fire_0005.fits")]


def test_strctname_appends_fits(win):
    win.strctname.setText("night3")
    win.strctname.setModified(True)
    win.on_strctname()
    assert win.strctname.text() == "night3.fits"


def test_dialogs_construct(app):
    d = PrefsDialog(GuiPrefs())
    assert d.windowTitle() == "Extraction Preferences"
    assert d.exit_btn.text() == "Exit Prefs"
    assert d.find.count() == 5 and d.find.itemText(4) == "Reference Star"
    box = d.show_help("aps_help")
    assert "OBJECT FINDING" in box.text()
    box.close()
    d.close()
    fs = _synthetic_fs()
    e = StructEditor(fs)
    assert e.windowTitle() == "fire_editstrct"
    assert list(e.buttons) == ["Change ObjID", "Change Type", "Change Name", "Change Telluric", "Change Arc",
                               "Done", "Cancel"]
    e.close()
    p = PlayConsole(fs)
    p.run_line("firestrct[0].object = 'Arc!'")
    assert fs[0].object == "Arc!"
    out = p.run_line("print(len(fs))")
    assert out.strip() == "5"
    p.close()
    from firehose_pyro.gui.dialogs import SkyMatchDialog
    objs = [FireRecord(fitsfile="fire_0010.fits", object="A", jd=1.0)]
    skies = [FireRecord(fitsfile="fire_0011.fits", jd=5.0), FireRecord(fitsfile="fire_0012.fits", jd=1.1)]
    s = SkyMatchDialog(objs, skies)
    assert s.matches() == {0: "fire_0012.fits"}
    s.close()


# ----------------------------------------------------------------- preferences
def test_prefs_map_to_pipeline_prefs(app):
    gp = GuiPrefs()
    p = gp.to_pipeline_prefs()
    assert (p.chkwpix, p.chkarc, p.chkobj, p.chkext, p.bright, p.sep_sky_exp, p.reset_sky_matches, p.clobber) == \
        (0, 0, 0, 0, False, False, False, False)
    d = PrefsDialog(gp)
    d.wpix.setCurrentIndex(2)
    d.arc.setCurrentIndex(1)
    d.sky.setCurrentIndex(1)
    d.skyreset.setCurrentIndex(1)
    d.find.setCurrentIndex(4)
    d.ext.setCurrentIndex(1)
    d.clobber.setChecked(True)
    base = PipelinePrefs.idl2019()
    p = gp.to_pipeline_prefs(base)
    assert p.chkwpix == 2 and p.chkarc == 1 and p.chkobj == 4
    assert p.sep_sky_exp and p.reset_sky_matches and p.bright and p.clobber
    assert p.oh_from_struct and p.archive_shift == "auto" and p.tweak_level == 0.8   # port options kept
    assert GuiPrefs.from_pipeline_prefs(p).to_pipeline_prefs(base) == p
    d.findverb.setCurrentIndex(2)
    assert logging.getLogger("firehose_pyro.echelle.findobj").level == logging.DEBUG
    d.findverb.setCurrentIndex(0)
    logging.getLogger("firehose_pyro.echelle.findobj").setLevel(logging.NOTSET)


def test_prefs_advanced_section_edits_base_prefs(app):
    from types import SimpleNamespace

    from firehose_pyro.gui.prefs_dialog import ADVANCED
    hook = SimpleNamespace(fix_idl_bugs=True)
    owner = SimpleNamespace(base_prefs=PipelinePrefs(), telluric_interactive_hook=hook)
    d = PrefsDialog(GuiPrefs(), owner=owner)
    assert len(d.advanced) == len(ADVANCED) and not d.gsky.isChecked()
    assert d.advanced["Known IDL bugs"].currentIndex() == 0            # defaults shown
    d.gsky.setChecked(True)
    d.advanced["Known IDL bugs"].setCurrentIndex(1)
    d.advanced["Archive shift (order mask)"].setCurrentIndex(2)
    d.advanced["Illumination flat"].setCurrentIndex(1)
    d.advanced["Order 29-31 row cuts"].setCurrentIndex(1)
    p = owner.base_prefs
    assert p.save_global_sky and not p.fix_idl_bugs and p.archive_shift == 44 and p.row_cuts == "idl"
    assert not p.apply_illumflat and p.apply_illumflat_telluric
    assert hook.fix_idl_bugs is False                                  # telluric panels follow
    d2 = PrefsDialog(GuiPrefs(), owner=SimpleNamespace(base_prefs=PipelinePrefs.idl2019()))
    assert d2.advanced["Known IDL bugs"].currentIndex() == 1           # --idl2019 shown as such
    assert d2.advanced["Illumination flat"].currentIndex() == 1
    assert d.advanced["Order 11 sky"].currentIndex() == 0              # nod subtraction (default)
    d.advanced["Order 11 sky"].setCurrentIndex(1)
    assert owner.base_prefs.nod_orders == ()
    d.advanced["Order 11 sky"].setCurrentIndex(0)
    assert owner.base_prefs.nod_orders == (11,)
    assert d2.advanced["Order 11 sky"].currentIndex() == 1             # --idl2019: sky model
    assert d.advanced["Order 11 profile"].currentIndex() == 0          # from order 12 (default)
    d.advanced["Order 11 profile"].setCurrentIndex(1)
    assert owner.base_prefs.profile_from_order == {}
    d.advanced["Order 11 profile"].setCurrentIndex(0)
    assert owner.base_prefs.profile_from_order == {11: 12}
    assert d2.advanced["Order 11 profile"].currentIndex() == 1         # --idl2019: own fit
    assert PrefsDialog(GuiPrefs()).gsky is None                       # no owner: IDL dialog only
    d.close()


def test_prefs_dialog_fits_screen(app):
    """PUNCHLIST F7 (minimum fix): sections scroll, the dialog is at most 85% of the screen height,
    and the Exit button is outside the scroll area (always visible)."""
    from types import SimpleNamespace
    d = PrefsDialog(GuiPrefs(), owner=SimpleNamespace(base_prefs=PipelinePrefs()))
    avail = (d.screen() or app.primaryScreen()).availableGeometry().height()
    assert d.height() <= int(0.85 * avail)
    assert d.scroll.widget().isAncestorOf(d.advanced["Order 11 sky"])
    assert not d.scroll.widget().isAncestorOf(d.exit_btn)
    d.close()


def test_window_prefs_dialog_is_shared(win):
    win.on_fire_pipe_preferences()
    win.prefs_dialog.ext.setCurrentIndex(1)
    assert win.pipeline_prefs().bright is True
    win.prefs_dialog.close()


# ----------------------------------------------------------------- structure editor
def test_edit_operations():
    fs = _synthetic_fs()
    change_objid(fs, [4], 7)
    assert fs[4].obj_id == 7
    change_type(fs, [4], "SKY")
    assert fs[4].exptype == "SKY"
    change_name(fs, [4], "QSO")                 # adopts the obj_id of the other QSO exposures
    assert fs[4].object == "QSO" and fs[4].obj_id == 1
    assert change_telluric(fs, [2], ["/raw/fire_0002.fits"])
    assert fs[2].tfiles == "0002" and fs[2].tarcs == "0001"
    assert not change_telluric(fs, [4], ["/raw/fire_0099.fits"])   # TFILES set anyway (IDL)
    assert fs[4].tfiles == "0099"
    change_arc(fs, [1], "/raw/fire_0007.fits")  # a TELL: TARCS of its users follow
    assert fs[1].arcfile == "fire_0007.fits" and fs[1].arcs == "0007"
    assert fs[2].tarcs == "0007" and fs[3].tarcs == "0007"


def test_model_edit_cell():
    fs = _synthetic_fs()
    m = FireStructModel(fs)
    col = [h for h, _ in m.columns].index("Obj.ID")
    assert m.setData(m.index(4, col), "12")
    assert fs[4].obj_id == 12
    assert not m.setData(m.index(4, col), "abc")
    assert not m.setData(m.index(4, 0), "3")           # Index is read-only
    m.set_all_fields(True)
    col = [h for h, _ in m.columns].index("AIRMASS")
    assert m.setData(m.index(0, col), "1.25") and fs[0].airmass == 1.25


@pytest.mark.golden
def test_golden_struct_edit_roundtrip(win, tmp_path):
    src = _golden_struct()
    if src is None:
        pytest.skip("golden firestrct not available (set FIREHOSE_GOLDEN)")
    win.load_struct(str(src))
    n = len(win.fs)
    assert win.w_spec_target.count() == len(MW.target_list(win.fs)) > 0
    out = tmp_path / "edited.fits"
    ed = StructEditor(win.fs, fitsname=str(out), parent=win)
    col = [h for h, _ in ed.model.columns].index("Object")
    i = win.fs.scis()[0]
    assert ed.model.setData(ed.model.index(i, col), "EDITED_NAME")
    assert win.fs[i].object != "EDITED_NAME"                  # editor works on a copy
    ed.view.selectRow(i)
    ed.ask_int = lambda title, default: (42, True)
    ed.on_chgobjid()
    ed.on_done()
    assert ed.result_fs[i].obj_id == 42
    back = FireStruct.read(str(out))
    assert len(back) == n and back[i].object == "EDITED_NAME" and back[i].obj_id == 42
    others = [j for j in range(n) if j != i]
    assert [back[j].fitsfile for j in others] == [win.fs[j].fitsfile for j in others]
    # Save Structure / Load Structure through the window
    win.set_struct(back)
    win.strctname.setText(str(tmp_path / "saved.fits"))
    win.on_write_struct()
    win.on_load_struct()
    assert win.fs[i].object == "EDITED_NAME"
    assert "FIRE structure loaded from" in win.console.toPlainText()


@pytest.mark.golden
def test_golden_telluric_tree(win):
    src = _golden_struct()
    if src is None:
        pytest.skip("golden firestrct not available (set FIREHOSE_GOLDEN)")
    win.reduxdir.setText(str(src.parent) + "/")
    win.load_struct(str(src))
    tree = MW.extracted_tree(win.fs, str(src.parent))
    assert win.w_telcor_targets.topLevelItemCount() == len(tree) > 0
    assert win.w_combine_targets.count() == len(tree)
    leaf = win.w_telcor_targets.topLevelItem(0).child(0)
    assert leaf.text(0).startswith("Obj_") and leaf.text(0).endswith(".fits")


# ----------------------------------------------------------------- worker
def test_worker_keeps_ui_responsive_and_delivers_logs(app):
    console = LogConsole()
    handler = QtLogHandler()
    console.attach(handler)
    lg = logging.getLogger("firehose_pyro.test_worker")
    lg.addHandler(handler)
    lg.setLevel(logging.INFO)
    ticks = []
    timer = QTimer()
    timer.timeout.connect(lambda: ticks.append(time.monotonic()))
    timer.start(10)
    main_thread = QThread.currentThread()
    seen_threads = []

    def long_job(token, n):
        seen_threads.append(QThread.currentThread())
        for k in range(n):
            token.check()
            lg.info("step %d", k)
            time.sleep(0.03)
        return n

    results = []
    mgr = JobManager()
    job = Job("fake", long_job, 10)
    job.succeeded.connect(lambda r, el: results.append(r))
    assert mgr.start(job)
    assert not mgr.start(Job("other", long_job, 1))           # one job at a time
    assert _wait(lambda: results, 10)
    timer.stop()
    assert results == [10]
    assert seen_threads[0] is not main_thread
    assert len(ticks) >= 10                                     # the event loop kept running (~0.3 s job)
    _wait(lambda: "step 9" in console.toPlainText(), 2)
    assert all(f"step {k}" in console.toPlainText() for k in range(10))
    _wait(lambda: not mgr.busy, 2)
    lg.removeHandler(handler)


def test_worker_cancel_and_failure(app):
    out = []

    def forever(token):
        while True:
            token.check()
            time.sleep(0.01)

    job = Job("forever", forever)
    job.cancelled.connect(lambda el: out.append("cancelled"))
    job.start()
    time.sleep(0.05)
    job.cancel()
    assert _wait(lambda: out, 5) and out == ["cancelled"]
    job.wait()

    def boom(token):
        raise ValueError("bad input")

    job = Job("boom", boom)
    job.failed.connect(lambda msg, tb, el: out.append(msg))
    job.start()
    assert _wait(lambda: len(out) == 2, 5)
    assert out[1] == "ValueError: bad input"
    job.wait()


def test_cancel_not_swallowed_by_pipeline_guard():
    from firehose_pyro.gui.worker import CancelToken, JobCancelled
    t = CancelToken()
    t.cancel()
    with pytest.raises(JobCancelled):
        try:
            t.check()
        except Exception:                 # the pipeline's guard
            pytest.fail("JobCancelled caught by 'except Exception'")


def test_gui_bridge_runs_on_gui_thread(app):
    bridge = GuiBridge()
    where = []

    def on_gui(x):
        where.append(QThread.currentThread())
        return x * 2

    res = []
    job = Job("bridge", lambda token: bridge.call(on_gui, 21))
    job.succeeded.connect(lambda r, el: res.append(r))
    job.start()
    assert _wait(lambda: res, 5)
    assert res == [42] and where[0] is app.thread()
    job.wait()
    assert bridge.call(on_gui, 1) == 2                        # direct call on the GUI thread


def test_run_pipeline_through_worker(win, monkeypatch):
    """Run Pipeline with a fake FirePipe: prefs/callbacks wiring, status-callback cancel check, log lines."""
    import firehose_pyro.echelle.pipeline as P
    seen = {}

    class FakePipe:
        def __init__(self, fs, reduxdir, rawdir=None, prefs=None, callbacks=None, fitsname=None):
            seen.update(prefs=prefs, callbacks=callbacks, fitsname=fitsname)

        def run(self, targets=None, frames=None):
            seen["targets"] = targets
            for k in range(3):
                seen["callbacks"].status(f"step {k}")
                logging.getLogger("firehose_pyro.echelle.pipeline").info("fake exposure %d", k)
                time.sleep(0.02)
            return P.PipelineResult()

    monkeypatch.setattr(P, "FirePipe", FakePipe)
    win.set_struct(_synthetic_fs())
    win.gui_prefs.extmode = 1
    win.w_spec_target.item(0).setSelected(True)
    win.on_go_pipe()
    assert _wait(lambda: "How was lunch?" in win.console.toPlainText(), 10)
    assert seen["targets"] == ["QSO"] and seen["prefs"].bright is True
    assert "fake exposure 2" in win.console.toPlainText()
    assert win.jobs.current is None or not win.jobs.busy


def test_go_pipe_progress_panel_and_live_tree(win, monkeypatch, tmp_path):
    """Serial run: progress events reach the Extract-tab panel; a finished frame refreshes the Telluric tree (F3)."""
    import firehose_pyro.echelle.pipeline as P
    refreshed = []

    class FakePipe:
        def __init__(self, fs, reduxdir, rawdir=None, prefs=None, callbacks=None, fitsname=None):
            self.cb, self.prefs = callbacks, prefs

        def run(self, targets=None, frames=None):
            assert self.cb.extract_plot is not None             # serial: live plots stay available
            for f in ("0001", "0002"):
                self.cb.progress(f, P.PROGRESS_QUEUED, 0.0)
            self.cb.progress("0001", P.PROGRESS_START, 0.0)
            self.cb.progress("0001", "extraction order 3 of 21", 0.4)
            time.sleep(0.3)                                    # > one 10 Hz panel tick
            self.cb.progress("0001", "done", 1.0)
            self.cb.progress("0002", "failed", 1.0)
            time.sleep(0.3)
            return P.PipelineResult()

    monkeypatch.setattr(P, "FirePipe", FakePipe)
    monkeypatch.setattr(win, "populate_telluric_tree", lambda: refreshed.append(1))
    win.extract_progress.on_frame_finished = win.populate_telluric_tree
    win.set_struct(_synthetic_fs())
    win.w_spec_target.item(0).setSelected(True)
    win.on_go_pipe()
    assert _wait(lambda: "How was lunch?" in win.console.toPlainText(), 10)
    panel = win.extract_progress
    assert panel.overall.maximum() == 2 and panel.overall.value() == 2
    assert "done 1" in panel.counts.text() and "failed 1" in panel.counts.text()
    assert len(refreshed) >= 3 and not panel.timer.isActive()  # panel (frame done) + job done + job finished


def test_phase4_hooks(win, monkeypatch):
    win.set_struct(_synthetic_fs())
    win.w_combine_targets.addItems(["QSO"])
    win.w_combine_targets.item(0).setSelected(True)
    monkeypatch.setitem(sys.modules, "firehose_pyro.combine", None)     # import fails
    win.on_go_combine()
    assert "Combining is not available yet" in win.console.toPlainText()
    called = {}

    def fire_guicombine(fs, targets, redux_dir, orders=False):     # signature of combine.fire_guicombine
        called.update(targets=targets, orders=orders)
        return "ok"

    monkeypatch.setitem(sys.modules, "firehose_pyro.combine", types.SimpleNamespace(fire_guicombine=fire_guicombine))
    win.multispec_outbt.setChecked(True)
    win.on_go_combine()
    assert _wait(lambda: "Done combining" in win.console.toPlainText(), 5)
    assert called == {"targets": ["QSO"], "orders": True}
    win.on_go_sensfunc()
    assert "target has not been chosen" in win.console.toPlainText()


# ----------------------------------------------------------------- log handler
def test_log_handler_formats():
    h = QtLogHandler()
    got = []
    h.record.connect(lambda t, lv: got.append(t))
    lg = logging.getLogger("firehose_pyro.test_fmt")
    lg.addHandler(h)
    lg.setLevel(logging.INFO)
    lg.info("plain")
    lg.warning("careful")
    lg.error("broken")
    lg.removeHandler(h)
    QCoreApplication.processEvents()
    assert got[0] == "plain" and got[1] == "WARNING: careful"
    assert got[2] == f"\n{STARS}\nbroken\n{STARS}\n"


# ----------------------------------------------------------------- display (no ds9 needed)
class FakeRunner:
    def __init__(self, access="yes"):
        self.calls = []
        self.access = access

    def __call__(self, cmd, input=None, **kw):
        self.calls.append((cmd, input, kw.get("env", {}).get("XPA_METHOD")))
        import subprocess
        out = self.access.encode() if cmd[0] == "xpaaccess" else b""
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr=b"")


def test_xpa_command_strings():
    assert D.xpa_set_cmd("ds9", "scale", "zscale") == ["xpaset", "-p", "ds9", "scale", "zscale"]
    assert D.xpa_set_cmd("ds9", "regions", stdin=True) == ["xpaset", "ds9", "regions"]
    assert D.xpa_get_cmd("ds9", "frame") == ["xpaget", "ds9", "frame"]
    assert D.scale_args((0.5, 1.5)) == [["scale", "linear"], ["scale", "limits", "0.5", "1.5"]]
    assert D.scale_args(mode="zscale") == [["scale", "linear"], ["scale", "mode", "zscale"]]
    assert D.scale_args(mode="histequ") == [["scale", "histequ"], ["scale", "mode", "minmax"]]


def test_xpa_display_with_fake_runner(tmp_path):
    import numpy as np
    r = FakeRunner()
    d = D.XPADisplay(runner=r, tmpdir=str(tmp_path))
    t = D.DS9_TARGET
    assert d.available()
    img = np.arange(12, dtype=float).reshape(3, 4)
    d.show_image(img, title="test", limits=(0, 10), mode=None, new_frame=True)
    cmds = [c for c, _, _ in r.calls]
    assert ["xpaset", "-p", t, "frame", "new"] in cmds
    load = [c for c in cmds if c[:4] == ["xpaset", "-p", t, D.LOAD_CMD]][0]
    from astropy.io import fits
    assert fits.getdata(load[4]).shape == (3, 4)                  # numpy order preserved on disk
    assert ["xpaset", "-p", t, "scale", "limits", "0", "10"] in cmds
    assert all(env == "local" for _, _, env in r.calls)          # XPA_METHOD=local
    left = np.full((2, 100), 10.0)
    right = np.full((2, 100), 20.0)
    d.show_orders(img, left, right)
    cmd, data, _ = r.calls[-1]
    assert cmd == ["xpaset", t, "regions"]
    text = data.decode()
    assert text.count("segment(") == 4 and "11.00,1.00" in text and "21.00,100.00" in text
    assert ["xpaset", "-p", t, "regions", "delete", "all"] in [c for c, _, _ in r.calls]
    d.lock_crosshair()
    assert r.calls[-2][0] == ["xpaset", "-p", t, "lock", "crosshair", "image"]
    assert not D.XPADisplay(runner=FakeRunner("no")).available()


def test_null_display_and_factory():
    import numpy as np
    d = D.make_display("none")
    assert isinstance(d, D.NullDisplay)
    d.flat_chk("display", {"image": np.zeros((4, 4)), "min": 0.9, "max": 1.1, "title": "pixel flat"})
    d.flat_chk("illum_fit", {})
    assert len(d.log) == 1 and d.log[0].info["limits"] == (0.9, 1.1)
    assert isinstance(D.make_display("ds9", launch=False), D.XPADisplay)


def test_point_regions():
    t = D.point_regions([0, 9], [4, 5])
    assert "point(1.00,5.00)" in t and "point(10.00,6.00)" in t


# ----------------------------------------------------------------- app entry point
def test_app_parser_and_logo():
    from firehose_pyro.gui.app import build_parser
    a = build_parser().parse_args(["--idl2019", "--display", "none", "--struct", "x.fits"])
    assert a.idl2019 and a.display == "none" and a.struct == "x.fits"
    pix = MW.logo_pixmap()
    assert pix is not None and pix.width() == 104


def test_phase_hooks_resolve_real_packages():
    """The GUI's Telluric/Combine Go buttons must find the real entry points (not just fakes)."""
    from firehose_pyro.gui.main_window import phase_hook
    assert phase_hook("telluric", ("fire_telluric", "run_telluric")) is not None
    assert phase_hook("combine", ("fire_guicombine", "combine_targets")) is not None


def test_extract_plot_window_and_wiring(app, win):
    import numpy as np

    from firehose_pyro.gui.extract_plots import ExtractPlotWindow
    w = ExtractPlotWindow()
    xb = np.linspace(-0.25, 0.25, 50)
    g = 0.1 * np.exp(-0.5 * (xb / 0.04) ** 2)
    for order in (31, 30, 29):
        w.handle("profile", dict(order=order, xx=xb, yy=g, xbin=xb, ybin=g, gfit=g, fwhm_arcsec=1.1, s2n=12.0))
    assert sorted(w.fwhm_pts) == [29, 30, 31] and "Order 29" in w.ax_prof.get_title()
    w.handle("fwhm", dict(orders=31 - np.arange(21), fwhm=np.full(21, 0.2), s2n=np.full(21, 10.0), measured=0.2,
                          used=0.2, good=np.arange(21)))
    assert len(w.fwhm_pts) == 21
    x = np.linspace(-20, 20, 400)
    w.handle("objprofile", dict(order=25, x=x, data=np.exp(-0.5 * (x / 4) ** 2), x_model=x,
                                model=np.exp(-0.5 * (x / 4) ** 2)))
    assert "Order 25" in w.ax_obj.get_title() and w.events == 5
    w.close()
    # main window: hook present by default, absent when switched off in Preferences
    assert win.pipeline_callbacks(None).extract_plot is not None
    d = PrefsDialog(win.gui_prefs, owner=win)
    d.liveplots.setChecked(False)
    assert win.live_extract_plots is False and win.pipeline_callbacks(None).extract_plot is None
    win.extract_plot("profile", dict(order=31, xx=xb, yy=g, xbin=xb, ybin=g, gfit=g, fwhm_arcsec=1.0))
    assert win.extract_plot_window is not None
    win.extract_plot_window.close()


def test_extract_tab_cancel_button(app, win):
    """The Extract tab has a visible 'Cancel run' button, live only while a reduction runs."""
    import threading
    bt = win.extract_progress.cancel_bt
    assert not bt.isEnabled()
    release = threading.Event()

    def work(token):
        while not release.is_set():
            token.check()
            release.wait(0.02)
        return None

    win.extract_progress.start("serial")
    win.run_job("fire_pipe", work, on_finish=win.extract_progress.stop)
    assert bt.isEnabled()
    bt.click()                                            # cancels the job
    assert not bt.isEnabled() and bt.text().startswith("Cancelling")
    assert win.jobs.wait(5000)
    for _ in range(50):
        app.processEvents()
        if bt.text() == "Cancel run":
            break
    release.set()
    assert bt.text() == "Cancel run" and not bt.isEnabled()
