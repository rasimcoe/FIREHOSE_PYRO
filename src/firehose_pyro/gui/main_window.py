"""The FIREHOSE main window: port of ``firehose.pro`` (``firehose``, ``fire_event``,
``populate_telluric_tree``).

Layout, labels, menus and hot keys follow the IDL widget tree (see ``docs/GUI_MAP.md`` for
the widget-by-widget map). Each IDL ``uvalue`` case of ``fire_event`` is a method
``on_<uvalue>`` here; menu actions are kept in :attr:`FirehoseWindow.actions` keyed by the
IDL ``uvalue``. Messages written to the "Output from FIREHOSE" pane keep the IDL wording.

Differences from IDL (fixes of known quirks, all documented in GUI_MAP.md):

* Long actions (Generate Structure, Trace Orders, Make Flat Field, Run Pipeline, Correct
  Tellurics, Combine to 1D) run on a worker thread (:mod:`firehose_pyro.gui.worker`); the
  window stays responsive and a status-bar "Cancel" button stops the job at the next step.
* Prompts that IDL made in the IDL terminal (Set Title, "Play with firestrct", the
  no-catalog ``stop``) are Qt dialogs.
* Relative structure file names are resolved against the Redux Directory (IDL: the IDL
  process's working directory, which the GUI assumed to be the redux directory).
"""
from __future__ import annotations

import getpass
import glob
import importlib
import inspect
import logging
import os
import time
from collections.abc import Callable

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QAction, QIcon, QImage, QKeySequence, QPixmap, qRgb
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from firehose_pyro.echelle.pipeline import PipelineCallbacks, PipelinePrefs
from firehose_pyro.gui import help_text
from firehose_pyro.gui.display import Display, NullDisplay
from firehose_pyro.gui.log_console import LogConsole, install_handler, remove_handler, str_time
from firehose_pyro.gui.prefs_dialog import GuiPrefs, PrefsDialog
from firehose_pyro.gui.worker import GuiBridge, Job, JobManager
from firehose_pyro.io.firestrct import FireStruct
from firehose_pyro.io.naming import is_fits
from firehose_pyro.paths import data_path

log = logging.getLogger("firehose_pyro.gui")

TAB_TITLES = ["Setup", "Trace", "Flats", "Structure", "Extract", "Telluric", "Combine", "Quicklook"]
NOT_LOADED = ("been created or loaded yet!  Please visit the 'Structure' tag, generate/load a structure, and"
              " then try again.")
QUIET_LOGGERS = ("firehose_pyro.echelle.extract", "firehose_pyro.echelle.localsky",
                 "firehose_pyro.echelle.profile", "firehose_pyro.echelle.findobj")


def s_or_not(n: int, reverse: bool = False) -> str:
    """IDL ``s_or_not``: plural suffix (``/reverse``: verb agreement, 's' for singular)."""
    plural = n != 1
    return ("" if plural else "s") if reverse else ("s" if plural else "")


def default_rawdir(cwd: str | None = None) -> str:
    """IDL: ``<parent of cwd>/Raw/`` if it exists, else the cwd."""
    cwd = cwd or os.getcwd()
    raw = os.path.join(os.path.dirname(cwd.rstrip("/")), "Raw") + "/"
    return raw if os.path.isdir(raw) else cwd


def target_list(fs: FireStruct) -> list[str]:
    """IDL: ``scis = firestrct[where(obj_id GE 0)]``, sorted by ``obj_id``, one object name per id."""
    recs = sorted((r for r in fs if r.obj_id >= 0), key=lambda r: r.obj_id)
    out, seen = [], set()
    for r in recs:
        if r.obj_id not in seen:
            seen.add(r.obj_id)
            out.append(r.object.strip())
    return out


def extracted_tree(fs: FireStruct, reduxdir: str) -> dict[str, list[str]]:
    """``populate_telluric_tree``: objects (by ``obj_id``) whose ``OBJSTRFILE`` exists -> leaf names.

    Leaf name = the path after the first '/', as IDL ``(strsplit(objstr,"/",/extract))[1]``
    (``Object/Obj_3050.fits`` -> ``Obj_3050.fits``).
    """
    ext = [r for r in fs if r.obj_id >= 0 and r.objstrfile.strip()
           and os.path.isfile(_resolve(reduxdir, r.objstrfile.strip()))]
    ext.sort(key=lambda r: r.obj_id)
    tree: dict[str, list[str]] = {}
    seen = set()
    for r in ext:
        if r.obj_id in seen:
            continue
        seen.add(r.obj_id)
        tree[r.object.strip()] = []
    for name in tree:
        for r in ext:
            if r.object.strip() == name:
                parts = [p for p in r.objstrfile.strip().split("/") if p]
                tree[name].append(parts[1] if len(parts) > 1 else parts[0])
    return tree


def _resolve(base: str, name: str) -> str:
    return name if os.path.isabs(name) else os.path.join(base, name)


def phase_hook(module: str, names: tuple[str, ...]) -> Callable | None:
    """Lazily find a Phase-4 entry point: the first of ``names`` in ``firehose_pyro.<module>``."""
    try:
        mod = importlib.import_module(f"firehose_pyro.{module}")
    except ImportError:
        return None
    for n in names:
        fn = getattr(mod, n, None)
        if callable(fn):
            return fn
    return None


def call_flexible(fn: Callable, *args, **kwargs):
    """Call ``fn`` with the keyword arguments it accepts (Phase-4 APIs are not fixed yet)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, **kwargs)
    if any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(*args, **kwargs)
    return fn(*args, **{k: v for k, v in kwargs.items() if k in sig.parameters})


def default_spectrum_viewer(src, **kw):
    """Default ``spectrum_viewer_hook``: a native Qt :class:`~firehose_pyro.gui.spec_viewer.SpectrumWindow`
    (imported lazily: matplotlib is only loaded when a spectrum is first shown)."""
    from firehose_pyro.gui.spec_viewer import open_spectrum
    return open_spectrum(src, **kw)


def tellspec_for(fs: FireStruct, objstrfile: str, reduxdir: str) -> str | None:
    """The ``Tel_####_####_tellspec.fits`` that ``fire_telluric`` uses for science file ``objstrfile``,
    if it exists (names as ``fire_telluric_filenames``: all of the frame's telluric exposures
    combined into ``Obj_<n1>_<n2>``; one exposure -> its own name)."""
    from pathlib import Path
    try:
        rec = next(r for r in fs if Path(r.objstrfile.strip()).name == Path(objstrfile).name)
        ntell = int(rec.num_tfiles) or len([t for t in str(rec.tfiles).split(";") if t.strip()])
        tel = [Path(rec.get("tobjstrfile", std=k + 1, donotset=True)).stem for k in range(ntell)]
    except Exception:          # noqa: BLE001 - best effort, the viewer works without the overlay
        return None
    if not tel:
        return None
    stem = "Obj_" + "_".join(t.split("_")[-1] for t in tel) if len(tel) > 1 else tel[0]
    path = os.path.join(_resolve(reduxdir, "Object"), "Tel" + stem[3:] + "_tellspec.fits")
    return path if os.path.isfile(path) else None


def logo_pixmap() -> QPixmap | None:
    """The FIRE logo of the Setup tab (``Doc/fire_logo.bmp``).

    IDL showed ``CVTTOBM(read_bmp(logo_file))``: the BMP's colour *indices* (the palette is
    nearly black throughout, indices 0-33) thresholded to a two-colour bitmap. Same here: index 0
    (background) white, any other index black.
    """
    try:
        img = QImage(str(data_path("gui/fire_logo.bmp")))
    except FileNotFoundError:
        return None
    if img.isNull():
        return None
    if img.format() == QImage.Format.Format_Indexed8:
        img.setColorTable([qRgb(255, 255, 255)] + [qRgb(0, 0, 0)] * (img.colorCount() - 1))
    return QPixmap.fromImage(img)


class FirehoseWindow(QMainWindow):
    """Main window. ``display``: image display backend (default headless);
    ``base_prefs``: port options not in the IDL dialog (e.g. ``PipelinePrefs.idl2019()``)."""

    def __init__(self, rawdir: str | None = None, reduxdir: str | None = None, display: Display | None = None,
                 base_prefs: PipelinePrefs | None = None, strctname: str = "firestrct.fits", parent=None):
        super().__init__(parent)
        self.cwd = os.getcwd()
        self.fs: FireStruct | None = None
        self.display = display or NullDisplay()
        self.base_prefs = base_prefs or PipelinePrefs()
        self.gui_prefs = GuiPrefs.from_pipeline_prefs(self.base_prefs)
        self.catalogs: list[str] = []
        self.jobs = JobManager(self)
        from firehose_pyro.gui.sleep_guard import SleepGuard
        self.sleep_guard = SleepGuard(self)
        self.bridge = GuiBridge(self)
        self.prefs_dialog: PrefsDialog | None = None
        self.actions: dict[str, QAction] = {}
        self.last_result = None
        # Phase-6 hooks (native Qt 1D/telluric tools); None = not available yet
        from firehose_pyro.gui.telluric_panels import TelluricInteractive  # panels load matplotlib lazily
        self.telluric_interactive_hook = TelluricInteractive(self, self.bridge,
                                                             fix_idl_bugs=self.base_prefs.fix_idl_bugs)
        self.spectrum_viewer_hook: Callable | None = default_spectrum_viewer   # gui/spec_viewer.py
        self.spectrum_windows: list = []
        self.live_extract_plots = True          # Preferences > Spectral Extraction (PUNCHLIST F1)
        self.extract_plot_window = None
        self.pick_spectrum_file: Callable[[str], str] | None = None   # tests replace the file dialog
        # interactive apertures (xatv_xy) and slit-edge editing (fire_traceorders /INTER): ds9 + Qt dialogs
        self.findobj_inter_hook: Callable | None = self.findobj_inter
        self.trace_edit_hook: Callable | None = self.edit_edges
        self._chk_muted: set[str] = set()

        self.setWindowTitle("FIREHOSE")
        self._build_menus()
        self._build_central(rawdir or default_rawdir(self.cwd),
                            reduxdir or self.cwd.rstrip("/") + "/", strctname)
        self._build_statusbar()
        self.handler = install_handler(self.console)
        for name in QUIET_LOGGERS:          # per-order chatter, as in firehose-run
            if logging.getLogger(name).level == logging.NOTSET:
                logging.getLogger(name).setLevel(logging.WARNING)
        self.refresh_flat_lists()
        self.tabs.currentChanged.connect(lambda _i: self.refresh_flat_lists())

    # ================================================================ hooks for tests
    def ask_yes_no(self, text: str, title: str = "FIREHOSE") -> bool:
        b = QMessageBox.question(self, title, text, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        return b == QMessageBox.StandardButton.Yes

    def pick_dir(self, title: str, start: str) -> str:
        return QFileDialog.getExistingDirectory(self, title, start)

    def pick_files(self, title: str, start: str, filt: str = "FITS files (*.fits)", multi: bool = True) -> list[str]:
        if multi:
            return QFileDialog.getOpenFileNames(self, title, start, filt)[0]
        f = QFileDialog.getOpenFileName(self, title, start, filt)[0]
        return [f] if f else []

    def prompt_continue(self, text: str) -> None:
        """IDL ``xatv, /block`` ("press q to continue") -> a Continue dialog (GUI thread)."""
        QMessageBox.information(self, "FIREHOSE", text)

    def prompt_more(self, text: str) -> bool:
        """Continue dialog for repeated displays (one per order/frame): False = "Stop showing these"."""
        box = QMessageBox(QMessageBox.Icon.Information, "FIREHOSE", text, parent=self)
        box.addButton("Continue", QMessageBox.ButtonRole.AcceptRole)
        stop = box.addButton("Stop showing these", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        return box.clickedButton() is not stop

    # ================================================================ ds9 display hooks (worker thread)
    def _shows(self) -> bool:
        return bool(getattr(self.display, "interactive", False)) or not isinstance(self.display, NullDisplay)

    def _inspect(self, key: str, text: str, repeated: bool = False) -> None:
        """After a display call on the worker: block on a Continue prompt (GUI thread), unless muted."""
        if not self._shows() or key in self._chk_muted:
            return
        if repeated:
            if not self.bridge.call(self.prompt_more, text):
                self._chk_muted.add(key)
        else:
            self.bridge.call(self.prompt_continue, text)

    def trace_chk(self, image, left, right) -> None:
        """``fire_traceorders, /CHK``: trace image + edges in ds9."""
        self.display.show_orders(image, left, right, title="fire_findslits: order traces")
        self._inspect("trace", "Inspect the order traces in ds9, then press OK to continue.")

    def flat_chk(self, event: str, payload: dict) -> None:
        """``fire_makeflat``/``fire_superflat`` ``/CHK`` displays (flats at the IDL min/max)."""
        if event != "display" or "flat" in self._chk_muted:
            return
        self.display.flat_chk(event, payload)
        self._inspect("flat", f"Showing the {payload.get('title', 'flat')} in ds9 (min {payload.get('min')}, "
                              f"max {payload.get('max')}).  Press Continue when done.", repeated=True)

    def findobj_chk(self, image, objstr) -> None:
        """``fire_findobj`` CHK (Inspect Results): sky-subtracted frame with traces/apertures."""
        self.display.findobj_chk(image, objstr)
        self._inspect("findobj", "Inspect the apertures in ds9, then press OK to continue.")

    def tilts_chk(self, stage: str, **info) -> None:
        """``fire_wavepix`` Inspect/Debug: rectified order with the traced arc lines, one per order."""
        if "tilts" in self._chk_muted:
            return
        if self.display.tilts_chk(stage, **info):
            self._inspect("tilts", f"Slit tilts of order {31 - int(info.get('islit', 0))}: arc lines (green fits, "
                                   "red measured) on the rectified order in ds9.", repeated=True)

    def extract_chk(self, skysub, resid, objstr) -> None:
        """``fire_echextobj`` CHK: sky-subtracted image (frame 1) and residual image (frame 2)."""
        if "extract" in self._chk_muted:
            return
        self.display.extract_chk(skysub, resid, objstr)
        self._inspect("extract", "ds9 frame 1: sky-subtracted image (-50..200); frame 2: residual "
                                 "(sci-sky-obj)*sqrt(ivar) (-6..6).  Press Continue when done.", repeated=True)

    def findobj_inter(self, img, waveimg, tset_slits, box_rad, title, mode="xy"):
        """``fire_findobj /INTER`` / ``PROF_TABINPUT`` (``xatv_xy``): see :mod:`firehose_pyro.gui.aperture_tool`."""
        from firehose_pyro.gui.aperture_tool import make_findobj_inter
        disp = self.display if self._shows() else None
        return make_findobj_inter(disp, self, self.bridge)(img, waveimg, tset_slits, box_rad, title, mode)

    def edit_edges(self, fsum, xleft, xright, image=None, row=None):
        """``fire_traceorders /INTER``: see :mod:`firehose_pyro.gui.edge_editor`."""
        from firehose_pyro.gui.edge_editor import make_edge_editor
        disp = self.display if self._shows() else None
        return make_edge_editor(disp, self, self.bridge)(fsum, xleft, xright, image=image, row=row)

    def ask_text(self, title: str, label: str, default: str = "") -> tuple[str, bool]:
        return QInputDialog.getText(self, title, label, text=default)

    # ================================================================ messages
    def say(self, msg: str) -> None:
        """``WIDGET_CONTROL, s.wtext, set_value=msg, /append``."""
        self.console.append_text(msg)

    def siren(self, msg: str) -> None:
        """``fire_siren, msg, widget=s.wtext, /append``."""
        self.console.siren(msg)

    # ================================================================ build: menus
    def _action(self, menu, text: str, uvalue: str, slot, shortcut: str | None = None) -> QAction:
        a = QAction(text, self)
        a.setMenuRole(QAction.MenuRole.NoRole)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
            a.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
        a.triggered.connect(lambda _=False: slot())
        menu.addAction(a)
        self.actions[uvalue] = a
        return a

    def _build_menus(self) -> None:
        bar = self.menuBar()
        m = bar.addMenu("File")
        self._action(m, "Load saved firestrct", "load_struct", self.on_load_struct, "Ctrl+L")
        self._action(m, "Save firestrct", "write_struct", self.on_write_struct, "Ctrl+S")
        self._action(m, "Quit", "quit", self.on_quit, "Ctrl+Q")

        m = bar.addMenu("Options")
        self._action(m, "Clear Output from FIREHOSE", "clear", self.on_clear, "Ctrl+Shift+C")
        self._action(m, "Set Title...", "firehose_label", self.on_firehose_label)
        self._action(m, "Play with firestrct", "play", self.on_play)
        run = m.addMenu("Run...")
        self._action(run, "Extraction pipeline", "go_pipe", self.on_go_pipe, "Ctrl+E")
        self._action(run, "Telluric correction", "go_sensfunc", self.on_go_sensfunc, "Ctrl+T")
        self._action(run, "Combine to 1D", "go_combine", self.on_go_combine, "Ctrl+1")

        m = bar.addMenu("Display")
        self._action(m, "Current working directory", "pwd", self.on_pwd)
        self._action(m, "Current Raw data directory", "raw", self.on_raw, "Ctrl+D")
        self._action(m, "Object IDs", "show_objids", self.on_show_objids)
        c = m.addMenu("Contents")
        for sub in ("Arcs", "Final", "Flat", "Object"):
            self._action(c, f"{sub}/", f"{sub.lower()}dir", lambda s=sub: self.on_contents(s))
        self._action(m, "Time firestrct last saved", "timesaved", self.on_timesaved)

        m = bar.addMenu("Help")
        self._action(m, "About FIREHOSE", "about", self.on_about)
        self._action(m, "FIRE website", "website", self.on_website)
        h = m.addMenu("Help with Sections")
        for t in TAB_TITLES:
            key = t.lower()
            self._action(h, t, f"{key} help", lambda k=key: self.say(help_text.SECTIONS[k]))
        self._action(m, "Hot keys list", "hot keys", lambda: self.say(help_text.SECTIONS["hotkeys"]))

    # ================================================================ build: central widget
    def _chars(self, n: int) -> int:
        return self.fontMetrics().horizontalAdvance("M") * n + 12

    def _lines(self, n: int) -> int:
        return self.fontMetrics().lineSpacing() * n + 12

    def _button(self, text: str, slot, tooltip: str = "", size: tuple[int, int] | None = None) -> QPushButton:
        b = QPushButton(text)
        b.setAutoDefault(False)
        if tooltip:
            b.setToolTip(tooltip)
        if size:
            b.setFixedSize(*size)
        b.clicked.connect(lambda _=False: slot())
        return b

    def _multi_text(self, xsize: int, ysize: int) -> QPlainTextEdit:
        """IDL ``WIDGET_TEXT(/editable, xsize, ysize, /scroll)``; one file name per line."""
        t = QPlainTextEdit()
        t.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        t.setFixedSize(self._chars(xsize), self._lines(ysize))
        return t

    def _line(self, xsize: int, text: str = "") -> QLineEdit:
        e = QLineEdit(text)
        e.setMinimumWidth(self._chars(xsize))
        return e

    def _list(self, xsize: int, ysize: int, multi: bool = True) -> QListWidget:
        w = QListWidget()
        if multi:
            w.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        w.setFixedSize(self._chars(xsize), self._lines(ysize))
        return w

    def _build_central(self, rawdir: str, reduxdir: str, strctname: str) -> None:
        main = QWidget()
        col = QVBoxLayout(main)
        self.wlabel = QLabel("Output from FIREHOSE")
        self.wlabel.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        col.addWidget(self.wlabel)
        self.console = LogConsole(welcome=f"Welcome, {getpass.getuser()}")
        col.addWidget(self.console, 1)
        self.tabs = QTabWidget()
        col.addWidget(self.tabs)
        self._tab_setup(rawdir, reduxdir)
        self._tab_trace()
        self._tab_flats()
        self._tab_structure(strctname)
        self._tab_extract()
        self._tab_telluric()
        self._tab_combine()
        self._tab_quicklook()
        self.setCentralWidget(main)

    def _page(self, title: str, layout_cls=QVBoxLayout):
        w = QWidget()
        lay = layout_cls(w)
        self.tabs.addTab(w, title)
        return w, lay

    def _tab_setup(self, rawdir: str, reduxdir: str) -> None:
        _, row = self._page("Setup", QHBoxLayout)            # wt1aa (/row)
        col = QVBoxLayout()                                    # wt1 (/col)
        row.addLayout(col)
        grid = QGridLayout()                                   # rows wt1a, wt1c, wt1b, columns aligned
        col.addLayout(grid)
        grid.addWidget(QLabel("Raw Directory"), 0, 0)
        self.setupdir = self._line(25, rawdir)
        self.setupdir.editingFinished.connect(self.on_rawdir)
        grid.addWidget(self.setupdir, 0, 1)
        grid.addWidget(self._button("Browse", self.on_raw_pick), 0, 2)
        grid.addWidget(self._button("Set to default", self.on_default_raw), 0, 3)
        grid.addWidget(QLabel("Redux Directory"), 1, 0)
        self.reduxdir = self._line(25, reduxdir)
        self.reduxdir.editingFinished.connect(self.on_reduxdir)
        grid.addWidget(self.reduxdir, 1, 1)
        grid.addWidget(self._button("Browse", self.on_redux_pick), 1, 2)
        grid.addWidget(self._button("Set to default", self.on_default_redux), 1, 3)
        grid.addWidget(QLabel("Observing Catalog"), 2, 0, Qt.AlignmentFlag.AlignTop)
        self.obscat_list = self._list(25, 3, multi=False)
        grid.addWidget(self.obscat_list, 2, 1, Qt.AlignmentFlag.AlignLeft)
        grid.addWidget(self._button("Browse", self.on_cat_pick), 2, 2, Qt.AlignmentFlag.AlignTop)
        grid.setColumnStretch(1, 1)
        col.addStretch(1)
        self.logo = QPushButton()
        self.logo.setFixedSize(125, 125)
        pix = logo_pixmap()
        if pix is None:
            self.logo.setText("FIRE")
        else:
            self.logo.setIcon(QIcon(pix))
            self.logo.setIconSize(QSize(pix.width(), pix.height()))
        self.logo.clicked.connect(self.on_website)
        row.addWidget(self.logo, 0, Qt.AlignmentFlag.AlignCenter)

    def _tab_trace(self) -> None:
        _, col = self._page("Trace")                           # /col, /base_align_right
        r = QHBoxLayout()
        r.addStretch(1)
        r.addWidget(QLabel("Trace Flat"))
        self.tflt_file = self._multi_text(40, 4)
        r.addWidget(self.tflt_file)
        r.addWidget(self._button("Browse", self.on_trace_pick))
        col.addLayout(r)
        col.addWidget(self._button("Trace Orders", self.on_go_trace), 0, Qt.AlignmentFlag.AlignRight)
        self.traceinterbt = QCheckBox("Interactive")
        self.traceinterbt.setToolTip("Toggle interactive editing of slit boundaries")
        col.addWidget(self.traceinterbt, 0, Qt.AlignmentFlag.AlignLeft)
        col.addStretch(1)

    def _tab_flats(self) -> None:
        _, col = self._page("Flats")                           # /col, /base_align_left
        left = QHBoxLayout()                                   # wleft (/row)
        left.addWidget(QLabel("Flat Field Files"))
        self.flatfiles = self._multi_text(40, 4)
        left.addWidget(self.flatfiles)
        left.addWidget(self._button("Browse", self.on_flat_pick))
        left.addWidget(QLabel("Illum Flat Files"))
        self.illumflatfiles = self._multi_text(40, 4)
        left.addWidget(self.illumflatfiles)
        left.addWidget(self._button("Browse", self.on_illum_flat_pick))
        left.addStretch(1)
        col.addLayout(left)
        right = QHBoxLayout()                                  # wright (/row)
        right.addWidget(QLabel("Slit Tilt File"))
        self.pixarcfile = self._line(40)
        right.addWidget(self.pixarcfile)
        right.addWidget(self._button("Browse", self.on_pix_arc_pick))
        right.addWidget(QLabel("Order Mask"))
        self.omsk = self._line(40)
        right.addWidget(self.omsk)
        right.addWidget(self._button("Browse", self.on_omsk_pick))
        right.addStretch(1)
        col.addLayout(right)
        w3 = QHBoxLayout()
        w3.addWidget(self._button("Make Flat Field", self.on_go_flat))
        self.flatinterbt = QCheckBox("Interactive")
        self.flatinterbt.setToolTip("Toggle interactive viewing of flats in each order")
        w3.addWidget(self.flatinterbt)
        w3.addStretch(1)
        col.addLayout(w3)
        col.addStretch(1)

    def _tab_structure(self, strctname: str) -> None:
        _, col = self._page("Structure")
        r = QHBoxLayout()
        r.addWidget(QLabel("Structure Filename"))
        self.strctname = QLineEdit(strctname)
        self.strctname.editingFinished.connect(self.on_strctname)
        r.addWidget(self.strctname, 1)
        r.addWidget(self._button("Generate Structure", self.on_make_struct))
        r.addWidget(self._button("Load Structure", self.on_load_struct))
        r.addWidget(self._button("Edit (and Save) Structure", self.on_edit_struct))
        r.addWidget(self._button("Run Script (and Save)", self.on_edit_script,
                                 tooltip="Run precomposed firestrct edit script"))
        r.addWidget(self._button("Save Structure", self.on_write_struct))
        col.addLayout(r)
        col.addWidget(QLabel("Select Flat Files, Illumination Files, and Order Masks for Reductions (Default All)"))
        r = QHBoxLayout()
        r.addWidget(QLabel("Pixel Flats"))
        self.strctflats = self._list(30, 5)
        r.addWidget(self.strctflats)
        r.addWidget(QLabel("Illum Flats"))
        self.strctiflats = self._list(30, 5)
        r.addWidget(self.strctiflats)
        r.addWidget(QLabel("Order Masks"))
        self.strctomask = self._list(30, 5)
        r.addWidget(self.strctomask)
        r.addStretch(1)
        col.addLayout(r)
        r = QHBoxLayout()
        self.fire_mkstrct_verbosebt = QCheckBox("Verbose?")
        self.fire_mkstrct_verbosebt.setToolTip("Print out some status information when generating the structure.")
        self.fire_mkstrct_loudbt = QCheckBox("Loud?")
        self.fire_mkstrct_loudbt.setToolTip("Print out A LOT of status information when generating the structure.")
        self.fire_no_cat = QCheckBox("Do not use Catalog")
        self.fire_no_cat.setToolTip("Do not use Magellan Observation catalog.")
        for w in (self.fire_mkstrct_verbosebt, self.fire_mkstrct_loudbt, self.fire_no_cat):
            r.addWidget(w)
        r.addStretch(1)
        col.addLayout(r)
        col.addStretch(1)

    def _target_panel(self, row: QHBoxLayout, label: str, widget: QWidget) -> None:
        sub = QHBoxLayout()
        sub.addWidget(QLabel(label), 0, Qt.AlignmentFlag.AlignTop)
        sub.addWidget(widget)
        row.addLayout(sub)

    def _tab_extract(self) -> None:
        _, col = self._page("Extract")
        r = QHBoxLayout()
        self.go_pipe_bt = self._button("Run Pipeline", self.on_go_pipe, size=(350, 150))
        r.addWidget(self.go_pipe_bt)
        self.w_spec_target = self._list(50, 8)
        self._target_panel(r, "Reduce ONLY these objects", self.w_spec_target)
        r.addStretch(1)
        col.addLayout(r)
        r = QHBoxLayout()
        r.addWidget(self._button("Preferences", self.on_fire_pipe_preferences,
                                 tooltip="Set preferences / interaction level for extraction process"))
        r.addStretch(1)
        col.addLayout(r)
        # not in IDL: run progress (overall + one row per running frame), serial and parallel (PUNCHLIST 38/F2)
        from firehose_pyro.gui.progress_panel import ExtractProgressPanel
        self.extract_progress = ExtractProgressPanel(on_frame_finished=self.populate_telluric_tree)
        self.extract_progress.cancel_bt.clicked.connect(self.on_cancel_job)
        col.addWidget(self.extract_progress)
        col.addStretch(1)

    def _tab_telluric(self) -> None:
        _, col = self._page("Telluric")
        r = QHBoxLayout()
        r.addWidget(self._button("Correct Tellurics", self.on_go_sensfunc, size=(350, 100)), 0,
                    Qt.AlignmentFlag.AlignTop)
        self.w_telcor_targets = QTreeWidget()
        self.w_telcor_targets.setHeaderHidden(True)
        self.w_telcor_targets.setFixedSize(self._chars(40), 140)
        self.w_telcor_targets.itemDoubleClicked.connect(self.on_telluric_leaf)
        self.w_telcor_targets.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.w_telcor_targets.customContextMenuRequested.connect(self.on_telluric_menu)
        self._target_panel(r, "Choose targets to calibrate tellurics", self.w_telcor_targets)
        r.addStretch(1)
        col.addLayout(r)
        r = QHBoxLayout()
        self.xtell_clobberbt = QCheckBox("Reset Telluric Correction")
        self.xtell_clobberbt.setToolTip("Ignores any previous calibration (turn off to go to Xtellcor Finish).")
        self.xtell_quickbt = QCheckBox("Quick")
        self.xtell_quickbt.setToolTip("Quick, but less acurate.  Can't make velocity shifts, or choose which "
                                      "telluric files to use.")
        r.addWidget(self.xtell_clobberbt)
        r.addWidget(self.xtell_quickbt)
        r.addStretch(1)
        r.addWidget(self._button("Rebuild Telluric File Tree", self.on_rebuild_telluric_tree))
        col.addLayout(r)
        col.addStretch(1)

    def _tab_combine(self) -> None:
        _, col = self._page("Combine")
        r = QHBoxLayout()
        r.addWidget(self._button("Combine to 1D", self.on_go_combine, size=(350, 150)))
        self.w_combine_targets = self._list(50, 8)
        self.w_combine_targets.setToolTip("Double-click: view the combined spectrum (FSpec/<target>_F.fits)")
        self.w_combine_targets.itemDoubleClicked.connect(self.on_combine_view)
        self._target_panel(r, "Choose targets to combine :", self.w_combine_targets)
        r.addStretch(1)
        col.addLayout(r)
        self.multispec_outbt = QCheckBox("Write out individual orders")
        self.multispec_outbt.setToolTip("Save separate fits files for the individual combined spectral orders")
        col.addWidget(self.multispec_outbt, 0, Qt.AlignmentFlag.AlignLeft)
        b = self._button("View Spectrum", self.on_combine_view_selected)
        b.setToolTip("View the combined spectra of the selected targets (none selected: choose a file)")
        col.addWidget(b, 0, Qt.AlignmentFlag.AlignLeft)
        col.addStretch(1)

    def _tab_quicklook(self) -> None:
        _, col = self._page("Quicklook")
        r = QHBoxLayout()
        r.addWidget(QLabel("Quicklook Target"))
        self.qlfile = self._line(40)
        r.addWidget(self.qlfile)
        r.addWidget(self._button("Browse", self.on_ql_file_pick))
        r.addStretch(1)
        col.addLayout(r)
        r = QHBoxLayout()
        r.addWidget(self._button("Quicklook", self.on_go_ql))
        b = self._button("View Spectrum", self.on_view_spectrum_file)
        b.setToolTip("Choose a 1D product (FSpec/*_F.fits, Object/Obj_*.fits, ...) and plot it")
        r.addWidget(b)
        r.addStretch(1)
        col.addLayout(r)
        col.addStretch(1)

    def _build_statusbar(self) -> None:
        sb = self.statusBar()
        self.job_label = QLabel("")
        self.cancel_bt = QPushButton("Cancel")
        self.cancel_bt.setToolTip("Stop the running job at the next step")
        self.cancel_bt.setVisible(False)
        self.cancel_bt.clicked.connect(self.on_cancel_job)
        sb.addWidget(self.job_label, 1)
        sb.addPermanentWidget(self.cancel_bt)
        self.jobs.busy_changed.connect(self._busy)

    def _busy(self, busy: bool) -> None:
        self.cancel_bt.setVisible(busy)
        self.cancel_bt.setEnabled(True)
        job = self.jobs.current
        self.job_label.setText(f"Running: {job.name}" if busy and job else "")
        if busy and job:
            self.sleep_guard.job_started(job.name)     # extraction only, on AC power, lid open (F5)
        else:
            self.sleep_guard.job_finished()

    # ================================================================ state helpers
    def raw_dir(self) -> str:
        return self.setupdir.text().strip()

    def redux_dir(self) -> str:
        return self.reduxdir.text().strip()

    def strct_path(self) -> str:
        return _resolve(self.redux_dir(), self.strctname.text().strip())

    @staticmethod
    def _files(widget) -> list[str]:
        text = widget.toPlainText() if isinstance(widget, QPlainTextEdit) else widget.text()
        return [s.strip() for s in text.replace(",", "\n").splitlines() if s.strip()]

    def _require_fs(self, what: str) -> bool:
        if self.fs is None:
            self.siren(f"fire_event: ERROR!  Cannot {what} because firestrct has not " + NOT_LOADED)
            return False
        return True

    def set_struct(self, fs: FireStruct | None) -> None:
        """Install a FireStruct and refresh the target lists (Extract) and the telluric tree."""
        self.fs = fs
        self.refresh_targets()
        self.populate_telluric_tree()

    def refresh_targets(self) -> None:
        targets = target_list(self.fs) if self.fs is not None else []
        if self.fs is not None and not targets:
            targets = [str(i) for i in range(len(self.fs))]
        self.w_spec_target.clear()
        self.w_spec_target.addItems(targets)

    def refresh_flat_lists(self) -> None:
        """IDL tail of ``fire_event``: relist ``Flat/Pixflat*``, ``Illumflat*``, ``Orders*`` after every event."""
        flat = os.path.join(self.redux_dir(), "Flat")
        for w, pat in ((self.strctflats, "Pixflat*"), (self.strctiflats, "Illumflat*"),
                       (self.strctomask, "Orders*")):
            files = sorted(glob.glob(os.path.join(flat, pat))) if os.path.isdir(flat) else []
            if self._paths(w) != files:
                w.clear()
                for f in files:                 # show the file name; full path as data + tooltip
                    item = QListWidgetItem(os.path.basename(f))
                    item.setData(Qt.ItemDataRole.UserRole, f)
                    item.setToolTip(f)
                    w.addItem(item)

    @staticmethod
    def _paths(w: QListWidget, selected: bool = False) -> list[str]:
        items = w.selectedItems() if selected else [w.item(i) for i in range(w.count())]
        items = sorted(items, key=w.row)
        return [it.data(Qt.ItemDataRole.UserRole) or it.text() for it in items]

    def populate_telluric_tree(self) -> None:
        """``populate_telluric_tree``: rebuild the Telluric tree and the Combine list.

        Also called each time a frame finishes during a pipeline run (PUNCHLIST F3), so the
        selection (Telluric tree item, Combine targets) is kept across rebuilds."""
        sel = [it.text(0) for it in self.w_telcor_targets.selectedItems()]
        csel = set(self._selected(self.w_combine_targets))
        self.w_telcor_targets.clear()
        if self.fs is None:
            return
        tree = extracted_tree(self.fs, self.redux_dir())
        for obj, leaves in tree.items():
            branch = QTreeWidgetItem([obj])
            for leaf in leaves:
                branch.addChild(QTreeWidgetItem([leaf]))
            self.w_telcor_targets.addTopLevelItem(branch)
            branch.setExpanded(True)
            for item in [branch] + [branch.child(k) for k in range(branch.childCount())]:
                if item.text(0) in sel:
                    item.setSelected(True)
        if tree:
            self.w_combine_targets.clear()
            self.w_combine_targets.addItems(list(tree))
            for k in range(self.w_combine_targets.count()):
                if self.w_combine_targets.item(k).text() in csel:
                    self.w_combine_targets.item(k).setSelected(True)

    @staticmethod
    def _selected(widget: QListWidget) -> list[str]:
        rows = sorted(widget.row(i) for i in widget.selectedItems())
        return [widget.item(r).text() for r in rows]

    # ================================================================ jobs
    def run_job(self, name: str, fn: Callable, on_success: Callable | None = None,
                on_finish: Callable | None = None, *args, **kwargs) -> Job | None:
        if self.jobs.busy:
            self.siren(f"fire_event: FIREHOSE is busy ({self.jobs.current.name}).  Wait for it to finish or "
                       "cancel it, then try again.")
            return None
        job = Job(name, fn, *args, parent=self, **kwargs)

        def ok(result, elapsed):
            if on_success is not None:
                on_success(result, elapsed)

        def failed(msg, tb, elapsed):
            log.debug(tb)
            self.siren(f"{name}: ERROR!  {msg}  (after {elapsed:.1f} s)")

        def cancelled(elapsed):
            self.siren(f"{name}: cancelled by user after {elapsed:.1f} s.")

        job.succeeded.connect(ok)
        job.failed.connect(failed)
        job.cancelled.connect(cancelled)
        job.done.connect(self.refresh_flat_lists)
        if on_finish is not None:
            job.done.connect(on_finish)
        self.jobs.start(job)
        return job

    def on_cancel_job(self) -> None:
        if self.jobs.busy:
            self.jobs.cancel()
            self.cancel_bt.setEnabled(False)
            self.extract_progress.cancelling()
            self.say("Cancel requested; the job stops at the next step...")

    # ================================================================ menu events
    def on_quit(self) -> None:
        if self.ask_yes_no("Extinguish fire (quit firehose)?  "):
            if self.jobs.busy:
                self.jobs.cancel()
                self.jobs.wait(5000)
            self.close()
        else:
            self.say("Action aborted by user.  Thanks for stickin' around.")

    def on_clear(self) -> None:
        self.console.set_text("All clear...")

    def on_pwd(self) -> None:
        self.say("Current working directory is " + os.getcwd())

    def on_raw(self) -> None:
        self.say("Current raw data directory is " + self.raw_dir())

    def on_website(self) -> None:
        self.say(help_text.WEBSITE)

    def on_about(self) -> None:
        QMessageBox.about(self, "About", help_text.ABOUT)

    def on_contents(self, sub: str) -> None:
        d = os.path.join(self.redux_dir(), sub) + "/"
        vals = sorted(os.listdir(d)) if os.path.isdir(d) else []
        self.say("")
        self.say(f"Contents of {sub}/ directory ({d}):")
        self.say("  ".join(vals))
        self.say("")

    def on_timesaved(self) -> None:
        f = self.strct_path()
        if not os.path.exists(f):
            self.siren(f"fire_event: firestrct file named {f} does not exist!  Please use the 'Structure' tag to "
                       "create this structure.")
        else:
            self.say(f"Time {f} last saved: " + time.ctime(os.path.getmtime(f)))

    def on_firehose_label(self) -> None:
        title, ok = self.ask_text("Set Title...", "Please enter the new title:", self.windowTitle())
        if ok:
            self.say("New title entered as: " + title)
            self.setWindowTitle(title)

    def on_play(self) -> None:
        if not self._require_fs("provide access to firestrct"):
            return
        from firehose_pyro.gui.strct_editor import PlayConsole
        self.say("")
        self.say("**** Play with firestrct **** (recommended for advanced users only).  A Python console opens "
                 "with the loaded structure as 'firestrct'.  Make any changes desired, then close the window."
                 + str_time())
        t0 = time.monotonic()
        PlayConsole(self.fs, self).exec()
        self.say("  ...done playing with firestrct.  Changes NOT saved.  Visit 'Structure' tab to save changes, "
                 "if desired." + str_time(time.monotonic() - t0))
        self.set_struct(self.fs)

    def on_show_objids(self) -> None:
        if not self._require_fs("determine obj_ids"):
            return
        ids = sorted({r.obj_id for r in self.fs if r.obj_id > -1})
        if not ids:
            self.say("No valid obj ids exist")
            return
        self.say("Object IDs" + str_time())
        for i in ids:
            name = next(r.object for r in self.fs if r.obj_id == i)
            self.say(f"  obj id: {i:3d}    object: {name}")

    # ================================================================ setup tab
    def _check_dir(self, edit: QLineEdit, kind: str) -> None:
        new_path = edit.text().strip()
        if not os.path.isdir(new_path):
            # IDL reset the redux field to the *raw* default (../Raw/) too; the cwd is used here
            default = default_rawdir(os.getcwd()) if kind == "raw" else os.getcwd().rstrip("/") + "/"
            self.siren(f"fire_event: ERROR! Entered {kind} directory path as {new_path}, but this directory does "
                       f"not exist!  Resetting to the default = {default}")
            edit.setText(default)
        else:
            self.say(f"{'Raw' if kind == 'raw' else 'Reductions'} path has been updated to " + new_path)
            self.say("Current working directory is " + os.getcwd())
        if kind == "redux":
            self.refresh_flat_lists()

    def on_rawdir(self) -> None:
        if self.setupdir.isModified():
            self.setupdir.setModified(False)
            self._check_dir(self.setupdir, "raw")

    def on_reduxdir(self) -> None:
        if self.reduxdir.isModified():
            self.reduxdir.setModified(False)
            self._check_dir(self.reduxdir, "redux")

    def on_default_raw(self) -> None:
        cwd = os.getcwd()
        raw = default_rawdir(cwd)
        self.setupdir.setText(raw)
        self.say("Raw path has been updated to " + raw)
        self.say("Current working directory is " + cwd)

    def on_default_redux(self) -> None:
        cwd = os.getcwd()
        self.reduxdir.setText(cwd.rstrip("/") + "/")
        self.say("Reductions path has been updated to " + self.redux_dir())
        self.say("Current working directory is " + cwd)
        self.refresh_flat_lists()

    def on_raw_pick(self) -> None:
        ini = self.raw_dir()
        path = self.pick_dir("Please choose raw data directory", ini)
        if not path:
            self.say("Action aborted by user.  Raw path not changed, remains " + ini)
            return
        self.setupdir.setText(path)
        self.say("Raw path has been updated to " + path)
        self.say("Current working directory is " + os.getcwd())

    def on_redux_pick(self) -> None:
        ini = self.redux_dir()
        path = self.pick_dir("Please choose reductions data directory", ini)
        if not path:
            self.say("Action aborted by user.  Reduction path not changed, remains " + ini)
            return
        self.reduxdir.setText(path)
        self.say("Reductions path has been updated to " + path)
        self.say("Current working directory is " + os.getcwd())
        self.refresh_flat_lists()

    def on_cat_pick(self) -> None:
        files = self.pick_files("Please pick an observing catalog", self.raw_dir(), "All files (*)")
        if not files:
            cur = ", ".join(self.catalogs) or "(unknown)"
            self.say(f"Action aported by user.  Observing catalog remains {cur}.")
            return
        self.catalogs = list(files)
        self.obscat_list.clear()
        self.obscat_list.addItems(self.catalogs)
        self.say("Observing catalog changed to " + ", ".join(self.catalogs) + ".")

    # ================================================================ trace tab
    def _pick_into(self, widget, title: str, start: str, what: str, multi: bool = True,
                   filt: str = "FITS files (*.fits)") -> None:
        files = self.pick_files(title, start, filt, multi)
        if files:
            if isinstance(widget, QPlainTextEdit):
                widget.setPlainText("\n".join(files))
            else:
                widget.setText(files[0])
            return files
        cur = self._files(widget) or ["(unknown)"]
        self.say(f"Action aborted by user.  {what} remain{s_or_not(len(cur), reverse=True)} " + " ".join(cur))
        return None

    def on_trace_pick(self) -> None:
        files = self._pick_into(self.tflt_file, "Please select one or more trace flat files", self.raw_dir(),
                                "Trace flat(s)")
        if files:
            self.say(f"Trace flat{s_or_not(len(files))} added: " + " ".join(files))

    def on_go_trace(self) -> None:
        files = self._files(self.tflt_file)
        if not files:
            self.siren("fire_event: ERROR! Forgot to input Trace Flat(s).  Please use the 'Browse'  button, input "
                       "Trace Flats, and try again!")
            return
        bad = [f for f in files if not os.path.isfile(f)]
        if bad:
            self.siren(f"fire_event: ERROR! At least one of the Trace Flats ({' '.join(bad)}) does not exist!  "
                       "Please use the 'Browse'  button, input Trace Flats, and try again!")
            return
        inter = self.traceinterbt.isChecked()
        if inter and self.trace_edit_hook is None:
            log.warning("No slit-edge editor installed; tracing automatically.")
        show = self._shows()
        self._chk_muted.clear()
        self.say("Tracing orders." + (" ds9 will show the result;  press OK to continue after inspecting the trace."
                                      if show else "") + str_time())
        from firehose_pyro.io.naming import Product, product_filename
        redux = self.redux_dir()
        orderfile = os.path.join(redux, product_filename(Product.ORDERS, files))
        ostrfile = os.path.join(redux, product_filename(Product.ORDR_STR, files))
        archive_shift = self.base_prefs.archive_shift

        def work(token):
            from firehose_pyro.echelle.trace import findslits
            os.makedirs(os.path.dirname(orderfile), exist_ok=True)
            image = None
            if len(files) > 1:
                from firehose_pyro.echelle.flat import combine_flats
                image = combine_flats(files)[0]
            token.check()
            chk = self.trace_chk if show else None
            edit = self.trace_edit_hook if inter else None
            from firehose_pyro.echelle.ordermask import use_row_cuts
            with use_row_cuts(self.base_prefs.row_cuts):
                return findslits(files, orderfile=orderfile, ordr_str_file=ostrfile, image=image, clobber=True,
                                 archive_shift=archive_shift, edit_edges=edit, chk=chk)

        self.run_job("fire_findslits", work,
                     lambda res, el: self.say("Orders have been traced." + str_time(el) + f"  ({orderfile})"))

    # ================================================================ flats tab
    def on_flat_pick(self) -> None:
        files = self._pick_into(self.flatfiles, "Please select one or more Flat Field Files", self.raw_dir(),
                                "Flat files")
        if files:
            self.say("Flat Field files added as " + " ".join(files))

    def on_illum_flat_pick(self) -> None:
        files = self._pick_into(self.illumflatfiles, "Please select one or more IllumFlat Files", self.raw_dir(),
                                "Illumflat files")
        if files:
            self.say("Illum flat files added as " + " ".join(files))

    def on_pix_arc_pick(self) -> None:
        files = self._pick_into(self.pixarcfile, "Please select a Slit Tilt File", self.raw_dir(),
                                "Pixel arc for flats", multi=False)
        if files:
            self.say("Pixel arc for flats added as " + files[0])

    def on_omsk_pick(self) -> None:
        files = self._pick_into(self.omsk, "Please select one or more Order Mask Files",
                                os.path.join(self.redux_dir(), "Flat"), "Order mask files", multi=False,
                                filt="Order masks (Orders*.fits)")
        if files:
            self.say("Order mask file added as " + files[0])

    def on_go_flat(self) -> None:
        inputs = [("Slit Tilt File", self._files(self.pixarcfile)), ("Flat Field Files", self._files(self.flatfiles)),
                  ("Illum Flat Files", self._files(self.illumflatfiles)), ("Order Mask", self._files(self.omsk))]
        for kind, files in inputs:
            if not files:
                self.siren(f"fire_event: ERROR!  User has not input the {kind}!  Use the 'Browse' button and select "
                           "the correct files.  Exiting without running fire_makeflat!")
                return
        for kind, files in inputs:
            bad = [f for f in files if not os.path.isfile(f)]
            if bad:
                self.siren(f"fire_event: ERROR!  At least one of the input {kind} ({' '.join(bad)}) does not exist!"
                           "  Use the 'Browse' button and select the correct files.  Exiting without running "
                           "fire_makeflat!")
                return
        (_, arc), (_, flats), (_, illums), (_, omsk) = inputs
        redux, chk = self.redux_dir(), self.flatinterbt.isChecked()
        self.say("Generating Flat Field...this takes 5-10 minutes" + str_time())
        base = self.base_prefs
        self._chk_muted.clear()
        flat_chk = self.flat_chk if (chk and self._shows()) else None

        def work(token):
            from firehose_pyro.echelle.calibrate import calibrate_night
            for f in flats + illums + arc:
                if os.path.dirname(os.path.abspath(f)) != os.path.dirname(os.path.abspath(flats[0])):
                    raise ValueError("flats, illumination flats and the slit tilt file must be in one directory")
            return calibrate_night(FireStruct(), os.path.dirname(os.path.abspath(flats[0])), redux,
                                   traceflat=omsk[0], tilt_arc=arc[0], pixflats=flats, illumflats=illums,
                                   steps=("tilts", "flats"), orderfile=omsk[0], archive_shift=base.archive_shift,
                                   tweak_level=base.tweak_level, flat_chk=flat_chk,
                                   fix_idl_bugs=base.fix_idl_bugs, row_cuts=base.row_cuts)

        def done(res, el):
            self.say("...done generating Flat Field!" + str_time(el))
            for p in (res.piximgfile, res.pixflatfile, res.illumflatfile, res.orderfile):
                if p is not None:
                    self.say("  wrote " + str(p))
            if chk and flat_chk is None:          # headless: record the products
                for p, lim, t in ((res.illumflatfile, (0.5, 1.5), "illumination flat"),
                                  (res.pixflatfile, (0.9, 1.1), "pixel flat")):
                    if p is not None:
                        self.display.show_file(str(p), title=t, limits=lim)

        self.run_job("fire_makeflat", work, done)

    # ================================================================ structure tab
    def _io_level(self) -> int:
        if self.fire_mkstrct_loudbt.isChecked():
            return logging.DEBUG
        return logging.INFO if self.fire_mkstrct_verbosebt.isChecked() else logging.WARNING

    def on_strctname(self) -> None:
        if not self.strctname.isModified():
            return
        self.strctname.setModified(False)
        name = self.strctname.text().strip()
        if not is_fits(name):
            name += ".fits"
            self.strctname.setText(name)
        if not os.path.exists(self.strct_path()):
            self.say(f"Structure filename changed to {name}{str_time()}.  No file currently saved under this name "
                     "exists in the current working directory. Hit 'Save Structure' button to save a loaded "
                     "structure to this new file name.")
        else:
            self.say(f"Structure filename changed to {name}{str_time()}.  A file currently saved under this name "
                     "exists in the current working directory. Hit 'Load Structure' button to read in this loaded "
                     "structure.")

    def flat_selection(self) -> dict[str, list[str]]:
        """IDL ``make_struct``: selected products of each list, or all when none is selected."""
        def pick(w):
            return self._paths(w, selected=True) or self._paths(w)
        omask_rows = sorted(self.strctomask.row(i) for i in self.strctomask.selectedItems())
        flat = os.path.join(self.redux_dir(), "Flat")
        ostrls = sorted(glob.glob(os.path.join(flat, "OStr*"))) if os.path.isdir(flat) else []
        ostrs = [ostrls[r] for r in omask_rows if r < len(ostrls)] if omask_rows else ostrls
        return {"pixflats": pick(self.strctflats), "illumflats": pick(self.strctiflats),
                "omasks": pick(self.strctomask), "ostrs": ostrs}

    def on_make_struct(self) -> None:
        no_cat = self.fire_no_cat.isChecked()
        if not self.catalogs and not no_cat:
            if not self.ask_yes_no(
                    "WARNING!  No observation catalog entered!  (See the 'Setup' tab within the GUI.)  "
                    "fire_mkstrct() can work without one, but inputting your Magellan telescope operator source "
                    "file dramatically reduces the amount of editing required later.\n\nContinue without it?  "
                    "(Select the 'Do not use Catalog' button to avoid this message.)"):
                self.say("Action aborted by user.  Structure not generated.")
                return
        rawpath, sel, level = self.raw_dir(), self.flat_selection(), self._io_level()
        objcats = None if (no_cat or not self.catalogs) else list(self.catalogs)
        self.say("Creating fire structure" + str_time() + ".  This takes about half a minute...")

        def work(token):
            from firehose_pyro.io.mkstrct import build_firestrct
            lg = logging.getLogger("firehose_pyro.io")
            old = lg.level
            lg.setLevel(level)
            try:
                kw = {k: v or None for k, v in sel.items()}
                return build_firestrct(rawpath, objcats=objcats, tellcats=True, **kw)
            finally:
                lg.setLevel(old)

        def done(fs, el):
            self.set_struct(fs)
            self.say(f"FIRE structure created but NOT saved{str_time(el)}.  To save this file to "
                     f"{self.strctname.text().strip()}, hit the 'Save Structure' button.")

        self.run_job("fire_mkstrct", work, done)

    def on_write_struct(self) -> None:
        if not self._require_fs("save structure"):
            return
        path = self.strct_path()
        self.fs.write(path)
        self.refresh_targets()
        self.say("FIRE structure written to " + path + str_time())

    def load_struct(self, path: str) -> None:
        fs = FireStruct.read(path)
        if any(r.extra for r in fs):
            self.say("Old version of firestrct structure definition detected.  Not a problem (extra tags kept), "
                     "but you might want to resave right now so that the latest version is stored.")
        self.set_struct(fs)
        self.say("FIRE structure loaded from " + path + str_time())

    def on_load_struct(self) -> None:
        path = self.strct_path()
        if not os.path.isfile(path):
            self.siren(f"fire_event: ERROR!  File {path} does not exist!  (Either it was not previously created and "
                       "saved, or you are in the wrong directory.)  Exiting without loading the structure!")
            return
        self.load_struct(path)

    def on_edit_struct(self) -> None:
        if not self._require_fs("edit firestrct"):
            return
        from firehose_pyro.gui.strct_editor import StructEditor
        path = self.strct_path()
        ed = StructEditor(self.fs, fitsname=path, rawpath=self.raw_dir(), parent=self)
        if ed.exec() and ed.result_fs is not None:
            self.set_struct(ed.result_fs)
            self.say("FIRE structure has been edited and written to " + path)
        else:
            self.say("Action aborted by user.  Structure edits discarded.")

    def on_edit_script(self) -> None:
        if not self._require_fs("run edit script"):
            return
        from firehose_pyro.io.edit_script import run_script
        self.say("Reading in template and editing data" + str_time() + "...")
        t0 = time.monotonic()
        lg = logging.getLogger("firehose_pyro.io")
        old = lg.level
        lg.setLevel(min(self._io_level(), logging.WARNING))
        try:
            res = run_script(self.fs, rawpath=self.redux_dir())
        finally:
            lg.setLevel(old)
        path = self.strct_path()
        self.fs.write(path)
        self.set_struct(self.fs)
        self.say(f"FIRE structure edited ({res.changes} change{s_or_not(res.changes)}, {len(res.errors)} "
                 f"error{s_or_not(len(res.errors))}) and result written to {path}{str_time(time.monotonic() - t0)}")

    # ================================================================ extract tab
    def on_fire_pipe_preferences(self) -> None:
        if self.prefs_dialog is None:
            self.prefs_dialog = PrefsDialog(self.gui_prefs, self, owner=self)
        self.prefs_dialog.show()
        self.prefs_dialog.raise_()

    def pipeline_prefs(self) -> PipelinePrefs:
        return self.gui_prefs.to_pipeline_prefs(self.base_prefs)

    def pipeline_callbacks(self, token, parallel: bool = False) -> PipelineCallbacks:
        """GUI implementations of the pipeline hooks (run on the worker; prompts go to the GUI thread).

        ``parallel``: no live extraction plots, and the progress hook does not check the cancel
        token (it runs on the parallel coordinator, which polls the token itself)."""
        from firehose_pyro.gui.dialogs import SkyMatchDialog
        show = self._shows()
        model = self.extract_progress.model

        def box_rad_fix(box_rad):
            val, ok = self.bridge.call(QInputDialog.getDouble, self, "box_rad",
                                       f"Extraction box radius is {box_rad}; enter a value >= 1:", 5.0, 1.0, 100.0, 1)
            return val if ok else box_rad

        def progress(frame, step, fraction):
            model.update(frame, step, fraction)          # no Qt here: the panel polls the model
            if not parallel and token is not None:
                token.check()                            # serial: cancel also between extracted orders

        return PipelineCallbacks(
            status=lambda msg: token.check(),
            match_skies=lambda objs, skies: self.bridge.call(SkyMatchDialog.ask, objs, skies, self),
            findobj_chk=self.findobj_chk,
            findobj_inter=self.findobj_inter_hook,      # aperture tool (ds9 + Qt profile dialog)
            tilts_chk=self.tilts_chk if show else None,
            extract_chk=self.extract_chk if show else None,
            extract_plot=(lambda ev, p: self.bridge.call(self.extract_plot, ev, p))
            if self.live_extract_plots and not parallel else None,
            box_rad_fix=box_rad_fix,
            progress=progress,
        )

    def extract_plot(self, event: str, payload: dict) -> None:
        """Live extraction plots (GUI thread; PUNCHLIST F1): one window, updated order by order."""
        if self.extract_plot_window is None:
            from firehose_pyro.gui.extract_plots import ExtractPlotWindow
            self.extract_plot_window = ExtractPlotWindow()
        self.extract_plot_window.handle(event, payload)

    def on_go_pipe(self) -> None:
        if not self._require_fs("run pipeline"):
            return
        runtargs = self._selected(self.w_spec_target)
        if not runtargs:
            if not self.ask_yes_no("Reducing ALL objects.  Proceed?"):
                self.say("Cancelled operation.")
                return
            runtargs = [self.w_spec_target.item(i).text() for i in range(self.w_spec_target.count())]
        prefs = self.pipeline_prefs()
        if prefs.chkobj in (2, 3) and self.findobj_inter_hook is None:
            log.warning("No interactive aperture tool installed; using the automated finder.")
        if (prefs.chkwpix or prefs.chkext) and not self._shows():
            log.warning("Slit-tilt and extraction displays need ds9 (firehose --display ds9).")
        self._chk_muted.clear()
        self.gui_prefs.apply_verbosity()
        fs, redux, raw, fitsname = self.fs, self.redux_dir(), self.raw_dir() or None, self.strct_path()
        self.say("Running pipeline" + str_time() + ".  Go get lunch, this will take a while...")
        parallel = bool(prefs.parallel)
        if parallel:
            self.say(f"Parallel processing: {prefs.nworkers} frames at a time"
                     + (f" on the Ray cluster at {prefs.ray_address}" if prefs.ray_address else " (local Ray)")
                     + "; live extraction plots are off.")

        def work(token):
            from firehose_pyro.echelle.pipeline import FirePipe
            pipe = FirePipe(fs, redux, rawdir=raw, prefs=prefs,
                            callbacks=self.pipeline_callbacks(token, parallel=parallel), fitsname=fitsname)
            if not parallel:
                return pipe.run(targets=runtargs)
            from firehose_pyro.echelle.parallel import run_pipeline
            result = run_pipeline(pipe, targets=runtargs, cancel=lambda: token.cancelled)
            token.check()                     # a cancelled parallel run ends as a cancelled job
            return result

        def done(result, el):
            self.last_result = result
            self.populate_telluric_tree()
            if result.exposures:
                self.say(result.summary())
            self.say("DONE running pipeline" + str_time(el) + "!  How was lunch?")
            self.say("Consider saving firestrct to store information on created files (optional).")

        def finish():
            self.extract_progress.stop()
            self.populate_telluric_tree()

        if not self.jobs.busy:                # (run_job refuses a second job; keep the running job's progress)
            self.extract_progress.start(f"parallel (Ray), {prefs.nworkers} workers" if parallel else "serial")
        self.run_job("fire_pipe", work, done, on_finish=finish)

    # ================================================================ telluric tab
    def on_rebuild_telluric_tree(self) -> None:
        if self.fs is None:
            self.siren("fire_event: ERROR!  Cannot populate telluric tree because firestrct has not " + NOT_LOADED)
            return
        self.populate_telluric_tree()

    def selected_telluric_leaf(self) -> str:
        items = self.w_telcor_targets.selectedItems()
        if not items or items[0].childCount() > 0 or items[0].parent() is None:
            return ""
        return items[0].text(0)

    def on_telluric_leaf(self, item, _col=0) -> None:
        """Double-click on a leaf (IDL ``telluric_leaf`` with ``ev.clicks EQ 2``)."""
        if item.parent() is not None:
            self.w_telcor_targets.setCurrentItem(item)
            self.on_go_sensfunc()

    def on_go_sensfunc(self) -> None:
        if not self._require_fs("correct tellurics"):
            return
        sci_object = self.selected_telluric_leaf()
        if not sci_object or not sci_object.endswith(".fits"):
            self.siren("fire_event: ERROR!  Cannot correct tellurics because target has not been chosen!  Please "
                       "choose a target for which to calibrate tellurics, and then try again.")
            return
        spot = [r for r in self.fs if r.objstrfile.strip().lower().endswith(sci_object.lower())]
        name = spot[0].object.strip() if len(spot) == 1 else None
        self.say(f"Calibrating telluric associated with object structure {sci_object}"
                 + (f", {name}" if name else "") + str_time())
        fn = phase_hook("telluric", ("fire_telluric", "run_telluric"))
        if fn is None:
            self.siren("fire_event: Telluric correction is not available yet (firehose_pyro.telluric, Phase 4).")
            return
        fs, kw = self.fs, dict(objstrfile=sci_object, clobber=self.xtell_clobberbt.isChecked(),
                               quick=self.xtell_quickbt.isChecked(), name=name, rawpath=self.raw_dir(),
                               reduxdir=self.redux_dir(), outdir=os.path.join(self.redux_dir(), "Object"),
                               interactive=self.telluric_interactive_hook,   # Phase 6: xtellcor Qt panels
                               fix_idl_bugs=self.base_prefs.fix_idl_bugs)    # False with --idl2019
        # The panels (exposure chooser, fire_xtellcor with xconkern/xscalelines/xfindshift, or
        # fire_xtellcor_finish) run on the GUI thread through self.bridge; the products are
        # written by fire_telluric on the worker.

        def done(res, el):
            if getattr(res, "cancelled", False):
                self.say(f"Telluric correction of {sci_object} cancelled; nothing written." + str_time(el))
            else:
                self.say(f"Done calibrating telluric for science object {sci_object}" + str_time(el))

        self.run_job("fire_telluric", lambda token: call_flexible(fn, fs, **kw), done)

    # ================================================================ combine tab
    def on_go_combine(self) -> None:
        if not self._require_fs("combine targets"):
            return
        targs = self._selected(self.w_combine_targets)
        if not targs:
            self.siren("fire_event: ERROR!  Cannot combine targets because target has not been chosen yet!  Please "
                       "choose a target to combine, and then try again.")
            return
        fn = phase_hook("combine", ("fire_guicombine", "combine_targets"))
        if fn is None:
            self.siren("fire_event: Combining is not available yet (firehose_pyro.combine, Phase 4).")
            return
        # combine.fire_guicombine(fire, targets, redux_dir, orders=...); viewer = Phase 6 hook, dropped if unsupported
        fs, kw = self.fs, dict(targets=targs, orders=self.multispec_outbt.isChecked(), redux_dir=self.redux_dir(),
                               viewer=self.spectrum_viewer_hook,
                               fix_overlap_sigma=self.base_prefs.fix_idl_bugs)   # False with --idl2019
        self.say("Combining telluric corrected spectra..." + str_time())
        def done(res, el):
            self.say("Done combining telluric corrected spectra" + str_time(el))
            self.show_combined(res)

        self.run_job("fire_guicombine", lambda token: call_flexible(fn, fs, **kw), done)

    def show_combined(self, results) -> None:
        """Open the viewer on each ``fire_guicombine`` result (``TargetResult.outfile``, ``_E`` as error)."""
        for r in results or []:
            out = getattr(r, "outfile", None)
            if out is not None and os.path.isfile(out):
                self.show_spectrum(str(out))

    def combined_file(self, target: str) -> str:
        return os.path.join(_resolve(self.redux_dir(), "FSpec"), f"{target.strip()}_F.fits")

    def on_combine_view(self, item) -> None:
        """Double-click on a Combine-tab target: view ``FSpec/<target>_F.fits`` (new; IDL had no viewer here)."""
        f = self.combined_file(item.text())
        if not os.path.isfile(f):
            self.siren(f"fire_event: {item.text()} has not been combined yet ({f} not found).")
            return
        self.show_spectrum(f)

    def on_combine_view_selected(self) -> None:
        """Combine-tab "View Spectrum": the selected targets' ``FSpec/<target>_F.fits``, else a file dialog."""
        targs = self._selected(self.w_combine_targets)
        if not targs:
            self.on_view_spectrum_file(start=_resolve(self.redux_dir(), "FSpec"))
            return
        for t in targs:
            f = self.combined_file(t)
            if os.path.isfile(f):
                self.show_spectrum(f)
            else:
                self.siren(f"fire_event: {t} has not been combined yet ({f} not found).")

    def on_view_spectrum_file(self, _checked=False, start: str | None = None) -> None:
        """"View Spectrum": pick any 1D product and open it in the viewer (new; IDL had none)."""
        if start is None:
            fsp = _resolve(self.redux_dir(), "FSpec")
            start = fsp if os.path.isdir(fsp) else self.redux_dir()
        if self.pick_spectrum_file is not None:
            f = self.pick_spectrum_file(start)
        else:
            f = QFileDialog.getOpenFileName(self, "View spectrum", start, "FITS (*.fits *.fits.gz);;All files (*)")[0]
        if f:
            self.show_spectrum(f)

    # ================================================================ spectrum viewer (Phase 6)
    def show_spectrum(self, src, **kw):
        """Open a 1D viewer through ``spectrum_viewer_hook`` (the ``x_splot`` windows of the IDL GUI)."""
        if self.spectrum_viewer_hook is None:
            self.siren("fire_event: no spectrum viewer available.")
            return None
        try:
            w = self.spectrum_viewer_hook(src, **kw)
        except Exception as e:     # noqa: BLE001 - report, keep the GUI alive
            self.siren(f"fire_event: cannot display {src}: {e}")
            return None
        if w is not None:
            self.spectrum_windows = [x for x in self.spectrum_windows if x.isVisible()] + [w]
        return w

    def objstr_path(self, leaf: str) -> str:
        """Telluric-tree leaf (``Obj_3050.fits``) -> full path of the record's ``OBJSTRFILE``."""
        for r in self.fs or []:
            f = r.objstrfile.strip()
            if f and f.lower().endswith(leaf.lower()):
                return _resolve(self.redux_dir(), f)
        return os.path.join(_resolve(self.redux_dir(), "Object"), leaf)

    def view_objstr(self, leaf: str):
        """View an extracted ``Obj_####.fits`` (all orders browsable), with its telluric spectrum if found."""
        path = self.objstr_path(leaf)
        if not os.path.isfile(path):
            self.siren(f"fire_event: {path} not found.")
            return None
        tel = tellspec_for(self.fs, path, self.redux_dir()) if self.fs is not None else None
        return self.show_spectrum(path, telluric=tel) if tel else self.show_spectrum(path)

    def on_telluric_menu(self, pos) -> None:
        item = self.w_telcor_targets.itemAt(pos)
        if item is None or item.parent() is None:
            return
        menu = QMenu(self)
        a_view = menu.addAction("View spectrum")
        a_cor = menu.addAction("Correct Tellurics")
        act = menu.exec(self.w_telcor_targets.viewport().mapToGlobal(pos))
        if act is a_view:
            self.view_objstr(item.text(0))
        elif act is a_cor:
            self.on_telluric_leaf(item)

    # ================================================================ quicklook tab
    def on_ql_file_pick(self) -> None:
        files = self._pick_into(self.qlfile, "Please pick a Quicklook Target", self.raw_dir(), "Quick look target",
                                multi=False)
        if files:
            self.say("Quicklook target is " + files[0])

    def on_go_ql(self) -> None:
        f = self.qlfile.text().strip()
        if f and os.path.isfile(f):
            from firehose_pyro.gui.spec_data import looks_like_spectrum
            if looks_like_spectrum(f):           # a 1D product (FSpec, Obj, Tel, 1-D FITS): plot it
                self.say("Quicklook: plotting " + f)
                self.show_spectrum(f)
                return
        self.siren("fire_event: Quick look not yet implemented!")
        if f and os.path.isfile(f) and not isinstance(self.display, NullDisplay):
            self.display.show_file(f, title=os.path.basename(f))

    # ================================================================ shutdown
    def closeEvent(self, ev) -> None:
        if self.jobs.busy:
            self.jobs.cancel()
            self.jobs.wait(10000)
        self.sleep_guard.job_finished()
        remove_handler(self.handler)
        close = getattr(self.display, "close", None)
        if close:
            close()
        super().closeEvent(ev)

