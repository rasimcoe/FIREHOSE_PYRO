"""The "Extraction Preferences" dialog: port of ``fire_pipe_setprefs`` (``firehose.pro``).

IDL kept the choices in ``COMMON share`` variables (``wpixmode``, ``arcmode``, ``arcverb``,
``skymode``, ``skyreset``, ``findmode``, ``findverb``, ``extmode``, ``fire_pipe_clobber``) that
the combo boxes set immediately (no OK/Cancel; "Exit Prefs" just closes the window). Here
they live in :class:`GuiPrefs`, edited in place by :class:`PrefsDialog` (non-modal, changes
apply at once, as in IDL), and :meth:`GuiPrefs.to_pipeline_prefs` maps them onto
:class:`~firehose_pyro.echelle.pipeline.PipelinePrefs` exactly as ``fire_event`` ``'go_pipe'``
passed them to ``fire_pipe``::

    fire_pipe, ..., BRIGHT=extmode, CLOBBER=fire_pipe_clobber, chkwpix=wpixmode, chkarc=arcmode,
               chkobj=findmode, chkext=extverb, SEP_SKY_EXP=skymode, RESET_SKY_MATCHES=skyreset

Notes (IDL behaviour; see docs/GUI_MAP.md):

* ``extverb`` has no widget in IDL and is never set (``chkext`` is always 0 there). The port adds
  a "User interaction" row (Automated / Inspect Results) to the Spectral Extraction frame so the
  ``fire_echextobj`` CHK display (sky-subtracted and residual images in ds9) can be switched on.
* The two "Verbosity" combo boxes (``arcverb``, ``findverb``) have no case in
  ``fire_pipe_setprefs_event`` and are not passed to ``fire_pipe``, so in IDL they do nothing.
  Here they set the log level of the wavelength-calibration and object-finding loggers
  (Silent = warnings only, Verbose = info, LOUD = debug): a GUI-only improvement that does not
  change any product.
* ``Verbose=verbose`` in the ``fire_pipe`` call refers to an undefined local, so IDL ran
  without ``/VERBOSE``; :attr:`PipelinePrefs.verbose` (default True) only adds log lines.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from firehose_pyro.echelle.pipeline import PipelinePrefs, default_nworkers
from firehose_pyro.gui.help_text import PREFS

WPIX_OPTIONS = ["Silent", "Inspect Results (slow)", "Debug"]
ARC_OPTIONS = ["No Plots", "Inspect Results", "Interactive"]
VERB_OPTIONS = ["Silent", "Verbose", "LOUD"]
SKY_OPTIONS = ["Derive from sci frame", "Use separate file"]
SKY_RESET_OPTIONS = ["No", "Yes"]
FIND_OPTIONS = ["Automated", "Inspect Results", "Interactive/User Fit", "Interpolation Table", "Reference Star"]
EXT_OPTIONS = ["Optimal (Faint objs)", "Boxcar (Bright objs)"]
EXTCHK_OPTIONS = ["Automated", "Inspect Results"]
LIVEPLOTS_TIP = ("The IDL FIREHOSE plot windows: each order's spatial profile and Gaussian FWHM, FWHM vs order, and "
                 "the optimal-extraction profile.")

#: Advanced (port) options: (label, PipelinePrefs field(s), [(choice text, {field: value})], tooltip).
#: Not in the IDL dialog (owner decision 2026-11-27, PUNCHLIST 45).
ADVANCED = [
    ("Known IDL bugs", [("Fix (default)", {"fix_idl_bugs": True}), ("Reproduce (IDL 2019)", {"fix_idl_bugs": False})],
     "Fix the known IDL bugs (tilts, wavecal, sky, extraction, telluric, combine; PUNCHLIST 9-52)"),
    ("Archive shift (order mask)", [("auto (measured)", {"archive_shift": "auto"}),
                                    ("34 (source)", {"archive_shift": 34}),
                                    ("44 (Jan 2019)", {"archive_shift": 44})],
     "Column shift of the archived wavelength map used to trim each order (PUNCHLIST 5)"),
    ("Flat edge-tweak threshold", [("0.8", {"tweak_level": 0.8}), ("0.9 (source)", {"tweak_level": 0.9})],
     "Order edges move in to where the illumination drops below this fraction of peak (PUNCHLIST 14)"),
    ("Order 29-31 row cuts", [("auto (from traces)", {"row_cuts": "auto"}), ("IDL (fixed rows)", {"row_cuts": "idl"})],
     "Rows cut from orders 29-31 in the order masks (PUNCHLIST 13b)"),
    ("Illumination flat", [("All frames", {"apply_illumflat": True, "apply_illumflat_telluric": True}),
                           ("Tellurics only (2019)", {"apply_illumflat": False, "apply_illumflat_telluric": True}),
                           ("None", {"apply_illumflat": False, "apply_illumflat_telluric": False})],
     "Which frames are divided by the illumination flat (PUNCHLIST 33)"),
    ("Arc calibration", [("OH/ThAr from firestrct", {"oh_from_struct": True}),
                         ("ThAr everywhere (source hack)", {"oh_from_struct": False})],
     "Use each frame's OH_CAL flag (OH for long science exposures) (PUNCHLIST 18)"),
    ("Frames with USE = 0", [("Skip", {"honor_use": True}), ("Reduce (IDL)", {"honor_use": False})],
     "Honour the firestrct USE flag when choosing frames (PUNCHLIST 37)"),
    ("Order 11 object position", [("Trace", {"last_order_xfrac_offset": None}),
                                  ("Order 12 + 0.05 (2019)", {"last_order_xfrac_offset": 0.05})],
     "The 2019 IDL set order 11's position from order 12 instead of tracing it (PUNCHLIST 22)"),
    ("Order 11 sky", [("Nod subtraction (A−B)", {"nod_orders": (11,)}),
                      ("Sky model (IDL)", {"nod_orders": ()})],
     "Order 11: subtract the nod partner (opposite slit position) instead of modelling the thermal sky "
     "(PUNCHLIST 59)"),
    ("Order 11 profile", [("From order 12", {"profile_from_order": {11: 12}}),
                          ("Own fit (IDL)", {"profile_from_order": {}})],
     "Order 11: use order 12's fitted spatial profile (recentred on order 11's trace, scaled to its slit width) "
     "instead of fitting order 11's own, which comes out too broad on faint objects (PUNCHLIST 59)"),
    ("Heliocentric correction", [("Correct", {"helio_mode": "correct"}), ("IDL (2019)", {"helio_mode": "idl"})],
     "IDL's correction is off by up to 0.12 km/s (PUNCHLIST 27)"),
    ("Detector gain", [("1.34 e-/DN", {"fix_gain": True}), ("1.2 (header, IDL)", {"fix_gain": False})],
     "Gain in e-/DN; FIRE headers say 1.2, the true value is 1.34 (PUNCHLIST 1)"),
]


def advanced_index(prefs: PipelinePrefs, choices) -> int:
    """Index of the choice matching ``prefs`` (first choice if none matches)."""
    for i, (_, values) in enumerate(choices):
        if all(getattr(prefs, k) == v for k, v in values.items()):
            return i
    return 0


ARC_LOGGERS = ("firehose_pyro.echelle.wavecal", "firehose_pyro.echelle.arcfit")
FIND_LOGGERS = ("firehose_pyro.echelle.findobj",)
_VERB_LEVEL = {0: logging.WARNING, 1: logging.INFO, 2: logging.DEBUG}


@dataclass
class GuiPrefs:
    """The IDL ``COMMON share`` preference variables (defaults from ``firehose.pro`` init)."""
    wpixmode: int = 0
    arcmode: int = 0
    arcverb: int = 0
    skymode: int = 0
    skyreset: int = 0
    findmode: int = 0
    findverb: int = 0
    extmode: int = 0
    extverb: int = 0          # no widget in IDL
    clobber: bool = False     # fire_pipe_clobber

    def to_pipeline_prefs(self, base: PipelinePrefs | None = None) -> PipelinePrefs:
        """Map onto :class:`PipelinePrefs`; port options (``oh_from_struct`` etc.) come from ``base``."""
        return (base or PipelinePrefs()).replace(
            chkwpix=int(self.wpixmode), chkarc=int(self.arcmode), chkobj=int(self.findmode),
            chkext=int(self.extverb), bright=bool(self.extmode), sep_sky_exp=bool(self.skymode),
            reset_sky_matches=bool(self.skyreset), clobber=bool(self.clobber))

    @classmethod
    def from_pipeline_prefs(cls, p: PipelinePrefs) -> GuiPrefs:
        return cls(wpixmode=p.chkwpix, arcmode=p.chkarc, findmode=p.chkobj, extverb=p.chkext,
                   extmode=int(bool(p.bright)), skymode=int(bool(p.sep_sky_exp)),
                   skyreset=int(bool(p.reset_sky_matches)), clobber=bool(p.clobber))

    def apply_verbosity(self) -> None:
        """GUI-only: Verbosity combos -> logger levels (IDL ignored them)."""
        for name in ARC_LOGGERS:
            logging.getLogger(name).setLevel(_VERB_LEVEL[self.arcverb])
        for name in FIND_LOGGERS:
            logging.getLogger(name).setLevel(_VERB_LEVEL[self.findverb])


def _framed(parent_layout: QVBoxLayout, title: str) -> QGridLayout:
    """IDL ``WIDGET_BASE(prefsbase, /column, /frame)`` + its ``WIDGET_LABEL`` title; the rows
    (label, combo box, "?") go into a grid so the combo boxes line up."""
    frame = QFrame()
    frame.setFrameShape(QFrame.Shape.StyledPanel)
    lay = QGridLayout(frame)
    lay.setContentsMargins(8, 6, 8, 6)
    lay.setVerticalSpacing(4)
    lay.addWidget(QLabel(title), 0, 0, 1, 4)
    lay.setColumnStretch(3, 1)
    parent_layout.addWidget(frame)
    return lay


class PrefsDialog(QDialog):
    """Non-modal "Extraction Preferences" window; edits ``prefs`` in place (``changed`` signal)."""

    changed = pyqtSignal()

    def __init__(self, prefs: GuiPrefs, parent=None, owner=None):
        """``owner``: object whose ``base_prefs`` (:class:`PipelinePrefs`) the Advanced section and
        the gsky checkbox edit (the main window); None hides them."""
        super().__init__(parent)
        self.prefs = prefs
        self.owner = owner
        self.setWindowTitle("Extraction Preferences")
        self.setObjectName("prefsbase")
        # Sections in a scroll area (PUNCHLIST F7, minimum fix): the dialog fits the screen and
        # "Exit Prefs" stays visible below the sections.
        outer = QVBoxLayout(self)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        top = QVBoxLayout(content)
        top.setContentsMargins(0, 0, 0, 0)

        lay = _framed(top, "Slit Tilt Mapping")
        self.wpix = self._row(lay, "User Interaction:   ", WPIX_OPTIONS, "wpixmode", "wpix_help")
        lay = _framed(top, "Wavelength Calibration")
        self.arc = self._row(lay, "User interaction:   ", ARC_OPTIONS, "arcmode", "arc_help")
        self.arcverb = self._row(lay, "Verbosity:          ", VERB_OPTIONS, "arcverb")
        lay = _framed(top, "Sky Model")
        self.sky = self._row(lay, "Sky model calculation:   ", SKY_OPTIONS, "skymode", "sky_help")
        self.skyreset = self._row(lay, "Reset matched sky exposures:   ", SKY_RESET_OPTIONS, "skyreset", "sky_help2")
        lay = _framed(top, "Object/Aperture Finding")
        self.find = self._row(lay, "User interaction:   ", FIND_OPTIONS, "findmode", "aps_help")
        self.findverb = self._row(lay, "Verbosity:          ", VERB_OPTIONS, "findverb")
        lay = _framed(top, "Spectral Extraction")
        self.ext = self._row(lay, "Extraction Method:  ", EXT_OPTIONS, "extmode")
        self.extchk = self._row(lay, "User interaction:   ", EXTCHK_OPTIONS, "extverb")   # not in IDL (chkext)
        self.extchk.setToolTip("Show the sky-subtracted and residual images in ds9 after each science extraction "
                               "(fire_echextobj CHK; no widget in IDL)")
        self.gsky = None
        self.liveplots = None
        self.advanced: dict[str, QComboBox] = {}
        if owner is not None:
            self.gsky = QCheckBox("Save global sky model (Final/gsky####.fits.gz)")
            self.gsky.setToolTip("Also write the global sky model of each frame (not an IDL product; ~13 MB/frame)")
            self.gsky.setChecked(bool(owner.base_prefs.save_global_sky))
            self.gsky.toggled.connect(lambda on: self._set_base(save_global_sky=bool(on)))
            lay.addWidget(self.gsky, lay.rowCount(), 0, 1, 3)
            self.liveplots = QCheckBox("Show live extraction plots (profile, FWHM; serial runs)")
            self.liveplots.setToolTip(LIVEPLOTS_TIP)
            self.liveplots.setChecked(bool(getattr(owner, "live_extract_plots", True)))
            self.liveplots.toggled.connect(self._set_liveplots)
            lay.addWidget(self.liveplots, lay.rowCount(), 0, 1, 3)
        lay = _framed(top, "Overwrite existing extractions (slow)?")
        self.clobber = QCheckBox("Clobber")
        self.clobber.setToolTip("Delete files.")
        self.clobber.setChecked(bool(prefs.clobber))
        self.clobber.toggled.connect(self._set_clobber)
        lay.addWidget(self.clobber, 1, 0)

        self.parallel = None
        self.nworkers = None
        if owner is not None:
            self._parallel_frame(top)
            lay = _framed(top, "Advanced (not in IDL FIREHOSE)")
            for label, choices, tip in ADVANCED:
                r = lay.rowCount()
                lay.addWidget(QLabel(label), r, 0)
                combo = QComboBox()
                combo.addItems([c[0] for c in choices])
                combo.setCurrentIndex(advanced_index(owner.base_prefs, choices))
                combo.setToolTip(tip)
                combo.currentIndexChanged.connect(lambda i, ch=choices: self._set_base(**ch[i][1]))
                lay.addWidget(combo, r, 1)
                self.advanced[label] = combo

        top.addStretch(1)
        self.scroll.setWidget(content)
        outer.addWidget(self.scroll)
        self.exit_btn = QPushButton("Exit Prefs")
        self.exit_btn.setAutoDefault(False)
        self.exit_btn.clicked.connect(self.close)
        outer.addWidget(self.exit_btn)
        self.help_boxes: list[QMessageBox] = []
        self._fit_to_screen(content)

    def _fit_to_screen(self, content: QWidget) -> None:
        """Width of the sections (plus a scroll bar); height = all sections, at most 85% of the
        available screen height."""
        hint = content.sizeHint()
        bar = self.scroll.verticalScrollBar().sizeHint().width()
        extra = self.exit_btn.sizeHint().height() + 40
        screen = self.screen() or QGuiApplication.primaryScreen()
        avail = screen.availableGeometry().height() if screen is not None else 800
        self.resize(hint.width() + bar + 30, min(hint.height() + extra, int(0.85 * avail)))

    def _row(self, lay: QGridLayout, label: str, options: list[str], attr: str, help_key: str | None = None):
        r = lay.rowCount()
        lay.addWidget(QLabel(label.rstrip()), r, 0)
        combo = QComboBox()
        combo.addItems(options)
        combo.setCurrentIndex(int(getattr(self.prefs, attr)))
        combo.currentIndexChanged.connect(lambda i, a=attr: self._set(a, i))
        lay.addWidget(combo, r, 1)
        if help_key is not None:
            b = QPushButton("?")
            b.setAutoDefault(False)
            b.setFixedWidth(b.fontMetrics().horizontalAdvance("?") + 24)
            b.clicked.connect(lambda _=False, k=help_key: self.show_help(k))
            lay.addWidget(b, r, 2)
        return combo

    def _set(self, attr: str, index: int) -> None:
        setattr(self.prefs, attr, int(index))
        if attr in ("arcverb", "findverb"):
            self.prefs.apply_verbosity()
        self.changed.emit()

    def _parallel_frame(self, top: QVBoxLayout) -> None:
        """"Parallel processing" (not in IDL; PUNCHLIST 38/F2): on/off and number of workers, in
        ``owner.base_prefs`` (``parallel``, ``nworkers``)."""
        from firehose_pyro.echelle.parallel import ray_available
        lay = _framed(top, "Parallel processing (not in IDL FIREHOSE)")
        have_ray = ray_available()
        self.parallel = QCheckBox("Reduce frames in parallel (Ray)")
        tip = ("Reduce several science frames (each with its tellurics) at once, as Ray tasks. Products are the same "
               "as a serial run. Interactive checks and live plots need a serial run.")
        if not have_ray:
            tip += "  Ray is not installed (pip install 'firehose-pyro[ray]'): runs serially."
        self.parallel.setToolTip(tip)
        self.parallel.setChecked(bool(self.owner.base_prefs.parallel))
        self.parallel.toggled.connect(self._set_parallel)
        lay.addWidget(self.parallel, lay.rowCount(), 0, 1, 3)
        r = lay.rowCount()
        lay.addWidget(QLabel("Workers (frames at once)"), r, 0)
        self.nworkers = QSpinBox()
        self.nworkers.setRange(1, max(64, os.cpu_count() or 1))
        self.nworkers.setValue(int(self.owner.base_prefs.nworkers))
        self.nworkers.setToolTip(f"Default {default_nworkers()} (this computer has {os.cpu_count()} CPU cores)")
        self.nworkers.valueChanged.connect(lambda v: self._set_base(nworkers=int(v)))
        lay.addWidget(self.nworkers, r, 1)
        if not have_ray:
            lay.addWidget(QLabel("Ray not installed: runs serially"), lay.rowCount(), 0, 1, 3)
        self._sync_parallel_widgets()

    def _set_parallel(self, on: bool) -> None:
        self._set_base(parallel=bool(on))
        self._sync_parallel_widgets()

    def _sync_parallel_widgets(self) -> None:
        """Live plots are for serial runs only: disable that checkbox while parallel is on."""
        on = bool(self.owner.base_prefs.parallel)
        if self.nworkers is not None:
            self.nworkers.setEnabled(on)
        if self.liveplots is not None:
            self.liveplots.setEnabled(not on)
            self.liveplots.setToolTip(LIVEPLOTS_TIP + ("  Off while parallel processing is on (serial runs only)."
                                                       if on else "  Serial runs only."))

    def _set_liveplots(self, on: bool) -> None:
        self.owner.live_extract_plots = bool(on)
        self.changed.emit()

    def _set_base(self, **kw) -> None:
        """Advanced section / gsky: replace fields of the owner's ``base_prefs``."""
        self.owner.base_prefs = self.owner.base_prefs.replace(**kw)
        hook = getattr(self.owner, "telluric_interactive_hook", None)
        if "fix_idl_bugs" in kw and hook is not None and hasattr(hook, "fix_idl_bugs"):
            hook.fix_idl_bugs = bool(kw["fix_idl_bugs"])
        self.changed.emit()

    def _set_clobber(self, on: bool) -> None:
        self.prefs.clobber = bool(on)
        self.changed.emit()

    def show_help(self, key: str) -> QMessageBox:
        """IDL ``x_helpwidg, helpstr``: a non-modal text window."""
        box = QMessageBox(QMessageBox.Icon.NoIcon, "Help", PREFS[key], QMessageBox.StandardButton.Close, self)
        box.setModal(False)
        box.show()
        self.help_boxes.append(box)
        return box
