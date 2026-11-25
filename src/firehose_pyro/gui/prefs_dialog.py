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
from dataclasses import dataclass

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from firehose_pyro.echelle.pipeline import PipelinePrefs
from firehose_pyro.gui.help_text import PREFS

WPIX_OPTIONS = ["Silent", "Inspect Results (slow)", "Debug"]
ARC_OPTIONS = ["No Plots", "Inspect Results", "Interactive"]
VERB_OPTIONS = ["Silent", "Verbose", "LOUD"]
SKY_OPTIONS = ["Derive from sci frame", "Use separate file"]
SKY_RESET_OPTIONS = ["No", "Yes"]
FIND_OPTIONS = ["Automated", "Inspect Results", "Interactive/User Fit", "Interpolation Table", "Reference Star"]
EXT_OPTIONS = ["Optimal (Faint objs)", "Boxcar (Bright objs)"]
EXTCHK_OPTIONS = ["Automated", "Inspect Results"]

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

    def __init__(self, prefs: GuiPrefs, parent=None):
        super().__init__(parent)
        self.prefs = prefs
        self.setWindowTitle("Extraction Preferences")
        self.setObjectName("prefsbase")
        top = QVBoxLayout(self)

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
        lay = _framed(top, "Overwrite existing extractions (slow)?")
        self.clobber = QCheckBox("Clobber")
        self.clobber.setToolTip("Delete files.")
        self.clobber.setChecked(bool(prefs.clobber))
        self.clobber.toggled.connect(self._set_clobber)
        lay.addWidget(self.clobber, 1, 0)

        self.exit_btn = QPushButton("Exit Prefs")
        self.exit_btn.setAutoDefault(False)
        self.exit_btn.clicked.connect(self.close)
        top.addWidget(self.exit_btn)
        self.help_boxes: list[QMessageBox] = []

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
