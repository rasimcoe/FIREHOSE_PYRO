"""Qt ports of the ``fire_xtellcor`` and ``fire_xtellcor_finish`` main panels and of the
``fire_telluric`` exposure chooser.

``fire_xtellcor`` (``Spextool/pro/fire_xtellcor.pro``) layout: Done, message line (airmasses),
then two columns of framed steps: *1. Load Spectra* (Path, Std Spectra, Std Mag (B,V), Obj
Spectra, Re-load Spectra), *2. Construct Convolution Kernel* (Method, Order, Construct Kernel),
*3. Construct Telluric Spectra* (Scale Lines, Units, Construct Telluric Spectra), *4. Determine
Shift* (Order, Get Shift, ``Shift:`` label, Auto-fit All Orders), *5. Write File* (Object File,
Write File), and Help. Steps are gated as in IDL ("Previous steps not complete.").

The panel only computes; "Write File" accepts the dialog and the caller
(:func:`firehose_pyro.telluric.fire_telluric.fire_telluric`) writes the products from the
returned :class:`~firehose_pyro.telluric.xtellcor.XtellcorResult` (with the kernel choice and the
xscalelines state, which the writer records in the tellspec header).

Deviations from IDL:

* Method ``IP`` is shown but disabled (no FIRE slit in the IP table: IDL errored for FIRE);
* only the default units (``ergs s-1 cm-2 A-1``) are offered (the only ones FIREHOSE used;
  ``fire_xtellcor_changeunits`` is the identity for them);
* the output-format/"Additional" toggles are omitted: FIRE always writes the tellspec, the
  corrected spectrum and the object structure;
* the aperture droplists are omitted (FIRE echelle spectra have one aperture);
* "Use each order's own scale curve" (off = IDL) works around the IDL bug that applies the
  mirror order's xscalelines curve (``fix_scale_order``; harmless with default scales). Checked by
  default (owner decision 2026-11-27, PUNCHLIST 52); unchecked with ``fix_idl_bugs=False``
  (``--idl2019``), which also makes "Auto-fit All Orders" ignore its windows as IDL did (48);
* closing with Done before Write cancels the telluric correction (nothing is written).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
)

from firehose_pyro.telluric import io as tio
from firehose_pyro.telluric import xtellcor as xt
from firehose_pyro.telluric.kernel import order_kernels
from firehose_pyro.telluric.scalelines import ScaleLines, initial_control_points
from firehose_pyro.telluric.shift import allshift
from firehose_pyro.telluric.vega import load_atrans, load_hlines, load_vega

from ._plotbase import frame_box, labeled_field, make_canvas
from .xconkern import XconkernPanel
from .xfindshift import XfindshiftPanel
from .xscalelines import XscalelinesPanel

XTELLCOR_HELP = """fire_xtellcor: build the telluric correction from an A0 V star and apply it.

1. Load Spectra: the A0 V (standard) and object spectra (FIRE object structures) and
   the star's B and V magnitudes. Re-load after changing any of them.
2. Construct Kernel: opens xconkern on the chosen order (default 26, the 6th order,
   with Pa delta). Mark continuum regions, fit, mark the line region, construct, Accept.
3. Scale Lines: opens xscalelines (adjust the H I line strengths per order; Accept
   keeps the defaults). Construct Telluric Spectra builds the correction for all orders.
4. Get Shift: opens fire_xfindshift on the chosen order (shift between the correction
   and the object). Auto-fit All Orders runs the FIRE auto-fit on all orders.
5. Write File: accept; the telluric spectrum (<name>_tellspec.fits), the corrected
   spectrum (<name>.fits) and the corrected object structure are written. The kernel
   choices, Vega velocity and xscalelines edits are recorded in the tellspec header
   (KC*, XS* keywords) so the result can be rebuilt.
Done closes the panel; without Write nothing is written.
Each sub-window has its own Help button with its mouse/key bindings."""

FINISH_HELP = """fire_xtellcor_finish: correct another object frame with an existing telluric spectrum.

1. Load Spectra: object structure and Tel_*_tellspec.fits (loaded on opening).
   The shifts stored in the tellspec header (SHIFTnn) are the starting values.
2. Get Shift: opens fire_xfindshift on the chosen order (all orders reachable there).
   "Apply to All Orders" runs the FIRE auto-fit on all orders (as in IDL).
3. Correct Spectrum: accept; the object structure is corrected with these shifts.
Done closes the panel without correcting."""

UNITS = "ergs s-1 cm-2 A-1"


class _StepDialog(QDialog):
    """Common bits of the two main panels: sub-dialog runner and error reporting."""

    #: test hook: ``dialog_driver(dlg) -> int`` runs a sub-panel instead of ``dlg.exec()``.
    dialog_driver = None
    quiet_errors = False

    def run_dialog(self, dlg) -> bool:
        if getattr(self, "quiet_errors", False):
            dlg.quiet_errors = True
        if self.dialog_driver is not None:
            return bool(self.dialog_driver(dlg))
        return dlg.exec() == QDialog.DialogCode.Accepted

    def error(self, text: str) -> None:
        self.message.setText(text)
        if not self.quiet_errors:
            QMessageBox.critical(self, self.windowTitle(), text)

    def show_help(self) -> None:
        box = QMessageBox(self)
        box.setWindowTitle(self.windowTitle() + " help")
        box.setText(self.HELP)
        box.exec()


class XtellcorPanel(_StepDialog):
    """``fire_xtellcor``. After ``exec() == Accepted``, ``xt_result`` is the :class:`XtellcorResult`."""

    HELP = XTELLCOR_HELP

    def __init__(self, stdfile, objfile, bmag: float, vmag: float, std=None, obj=None,
                 kernel_choice: xt.KernelChoice | None = None, scale_edit=None, shifts=None, name: str | None = None,
                 outname: str = "", vega=None, parent=None, fix_idl_bugs: bool = True):
        super().__init__(parent)
        self.fix_idl_bugs = fix_idl_bugs      # default of the scale-curve box; allshift windows
        self.setWindowTitle("fire_xtellcor" + (f" ({name})" if name else ""))
        stdfile, objfile = Path(stdfile), Path(objfile)
        self.vega = vega or load_vega()
        self.hlines, self.hnames = load_hlines()
        try:
            self.atrans = load_atrans()
        except FileNotFoundError:
            self.atrans = None
        self.prefill_choice = kernel_choice
        self.scale_edit = scale_edit
        self.init_shifts = shifts
        self.std, self.obj = std, obj
        self.cont = 0
        self.kernel_result = self.kernels = self.kernel_choice = None
        self.sl: ScaleLines | None = None
        self.tellspec = self.vegaspec = None
        self.shifts = None
        self.xt_result: xt.XtellcorResult | None = None
        self._build(stdfile, objfile, bmag, vmag, outname)
        self.load_spectra(std=std, obj=obj)

    # ------------------------------------------------------------------ layout
    def _build(self, stdfile: Path, objfile: Path, bmag, vmag, outname) -> None:
        lay = QVBoxLayout(self)
        done = QPushButton("Done")
        done.clicked.connect(self.reject)
        lay.addWidget(done)
        self.message = QLabel("")
        self.message.setWordWrap(True)
        lay.addWidget(self.message)
        cols = QHBoxLayout()
        lay.addLayout(cols)
        col1, col2 = QVBoxLayout(), QVBoxLayout()
        cols.addLayout(col1)
        cols.addLayout(col2)

        box, bl = frame_box("1.  Load Spectra")
        path = stdfile.parent
        row = QHBoxLayout()
        b = QPushButton("Path")
        b.clicked.connect(self.pick_path)
        row.addWidget(b)
        w, self.path_fld = labeled_field(":", str(path) + "/", 220)
        row.addWidget(w)
        bl.addLayout(row)
        row = QHBoxLayout()
        b = QPushButton("Std Spectra")
        b.clicked.connect(lambda: self.pick_file(self.std_fld))
        row.addWidget(b)
        w, self.std_fld = labeled_field(":", stdfile.name, 160)
        row.addWidget(w)
        bl.addLayout(row)
        row = QHBoxLayout()
        w, self.bmag_fld = labeled_field("Std Mag (B,V):", f"{bmag:g}", 60)
        row.addWidget(w)
        w, self.vmag_fld = labeled_field("", f"{vmag:g}", 60)
        row.addWidget(w)
        bl.addLayout(row)
        row = QHBoxLayout()
        b = QPushButton("Obj Spectra")
        b.clicked.connect(lambda: self.pick_file(self.obj_fld))
        row.addWidget(b)
        objtxt = objfile.name if objfile.parent == path else str(objfile)
        w, self.obj_fld = labeled_field(":", objtxt, 160)
        row.addWidget(w)
        bl.addLayout(row)
        b = QPushButton("Re-load Spectra")
        b.clicked.connect(lambda: self.load_spectra())
        bl.addWidget(b)
        col1.addWidget(box)

        box, bl = frame_box("2.  Construct Convolution Kernel")
        row = QHBoxLayout()
        row.addWidget(QLabel("Method:"))
        self.rb_deconv = QRadioButton("Deconvolution")
        self.rb_ip = QRadioButton("IP")
        self.rb_deconv.setChecked(True)
        self.rb_ip.setEnabled(False)
        self.rb_ip.setToolTip("The IP method has instrument profiles for SpeX slits only (no FIRE 0.6\" entry).")
        grp = QButtonGroup(self)
        grp.addButton(self.rb_deconv)
        grp.addButton(self.rb_ip)
        row.addWidget(self.rb_deconv)
        row.addWidget(self.rb_ip)
        row.addStretch(1)
        bl.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Order:"))
        self.stdorder_dl = QComboBox()
        row.addWidget(self.stdorder_dl)
        row.addStretch(1)
        bl.addLayout(row)
        b = QPushButton("Construct Kernel")
        b.clicked.connect(self.construct_kernel)
        bl.addWidget(b)
        col1.addWidget(box)
        col1.addStretch(1)

        box, bl = frame_box("3.  Construct Telluric Spectra")
        b = QPushButton("Scale Lines")
        b.clicked.connect(self.scale_lines)
        bl.addWidget(b)
        row = QHBoxLayout()
        row.addWidget(QLabel("Units:"))
        units = QComboBox()
        units.addItem(UNITS)
        units.setToolTip("FIREHOSE uses ergs s-1 cm-2 A-1 per DN/s.")
        row.addWidget(units)
        bl.addLayout(row)
        self.fix_scale_cb = QCheckBox("Use each order's own scale curve")
        self.fix_scale_cb.setToolTip("IDL applies the mirror order's xscalelines curve (order 31 gets order 11's). "
                                     "Off = IDL behaviour; only matters if line scales were edited.")
        self.fix_scale_cb.setChecked(self.fix_idl_bugs)      # PUNCHLIST 52: on by default (off with --idl2019)
        bl.addWidget(self.fix_scale_cb)
        b = QPushButton("Construct Telluric Spectra")
        b.clicked.connect(self.construct_tellspec)
        bl.addWidget(b)
        col2.addWidget(box)

        box, bl = frame_box("4.  Determine Shift")
        row = QHBoxLayout()
        row.addWidget(QLabel("Order:"))
        self.objorder_dl = QComboBox()
        self.objorder_dl.currentIndexChanged.connect(self.show_shift)
        row.addWidget(self.objorder_dl)
        row.addStretch(1)
        bl.addLayout(row)
        b = QPushButton("Get Shift")
        b.clicked.connect(self.get_shift)
        bl.addWidget(b)
        row = QHBoxLayout()
        self.shift_lbl = QLabel("Shift: 0.0")
        row.addWidget(self.shift_lbl)
        b = QPushButton("Auto-fit All Orders")
        b.clicked.connect(self.auto_fit_all)
        row.addWidget(b)
        bl.addLayout(row)
        col2.addWidget(box)

        box, bl = frame_box("5.  Write File")
        w, self.oname_fld = labeled_field("Object File:", outname, 160)
        bl.addWidget(w)
        b = QPushButton("Write File")
        b.clicked.connect(self.write_file)
        bl.addWidget(b)
        col2.addWidget(box)
        col2.addStretch(1)

        h = QPushButton("Help")
        h.clicked.connect(self.show_help)
        lay.addWidget(h)

    # ------------------------------------------------------------------ file pickers
    def pick_path(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select Path", self.path_fld.text())
        if d:
            self.path_fld.setText(d.rstrip("/") + "/")

    def pick_file(self, fld) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Pick a file", self.path_fld.text(), "FITS (*.fits)")
        if f:
            p = Path(f)
            fld.setText(p.name if str(p.parent) + "/" == self.path_fld.text() else str(p))

    def _file(self, fld) -> Path:
        t = fld.text().strip()
        return Path(t) if Path(t).is_absolute() else Path(self.path_fld.text().strip()) / t

    # ------------------------------------------------------------------ steps
    def _need(self, level: int) -> bool:
        if self.cont < level:
            self.error("Previous steps not complete.")
            return False
        return True

    def load_spectra(self, std=None, obj=None) -> bool:
        """``fire_xtellcor_loadspec``."""
        try:
            self.bmag = float(self.bmag_fld.text())
            self.vmag = float(self.vmag_fld.text())
            self.stdfile, self.objfile = self._file(self.std_fld), self._file(self.obj_fld)
            self.std = std if std is not None else tio.readspec_jjb(self.stdfile)
            self.obj = obj if obj is not None else tio.readspec_jjb(self.objfile)
        except (OSError, ValueError) as e:
            self.error(f"Cannot load spectra: {e}")
            return False
        sa, oa = self.std.airmass, self.obj.airmass
        self.message.setText(f"Std Airmass:{sa:7.4f}, Obj Airmass:{oa:7.4f}, (Std-Obj) Airmass: {sa - oa:7.4f}")
        self.shifts = (np.zeros(self.obj.norders) if self.init_shifts is None
                       else np.array(self.init_shifts, dtype=np.float64))
        for dl, orders in ((self.stdorder_dl, self.std.orders), (self.objorder_dl, self.obj.orders)):
            dl.blockSignals(True)
            dl.clear()
            dl.addItems([f"{int(o):02d}" for o in orders])
            dl.blockSignals(False)
        default = xt.default_kernel_order(self.std.orders)
        want = self.prefill_choice.order if (self.prefill_choice and self.prefill_choice.order) else default
        hits = np.flatnonzero(self.std.orders == want)
        self.stdorder_dl.setCurrentIndex(int(hits[0]) if hits.size else 5)
        self.objorder_dl.setCurrentIndex(0)
        self.show_shift()
        self.cont = 1
        self.kernel_result = self.kernels = self.kernel_choice = None
        self.sl = None
        self.tellspec = None
        return True

    def kernel_order(self) -> int:
        return int(self.std.orders[self.stdorder_dl.currentIndex()])

    def construct_kernel(self) -> bool:
        """``fire_xtellcor_conkernel`` (Deconvolution): xconkern, then one kernel per order."""
        if not self._need(1):
            return False
        order = self.kernel_order()
        idx = int(np.flatnonzero(self.std.orders == order)[0])
        prefill = self.prefill_choice if (self.prefill_choice and self.prefill_choice.order in (None, order)) else None
        dlg = XconkernPanel(self.std.spec[idx, 0], self.std.spec[idx, 1], self.vega, self.atrans, order=order,
                            choice=prefill, parent=self)
        if not self.run_dialog(dlg) or dlg.kres is None:
            return False
        self.kernel_result = dlg.kres
        self.kernel_choice = dlg.choice()
        self.kernels = order_kernels(dlg.kres.kernel, self.std.disp.astype(np.float64), idx)
        self.cont = 2
        self.sl = None
        self.message.setText(f"Kernel from order {order}: vshift {self.kernel_result.vshift:.3f} km/s, "
                             f"line scale {self.kernel_result.scale:.4f}")
        return True

    def default_scalelines(self) -> ScaleLines:
        waves = [self.std.spec[i, 0].astype(np.float64) for i in range(self.std.norders)]
        sl = ScaleLines(initial_control_points(waves, self.hlines, self.kernel_result.scale),
                        [[] for _ in waves], float(self.kernel_result.vshift))
        if self.scale_edit is not None and self.prefill_choice is not None and self.kernel_choice is not None \
                and _same_choice(self.prefill_choice, self.kernel_choice):
            sl = self.scale_edit(sl)       # recorded xscalelines edits belong to the recorded kernel only
        return sl

    def scale_lines(self) -> bool:
        """``fire_xtellcor_getscales``: xscalelines."""
        if not self._need(2):
            return False
        dlg = XscalelinesPanel(self.std, self.obj, self.bmag, self.vmag, self.kernels, self.kernel_result.scale,
                               self.kernel_result.vshift, self.vega, self.hlines, self.hnames, self.atrans,
                               scalelines=self.sl or self.default_scalelines(), parent=self)
        if not self.run_dialog(dlg):
            return False
        self.sl = dlg.scalelines()
        self.cont = 3
        return True

    def construct_tellspec(self) -> bool:
        """``fire_xtellcor_contellspec``."""
        if not self._need(3):
            return False
        waves = [self.std.spec[i, 0].astype(np.float64) for i in range(self.std.norders)]
        scales = self.sl.scales(waves)
        self.tellspec, self.vegaspec = xt.construct_tellspec(
            self.std, self.obj.orders, self.bmag, self.vmag, self.kernels, scales, self.sl.cutreg, self.sl.vshift,
            self.vega, fix_scale_order=self.fix_scale_cb.isChecked())
        self.cont = 4
        self.message.setText("Telluric spectra constructed for orders "
                             f"{int(self.obj.orders[0])}..{int(self.obj.orders[-1])}.")
        return True

    def tel_index(self):
        return [i if np.any(self.std.orders == o) else None for i, o in enumerate(self.obj.orders)]

    def show_shift(self, *_):
        i = self.objorder_dl.currentIndex()
        if self.shifts is not None and 0 <= i < len(self.shifts):
            self.shift_lbl.setText(f"Shift: {self.shifts[i]:6.2f}")

    def get_shift(self) -> bool:
        """``fire_xtellcor_getshift``: fire_xfindshift on the chosen order."""
        if not self._need(4):
            return False
        dlg = XfindshiftPanel(self.obj, self.tellspec, self.shifts, self.objorder_dl.currentIndex(),
                              tel_index=self.tel_index(), parent=self, allshift_windows=self.fix_idl_bugs)
        if self.run_dialog(dlg):
            self.shifts = np.array(dlg.shifts, dtype=np.float64)
        self.cont = 5                                  # IDL: set even when cancelled
        self.show_shift()
        return True

    def auto_fit_all(self) -> bool:
        """``fire_xtellcor_allshift``."""
        if not self._need(4):
            return False
        self.shifts = allshift(self.obj.spec, self.obj.orders, self.tellspec, self.shifts,
                               use_wave_window=self.fix_idl_bugs)
        self.cont = 5
        self.show_shift()
        self.message.setText("Auto-fit shifts: " + " ".join(f"{s:.2f}" for s in self.shifts))
        return True

    def build_result(self) -> xt.XtellcorResult:
        corspec, nn = xt.correct_spectrum(self.tellspec, self.obj.spec, self.shifts, tel_index=self.tel_index())
        return xt.XtellcorResult(self.tellspec, self.vegaspec, corspec, nn, np.array(self.shifts), self.kernel_result,
                                 self.kernels, self.sl, self.sl.vshift, self.std.airmass - self.obj.airmass,
                                 self.std, self.obj, xt.resolve_choice(self.kernel_choice, self.std))

    def write_file(self) -> bool:
        """``fire_xtellcor_writefile``: accept (the caller writes)."""
        if not self._need(5):
            return False
        self.outname = self.oname_fld.text().strip()
        self.xt_result = self.build_result()
        self.accept()
        return True


def _same_choice(a: xt.KernelChoice, b: xt.KernelChoice) -> bool:
    return (int(a.degree) == int(b.degree) and np.allclose(sorted(a.linereg), sorted(b.linereg))
            and len(a.normreg) == len(b.normreg) and np.allclose(np.ravel(a.normreg), np.ravel(b.normreg)))


class FinishPanel(_StepDialog):
    """``fire_xtellcor_finish``: ``shifts`` after ``exec() == Accepted`` ("Correct Spectrum")."""

    HELP = FINISH_HELP

    def __init__(self, tellspec_file, objfile, obj=None, shifts=None, name: str | None = None, parent=None,
                 fix_idl_bugs: bool = True):
        super().__init__(parent)
        self.fix_idl_bugs = fix_idl_bugs      # allshift windows (PUNCHLIST 48)
        self.setWindowTitle("FIRE Xtellcor Finish" + (f" ({name})" if name else ""))
        tellspec_file, objfile = Path(tellspec_file), Path(objfile)
        self.init_shifts = shifts
        self.obj = obj
        lay = QVBoxLayout(self)
        done = QPushButton("Done")
        done.clicked.connect(self.reject)
        lay.addWidget(done)
        self.message = QLabel("")
        self.message.setWordWrap(True)
        lay.addWidget(self.message)

        box, bl = frame_box("1.  Load Spectra")
        row = QHBoxLayout()
        row.addWidget(QPushButton("Path", clicked=self.pick_path))
        w, self.path_fld = labeled_field(":", str(objfile.parent) + "/", 260)
        row.addWidget(w)
        bl.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QPushButton("Obj Spectra", clicked=lambda: self.pick_file(self.obj_fld)))
        w, self.obj_fld = labeled_field(":", objfile.name, 160)
        row.addWidget(w)
        bl.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QPushButton("Tel Spectra", clicked=lambda: self.pick_file(self.tel_fld)))
        teltxt = tellspec_file.name if tellspec_file.parent == objfile.parent else str(tellspec_file)
        w, self.tel_fld = labeled_field(":", teltxt, 160)
        row.addWidget(w)
        bl.addLayout(row)
        bl.addWidget(QPushButton("Load Spectra", clicked=lambda: self.load_spectra()))
        lay.addWidget(box)

        box, bl = frame_box("2.  Get Shift")
        row = QHBoxLayout()
        row.addWidget(QLabel("Order:"))
        self.objorder_dl = QComboBox()
        self.objorder_dl.currentIndexChanged.connect(self.show_shift)
        row.addWidget(self.objorder_dl)
        row.addStretch(1)
        bl.addLayout(row)
        bl.addWidget(QPushButton("Get Shift", clicked=self.get_shift))
        row = QHBoxLayout()
        self.shift_lbl = QLabel("Shift: 0.0")
        row.addWidget(self.shift_lbl)
        allb = QPushButton("Apply to All Orders", clicked=self.auto_fit_all)
        allb.setToolTip("As in IDL, this runs the FIRE auto-fit (fire_xtellcor_finish_allshift) on all orders.")
        row.addWidget(allb)
        bl.addLayout(row)
        lay.addWidget(box)

        box, bl = frame_box("3.  Write File")
        bl.addWidget(QLabel("The object structure is corrected in place (in the output directory)."))
        bl.addWidget(QPushButton("Correct Spectrum", clicked=self.correct))
        lay.addWidget(box)
        lay.addWidget(QPushButton("Help", clicked=self.show_help))
        self.tel = None
        self.load_spectra(obj=obj)

    def pick_path(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select Path", self.path_fld.text())
        if d:
            self.path_fld.setText(d.rstrip("/") + "/")

    def pick_file(self, fld) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Pick a file", self.path_fld.text(), "FITS (*.fits)")
        if f:
            fld.setText(f)

    def _file(self, fld) -> Path:
        t = fld.text().strip()
        return Path(t) if Path(t).is_absolute() else Path(self.path_fld.text().strip()) / t

    def load_spectra(self, obj=None) -> bool:
        """``fire_xtellcor_finish_loadspec`` (shifts start from the file's ``SHIFTnn``, "AJB hack")."""
        try:
            self.tel = tio.fire_readspec(self._file(self.tel_fld))
            self.obj = obj if obj is not None else tio.readspec_jjb(self._file(self.obj_fld))
        except (OSError, ValueError, KeyError) as e:
            self.error(f"Cannot load spectra: {e}")
            return False
        start = self.tel.shifts if self.init_shifts is None else self.init_shifts
        self.shifts = np.array(start, dtype=np.float64)[: self.obj.norders]
        self.init_shifts = None
        telorders = list(self.tel.orders)
        self.tel_index = [telorders.index(o) if o in telorders else None for o in self.obj.orders]
        self.objorder_dl.blockSignals(True)
        self.objorder_dl.clear()
        self.objorder_dl.addItems([f"{int(o):02d}" for o in self.obj.orders])
        self.objorder_dl.blockSignals(False)
        self.objorder_dl.setCurrentIndex(0)
        ta, oa = self.tel.airmass, self.obj.airmass
        self.message.setText(f"Telluric Airmass:{ta:7.4f}, Object Airmass:{oa:7.4f}\n"
                             f"(Telluric-Obj) Airmass: {ta - oa:7.4f}")
        self.show_shift()
        return True

    def show_shift(self, *_):
        i = self.objorder_dl.currentIndex()
        if self.tel is not None and 0 <= i < len(self.shifts):
            self.shift_lbl.setText(f"Shift: {self.shifts[i]:6.2f}")

    def get_shift(self) -> bool:
        if self.tel is None:
            self.error("Spectra not yet loaded.  Please load spectra and try again.")
            return False
        dlg = XfindshiftPanel(self.obj, self.tel.spec, self.shifts, self.objorder_dl.currentIndex(),
                              tel_index=self.tel_index, parent=self, allshift_windows=self.fix_idl_bugs)
        if self.run_dialog(dlg):
            self.shifts = np.array(dlg.shifts, dtype=np.float64)
        self.show_shift()
        return True

    def auto_fit_all(self) -> bool:
        if self.tel is None:
            self.error("Spectra not yet loaded.  Please load spectra and try again.")
            return False
        self.shifts = allshift(self.obj.spec, self.obj.orders, self.tel.spec, self.shifts,
                               use_wave_window=self.fix_idl_bugs)
        self.show_shift()
        return True

    def correct(self) -> bool:
        if self.tel is None:
            self.error("Spectra not yet loaded.  Please load spectra and try again.")
            return False
        self.accept()
        return True


class ChooseTelluricsDialog(QDialog):
    """The ``fire_telluric`` widget: pick the A0 V exposures to combine (``View Extraction``, ``Continue``)."""

    def __init__(self, telobjs, parent=None):
        super().__init__(parent)
        self.setWindowTitle("fire_telluric")
        self.telobjs = [str(t) for t in telobjs]
        lay = QVBoxLayout(self)
        for line in ("Multiple exposures found for this calibrator.", "Select exposures to view or combine and",
                     "click continue to move on to telluric", "calibration."):
            lay.addWidget(QLabel(line))
        bar = QHBoxLayout()
        bar.addWidget(QPushButton("View Extraction", clicked=self.view))
        bar.addWidget(QPushButton("Cancel", clicked=self.reject))
        bar.addWidget(QPushButton("Continue", clicked=self.on_continue))
        lay.addLayout(bar)
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        self.list.addItems([Path(t).name for t in self.telobjs])
        self.list.setMinimumWidth(320)
        lay.addWidget(self.list)
        self.message = QLabel("")
        lay.addWidget(self.message)
        self.quiet_errors = False

    def selected(self) -> list[str]:
        rows = sorted(self.list.row(i) for i in self.list.selectedItems())
        return [self.telobjs[r] for r in rows]

    def on_continue(self) -> None:
        if not self.selected():
            self.message.setText("fire_telluric_combine: No objects chosen!  Aborting!")
            return
        self.accept()

    def view(self) -> None:
        """``fire_telluric_display``: overplot up to two selected extractions (``x_splot``)."""
        from firehose_pyro.echelle import objstruct
        sel = self.selected()[:2]
        if not sel:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Individual telluric extractions")
        v = QVBoxLayout(dlg)
        canvas, (ax,) = make_canvas(800, 400)
        for k, f in enumerate(sel):
            o, _ = objstruct.read(f)
            for i in range(len(o)):
                ax.plot(o["WAVE"][i], o["FX"][i], color=("black", "tab:red")[k], lw=0.6,
                        label=Path(f).name if i == 0 else None)
        ax.legend(fontsize=8)
        ax.set_xlabel("Wavelength (A)")
        v.addWidget(canvas)
        self.viewer = dlg
        if not self.quiet_errors:
            dlg.exec()

    @classmethod
    def ask(cls, telobjs, parent=None) -> list[str] | None:
        dlg = cls(telobjs, parent)
        return dlg.selected() if dlg.exec() == QDialog.DialogCode.Accepted else None
