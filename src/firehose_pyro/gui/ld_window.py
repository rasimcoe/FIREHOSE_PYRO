"""The FIREHOSE low-dispersion (prism) window: PyQt6 port of ``firehose_ld.pro``.

Layout and labels as in IDL: Raw / Redux directories, Object file, Sky (optional), Arc file, Blue / Red flat
files (each with Browse), then the buttons Trace Slit, Solve Arc, Make Flat, Find Object, Extract; menus File
(Quit), Options (Preferences), Help. Port additions: a "Post-processing" box with Combine and Telluric
(IDL left these to the separate ``fire_xcombspec`` / ``fire_xtellcor_ld`` programs), a log console and a
status bar with Cancel. Every step runs on a worker thread (:class:`~firehose_pyro.gui.worker.Job`); the
science is in :mod:`firehose_pyro.longslit.pipeline`.

Interactive steps (Preferences): Solve Arc with "User Reidentify" opens the line-ID dialog
(:mod:`firehose_pyro.gui.arc_identify`, IDL ``x_identify``); Make Flat with "User Inspect" shows the pixel
flat in ds9 (0.9-1.1); Find Object with "Inspect Results" shows the sky-subtracted frame with the trace;
Extract shows the spectrum (IDL ``x_splot``). "User Specify" / "User Initial Guess" object finding (ds9
clicks, IDL ``xatv_xy``) is not available yet and falls back to "Inspect Results".
"""
from __future__ import annotations

import logging
import os
from collections.abc import Callable

import numpy as np
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from firehose_pyro.gui.log_console import LogConsole, install_handler, remove_handler
from firehose_pyro.gui.worker import GuiBridge, Job, JobManager
from firehose_pyro.longslit import pipeline as P
from firehose_pyro.longslit.wavecal import WAVE_NORD as W_NORD

log = logging.getLogger(__name__)

HELP = {
    "Setup": "Give the Raw and Redux directories and the file names (Browse picks from the Raw directory). "
             "Blue/Red flat fields take one or more files separated by commas or spaces.",
    "Trace": "Trace Slit finds the slit edges on the first red flat (Flat/Slit_####.fits).",
    "Arc": "Solve Arc fits the arc lines (archived NeAr solution, re-identified) and the line tilts "
           "(Arcs/ArcImg_####.fits). Preferences > Arc: 'User Reidentify' opens the line identification window.",
    "Flats": "Make Flat blends the blue and red dome flats at the transition row and builds the pixel flat "
             "(Flat/PixFlat_####.fits). The flat is 1.0 above 2.0 um, where the lamp does not dominate.",
    "Extract": "Find Object models the sky and finds the object (Final/F_####.fits); Extract refines the sky "
               "locally and extracts the spectrum (Object/ObjStr_####.fits and Object/Spec_####.fits).",
    "Combine": "Combine adds several extracted exposures (Final/F_####.fits) into Object/coadd_<name>.fits.",
    "Telluric": "Telluric corrects an object spectrum with an A0 V standard (fire_xtellcor_ld): B and V of the "
                "standard, kernel FWHM (default 0.012 um) and v sin i.",
}


class LDPrefsDialog(QDialog):
    """``firehose_ld_setprefs``: the IDL rows, plus an Advanced box with the port's options."""

    def __init__(self, prefs: P.LDPrefs, parent=None):
        super().__init__(parent)
        self.setWindowTitle("FIREHOSE Preferences")
        self.prefs = prefs
        lay = QVBoxLayout(self)

        def combo(options, value):
            c = QComboBox()
            c.addItems(options)
            c.setCurrentIndex(int(value))
            return c

        box = QGroupBox("Arc Solution Preferences")
        f = QFormLayout(box)
        self.arc = combo(P.ARC_OPTIONS, prefs.arcmode)
        f.addRow("User Interaction:", self.arc)
        lay.addWidget(box)
        box = QGroupBox("Flat Field Preferences")
        f = QFormLayout(box)
        self.flat = combo(P.FLAT_OPTIONS, prefs.flatmode)
        f.addRow("User Interaction:", self.flat)
        self.splitrow = QSpinBox()
        self.splitrow.setRange(600, 2047)
        self.splitrow.setValue(int(prefs.splitrow))
        f.addRow("Red/Blue transition row:", self.splitrow)
        lay.addWidget(box)
        box = QGroupBox("Object Finding Preferences")
        f = QFormLayout(box)
        self.obj = combo(P.OBJ_OPTIONS, prefs.objmode)
        f.addRow("User Interaction:", self.obj)
        lay.addWidget(box)
        box = QGroupBox("Extraction Preferences")
        f = QFormLayout(box)
        self.ext = combo(P.EXT_OPTIONS, prefs.extmode)
        f.addRow("Extraction style:", self.ext)
        lay.addWidget(box)
        box = QGroupBox("Overwrite existing extractions?")
        f = QFormLayout(box)
        self.clobber = QCheckBox("Clobber")
        self.clobber.setChecked(bool(prefs.clobber))
        f.addRow(self.clobber)
        lay.addWidget(box)
        box = QGroupBox("Advanced (not in IDL FIREHOSE)")
        f = QFormLayout(box)
        self.fix = QCheckBox("Fix known IDL bugs")
        self.fix.setChecked(bool(prefs.fix_idl_bugs))
        f.addRow(self.fix)
        self.flatmax = QDoubleSpinBox()
        self.flatmax.setRange(0.8, 3.0)
        self.flatmax.setDecimals(2)
        self.flatmax.setSingleStep(0.05)
        self.flatmax.setValue(prefs.flat_max_wave if prefs.flat_max_wave is not None else 3.0)
        self.flatmax.setToolTip("Pixel flat set to 1.0 above this wavelength (3.0 = flat everywhere)")
        f.addRow("Pixel flat up to (um):", self.flatmax)
        self.nord = QSpinBox()
        self.nord.setRange(3, 12)
        self.nord.setValue(int(prefs.wave_nord or W_NORD))
        f.addRow("Wavelength fit order:", self.nord)
        self.extrap = combo(["quadratic", "none"], 0 if prefs.wave_extrapolate == "quadratic" else 1)
        self.extrap.setToolTip("Beyond the last arc line: quadratic continuation, or the polynomial itself (IDL)")
        f.addRow("Extrapolation beyond the lines:", self.extrap)
        self.fwhm = QDoubleSpinBox()
        self.fwhm.setRange(0.002, 0.05)
        self.fwhm.setDecimals(4)
        self.fwhm.setSingleStep(0.001)
        self.fwhm.setValue(prefs.tell_fwhm)
        f.addRow("Telluric kernel FWHM (um):", self.fwhm)
        self.vrot = QDoubleSpinBox()
        self.vrot.setRange(0.0, 500.0)
        self.vrot.setValue(prefs.tell_vrot)
        f.addRow("Standard v sin i (km/s):", self.vrot)
        lay.addWidget(box)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        bb.button(QDialogButtonBox.StandardButton.Close).setText("Exit Prefs")
        bb.rejected.connect(self.accept)
        lay.addWidget(bb)

    def apply(self) -> P.LDPrefs:
        p = self.prefs
        p.arcmode, p.flatmode, p.objmode, p.extmode = (self.arc.currentIndex(), self.flat.currentIndex(),
                                                       self.obj.currentIndex(), self.ext.currentIndex())
        p.splitrow = int(self.splitrow.value())
        p.clobber = self.clobber.isChecked()
        p.fix_idl_bugs = self.fix.isChecked()
        p.flat_max_wave = None if self.flatmax.value() >= 3.0 else float(self.flatmax.value())
        p.wave_nord = int(self.nord.value())
        p.wave_extrapolate = self.extrap.currentText()
        p.tell_fwhm = float(self.fwhm.value())
        p.tell_vrot = float(self.vrot.value())
        return p

    def accept(self) -> None:
        self.apply()
        super().accept()


class TelluricDialog(QDialog):
    """Inputs of the Telluric step (IDL ``fire_xtellcor_ld`` "Load Spectra" box)."""

    def __init__(self, reduxdir: str, prefs: P.LDPrefs, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Telluric correction (fire_xtellcor_ld)")
        self.reduxdir = reduxdir
        f = QFormLayout(self)
        self.std = QLineEdit()
        self.obj = QLineEdit()
        for edit, label in ((self.std, "A0 V standard spectrum"), (self.obj, "Object spectrum")):
            row = QHBoxLayout()
            row.addWidget(edit, 1)
            b = QPushButton("Browse")
            b.setAutoDefault(False)
            b.clicked.connect(lambda _=False, e=edit: self._browse(e))
            row.addWidget(b)
            f.addRow(label + ":", row)
        self.std.editingFinished.connect(self._lookup)
        self.bmag, self.vmag = QDoubleSpinBox(), QDoubleSpinBox()
        for s in (self.bmag, self.vmag):
            s.setRange(-5.0, 25.0)
            s.setDecimals(3)
        f.addRow("Standard B magnitude:", self.bmag)
        f.addRow("Standard V magnitude:", self.vmag)
        self.shift = QDoubleSpinBox()
        self.shift.setRange(-10.0, 10.0)
        self.shift.setSingleStep(0.1)
        f.addRow("Shift (pixels):", self.shift)
        self.outname = QLineEdit()
        f.addRow("Output name:", self.outname)
        self.note = QLabel(f"Kernel FWHM {prefs.tell_fwhm:g} um, v sin i {prefs.tell_vrot:g} km/s (Preferences)")
        f.addRow(self.note)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _browse(self, edit: QLineEdit) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Spectrum", os.path.join(self.reduxdir, "Object"),
                                              "FITS (*.fits *.fits.gz)")
        if path:
            edit.setText(path)
            if edit is self.std:
                self._lookup()
            if edit is self.obj and not self.outname.text():
                self.outname.setText(os.path.splitext(os.path.basename(path))[0].replace("coadd_", ""))

    def _lookup(self) -> None:
        """B and V of the standard from the packaged catalog (by the header ``OBJECT``), when known."""
        from astropy.io import fits

        from firehose_pyro.longslit.telluric import catalog_mags
        try:
            name = str(fits.getheader(self.std.text()).get("OBJECT", ""))
        except (OSError, FileNotFoundError):
            return
        bv = catalog_mags(name)
        if bv is not None:
            self.bmag.setValue(bv[0])
            self.vmag.setValue(bv[1])
            self.note.setText(self.note.text().split("  [")[0] + f"  [{name}: B, V from the catalog]")


class LDWindow(QMainWindow):
    """``firehose_ld``: the low-dispersion reduction window."""

    def __init__(self, rawdir: str | None = None, reduxdir: str | None = None, display=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("FIREHOSE Low-Dispersion")
        self.display = display
        self.prefs = P.LDPrefs()
        self.jobs = JobManager(self)
        self.bridge = GuiBridge(self)
        cwd = os.getcwd().rstrip("/") + "/"
        if reduxdir is None:
            reduxdir = cwd
        if rawdir is None:
            up = os.path.join(os.path.dirname(cwd.rstrip("/")), "Raw")
            rawdir = up + "/" if os.path.isdir(up) else ""
        self._build(rawdir, reduxdir)
        self.handler = install_handler(self.console)
        self.jobs.busy_changed.connect(self._busy)

    # ------------------------------------------------------------------ layout
    def _build(self, rawdir: str, reduxdir: str) -> None:
        bar = self.menuBar()
        m = bar.addMenu("File")
        a = QAction("Quit", self)
        a.setShortcut(QKeySequence("Ctrl+Q"))
        a.triggered.connect(self.close)
        m.addAction(a)
        m = bar.addMenu("Options")
        a = QAction("Preferences", self)
        a.triggered.connect(self.on_prefs)
        m.addAction(a)
        m = bar.addMenu("Help")
        a = QAction("About FIREHOSE", self)
        a.triggered.connect(lambda: self._info("About FIREHOSE", "FIREHOSE low-dispersion (prism) reduction, "
                                               "Python port of firehose_ld.pro."))
        m.addAction(a)
        sec = m.addMenu("Help with Sections")
        for key, text in HELP.items():
            a = QAction(key, self)
            a.triggered.connect(lambda _=False, k=key, t=text: self._info(k, t))
            sec.addAction(a)

        central = QWidget()
        lay = QVBoxLayout(central)
        grid = QGridLayout()
        self.fields: dict[str, QLineEdit] = {}
        rows = [("raw", "Raw Directory", rawdir, "dir"), ("redux", "Redux Directory", reduxdir, "dir"),
                ("object", "Object File", "", "raw"), ("sky", "Sky   (optional)", "", "raw"),
                ("arc", "Arc File", "", "raw"), ("bflat", "Blue Flat File", "", "raws"),
                ("rflat", "Red Flat File", "", "raws")]
        for r, (key, label, value, kind) in enumerate(rows):
            grid.addWidget(QLabel(label), r, 0)
            edit = QLineEdit(value)
            edit.setMinimumWidth(320)
            grid.addWidget(edit, r, 1)
            b = QPushButton("Browse")
            b.setAutoDefault(False)
            b.clicked.connect(lambda _=False, k=key, kd=kind: self._browse(k, kd))
            grid.addWidget(b, r, 2)
            self.fields[key] = edit
        lay.addLayout(grid)
        self.buttons: dict[str, QPushButton] = {}
        col = QVBoxLayout()
        for key, label in (("trace", "Trace Slit"), ("arc", "Solve Arc"), ("flat", "Make Flat"),
                           ("findobj", "Find Object"), ("extract", "Extract")):
            b = QPushButton(label)
            b.setAutoDefault(False)
            b.clicked.connect(getattr(self, f"on_{key}"))
            col.addWidget(b)
            self.buttons[key] = b
        lay.addLayout(col)
        box = QGroupBox("Post-processing (not in the IDL window)")
        h = QHBoxLayout(box)
        for key, label in (("combine", "Combine"), ("telluric", "Telluric")):
            b = QPushButton(label)
            b.setAutoDefault(False)
            b.clicked.connect(getattr(self, f"on_{key}"))
            h.addWidget(b)
            self.buttons[key] = b
        lay.addWidget(box)
        self.console = LogConsole(welcome="FIREHOSE low-dispersion")
        lay.addWidget(self.console, 1)
        self.setCentralWidget(central)
        sb = QStatusBar()
        self.status = QLabel("")
        sb.addWidget(self.status, 1)
        self.cancel_bt = QPushButton("Cancel")
        self.cancel_bt.setEnabled(False)
        self.cancel_bt.clicked.connect(self.jobs.cancel)
        sb.addPermanentWidget(self.cancel_bt)
        self.setStatusBar(sb)

    # ------------------------------------------------------------------ helpers
    def setup(self) -> P.LDSetup:
        f = {k: e.text().strip() for k, e in self.fields.items()}
        return P.LDSetup(rawdir=f["raw"], reduxdir=f["redux"], object=os.path.basename(f["object"]),
                         sky=os.path.basename(f["sky"]), arc=os.path.basename(f["arc"]),
                         blueflats=[os.path.basename(x) for x in P.split_list(f["bflat"])],
                         redflats=[os.path.basename(x) for x in P.split_list(f["rflat"])])

    def _browse(self, key: str, kind: str) -> None:
        start = self.fields["raw"].text() or os.getcwd()
        if kind == "dir":
            path = QFileDialog.getExistingDirectory(self, "Directory", self.fields[key].text() or os.getcwd())
            if path:
                self.fields[key].setText(path.rstrip("/") + "/")
        elif kind == "raws":
            paths, _ = QFileDialog.getOpenFileNames(self, "Flat files", start, "FITS (*.fits *.fits.gz)")
            if paths:
                self.fields[key].setText(", ".join(os.path.basename(p) for p in paths))
        else:
            path, _ = QFileDialog.getOpenFileName(self, "File", start, "FITS (*.fits *.fits.gz)")
            if path:
                self.fields[key].setText(os.path.basename(path))

    def _info(self, title: str, text: str) -> None:
        box = QMessageBox(QMessageBox.Icon.NoIcon, title, text, QMessageBox.StandardButton.Close, self)
        box.setModal(False)
        box.show()

    def say(self, msg: str) -> None:
        log.info(msg)
        self.status.setText(msg)

    def _busy(self, busy: bool) -> None:
        self.cancel_bt.setEnabled(busy)
        for b in self.buttons.values():
            b.setEnabled(not busy)

    def run_job(self, name: str, fn: Callable, on_success: Callable | None = None) -> Job | None:
        if self.jobs.busy:
            self.say(f"FIREHOSE is busy ({self.jobs.current.name}); wait for it or cancel it.")
            return None
        job = Job(name, lambda token: fn(), parent=self)
        job.succeeded.connect(lambda res, t: (self.say(f"{name}: done ({t:.1f} s)"),
                                              on_success(res) if on_success else None))
        job.failed.connect(lambda msg, tb, t: (log.debug(tb), self.say(f"{name}: ERROR! {msg}")))
        job.cancelled.connect(lambda t: self.say(f"{name}: cancelled"))
        self.say(f"{name}: running...")
        self.jobs.start(job)
        return job

    def _show(self, image, title: str, limits=None, regions: str | None = None) -> None:
        if self.display is None or not self.display.available():
            return
        try:
            self.display.show_image(image, title=title, limits=limits, mode="zscale")
            if regions:
                self.display.regions(regions)
        except Exception as e:                            # noqa: BLE001 - display problems never stop a reduction
            log.warning("display: %s", e)

    # ------------------------------------------------------------------ buttons
    def on_prefs(self) -> None:
        LDPrefsDialog(self.prefs, self).exec()

    def on_trace(self) -> None:
        s = self.setup()

        def done(res):
            tset, mask, path = res
            self.say(f"Trace Slit: wrote {path}")
            self._show(mask.astype(np.float32), "Trace Slit: slit mask", limits=(-1.0, 2.0))
        self.run_job("Trace Slit", lambda: P.trace_slit(s), done)

    def on_arc(self) -> None:
        s, p = self.setup(), self.prefs
        identify = None
        if p.arcmode == 1:
            from firehose_pyro.gui.arc_identify import identify_callback
            dlg_cb = identify_callback(self)
            identify = lambda *a: self.bridge.call(dlg_cb, *a)     # noqa: E731  (dialog on the GUI thread)

        def done(sol):
            self.say(f"Solve Arc: {sol.fit.gdpt.size} lines, rms {sol.fit.fitstr.rms:.2f} A -> {s.arcfile()}")
        self.run_job("Solve Arc", lambda: P.solve_arc(s, p, identify=identify), done)

    def on_flat(self) -> None:
        s, p = self.setup(), self.prefs

        def done(res):
            flat, info = res
            self.say(f"Make Flat: wrote {s.pixflatfile()}" + ("  (blue/red swapped)" if info.get("swapped") else ""))
            if p.flatmode == 1:
                self._show(flat, "Make Flat: pixel flat", limits=(0.9, 1.1))
        self.run_job("Make Flat", lambda: P.make_flat(s, p), done)

    def on_findobj(self) -> None:
        s, p = self.setup(), self.prefs
        if p.objmode >= 2:
            self.say("Find Object: hand-placed apertures are not available yet; using 'Inspect Results'.")

        def done(r):
            o = r.objstruct
            if o is None or not len(o):
                self.say("Find Object: WARNING, no object found")
                return
            self.say(f"Find Object: object at x = {float(np.median(o['XPOS'][0])):.1f} -> {s.finalfile()}")
            if p.objmode >= 1:
                from firehose_pyro.gui.display import trace_regions
                self._show(r.sciimg - r.skyimage, "Find Object: sky-subtracted frame", limits=(-70.0, 70.0),
                           regions=trace_regions(np.atleast_2d(np.asarray(o["XPOS"], dtype=float))))
        self.run_job("Find Object", lambda: P.find_object(s, p), done)

    def on_extract(self) -> None:
        s, p = self.setup(), self.prefs

        def done(r):
            sp = r.spec
            self.say(f"Extract: wrote {s.spexfile()}")
            from firehose_pyro.gui.spec_viewer import open_spectrum
            iv = sp["IVAR_OPT"]
            err = np.where(iv > 0, 1.0 / np.sqrt(np.where(iv > 0, iv, 1.0)), 0.0)
            self._viewer = open_spectrum((sp["WAVE_OPT"], sp["FLUX_OPT"], err), title=f"Extract: {s.object}",
                                         parent=self)
        self.run_job("Extract", lambda: P.extract(s, p), done)

    def on_combine(self) -> None:
        s = self.setup()
        paths, _ = QFileDialog.getOpenFileNames(self, "Exposures to combine (Final/F_####.fits)",
                                                os.path.join(s.reduxdir, "Final"), "FITS (*.fits *.fits.gz)")
        if not paths:
            return
        from astropy.io import fits
        name = str(fits.getheader(paths[0]).get("OBJECT", "object")).replace(" ", "")
        out = os.path.join(s.reduxdir, "Object", f"coadd_{name}.fits")
        self.run_job("Combine", lambda: P.combine(paths, out),
                     lambda c: self.say(f"Combine: {len(paths)} exposures -> {out}  (scales "
                                        f"{np.round(c.comb.ymult, 3).tolist()})"))

    def on_telluric(self) -> None:
        s, p = self.setup(), self.prefs
        dlg = TelluricDialog(s.reduxdir, p, self)
        if not dlg.exec():
            return
        std, obj = dlg.std.text().strip(), dlg.obj.text().strip()
        if not std or not obj:
            self.say("Telluric: give both spectra")
            return
        base = os.path.join(s.reduxdir, "Final", dlg.outname.text().strip() or "telluric")
        bmag, vmag, shift = dlg.bmag.value(), dlg.vmag.value(), dlg.shift.value()

        def done(res):
            r, files = res
            self.say("Telluric: wrote " + ", ".join(os.path.basename(f) for f in files))
            from firehose_pyro.gui.spec_viewer import open_spectrum
            w, f, e = r.corspec
            self._viewer = open_spectrum((w * 1e4, f, e), title=os.path.basename(base), parent=self)
        self.run_job("Telluric", lambda: P.telluric(std, obj, base, bmag, vmag, p, shift=shift), done)

    def closeEvent(self, event) -> None:          # noqa: N802 - Qt API
        if self.jobs.busy:
            self.jobs.cancel()
            self.jobs.wait(5000)
        remove_handler(self.handler)
        super().closeEvent(event)


def main(argv: list[str] | None = None) -> int:
    """``firehose-ld``: open the low-dispersion window."""
    import argparse
    import sys

    from PyQt6.QtWidgets import QApplication

    from firehose_pyro.gui.display import make_display
    ap = argparse.ArgumentParser(prog="firehose-ld", description="FIREHOSE low-dispersion (prism) GUI.")
    ap.add_argument("--raw", help="raw data directory (default ../Raw/ if it exists)")
    ap.add_argument("--redux", help="reduction directory (default: the current directory)")
    ap.add_argument("--display", choices=("auto", "ds9", "none"), default="auto")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    app = QApplication.instance() or QApplication(sys.argv[:1])
    win = LDWindow(rawdir=args.raw and os.path.abspath(args.raw).rstrip("/") + "/",
                   reduxdir=args.redux and os.path.abspath(args.redux).rstrip("/") + "/",
                   display=make_display(args.display))
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
