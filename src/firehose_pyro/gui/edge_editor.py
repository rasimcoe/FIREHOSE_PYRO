"""Interactive slit-edge editing: replacement for ``fire_traceorders, /INTER`` (``Flat/fire_traceorders.pro``).

IDL showed the saw-tooth-filtered cut ``fsum`` (median of rows 1250..1260) with ``f_splot``
twice ("Edit Left-Hand Order Boundaries", then the right-hand ones); the user added and
removed seed points; the result was accepted only with exactly ``norders`` edges spaced by more
than ``min_order_diff = 40`` pixels, otherwise "Invalid input ... Try again (exit if no)?".

Here one dialog edits both sets (``trace.traceorders`` ``edit_edges`` callback):

* the plot of ``fsum`` with left seeds (green, at the positive saw-tooth peaks) and right seeds
  (red, negative peaks): left click adds a left edge, right click (or shift+click) a right edge,
  dragging a seed moves it, ctrl/cmd+click (or the ``d`` key over the plot) deletes the
  nearest seed; new seeds snap to the nearest extremum of ``fsum`` within 6 pixels unless
  "Snap" is off;
* the two lists of positions are editable text;
* with ds9: "Show in ds9" draws the trace image with the seeds as short vertical line regions
  at the reference row; the user may move/delete them or create new regions there, and "Read
  from ds9" takes every region's x position back (tagged seeds keep their side, new ones are
  classified by the sign of ``fsum``: > 0 left, < 0 right).

The validation and the "Try again?" question follow IDL; answering No returns the original
seeds (and the tracer raises if those were unusable, as IDL's ``RETURN, 0``).
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)

MIN_ORDER_DIFF = 40.0
NORDERS = 21


# ----------------------------------------------------------------- pure helpers
def snap(fsum: np.ndarray, x: float, side: str, radius: int = 6) -> float:
    """Nearest maximum (``left``) or minimum (``right``) of ``fsum`` within ``radius`` pixels of ``x``."""
    n = fsum.size
    lo, hi = max(int(round(x)) - radius, 0), min(int(round(x)) + radius, n - 1)
    if hi <= lo:
        return float(x)
    seg = fsum[lo:hi + 1]
    return float(lo + (np.argmax(seg) if side == "left" else np.argmin(seg)))


def classify(fsum: np.ndarray, x: float) -> str:
    """``'left'`` where the saw-tooth cut is positive (left edges), else ``'right'``."""
    i = int(np.clip(round(x), 0, fsum.size - 1))
    return "left" if fsum[i] >= 0 else "right"


def validate(xs: np.ndarray, norders: int = NORDERS, min_diff: float = MIN_ORDER_DIFF) -> str:
    """IDL checks: ``''`` if valid, else the ``dialog_message`` text."""
    xs = np.sort(np.asarray(xs, dtype=float))
    if xs.size != norders:
        return f"Invalid input ({xs.size} found, {norders} expected)!"
    d = np.diff(xs)
    if d.size and d.min() <= min_diff:
        return f"Invalid input (two orders only {d.min():.1f} pixels apart)!"
    return ""


def seeds_from_regions(regions, fsum: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Left/right seeds from ds9 regions (tag ``left``/``right`` or classified by ``fsum``)."""
    left, right = [], []
    for r in regions:
        if r.shape in ("text",) or set(r.tags) & {"order", "trace", "aperture", "label"}:
            continue
        x, _ = r.center()
        side = "left" if "left" in r.tags else ("right" if "right" in r.tags else classify(fsum, x))
        (left if side == "left" else right).append(x)
    return np.sort(np.array(left, dtype=float)), np.sort(np.array(right, dtype=float))


def parse_list(text: str) -> np.ndarray:
    vals = []
    for tok in text.replace(",", " ").split():
        try:
            vals.append(float(tok))
        except ValueError:
            continue
    return np.sort(np.array(vals, dtype=float))


def format_list(xs) -> str:
    return ", ".join(f"{x:.1f}" for x in np.sort(np.asarray(xs, dtype=float)))


# ----------------------------------------------------------------- dialog (Qt)
class EdgeEditDialog:  # factory wrapper so the module imports without Qt
    """See :func:`build_edge_dialog`."""

    @staticmethod
    def ask(fsum, xleft, xright, image=None, row=None, display=None, parent=None, norders: int = NORDERS):
        """Run the editor (GUI thread); returns ``(xleft, xright)`` (the input on cancel)."""
        while True:
            dlg = build_edge_dialog(fsum, xleft, xright, image, row, display, parent, norders)
            if not dlg.exec():
                return xleft, xright
            nl, nr = dlg.result_edges()
            msg = validate(nl, norders) or validate(nr, norders)
            if not msg:
                return nl, nr
            if not dlg.ask_retry(msg + "  Try again (exit if no)?"):
                return xleft, xright
            xleft, xright = nl, nr


def build_edge_dialog(fsum, xleft, xright, image=None, row=None, display=None, parent=None, norders=NORDERS):
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure
    from PyQt6 import QtWidgets as W

    from firehose_pyro.gui.display import seed_regions

    class _Dialog(W.QDialog):
        def __init__(self):
            super().__init__(parent)
            self.setWindowTitle("fire_traceorders: Edit Order Boundaries")
            self.fsum = np.asarray(fsum, dtype=float)
            self.left = np.sort(np.asarray([] if xleft is None else xleft, dtype=float))
            self.right = np.sort(np.asarray([] if xright is None else xright, dtype=float))
            self.orig = (self.left.copy(), self.right.copy())
            self.image, self.row, self.display = image, row, display
            self._drag = None
            lay = W.QVBoxLayout(self)
            info = W.QLabel("Left click: add left edge (green).  Right or shift click: add right edge (red).  Drag a "
                            "seed to move it.  Ctrl/Cmd click or 'd': delete the nearest seed.  "
                            f"{norders} of each, more than {MIN_ORDER_DIFF:.0f} pixels apart, are required.")
            info.setWordWrap(True)
            lay.addWidget(info)
            self.fig = Figure(figsize=(9, 3.5))
            self.canvas = FigureCanvasQTAgg(self.fig)
            self.ax = self.fig.add_subplot(111)
            self.canvas.mpl_connect("button_press_event", self._press)
            self.canvas.mpl_connect("button_release_event", self._release)
            self.canvas.mpl_connect("key_press_event", self._key)
            lay.addWidget(self.canvas, 1)
            form = W.QFormLayout()
            self.left_edit = W.QLineEdit()
            self.right_edit = W.QLineEdit()
            self.left_edit.editingFinished.connect(self._from_text)
            self.right_edit.editingFinished.connect(self._from_text)
            form.addRow("Left edges:", self.left_edit)
            form.addRow("Right edges:", self.right_edit)
            lay.addLayout(form)
            self.status = W.QLabel("")
            lay.addWidget(self.status)
            row_l = W.QHBoxLayout()
            self.snap_box = W.QCheckBox("Snap to peak")
            self.snap_box.setChecked(True)
            row_l.addWidget(self.snap_box)
            has_ds9 = bool(getattr(display, "interactive", False))
            self.b_show = W.QPushButton("Show in ds9")
            self.b_show.clicked.connect(self.show_in_ds9)
            self.b_read = W.QPushButton("Read from ds9")
            self.b_read.clicked.connect(self.read_from_ds9)
            self.b_reset = W.QPushButton("Reset")
            self.b_reset.clicked.connect(self.reset)
            for b in (self.b_show, self.b_read):
                b.setEnabled(has_ds9)
            for b in (self.b_show, self.b_read, self.b_reset):
                row_l.addWidget(b)
            row_l.addStretch(1)
            bb = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Ok | W.QDialogButtonBox.StandardButton.Cancel)
            bb.accepted.connect(self.accept)
            bb.rejected.connect(self.reject)
            row_l.addWidget(bb)
            lay.addLayout(row_l)
            self.resize(1000, 520)
            self.refresh()

        # ---------------------------------------------------------- state
        def result_edges(self):
            return np.sort(self.left), np.sort(self.right)

        def set_edges(self, left, right) -> None:
            self.left, self.right = np.sort(np.asarray(left, float)), np.sort(np.asarray(right, float))
            self.refresh()

        def reset(self) -> None:
            self.set_edges(*self.orig)

        def add(self, x: float, side: str) -> None:
            if self.snap_box.isChecked():
                x = snap(self.fsum, x, side)
            if side == "left":
                self.left = np.sort(np.r_[self.left, x])
            else:
                self.right = np.sort(np.r_[self.right, x])
            self.refresh()

        def nearest(self, x: float):
            best = None
            for side, arr in (("left", self.left), ("right", self.right)):
                if arr.size:
                    i = int(np.argmin(np.abs(arr - x)))
                    d = abs(arr[i] - x)
                    if best is None or d < best[2]:
                        best = (side, i, d)
            return best

        def delete_nearest(self, x: float) -> None:
            nb = self.nearest(x)
            if nb is None:
                return
            side, i, _ = nb
            if side == "left":
                self.left = np.delete(self.left, i)
            else:
                self.right = np.delete(self.right, i)
            self.refresh()

        def ask_retry(self, msg: str) -> bool:
            b = W.QMessageBox.question(self.parent(), "fire_traceorders", msg)
            return b == W.QMessageBox.StandardButton.Yes

        # ---------------------------------------------------------- events
        def _tol(self) -> float:
            x0, x1 = self.ax.get_xlim()
            return 0.008 * (x1 - x0)

        def _press(self, ev) -> None:
            if ev.inaxes is not self.ax or ev.xdata is None:
                return
            mods = (ev.key or "")
            if "control" in mods or "cmd" in mods or "super" in mods:
                self.delete_nearest(ev.xdata)
                return
            nb = self.nearest(ev.xdata)
            if nb is not None and nb[2] <= self._tol():
                self._drag = nb[:2]
                return
            side = "right" if (ev.button == 3 or "shift" in mods) else "left"
            self.add(ev.xdata, side)

        def _release(self, ev) -> None:
            if self._drag is None:
                return
            side, i = self._drag
            self._drag = None
            if ev.xdata is None:
                return
            arr = self.left if side == "left" else self.right
            arr[i] = snap(self.fsum, ev.xdata, side) if self.snap_box.isChecked() else ev.xdata
            self.refresh()

        def _key(self, ev) -> None:
            if ev.key == "d" and ev.xdata is not None:
                self.delete_nearest(ev.xdata)

        def _from_text(self) -> None:
            self.left, self.right = parse_list(self.left_edit.text()), parse_list(self.right_edit.text())
            self.refresh()

        # ---------------------------------------------------------- display
        def refresh(self) -> None:
            ax = self.ax
            ax.clear()
            x = np.arange(self.fsum.size)
            ax.plot(x, self.fsum, color="0.3", lw=0.8)
            fi = lambda xs: self.fsum[np.clip(np.round(xs).astype(int), 0, self.fsum.size - 1)]  # noqa: E731
            if self.left.size:
                ax.plot(self.left, fi(self.left), "^", color="tab:green", ms=7, label="left")
            if self.right.size:
                ax.plot(self.right, fi(self.right), "v", color="tab:red", ms=7, label="right")
            ax.set_xlim(100, self.fsum.size)
            ax.set_xlabel("column")
            ax.set_title("saw-tooth filtered cut (fsum)")
            self.fig.tight_layout()
            self.canvas.draw_idle()
            self.left_edit.setText(format_list(self.left))
            self.right_edit.setText(format_list(self.right))
            msg = validate(self.left, norders) or validate(self.right, norders)
            self.status.setText(f"{self.left.size} left, {self.right.size} right" + (f"  -  {msg}" if msg else
                                                                                       "  -  OK"))

        def show_in_ds9(self) -> None:
            r = self.row if self.row is not None else 1255.0
            if self.image is not None:
                self.display.show_image(self.image, title="fire_traceorders: edge seeds", mode="zscale")
            self.display.regions(seed_regions(self.left, self.right, r))
            self.display.set_mode("region")

        def read_from_ds9(self) -> None:
            regs = self.display.get_regions()
            left, right = seeds_from_regions(regs, self.fsum)
            self.set_edges(left, right)

    return _Dialog()


def make_edge_editor(display=None, parent=None, bridge=None, norders: int = NORDERS):
    """The ``edit_edges`` callable for ``trace.findslits``/``traceorders`` (worker thread ->
    :class:`EdgeEditDialog` on the GUI thread through ``bridge``)."""
    def edit_edges(fsum, xleft, xright, image=None, row=None):
        call = bridge.call if bridge is not None else (lambda fn, *a, **k: fn(*a, **k))
        return call(EdgeEditDialog.ask, fsum, xleft, xright, image, row, display, parent, norders)
    return edit_edges
