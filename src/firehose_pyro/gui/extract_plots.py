"""Live extraction plots (PUNCHLIST F1): the plot windows IDL FIREHOSE showed while extracting.

IDL drew, for every object and order, the stacked spatial profile with its binned median and
Gaussian fit titled "FWHM = x arcsec" (``Extract/fire_echextobj.pro`` ~l.457), the FWHM-vs-order
fit (~l.553), and the ``fire_gprofile`` profile-fit plots. :class:`ExtractPlotWindow` shows the
same information in one non-blocking window that updates as the extraction proceeds:

* top left: the current order's normalised profile points, binned median and Gaussian fit;
* top right: FWHM (arcsec) vs order so far, with the adopted mean;
* bottom: the optimal-extraction profile of the current order, data vs model.

It is driven by :meth:`handle`, the ``plot(event, payload)`` hook of
:func:`firehose_pyro.echelle.extract.fire_echextobj` (called on the GUI thread).
"""
from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget

ARCSEC_PER_SLIT = 6.0     # IDL: FWHM title = c[2]*2.35*6 (slit fraction -> arcsec)


class ExtractPlotWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("FIREHOSE extraction")
        self.fig = Figure(figsize=(9, 6.5), dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        gs = self.fig.add_gridspec(2, 2)
        self.ax_prof = self.fig.add_subplot(gs[0, 0])
        self.ax_fwhm = self.fig.add_subplot(gs[0, 1])
        self.ax_obj = self.fig.add_subplot(gs[1, :])
        self.label = QLabel(" ")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(self.label)
        self.fwhm_pts: dict[int, float] = {}
        self.events = 0
        self.resize(900, 650)
        self._clear_fwhm()

    # ------------------------------------------------------------------ events
    def handle(self, event: str, payload: dict) -> None:
        self.events += 1
        if event == "profile":
            self.show_profile(payload)
        elif event == "fwhm":
            self.show_fwhm(payload)
        elif event == "objprofile":
            self.show_objprofile(payload)
        if not self.isVisible():
            self.show()
        self.canvas.draw_idle()

    def new_frame(self, title: str = "") -> None:
        """Start a new exposure: clear the FWHM panel."""
        self.fwhm_pts = {}
        self._clear_fwhm()
        if title:
            self.setWindowTitle(f"FIREHOSE extraction: {title}")

    def show_profile(self, p: dict) -> None:
        order = int(p["order"])
        if order == 31:                     # first order of a new object/exposure
            self.fwhm_pts = {}
        self.fwhm_pts[order] = float(p["fwhm_arcsec"])
        ax = self.ax_prof
        ax.clear()
        ax.plot(p["xx"], p["yy"], ",", color="0.35", alpha=0.6)
        ax.plot(p["xbin"], p["ybin"], color="tab:red", lw=2.5)
        ax.plot(p["xbin"], p["ybin"], "+", color="tab:green", ms=5)
        ax.plot(p["xbin"], p["gfit"], color="tab:blue", lw=1.2)
        top = float(np.nanmax(np.concatenate([p["ybin"], p["gfit"]]))) if np.size(p["ybin"]) else 1.0
        top = top if np.isfinite(top) and top > 0 else 1.0
        ax.set_ylim(-0.5 * top, 1.6 * top)      # IDL: fixed [-1, 1], which flattens faint profiles
        ax.set_xlim(-0.25, 0.25)
        ax.set_xlabel("slit position − object (slit fraction)")
        ax.set_title(f"Order {order}: FWHM = {p['fwhm_arcsec']:.2f} arcsec", fontsize=10)
        self._draw_fwhm()
        self.label.setText(f"Order {order}, object {p.get('object', 'a')}: S/N ≈ {p.get('s2n', float('nan')):.1f}, "
                           f"FWHM {p['fwhm_arcsec']:.2f}\"")

    def show_fwhm(self, p: dict) -> None:
        orders = np.asarray(p["orders"])
        fw = np.asarray(p["fwhm"]) * ARCSEC_PER_SLIT
        self.fwhm_pts = {int(o): float(f) for o, f in zip(orders, fw, strict=True) if f > 0}
        self._draw_fwhm(good=set(int(orders[i]) for i in np.asarray(p.get("good", []), dtype=int)),
                        measured=p.get("measured"), used=p.get("used"))

    def show_objprofile(self, p: dict) -> None:
        ax = self.ax_obj
        ax.clear()
        x, y = np.asarray(p["x"]), np.asarray(p["data"])
        ax.plot(x, y, ",", color="0.55", alpha=0.6, label="data / row flux")
        if x.size:
            edges = np.arange(np.floor(x.min()), np.ceil(x.max()) + 1)
            idx = np.digitize(x, edges)
            cen, med = [], []
            for k in range(1, edges.size):
                sel = idx == k
                if sel.sum() >= 5:
                    cen.append(edges[k - 1] + 0.5)
                    med.append(np.median(y[sel]))
            ax.plot(cen, med, "o-", color="tab:blue", ms=3, lw=1, label="binned median")
        ax.plot(p["x_model"], p["model"], color="tab:red", lw=1.5, label="profile model")
        top = float(np.nanmax(p["model"])) if np.size(p["model"]) else 1.0
        ax.set_ylim(-0.3 * top, 1.6 * top)
        ax.set_xlabel("column − trace (pix)")
        ax.set_title(f"Order {int(p['order'])}: optimal-extraction profile", fontsize=10)
        ax.legend(loc="upper right", fontsize=8)

    # ------------------------------------------------------------------ FWHM panel
    def _clear_fwhm(self) -> None:
        self.ax_fwhm.clear()
        self.ax_fwhm.set_xlim(10, 32)
        self.ax_fwhm.set_xlabel("order")
        self.ax_fwhm.set_ylabel("FWHM (arcsec)")

    def _draw_fwhm(self, good: set | None = None, measured=None, used=None) -> None:
        self._clear_fwhm()
        if not self.fwhm_pts:
            return
        o = np.array(sorted(self.fwhm_pts))
        f = np.array([self.fwhm_pts[k] for k in o])
        ax = self.ax_fwhm
        if good:
            g = np.isin(o, list(good))
            ax.plot(o[~g], f[~g], "o", mfc="none", color="0.5", label="S/N ≤ 3")
            ax.plot(o[g], f[g], "D", color="tab:cyan", label="used")
        else:
            ax.plot(o, f, "D", color="tab:cyan")
        if measured is not None:
            ax.axhline(measured * ARCSEC_PER_SLIT, color="tab:red", lw=1, label="mean")
        if used is not None and measured is not None and abs(used - measured) > 1e-6:
            ax.axhline(used * ARCSEC_PER_SLIT, color="tab:green", lw=1, ls="--", label="adopted")
        fin = f[np.isfinite(f) & (f > 0)]
        if fin.size:
            ax.set_ylim(0, min(max(2.0, 1.4 * np.percentile(fin, 90)), 6.0))
        if good or measured is not None:
            ax.legend(loc="upper right", fontsize=8)
