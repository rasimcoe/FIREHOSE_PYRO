"""Screenshots of the xtellcor Qt panels on the Jan 2019 golden data (offscreen).

Usage: python scripts/telluric_panel_screenshots.py OUTDIR [PAIR]

Drives every panel through the recovered 2019 kernel choice of PAIR (default 2030_2031;
``tests/data/telluric_jan19_kernel_choices.json``) and saves PNGs of each step to OUTDIR.
Needs FIREHOSE_GOLDEN (the golden bundle) and QT_QPA_PLATFORM=offscreen for headless runs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PyQt6.QtWidgets import QApplication

from firehose_pyro.gui.telluric_panels import (
    ChooseTelluricsDialog,
    FinishPanel,
    XconkernPanel,
    XfindshiftPanel,
    XscalelinesPanel,
    XtellcorPanel,
)
from firehose_pyro.validation.telluric_golden import redux_dir

ROOT = Path(__file__).resolve().parents[1]


def shot(widget, path: Path, size=None) -> None:
    if size:
        widget.resize(*size)
    widget.show()
    QApplication.processEvents()
    for c in widget.findChildren(type(getattr(widget, "canvas1", widget))):
        if hasattr(c, "draw"):
            c.draw()
    QApplication.processEvents()
    widget.grab().save(str(path))
    print("wrote", path)


def drive_xconkern(dlg: XconkernPanel, c: dict) -> None:
    dlg.key("n")
    for a, b in c["normreg"]:
        dlg.click("plot", a, 0)
        dlg.click("plot", b, 0)
    dlg.degree_dl.setCurrentIndex(c["degree"] - 1)
    dlg.fit_continuum()
    dlg.set_window(2)
    dlg.key("s")
    dlg.click("plot", c["linereg"][0], 0)
    dlg.click("plot", c["linereg"][1], 0)
    dlg.construct_kernel()


def main(outdir: str, pair: str = "2030_2031") -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    redux = redux_dir()
    kc = json.loads((ROOT / "tests/data/telluric_jan19_kernel_choices.json").read_text())[pair]
    ch = json.loads((ROOT / "tests/data/telluric_jan19_choices.json").read_text())[pair]
    info, frame = ch["info"], ch["xtellcor_frame"]
    shots = {}

    def driver(dlg):
        if isinstance(dlg, XconkernPanel):
            shot(dlg, out / "xconkern_spectrum_empty.png", (900, 760))
            dlg.key("n")
            for a, b in kc["normreg"]:
                dlg.click("plot", a, 0)
                dlg.click("plot", b, 0)
            dlg.degree_dl.setCurrentIndex(kc["degree"] - 1)
            dlg.fit_continuum()
            shot(dlg, out / "xconkern_spectrum_fit.png")
            dlg.set_window(2)
            dlg.key("s")
            dlg.click("plot", kc["linereg"][0], 0)
            dlg.click("plot", kc["linereg"][1], 0)
            dlg.construct_kernel()
            shot(dlg, out / "xconkern_normalized_kernel.png")
            dlg.key("x")
            dlg.click("plot", 0.995, 0)
            dlg.click("plot", 1.015, 0)
            shot(dlg, out / "xconkern_zoomed.png")
            dlg.accept()
            return True
        if isinstance(dlg, XscalelinesPanel):
            dlg.update_order(int(np.flatnonzero(dlg.std.orders == 26)[0]))
            dlg.set_vshift(info["vshift"])
            shot(dlg, out / "xscalelines_order26_telluric.png", (900, 760))
            dlg.update_order(int(np.flatnonzero(dlg.std.orders == 18)[0]))
            shot(dlg, out / "xscalelines_order18_telluric.png")
            dlg.set_spectype("Object")
            shot(dlg, out / "xscalelines_order18_object.png")
            dlg.set_spectype("Telluric")
            dlg.accept()
            return True
        if isinstance(dlg, XfindshiftPanel):
            dlg.set_order(int(np.flatnonzero(dlg.obj.orders == 23)[0]))
            shot(dlg, out / "xfindshift_order23.png", (900, 760))
            dlg.auto_find()
            shot(dlg, out / "xfindshift_order23_autofind.png")
            dlg.shifts[:] = [0.0 if v is None else v for v in ch["frames"][frame]["shifts"]]
            dlg.accept()
            return True
        shots[type(dlg).__name__] = dlg
        return dlg.exec()

    obj_path = redux / "Object" / frame
    std_path = redux / "Object" / f"Obj_{pair}.fits"
    p = XtellcorPanel(std_path, obj_path, info["bmag"], info["vmag"], name="screenshot", outname=f"Tel_{pair}")
    p.dialog_driver = driver
    shot(p, out / "xtellcor_main_loaded.png")
    p.construct_kernel()
    p.scale_lines()
    p.construct_tellspec()
    p.get_shift()
    shot(p, out / "xtellcor_main_after_shift.png")

    tel = redux / "Object" / f"Tel_{pair}_tellspec.fits"
    other = sorted(f for f in ch["frames"] if f != frame)[0]
    f = FinishPanel(tel, redux / "Object" / other, name="screenshot")
    shot(f, out / "xtellcor_finish.png")
    x = XfindshiftPanel(f.obj, f.tel.spec, f.shifts, 8, tel_index=f.tel_index, title="fire_xfindshift (finish)")
    shot(x, out / "xfindshift_finish_order23.png", (900, 760))

    c = ChooseTelluricsDialog([redux / "Object" / f"Obj_{n}.fits" for n in pair.split("_")])
    shot(c, out / "choose_tellurics.png")
    app.processEvents()


if __name__ == "__main__":
    main(*sys.argv[1:])
