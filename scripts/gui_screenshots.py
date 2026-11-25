"""Render every tab and dialog of the FIREHOSE GUI to PNG files (for layout review).

    python scripts/gui_screenshots.py [OUTDIR] [--struct firestrct.fits] [--redux DIR] [--raw DIR]

Default structure: the golden ``jan19/redux/firestrct.fits`` (``$FIREHOSE_GOLDEN``). Runs with
whatever Qt platform is available (``QT_QPA_PLATFORM=offscreen`` for headless; the offscreen
platform draws with the Fusion style, the default platform draws with the native style).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main(argv=None) -> int:
    golden = os.environ.get("FIREHOSE_GOLDEN", os.path.expanduser("~/DATA/FIRE/jan19_pyro/golden"))
    redux0 = os.path.join(golden, "jan19", "redux")
    p = argparse.ArgumentParser()
    p.add_argument("outdir", nargs="?", default=os.path.expanduser("~/DATA/FIRE/jan19_pyro/work/gui/screenshots"))
    p.add_argument("--redux", default=redux0)
    p.add_argument("--raw", default=os.path.join(golden, "jan19", "raw"))
    p.add_argument("--struct", default="firestrct.fits")
    args = p.parse_args(argv)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv[:1])
    from firehose_pyro.gui.main_window import FirehoseWindow
    from firehose_pyro.gui.prefs_dialog import PrefsDialog
    from firehose_pyro.gui.strct_editor import PlayConsole, StructEditor

    style = app.style().name()
    win = FirehoseWindow(rawdir=args.raw.rstrip("/") + "/", reduxdir=args.redux.rstrip("/") + "/",
                         strctname=args.struct)
    win.on_load_struct()
    win.on_show_objids()
    win.resize(win.sizeHint())
    win.show()
    app.processEvents()
    for i in range(win.tabs.count()):
        win.tabs.setCurrentIndex(i)
        if win.tabs.tabText(i) == "Telluric" and win.w_telcor_targets.topLevelItemCount():
            top = win.w_telcor_targets.topLevelItem(0)
            win.w_telcor_targets.setCurrentItem(top.child(0) if top.childCount() else top)
        app.processEvents()
        name = out / f"main_{i + 1}_{win.tabs.tabText(i).lower()}.png"
        win.grab().save(str(name))
        print(name)
    dlgs = {"prefs": PrefsDialog(win.gui_prefs, win),
            "strct_editor": StructEditor(win.fs, rawpath=args.raw, parent=win),
            "play": PlayConsole(win.fs, win)}
    ed = dlgs["strct_editor"]
    ed.view.selectRow(2)
    dlgs["play"].run_line("len(firestrct), firestrct[0].object")
    for key, d in dlgs.items():
        d.show()
        app.processEvents()
        if key != "strct_editor":
            d.resize(d.sizeHint())
        app.processEvents()
        name = out / f"dialog_{key}.png"
        d.grab().save(str(name))
        print(name)
        d.close()
    ed.all_fields.setChecked(True)
    ed.show()
    app.processEvents()
    ed.grab().save(str(out / "dialog_strct_editor_allfields.png"))
    print(out / "dialog_strct_editor_allfields.png", f"(style: {style})")
    win.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
