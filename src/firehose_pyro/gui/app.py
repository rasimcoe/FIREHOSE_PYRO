"""``firehose``: launch the FIREHOSE GUI (port of IDL ``firehose``, ``firehose.pro``).

Example::

    cd ~/DATA/FIRE/myrun/redux && firehose            # Raw dir defaults to ../Raw/ as in IDL
    firehose --raw ../Raw --redux . --struct firestrct.fits --idl2019 --display ds9

Port options that the IDL preferences dialog doesn't have (``oh_from_struct``, ``archive_shift``,
...) come from ``--idl2019`` and/or ``--prefs prefs.toml`` (same keys as ``firehose-run``); the
dialog then sets the IDL preferences on top of them.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

from firehose_pyro import __version__


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="firehose", description="FIREHOSE GUI (FIRE echelle reduction).")
    p.add_argument("--raw", help="raw data directory (default: ../Raw/ if it exists, else the current directory)")
    p.add_argument("--redux", help="reduction directory (default: the current directory)")
    p.add_argument("--struct", default="firestrct.fits", help="structure file name (default firestrct.fits)")
    p.add_argument("--load", action="store_true", help="load the structure file at start-up")
    p.add_argument("--prefs", help="TOML file of pipeline preferences (keys of PipelinePrefs)")
    p.add_argument("--idl2019", action="store_true", help="port options that reproduce the Jan 2019 IDL reduction")
    p.add_argument("--display", choices=("auto", "ds9", "none"), default="auto",
                   help="image display: ds9 via XPA, none (headless), or auto (ds9 if ds9 and the XPA tools are "
                        "found)")
    p.add_argument("--ds9", help="ds9 executable (default: $FIREHOSE_DS9, PATH, SAOImageDS9.app)")
    p.add_argument("--xpa-dir", help="directory of xpaset/xpaget/xpaaccess (default: $FIREHOSE_XPA_DIR, PATH, "
                                     "the Python environment, Homebrew/conda)")
    p.add_argument("--debug", action="store_true", help="debug logging in the terminal")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.WARNING,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    from PyQt6.QtWidgets import QApplication

    from firehose_pyro.echelle.pipeline import PipelinePrefs
    from firehose_pyro.gui.display import make_display
    from firehose_pyro.gui.main_window import FirehoseWindow

    base = PipelinePrefs.idl2019() if args.idl2019 else PipelinePrefs()
    if args.prefs:
        base = PipelinePrefs.from_toml(args.prefs, base=base)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("FIREHOSE")
    redux = args.redux and os.path.abspath(args.redux).rstrip("/") + "/"
    raw = args.raw and os.path.abspath(args.raw).rstrip("/") + "/"
    win = FirehoseWindow(rawdir=raw, reduxdir=redux, display=make_display(args.display, xpa_dir=args.xpa_dir, ds9=args.ds9), base_prefs=base,
                         strctname=args.struct)
    if args.load:
        win.on_load_struct()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
