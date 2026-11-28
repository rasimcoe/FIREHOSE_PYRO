"""Command-line runner: ``firehose-run`` (headless ``fire_pipe``).

Example (Jan 2019 night 3, from raw frames, calibrations included)::

    firehose-run firestrct.fits --raw ~/DATA/FIRE/jan19/Raw --redux work/night3 \\
        --frames 3023-3055 --calibrate --tilt-arc 3002 --idl2019

Equivalent to pressing "Run pipeline" in the IDL GUI's Spectra tab, with the preferences of
``fire_pipe_setprefs`` given as options or in a TOML file (``--prefs``; keys are the
:class:`~firehose_pyro.echelle.pipeline.PipelinePrefs` fields, top level or a ``[pipeline]``
table). Order of precedence: defaults < ``--idl2019`` < ``--prefs`` < explicit options.

``--parallel`` reduces the science frames as Ray tasks (``--workers N`` at once; ``--ray-address
auto`` joins a running Ray cluster, e.g. under Slurm: docs/SLURM.md); without Ray it runs serially.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from firehose_pyro import __version__


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="firehose-run", description="Reduce FIRE echelle data (port of fire_pipe).")
    p.add_argument("firestrct", help="FireStruct file (firestrct.fits, as written by the IDL GUI or firehose_pyro)")
    p.add_argument("--raw", help="directory of the raw fire_NNNN.fits frames (default: RAWPATH in the struct)")
    p.add_argument("--redux", required=True, help="reduction directory (Flat/, Arcs/, Final/, Object/ go here)")
    sel = p.add_mutually_exclusive_group()
    sel.add_argument("--targets", nargs="+", metavar="OBJ", help="object names to reduce (default: all science)")
    sel.add_argument("--frames", nargs="+", metavar="N",
                     help="science frame numbers to reduce; ranges like 3023-3055 allowed")
    p.add_argument("--calibrate", action="store_true",
                   help="build missing Orders/Pixflat/Illumflat products first (calibrate_night)")
    p.add_argument("--tilt-arc", help="slit-tilt (ThAr) frame for --calibrate, e.g. 3002 (not recorded in the struct)")
    p.add_argument("--trace-flat", help="trace flat for --calibrate (default: number in the Orders_NNNN.fits name)")
    p.add_argument("--clobber", action="store_true", help="redo wavelength solutions and extractions that exist")
    p.add_argument("--prefs", help="TOML file of pipeline preferences")
    p.add_argument("--idl2019", action="store_true",
                   help="settings that reproduce the Jan 2019 IDL reduction (OH_CAL from struct, archive shift auto, "
                        "tweak 0.8, order-11 offset 0.05, IDL helio, illumination flat on tellurics only)")
    p.add_argument("--bright", action="store_true", help="boxcar extraction for science frames (IDL extmode=1)")
    p.add_argument("--sep-sky", action="store_true", help="sky model from a matched SKY exposure (IDL skymode=1)")
    p.add_argument("--auto-match-skies", action="store_true",
                   help="with --sep-sky, match unmatched exposures to the nearest SKY frame in time")
    p.add_argument("--save-global-sky", action="store_true", help="also write Final/gsky####.fits.gz")
    p.add_argument("--nod-orders", nargs="+", metavar="ORD",
                   help="orders sky-subtracted with the nod partner (A-B) instead of the sky model "
                        "(default 11; 'none' = sky model everywhere, as IDL and --idl2019)")
    p.add_argument("--profile-from", nargs="+", metavar="ORD:SRC",
                   help="build the object profile of order ORD from order SRC's fitted profile (default 11:12; "
                        "'none' = every order fits its own, as IDL and --idl2019)")
    p.add_argument("--parallel", action="store_true",
                   help="reduce science frames in parallel with Ray (pip install 'firehose-pyro[ray]')")
    p.add_argument("--workers", type=int, metavar="N",
                   help="frames reduced at once with --parallel (default min(6, number of CPUs))")
    p.add_argument("--ray-address", metavar="ADDR",
                   help="with --parallel: join a running Ray cluster ('auto', e.g. under Slurm; default: start "
                        "a local Ray)")
    p.add_argument("--save-struct", help="write the updated FireStruct here after the run")
    p.add_argument("--log", help="also write the log to this file")
    p.add_argument("-q", "--quiet", action="store_true", help="warnings and errors only")
    p.add_argument("--debug", action="store_true", help="debug logging; re-raise errors instead of skipping")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def _setup_logging(args) -> None:
    level = logging.DEBUG if args.debug else logging.WARNING if args.quiet else logging.INFO
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if args.log:
        handlers.append(logging.FileHandler(args.log))
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", handlers=handlers,
                        force=True)
    if not args.debug:          # per-order chatter of the numerics
        for name in ("firehose_pyro.echelle.extract", "firehose_pyro.echelle.localsky",
                     "firehose_pyro.echelle.profile", "firehose_pyro.echelle.findobj"):
            logging.getLogger(name).setLevel(max(level, logging.WARNING))


def _frame_name(s: str) -> str:
    s = s.strip()
    return f"fire_{int(s):04d}.fits" if s.isdigit() else s


def main(argv: list[str] | None = None) -> int:
    from firehose_pyro.echelle.pipeline import (
        FirePipe,
        PipelinePrefs,
        ensure_calibrations,
        parse_nod_orders,
        parse_profile_from,
        select_frames,
    )
    from firehose_pyro.io.firestrct import read_firestrct

    args = build_parser().parse_args(argv)
    _setup_logging(args)
    log = logging.getLogger("firehose_pyro.cli")

    prefs = PipelinePrefs.idl2019() if args.idl2019 else PipelinePrefs()
    if args.prefs:
        prefs = PipelinePrefs.from_toml(args.prefs, base=prefs)
    over = {}
    if args.clobber:
        over["clobber"] = True
    if args.bright:
        over["bright"] = True
    if args.sep_sky:
        over["sep_sky_exp"] = True
    if args.auto_match_skies:
        over["auto_match_skies"] = True
    if args.save_global_sky:
        over["save_global_sky"] = True
    if args.nod_orders is not None:
        try:
            over["nod_orders"] = parse_nod_orders(" ".join(args.nod_orders))
        except ValueError as e:
            log.error("--nod-orders: %s", e)
            return 2
    if args.profile_from is not None:
        try:
            over["profile_from_order"] = parse_profile_from(" ".join(args.profile_from))
        except ValueError as e:
            log.error("--profile-from: %s", e)
            return 2
    if args.debug:
        over["raise_errors"] = True
    if args.parallel:
        over["parallel"] = True
    if args.workers is not None:
        if args.workers < 1:
            log.error("--workers must be at least 1")
            return 2
        over["nworkers"] = args.workers
    if args.ray_address:
        over["ray_address"] = args.ray_address
    prefs = prefs.replace(**over)

    fs = read_firestrct(args.firestrct)
    redux = Path(args.redux)
    redux.mkdir(parents=True, exist_ok=True)
    pipe = FirePipe(fs, redux, rawdir=args.raw, prefs=prefs, fitsname=args.save_struct)
    selection = select_frames(fs, args.targets, args.frames)
    indices = [i for _, idx in selection for i in idx]
    if not indices:
        log.error("no science frames selected")
        return 2
    log.info("firehose-run: %d science frame(s) of %d target(s); prefs: %s", len(indices), len(selection), prefs)
    if args.calibrate:
        try:
            ensure_calibrations(pipe, indices, tilt_arc=_frame_name(args.tilt_arc) if args.tilt_arc else None,
                                trace_flat=_frame_name(args.trace_flat) if args.trace_flat else None)
        except ValueError as e:
            log.error("calibration: %s", e)
            return 2
    else:
        from firehose_pyro.echelle.pipeline import calibration_sets
        for need in calibration_sets(pipe, indices):
            for m in need.missing(need_illum=prefs.apply_illumflat or prefs.apply_illumflat_telluric):
                log.warning("missing calibration %s (run with --calibrate to build it)", m)
    if prefs.parallel:
        from firehose_pyro.echelle.parallel import run_pipeline, shutdown_ray
        try:
            result = run_pipeline(pipe, targets=args.targets, frames=args.frames)
        finally:
            shutdown_ray()
    else:
        result = pipe.run(targets=args.targets, frames=args.frames)
    print(result.summary())
    if args.save_struct:
        fs.write(args.save_struct)
        log.info("FireStruct saved to %s", args.save_struct)
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
