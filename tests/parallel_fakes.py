"""Fake pipeline stages for the parallel-run tests (no real data).

Same fakes as the ``env`` fixture of ``test_pipeline.py``, but importable by Ray workers
(``worker_process_setup_hook='parallel_fakes.install'``), and every product write is logged to
``<redux>/calls.log`` so that tests can see what all processes did.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from astropy.io import fits

from firehose_pyro.io.firestrct import FireRecord
from firehose_pyro.io.naming import Product, product_filename

ON_EXTRACT = None        # optional hook(kw) called by the fake extraction (in-process tests)


def _log(redux: Path, line: str) -> None:
    with open(Path(redux) / "calls.log", "a") as f:
        f.write(line + "\n")


def calls(redux: Path) -> list[str]:
    p = Path(redux) / "calls.log"
    return p.read_text().splitlines() if p.exists() else []


def _raw(path, lamp=""):
    h = fits.Header()
    h["LAMP"] = lamp
    fits.PrimaryHDU(np.zeros((2, 2), np.float32), header=h).writeto(path, overwrite=True)


def sci(n, obj="QSO", oh=1, arcs="0010", tfiles="0020;0021", tarcs="0022", **kw) -> FireRecord:
    d = dict(fitsfile=f"fire_{n:04d}.fits", exptype="SCIENCE", object=obj, exptime=1800.0, oh_cal=oh,
             arcs=arcs, flats="0001;0002", illums="0003", tfiles=tfiles, tarcs=tarcs, tellname="HD1",
             pixflatfile="Flat/Pixflat_0001to0002.fits", illumflatfile="Flat/Illumflat_0.60_0003.fits",
             orderfile="Flat/Orders_0001.fits", ordr_str_file="Flat/OStr_fire_0001.fits", obj_id=1)
    return FireRecord(**{**d, **kw})


def make_dirs(tmp: Path) -> SimpleNamespace:
    raw, red = tmp / "raw", tmp / "redux"
    raw.mkdir(parents=True)
    (red / "Flat").mkdir(parents=True)
    for n in (30, 31, 32, 33, 20, 21, 23, 40):
        _raw(raw / f"fire_{n:04d}.fits")
    for n in (10, 22, 24):
        _raw(raw / f"fire_{n:04d}.fits", lamp="ThAr")
    for f in ("Pixflat_0001to0002.fits", "Illumflat_0.60_0003.fits", "Orders_0001.fits"):
        fits.PrimaryHDU(np.ones((2, 2), np.float32)).writeto(red / "Flat" / f)
    return SimpleNamespace(raw=raw, red=red)


# ------------------------------------------------------------------ fake stages
def fake_read_orders(path):
    return np.zeros((2, 2), np.int16), SimpleNamespace(left="L", right="R")


def fake_proc(path, pixflat=None, illumflat=None, maskbadpix=False, fix_gain=False):
    return SimpleNamespace(flux=np.ones((2, 2)), ivar=np.ones((2, 2)), hdr=fits.Header())


def fake_makescipix(a, s, arc2=None, thar=False, chk=None, fix_wpix2image_bug=True, fix_global_ncoeff=True):
    return SimpleNamespace(piximg=np.zeros((2, 2)))


def fake_skymodel(*a, **k):
    return np.zeros((2, 2))


def fake_findobj(img, ivar, wave, tset, std=False, **kw):
    return SimpleNamespace(objstr="objstr", box_rad=None, prof_img=None)


def fake_ext(*a, std=False, **kw):
    if ON_EXTRACT is not None:
        ON_EXTRACT(kw)
    op = kw.get("order_progress")
    sleep = float(os.environ.get("FIREHOSE_FAKE_EXT_SLEEP", "0"))
    for k in range(4):
        if op is not None:
            op(k, 4)
        if sleep:
            time.sleep(sleep)
    if op is not None:
        op(4, 4)
    return SimpleNamespace(std=std)


def fake_write_obj(ext, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("obj")
    _log(path.parent.parent, f"obj {path.name} pid={os.getpid()}")


def fake_write_final(ext, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gz = path.with_name(path.name + ".gz")
    gz.write_text("final")
    return gz


def fake_run_arc(job, slits, omask, outdir, chk=None, fix_idl_bugs=True):
    (outdir / "Arcs").mkdir(exist_ok=True)
    img = outdir / product_filename(Product.ARCIMG, [job.arcraw])
    fits.PrimaryHDU(np.full((2, 2), 4.0)).writeto(img, overwrite=True)
    arcf = outdir / product_filename(Product.ARC, [job.arcraw])
    arcf.write_text("arc")
    tw = os.path.basename(job.tweak_with) if job.tweak_with else "-"
    _log(outdir, f"arc {job.name} {job.lamp} {tw}")
    return SimpleNamespace(arcimg=img, arcfits=arcf)


def install(setter=setattr) -> None:
    """Patch the pipeline stages (``setter``: ``setattr`` in a Ray worker, ``monkeypatch.setattr`` in tests)."""
    from firehose_pyro.echelle import pipeline as P
    setter(P, "read_orders", fake_read_orders)
    setter(P, "proc", fake_proc)
    setter(P.T, "makescipix", fake_makescipix)
    setter(P.S, "fire_skymodel", fake_skymodel)
    setter(P.FO, "fire_findobj", fake_findobj)
    setter(P.X, "fire_echextobj", fake_ext)
    setter(P.X, "write_obj", fake_write_obj)
    setter(P.X, "write_final", fake_write_final)
    setter(P.C, "run_arc", fake_run_arc)
    setter(P.NOD, "nod_candidates", fake_nod_candidates)


def fake_nod_candidates(fs, rec, honor_use=True):
    """No nod partners (nod subtraction itself is tested in test_nod.py)."""
    return []
