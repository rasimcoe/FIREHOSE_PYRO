"""Compare a pipeline reduction directory with the IDL one (``Final/``, ``Object/``, ``Arcs/``).

Per order (index ``q`` = order ``31 - q``) of one exposure:

* ``flux_ratio``: median of ``FX_ours / FX_idl`` over pixels where both variances are > 0
  and ``FX_idl`` is detected at > 3 sigma; NaN if fewer than 50 such pixels (faint orders,
  where a pixel ratio is noise: use ``dz50``/``dz95`` there); ``ndet`` is that pixel count;
* ``sum_ratio``: ``sum(FX_ours) / sum(FX_idl)`` over the common good pixels (robust for faint
  objects, where pixel ratios are noise);
* ``dz50``/``dz95``: median / 95th percentile of ``|FX_ours - FX_idl| / sigma_idl``;
* ``var_ratio``: median ``VAR_ours / VAR_idl``;
* ``dv50``/``dv95`` (km/s): ``|lambda_ours - lambda_idl| / lambda * c`` of the wavelength images
  (``Arcs/ArcImg``) inside the order (FSR mask); ``None`` if the image is missing.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits

from firehose_pyro.echelle import objstruct as OS
from firehose_pyro.io.firestrct import read_firestrct
from firehose_pyro.io.naming import fitnum

C_KMS = 299792.458
NORD = 21


@dataclass
class OrderStats:
    order: int
    n: int
    flux_ratio: float
    sum_ratio: float
    dz50: float
    dz95: float
    var_ratio: float
    dv50: float | None = None
    dv95: float | None = None
    ndet: int = 0


def _gz(p: Path) -> Path:
    return p if p.is_file() else Path(str(p) + ".gz")


def compare_obj(ours: str | Path, idl: str | Path) -> list[OrderStats]:
    a, _ = OS.read(ours)
    b, _ = OS.read(idl)
    out = []
    for q in range(NORD):
        fa, fb = a["FX"][q].astype(np.float64), b["FX"][q].astype(np.float64)
        va, vb = a["VAR"][q].astype(np.float64), b["VAR"][q].astype(np.float64)
        g = (va > 0) & (vb > 0)
        if g.sum() < 10:
            out.append(OrderStats(31 - q, int(g.sum()), np.nan, np.nan, np.nan, np.nan, np.nan))
            continue
        sig = np.sqrt(vb[g])
        det = np.abs(fb[g]) > 3 * sig
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = float(np.median(fa[g][det] / fb[g][det])) if det.sum() >= 50 else np.nan
        dz = np.abs(fa[g] - fb[g]) / sig
        sb = fb[g].sum()
        out.append(OrderStats(31 - q, int(g.sum()), ratio, float(fa[g].sum() / sb) if sb != 0 else np.nan,
                              float(np.median(dz)), float(np.percentile(dz, 95)), float(np.median(va[g] / vb[g])),
                              ndet=int(det.sum())))
    return out


def compare_waveimg(ours: str | Path, idl: str | Path, omask: np.ndarray) -> dict[int, tuple[float, float]]:
    wa = fits.getdata(_gz(Path(ours))).astype(np.float64)
    wb = fits.getdata(_gz(Path(idl))).astype(np.float64)
    out = {}
    for order in range(31, 10, -1):
        m = (omask == order) & (wb > 0) & (wa > 0)
        if not m.any():
            continue
        dv = np.abs(10.0 ** (wa[m] - wb[m]) - 1.0) * C_KMS
        out[order] = (float(np.median(dv)), float(np.percentile(dv, 95)))
    return out


def compare_exposure(ours_redux: str | Path, idl_redux: str | Path, frame: str, arc: str | None = None,
                     omask: np.ndarray | None = None) -> list[OrderStats]:
    """Per-order statistics for ``Object/Obj_<frame>.fits`` (+ ``Arcs/ArcImg<arc>``) of two reductions."""
    ours_redux, idl_redux = Path(ours_redux), Path(idl_redux)
    stats = compare_obj(ours_redux / "Object" / f"Obj_{frame}.fits", idl_redux / "Object" / f"Obj_{frame}.fits")
    if arc is not None and omask is not None:
        wa = ours_redux / "Arcs" / f"ArcImg{arc}.fits.gz"
        wb = idl_redux / "Arcs" / f"ArcImg{arc}.fits.gz"
        if wa.is_file() and wb.is_file():
            dv = compare_waveimg(wa, wb, omask)
            for s in stats:
                if s.order in dv:
                    s.dv50, s.dv95 = dv[s.order]
    return stats


def format_table(frame: str, stats: list[OrderStats]) -> str:
    lines = [f"frame {frame}: order  n  ndet flux_ratio sum_ratio  dz50   dz95   var_ratio  dv50   dv95 (km/s)"]
    for s in stats:
        dv = "" if s.dv50 is None else f"{s.dv50:6.3f} {s.dv95:6.3f}"
        lines.append(f"         {s.order:5d} {s.n:5d} {s.ndet:5d} {s.flux_ratio:9.4f} {s.sum_ratio:9.4f} {s.dz50:6.3f} "
                     f"{s.dz95:6.3f} {s.var_ratio:9.4f}  {dv}")
    return "\n".join(lines)


def arc_map(fs) -> dict[str, str]:
    """frame -> arc frame of its ArcImg (science: ARCIMGFITS; telluric: the science record's TARCIMG)."""
    out = {}
    for r in fs:
        if r.exptype.strip().upper() != "SCIENCE":
            continue
        out[fitnum(r.fitsfile)] = fitnum(r.arcimgfits.replace("ArcImg", "fire_")) if r.arcimgfits else fitnum(
            r.fitsfile)
        tarcs = r.get("tarcs", donotcalc=True)
        for t in r.get("tfiles", donotcalc=True):
            if tarcs:
                out.setdefault(fitnum(t), fitnum(tarcs[0]))
    return out


def report(ours: Path, idl: Path, frames=None) -> tuple[str, dict[str, list[OrderStats]]]:
    from firehose_pyro.echelle.pipeline import _frame_set
    from firehose_pyro.echelle.traceset import read_orders

    omask, _ = read_orders(idl / "Flat" / "Orders_3010.fits")
    fsfile = ours / "firestrct_out.fits"
    arcs = arc_map(read_firestrct(str(fsfile if fsfile.is_file() else idl / "firestrct.fits")))
    want = None if frames is None else _frame_set(frames)
    lines, allstats = [], {}
    for f in sorted((ours / "Object").glob("Obj_*.fits")):
        fr = f.stem.split("_")[1]
        if "_" in f.stem[4:] or (want is not None and int(fr) not in want):
            continue
        if not (idl / "Object" / f.name).is_file():
            continue
        st = compare_exposure(ours, idl, fr, arcs.get(fr, fr), omask)
        allstats[fr] = st
        lines.append(format_table(fr, st))
    lines.append("")
    lines.append("summary: frame  med|flux_ratio-1|  max|flux_ratio-1| (worst order)  med dz50  med dv50  "
                 "max dv95 (km/s)")
    for fr, st in allstats.items():
        r = np.array([abs(s.flux_ratio - 1) for s in st])
        k = int(np.nanargmax(r))
        dv50 = [s.dv50 for s in st if s.dv50 is not None]
        dv95 = [s.dv95 for s in st if s.dv95 is not None]
        lines.append(f"         {fr}  {np.nanmedian(r):10.4f}  {r[k]:10.4f} ({st[k].order:2d})  "
                     f"{np.nanmedian([s.dz50 for s in st]):8.3f}  "
                     f"{(np.median(dv50) if dv50 else np.nan):8.3f}  {(max(dv95) if dv95 else np.nan):8.3f}")
    return "\n".join(lines), allstats
