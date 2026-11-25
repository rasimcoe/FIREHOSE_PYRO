"""Compare a pipeline reduction directory with the IDL one (``Final/``, ``Object/``, ``Arcs/``).

Per order (index ``q`` = order ``31 - q``) of one exposure:

* ``flux_ratio``: median of ``FX_ours / FX_idl`` over pixels where both variances are > 0
  and ``FX_idl`` is detected at > 3 sigma (falls back to all common pixels for faint orders);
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
        sel = det if det.sum() > 50 else np.ones_like(det)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = float(np.median(fa[g][sel] / fb[g][sel]))
        dz = np.abs(fa[g] - fb[g]) / sig
        sb = fb[g].sum()
        out.append(OrderStats(31 - q, int(g.sum()), ratio, float(fa[g].sum() / sb) if sb != 0 else np.nan,
                              float(np.median(dz)), float(np.percentile(dz, 95)), float(np.median(va[g] / vb[g]))))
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
    lines = [f"frame {frame}: order  n   flux_ratio  sum_ratio  dz50   dz95   var_ratio  dv50   dv95 (km/s)"]
    for s in stats:
        dv = "" if s.dv50 is None else f"{s.dv50:6.3f} {s.dv95:6.3f}"
        lines.append(f"         {s.order:5d} {s.n:5d} {s.flux_ratio:9.4f} {s.sum_ratio:9.4f} {s.dz50:6.3f} "
                     f"{s.dz95:6.3f} {s.var_ratio:9.4f}  {dv}")
    return "\n".join(lines)
