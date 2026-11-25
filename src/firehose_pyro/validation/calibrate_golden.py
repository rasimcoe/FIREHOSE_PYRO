"""Compare the products of :func:`firehose_pyro.echelle.calibrate.calibrate_night` with an IDL reduction.

Each function returns per-order statistics, so the end-to-end numbers can be set against the
stage-isolated ones (``tests/test_golden_{trace,tilts,flat,wavecal}.py``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from firehose_pyro.echelle import wavecal as wc
from firehose_pyro.echelle.ordermask import ordermask
from firehose_pyro.echelle.traceset import OrderStruct, read_orders
from firehose_pyro.validation.wavecal_golden import velocity_stats


def ostr_stats(mine: str | Path, idl: str | Path) -> dict[int, tuple[float, float]]:
    """Per order: RMS (pix) of the unpadded traced left/right edges (``OStr`` LHEDG/RHEDG)."""
    a, b = OrderStruct.read(mine), OrderStruct.read(idl)
    out = {}
    for i, o in enumerate(b.order):
        out[int(o)] = (float(np.sqrt(np.mean((a.lhedg[i] - b.lhedg[i]) ** 2))),
                       float(np.sqrt(np.mean((a.rhedg[i] - b.rhedg[i]) ** 2))))
    return out


def orders_stats(mine: str | Path, idl: str | Path) -> dict:
    """Final (illumination-tweaked) ``Orders`` file: edge-offset and mask differences."""
    m_mask, m_ts = read_orders(mine)
    i_mask, i_ts = read_orders(idl)
    el, er = m_ts.edges()
    il, ir = i_ts.edges()
    d0 = np.abs(m_ts.coeff[:, :, 0] - i_ts.coeff[:, :, 0])
    return dict(max_const_diff=float(d0.max()), edge_rms_left=float(np.sqrt(np.mean((el - il) ** 2))),
                edge_rms_right=float(np.sqrt(np.mean((er - ir) ** 2))),
                mask_pixels_differ=int(np.count_nonzero(m_mask != i_mask)))


def piximg_stats(mine: np.ndarray, idl: np.ndarray, omask: np.ndarray) -> dict[int, tuple[float, float, float]]:
    """Per order: (median, p95 |d|, max |d|) of ``piximg`` differences (pixels with |d| < 1)."""
    diff = mine - idl
    out = {}
    for o in range(31, 10, -1):
        d = diff[(omask == o) & (np.abs(diff) < 1.0) & (idl != 0)]
        if d.size:
            out[o] = (float(np.median(d)), float(np.percentile(np.abs(d), 95)), float(np.abs(d).max()))
    return out


def flat_stats(mine: np.ndarray, idl: np.ndarray, omask: np.ndarray) -> dict[int, tuple[int, float, float, float]]:
    """Per order: (npix, median, p95, max) of ``|mine/idl - 1|``."""
    out = {}
    for o in np.unique(omask[omask > 0]):
        sel = omask == o
        r = np.abs(mine[sel].astype(np.float64) / idl[sel] - 1.0)
        out[int(o)] = (int(sel.sum()), float(np.median(r)), float(np.percentile(r, 95)), float(r.max()))
    return out


def arc_stats(mine_dir: str | Path, idl_redux: str | Path, name: str, orderfile: str | Path) -> dict:
    """``ArcImg`` velocity differences per order (km/s) and per-order line-set agreement with ``Arc_sol``."""
    mine_dir, idl_redux = Path(mine_dir), Path(idl_redux)
    _, slits = read_orders(orderfile)
    om = ordermask(slits)
    a = fits.getdata(mine_dir / "Arcs" / f"ArcImg{name}.fits.gz")
    b = fits.getdata(idl_redux / "Arcs" / f"ArcImg{name}.fits.gz")
    fp = (om > 0) & (b != 0)
    st = velocity_stats(np.where(fp, a, 0), np.where(fp, b, 0), om)
    sol = wc.read_arc_solution(mine_dir / "Arcs" / f"Arc_sol_{name}.fits")
    isol = wc.read_arc_solution(idl_redux / "Arcs" / f"Arc_sol_{name}.fits.idl")
    same = [bool(np.array_equal(sol.lines(i)[1], isol.lines(i)[1])) for i in range(21)]
    rms_kms = {int(o): float(isol.fits[31 - o].rms / 10 ** np.median(b[om == o]) * wc.C_KMS)
               for o in range(31, 10, -1) if np.any(om == o)}
    return dict(stats=st, same=same, idl_rms_kms=rms_kms)
