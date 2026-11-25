"""pySpextool half of ``telluric_pyspextool_xcheck.py``. Runs in a SEPARATE venv with pySpextool installed.

Usage: <pyspextool-venv>/bin/python scripts/_pyspextool_side.py in.npz out.npz

Reads the arrays written by the FIREHOSE side (no FIRE/SpeX instrument layer is used) and calls
pySpextool's array-level telluric functions (``pyspextool.telluric.core``):
``measure_linerv``, ``deconvolve_line``, ``estimate_ewscales``, ``make_telluric_spectrum``,
``find_shift``. Variants (all with the same normalised A0 V order, Vega model, magnitudes):

* ``V1``: FIREHOSE kernel (converted to standard pixels), FIREHOSE scale and velocity ->
  isolates pySpextool's model construction (per-pixel kernel resampling, true convolution,
  Gordon+23 extinction) from FIREHOSE ``telluric.pro`` + one dispersion per order;
* ``V2``: pySpextool ``deconvolve_line`` kernel and EW scale (FIREHOSE velocity);
* ``V3``: as V2 with pySpextool ``measure_linerv`` velocity;
* ``V4``: as V3 with ``estimate_ewscales`` per-line scale factors (pySpextool's automatic step).
"""
from __future__ import annotations

import logging
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

from pyspextool.telluric import core  # noqa: E402

C = 2.99792458e5


def main(inp: str, out: str) -> None:
    d = dict(np.load(inp, allow_pickle=True))
    wv = d["wvega"].astype(float)
    fv = d["fvega"].astype(float)
    fc = d["fcvega"].astype(float)
    fc2 = d["fc2vega"].astype(float)
    std_w, std_f, std_e = d["std_wave"], d["std_flux"], d["std_err"]
    norders = std_w.shape[0]
    j0 = int(d["kernel_index"])
    l0, l1 = d["linereg"]
    nflux = d["nflux"]
    w0 = std_w[j0].astype(float)
    B, V = float(d["bmag"]), float(d["vmag"])
    vsh_fh = float(d["vshift_fh"])
    res = {}
    # radial velocity
    z = (w0 > l0) & (w0 < l1)
    try:
        zm = (wv > l0) & (wv < l1)
        rv = core.measure_linerv(w0[z], nflux[z], wv[zm], (fv / fc)[zm], peak_method="fit")
        rv_ps = float(rv["rv"]) if isinstance(rv, dict) else float(np.ravel(rv)[0])
    except Exception as exc:  # pragma: no cover - diagnostic
        print("measure_linerv failed:", exc)
        rv_ps = np.nan
    res["rv_ps"] = rv_ps
    # kernel (pySpextool deconvolution, model shifted by the FIREHOSE velocity)
    dk = core.deconvolve_line(w0, nflux, wv * (1 + vsh_fh / C), fv / fc, np.array([l0, l1]))
    kern_ps = np.asarray(dk["kernel"], dtype=float)
    if kern_ps.size % 2 == 0:
        kern_ps = np.append(kern_ps, 0.0)
    res["kernel_ps"] = kern_ps
    res["ew_scale_ps"] = float(dk["ew_scale"])
    res["maxdev_ps"] = float(dk["max_deviation"])
    res["rmsdev_ps"] = float(dk["rms_deviation"])
    kern_fh = d["kernel_fh_pix"].astype(float)
    s_fh = float(d["scale_fh"])

    def tell(kernel, rv, cp, cv):
        T = np.zeros_like(std_w, dtype=float)
        M = np.zeros_like(std_w, dtype=float)
        for j in range(norders):
            w = std_w[j].astype(float)
            t, _, m, _ = core.make_telluric_spectrum(
                w, std_f[j].astype(float), std_e[j].astype(float), float(rv), V, B, wv, fv, fc, fc2,
                kernel, 0.0, cp[j], cv[j], j)
            T[j], M[j] = t, m
        return T, M

    const = lambda s: ([np.array([std_w[j].min(), std_w[j].max()]) for j in range(norders)],  # noqa: E731
                       [np.array([s, s]) for _ in range(norders)])
    cp, cv = const(s_fh)
    res["T_V1"], res["M_V1"] = tell(kern_fh, vsh_fh, cp, cv)
    cp, cv = const(res["ew_scale_ps"])
    res["T_V2"], res["M_V2"] = tell(kern_ps, vsh_fh, cp, cv)
    rv3 = rv_ps if np.isfinite(rv_ps) else vsh_fh
    res["T_V3"], res["M_V3"] = tell(kern_ps, rv3, cp, cv)
    # automatic EW scales per order (lines inside the order)
    hl = d["hlines"].astype(float)
    cps, cvs, scales_out = [], [], []
    for j in range(norders):
        w = std_w[j].astype(float)
        lines = hl[(hl > w.min()) & (hl < w.max())]
        atm = np.interp(w, d["awave"], d["atrans"])
        if lines.size == 0:
            cps.append(np.array([w.min(), w.max()]))
            cvs.append(np.array([res["ew_scale_ps"]] * 2))
            scales_out.append([])
            continue
        try:
            good = np.isfinite(std_f[j]) & (std_f[j] > 0)
            ff = np.where(good, std_f[j], np.nan).astype(float)
            ff = np.interp(np.arange(w.size), np.flatnonzero(good), ff[good])
            _, _, sc = core.estimate_ewscales(w, ff, float(rv3), V, B, wv, fv, fc, fc2, kern_ps, 0.0,
                                              float(res["ew_scale_ps"]), lines, atm, 3)
            pts = np.concatenate([[w.min()], lines, [w.max()]])
            vals = np.concatenate([[res["ew_scale_ps"]], sc, [res["ew_scale_ps"]]])
        except Exception as exc:  # pragma: no cover - diagnostic
            print("estimate_ewscales failed order", j, exc)
            pts, vals, sc = np.array([w.min(), w.max()]), np.array([res["ew_scale_ps"]] * 2), []
        cps.append(pts)
        cvs.append(vals)
        scales_out.append(list(np.ravel(sc)))
    res["T_V4"], res["M_V4"] = tell(kern_ps, rv3, cps, cvs)
    res["ewscales_V4"] = np.array([np.array(s, dtype=float) for s in scales_out], dtype=object)
    # shifts on the science frame with FIREHOSE's telluric spectrum and the allshift windows
    obj_w, obj_f, tint = d["obj_wave"], d["obj_flux"], d["tel_on_obj"]
    sh = np.zeros(obj_w.shape[0])
    for j, (a, b) in enumerate(d["windows"]):
        if a <= 0:
            continue
        sh[j] = core.find_shift(obj_w[j].astype(float), obj_f[j].astype(float), tint[j].astype(float), [a, b])
    res["shifts_ps"] = sh
    np.savez(out, **res)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
