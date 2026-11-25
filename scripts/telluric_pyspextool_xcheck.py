"""Cross-check the FIREHOSE xtellcor port against pySpextool's telluric module.

Runs FIREHOSE (this package) and pySpextool (``ext/pyspextool``, BSD-3; separate venv because it
pins numpy<2) on the same FIRE A0 V and science spectra, then writes numbers and plots to
``~/DATA/FIRE/jan19_pyro/work/telluric/pyspextool_xcheck/``.

Usage::

    FIREHOSE_GOLDEN=... python scripts/telluric_pyspextool_xcheck.py --psvenv <venv> [--pair 2030_2031]

Inputs (IDL products, stage isolation): the combined A0 V ``Obj_<pair>.fits``, the science frame
that ``fire_xtellcor`` corrected first, B/V and the Vega velocity from ``Tel_<pair>_tellspec.fits``.
The kernel step needs GUI choices that the 2019 run did not record; both codes get the same
continuum-normalised kernel order (26) and line region (``--normreg``, ``--linereg``, ``--degree``).

Comparisons (each changes one ingredient; see ``_pyspextool_side.py``):

* kernel construction (FIREHOSE ``vegaconv`` vs pySpextool ``deconvolve_line``), velocity
  (``vegacorr`` vs ``measure_linerv``);
* model construction with the *same* kernel (FIREHOSE: one kernel per order, rescaled with the
  dispersion at pixel 1500, IDL CONVOL correlation on the Vega grid, CCM extinction; pySpextool:
  kernel in standard pixels resampled at every pixel, true convolution, Gordon+23 extinction);
* EW scales: FIREHOSE constant (what the 2019 user kept) vs pySpextool's fitted per-line scales;
* shifts: FIREHOSE "Auto-fit All Orders" (whole order: IDL ignores the windows) vs pySpextool
  ``find_shift`` on the windows.

Quality metric (model independent): the telluric spectrum should show no H I line, so for each
line we measure the residual in ``T / running-median(T)`` within +-1.5 resolution elements of the
line (mean |ratio-1|), and compare it with the same statistic at line-free positions.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from firehose_pyro.telluric import io as tio
from firehose_pyro.telluric import xtellcor as xt
from firehose_pyro.telluric._numerics import interpspec
from firehose_pyro.telluric.kernel import order_kernels, xconkern
from firehose_pyro.telluric.shift import ALLSHIFT_MAXWV, ALLSHIFT_MINWV, allshift
from firehose_pyro.telluric.vega import VDISP, load_atrans, load_hlines, load_vega
from firehose_pyro.validation.telluric_golden import redux_dir, tellspec_info

OUT = Path.home() / "DATA/FIRE/jan19_pyro/work/telluric/pyspextool_xcheck"
C = 2.99792458e5


def kernel_to_pixels(kernel_vega, disp):
    """FIREHOSE order kernel (Vega grid, centred) -> odd kernel on the standard's pixel grid."""
    n = kernel_vega.size
    xv = (np.arange(n) - n / 2.0) * VDISP / disp
    half = int(np.ceil(np.abs(xv).max()))
    xp = np.arange(-half, half + 1, dtype=float)
    k = np.interp(xp, xv, kernel_vega, left=0.0, right=0.0)
    return k / k.sum()


def line_residuals(T, wave, hlines, disp, fwhm_pix=8.0):
    """Mean |T/median_filter(T) - 1| around each H line and at line-free control points.

    Only positions where the (smoothed) model atmosphere transmits > 97% are used, so that real
    telluric structure does not dominate; what remains at the H lines is the stellar-line residual.
    """
    from scipy.ndimage import median_filter, uniform_filter1d
    aw, at = load_atrans()
    out_line, out_ctrl = [], []
    for j in range(T.shape[0]):
        t = T[j]
        good = np.isfinite(t) & (t > 0)
        if good.sum() < 500:
            continue
        tt = np.where(good, t, np.nan)
        base = median_filter(np.nan_to_num(tt, nan=np.nanmedian(tt)), size=61, mode="nearest")
        r = np.abs(tt / base - 1)
        half = int(round(1.5 * fwhm_pix))
        trans = np.interp(wave[j], aw, uniform_filter1d(at, 25))
        clean = uniform_filter1d((trans > 0.97).astype(float), 2 * half + 1) > 0.999
        lines = hlines[(hlines > wave[j][100]) & (hlines < wave[j][-100])]
        for lw in lines:
            i = int(np.argmin(np.abs(wave[j] - lw)))
            if clean[i]:
                out_line.append((31 - j, float(lw), float(np.nanmean(r[i - half:i + half + 1]))))
        rng = np.random.default_rng(j)
        for i in rng.integers(200, wave.shape[1] - 200, 40):
            if clean[i] and np.all(np.abs(wave[j][i] - hlines) > 0.004):
                out_ctrl.append(float(np.nanmean(r[i - half:i + half + 1])))
    return out_line, out_ctrl


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--psvenv", required=True, help="venv with pySpextool installed")
    ap.add_argument("--pair", default="2030_2031")
    # default: the 2019 user's choice for 2030_2031 recovered from the IDL products
    ap.add_argument("--linereg", default="0.998985,1.010935")
    ap.add_argument("--normreg", default="0.98969,0.99748;1.0127,1.02482")
    ap.add_argument("--degree", type=int, default=6)
    ap.add_argument("--reuse", action="store_true", help="reuse an existing pySpextool output file")
    args = ap.parse_args()
    redux = redux_dir()
    if redux is None:
        print("set FIREHOSE_GOLDEN")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    pair = args.pair
    info = tellspec_info(redux / "Object" / f"Tel_{pair}_tellspec.fits")
    choices = json.loads((Path(__file__).resolve().parents[1] / "tests/data/telluric_jan19_choices.json").read_text())
    sci = choices[pair]["xtellcor_frame"]
    std = tio.readspec_jjb(redux / "Object" / f"Obj_{pair}.fits")
    obj = tio.readspec_jjb(redux / "Object" / sci)
    vega = load_vega()
    hl, _ = load_hlines()
    j0 = 5
    linereg = tuple(float(v) for v in args.linereg.split(","))
    normreg = [tuple(float(v) for v in r.split(",")) for r in args.normreg.split(";")]
    w0 = std.spec[j0, 0].astype(float)
    kr = xconkern(w0, std.spec[j0, 1].astype(float), vega, normreg, linereg, degree=args.degree)
    kern = order_kernels(kr.kernel, std.disp.astype(float), j0)
    sl = np.full((21, 3000), kr.scale)
    T_fh, M_fh = xt.construct_tellspec(std, obj.orders, info.bmag, info.vmag, kern, sl, None, kr.vshift, vega)
    # golden-equivalent run: IDL's velocity, kernel from IDL product unknown -> report only
    # shifts on the science frame
    sh_fh = allshift(obj.spec, obj.orders, T_fh, np.zeros(21))
    sh_fh_win = allshift(obj.spec, obj.orders, T_fh, np.zeros(21), use_wave_window=True)
    tel_on_obj = np.zeros_like(obj.spec[:, 1])
    for j in range(21):
        tel_on_obj[j] = interpspec(T_fh[j, 0], T_fh[j, 1], obj.spec[j, 0], float32=True)[0]
    aw, at = load_atrans()
    inp = OUT / f"in_{pair}.npz"
    np.savez(inp, wvega=vega.wvega, fvega=vega.fvega, fcvega=vega.fcvega, fc2vega=vega.fc2vega,
             std_wave=std.spec[:, 0], std_flux=std.spec[:, 1], std_err=std.spec[:, 2], kernel_index=j0,
             linereg=np.array(linereg), nflux=kr.nflux, bmag=info.bmag, vmag=info.vmag, vshift_fh=kr.vshift,
             kernel_fh_pix=kernel_to_pixels(kern[j0], float(std.disp[j0])), scale_fh=kr.scale, hlines=hl,
             awave=aw, atrans=at, obj_wave=obj.spec[:, 0], obj_flux=obj.spec[:, 1], tel_on_obj=tel_on_obj,
             windows=np.array(list(zip(ALLSHIFT_MINWV, ALLSHIFT_MAXWV, strict=True))))
    outp = OUT / f"out_{pair}.npz"
    side = Path(__file__).with_name("_pyspextool_side.py")
    if not (args.reuse and outp.exists()):
        subprocess.run([str(Path(args.psvenv) / "bin" / "python"), "-I", str(side), str(inp), str(outp)], check=True)
    ps = dict(np.load(outp, allow_pickle=True))
    # ---- numbers
    res = {"pair": pair, "science": sci, "kernel_choice": {"normreg": normreg, "linereg": linereg,
                                                           "degree": args.degree},
           "idl_2019": {"vshift": info.vshift, "maxdev": info.maxdev, "rmsdev": info.rmsdev},
           "firehose": {"vshift": kr.vshift, "scale": kr.scale, "maxdev": kr.maxdev, "rmsdev": kr.rmsdev,
                        "kernel_fwhm_pix": fwhm(kernel_to_pixels(kern[j0], float(std.disp[j0])))},
           "pyspextool": {"rv": float(ps["rv_ps"]), "ew_scale": float(ps["ew_scale_ps"]),
                          "maxdev": float(ps["maxdev_ps"]), "rmsdev": float(ps["rmsdev_ps"]),
                          "kernel_fwhm_pix": fwhm(ps["kernel_ps"])}}
    T = {"FH": T_fh[:, 1], "IDL2019": tio.fire_readspec(redux / "Object" / f"Tel_{pair}_tellspec.fits").spec[:, 1]}
    for v in ("V1", "V2", "V3", "V4"):
        T[v] = ps[f"T_{v}"]
    comp = {}
    for v in ("V1", "V2", "V3", "V4"):
        rows = []
        for j in range(21):
            ok = np.isfinite(T[v][j]) & np.isfinite(T["FH"][j]) & (T["FH"][j] != 0) & (std.spec[j, 1] > 0)
            r = np.abs(T[v][j][ok] / T["FH"][j][ok] - 1)
            d = np.abs(T[v][j][ok] - T["FH"][j][ok]) / T_fh[j, 2][ok]
            rows.append([31 - j, float(np.median(r)), float(np.percentile(r, 95)), float(np.median(d)),
                         float(np.percentile(d, 95))])
        comp[v] = rows
    res["T_ratio_vs_firehose_per_order"] = {"columns": ["order", "med|r-1|", "p95|r-1|", "med|d|/sig", "p95|d|/sig"],
                                           **comp}
    qual = {}
    for k, t in T.items():
        ln, ctrl = line_residuals(t, std.spec[:, 0], hl, std.disp)
        qual[k] = {"median_line_residual": float(np.nanmedian([x[2] for x in ln])),
                   "mean_line_residual": float(np.nanmean([x[2] for x in ln])),
                   "median_control": float(np.nanmedian(ctrl)), "per_line": ln}
    res["H_line_residuals"] = qual
    res["shifts"] = {"firehose_allshift_wholeorder(IDL)": sh_fh.tolist(),
                     "firehose_allshift_windows": sh_fh_win.tolist(),
                     "pyspextool_find_shift_windows": ps["shifts_ps"].tolist(),
                     "idl_2019_header": tio.fire_readspec(
                         redux / "Object" / f"Tel_{pair}_tellspec.fits").shifts.tolist()}
    res["ewscales_V4"] = [list(map(float, s)) for s in ps["ewscales_V4"]]
    (OUT / f"xcheck_{pair}.json").write_text(json.dumps(res, indent=1))
    plots(pair, std, T, ps, kern[j0], j0, hl, kr)
    print(json.dumps({k: res[k] for k in ("firehose", "pyspextool", "idl_2019")}, indent=1))
    for k, q in qual.items():
        print(k, "H-line residual median {:.4f} mean {:.4f}  (line-free {:.4f})".format(
            q["median_line_residual"], q["mean_line_residual"], q["median_control"]))
    for v in ("V1", "V2", "V3", "V4"):
        a = np.array(comp[v])
        print(v, f"vs FH: median over orders of med|r-1| {np.median(a[:, 1]):.2e}, p95 {np.median(a[:, 2]):.2e}")
    print("shifts FH(whole order)", np.round(sh_fh, 3))
    print("shifts FH(windows)    ", np.round(sh_fh_win, 3))
    print("shifts pySpextool     ", np.round(ps["shifts_ps"], 3))
    return 0


def fwhm(k):
    """FWHM (pixels) of a Gaussian fitted to the kernel core."""
    from firehose_pyro.telluric._numerics import mpfitpeak
    k = np.asarray(k, dtype=float)
    x = np.arange(k.size, dtype=float)
    a, _ = mpfitpeak(x, k, nterms=4)
    return float(2.3548 * a[2])


def plots(pair, std, T, ps, kern_fh_vega, j0, hl, kr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(10, 7))
    kp = kernel_to_pixels(kern_fh_vega, float(std.disp[j0]))
    x1 = np.arange(kp.size) - kp.size // 2
    x2 = np.arange(ps["kernel_ps"].size) - ps["kernel_ps"].size // 2
    ax[0].plot(x1, kp, label="FIREHOSE vegaconv (order 26, pixels)")
    ax[0].plot(x2, ps["kernel_ps"], label="pySpextool deconvolve_line")
    ax[0].set_xlim(-60, 60)
    ax[0].legend()
    ax[0].set_xlabel("pixel (A0 V rotation dominates the kernel width)")
    w = std.spec[j0, 0]
    zoom = (w > 0.995) & (w < 1.016)
    for k, t in T.items():
        ax[1].plot(w[zoom], (t[j0] / np.nanmedian(t[j0][zoom]))[zoom], lw=0.6, label=k)
    for h in hl[(hl > w.min()) & (hl < w.max())]:
        ax[1].axvline(h * (1 + kr.vshift / C), color="k", lw=0.4, ls=":")
    ax[1].set_ylim(0.9, 1.1)
    ax[1].legend(fontsize=7)
    ax[1].set_title(f"{pair}: telluric spectrum, order 26 (normalised)")
    fig.tight_layout()
    fig.savefig(OUT / f"kernel_order26_{pair}.png", dpi=90)
    plt.close(fig)
    fig, axs = plt.subplots(7, 3, figsize=(16, 20))
    for j, a in enumerate(axs.ravel()):
        wj = std.spec[j, 0]
        ok = std.spec[j, 1] > 0
        for k in ("V1", "V2", "V3", "V4"):
            a.plot(wj[ok], (T[k][j] / T["FH"][j])[ok], lw=0.5, label=k)
        a.set_ylim(0.9, 1.1)
        a.set_title(f"order {31 - j}", fontsize=8)
    axs[0, 0].legend(fontsize=6)
    fig.suptitle(f"{pair}: pySpextool variants / FIREHOSE telluric spectrum")
    fig.tight_layout()
    fig.savefig(OUT / f"ratio_all_orders_{pair}.png", dpi=70)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
