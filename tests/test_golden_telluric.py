"""Telluric (xtellcor port) regression against the IDL ``redux/Object`` products (needs FIREHOSE_GOLDEN).

Stage isolation: inputs are the IDL ``Obj_####.fits`` (science; FX/VAR/EXP) and the IDL
``Tel_####_####_tellspec.fits``. Interactive choices come from
``tests/data/telluric_jan19_choices.json`` (``scripts/telluric_recover_choices.py``): the
``SHIFTnn`` header values for the frame ``fire_xtellcor`` corrected first, and per-order shifts
solved from ``FLUX`` for frames re-corrected with ``fire_xtellcor_finish`` (the GUI shifts are
not stored).

What is checked:

* ``Tel_####_####.fits`` (the first science frame corrected by ``fire_xtellcor_writefile``),
  all 8 pairs, wave/flux/error planes;
* ``FLUX``/``SIG``/``NOSIG`` of every corrected science ``Obj_####.fits`` (22 frames; finish error
  formula, which uses the corrected flux, for the re-corrected frames);
* ``fire_stdcombine`` against the IDL ``Obj_####_####.fits`` combined A0 V spectra;
* ``telluric.pro`` (the model construction) on the kernel order: with a free kernel solved from
  the IDL ``_tellspec`` the port reproduces it to ~1e-5 (the kernel itself depends on
  unrecorded GUI clicks, see the module docstring of ``firehose_pyro.telluric.kernel``).

Known input effect: the IDL writers rewrote ``WAVE`` of the science files as
``float32(wave/1e4)*1e4`` after use; for orders where science and telluric share the wavelength
grid (order index 17, 14) the round trip moves a few pixels by one float32 ulp, which changes
the interpolation there by ~1e-5 relative.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from firehose_pyro.echelle import objstruct
from firehose_pyro.telluric import io as tio
from firehose_pyro.telluric import xtellcor as xt
from firehose_pyro.validation.telluric_golden import redux_dir

pytestmark = pytest.mark.golden

REDUX = redux_dir()
needs_bundle = pytest.mark.skipif(REDUX is None, reason="no golden jan19 bundle (set FIREHOSE_GOLDEN)")
CHOICES = json.loads((Path(__file__).parent / "data" / "telluric_jan19_choices.json").read_text())
PAIRS = sorted(CHOICES)
FRAMES = [(p, f) for p in PAIRS for f in CHOICES[p]["frames"]]


def _stats(ours, idl, err):
    """Per-order (median, p95) of |ours/idl - 1| and of |ours - idl|/err over usable pixels."""
    out = []
    for i in range(ours.shape[0]):
        ok = (idl[i] != 0) & np.isfinite(idl[i]) & np.isfinite(err[i]) & (err[i] > 0) & np.isfinite(ours[i])
        if ok.sum() < 50:
            out.append((0.0, 0.0, 0.0, 0.0))
            continue
        r = np.abs(ours[i][ok] / idl[i][ok] - 1)
        d = np.abs(ours[i][ok] - idl[i][ok]) / err[i][ok]
        out.append((np.median(r), np.percentile(r, 95), np.median(d), np.percentile(d, 95)))
    return np.array(out)


def _check(s, e):
    """Bounds from the measured agreement (8 Tel files + 24 science files, see module docstring).

    Measured worst cases: all orders but index 17: median |ratio-1| <= 3e-5, p95 <= 2.7e-4,
    p95 |delta|/sigma <= 2e-3; order index 17 (shared wavelength grid, WAVE round trip):
    median <= 2.7e-4, p95 <= 2.6e-3, p95 |delta|/sigma <= 3.7e-3.
    """
    m = np.arange(s.shape[0]) != 17
    assert np.all(s[m, 0] < 5e-5) and np.all(s[m, 1] < 5e-4), s[:, :2]
    assert np.all(s[:, 0] < 5e-4) and np.all(s[:, 1] < 4e-3), s[:, :2]
    assert np.all(s[:, 3] < 6e-3), s[:, 3]
    assert np.all(e[m, 0] < 5e-5) and np.all(e[:, 1] < 4e-3), e[:, :2]


@needs_bundle
@pytest.mark.parametrize("pair", PAIRS)
def test_tel_corrected_first_frame(pair):
    """``Tel_####_####.fits`` = first science frame corrected by ``fire_xtellcor_writefile``."""
    tf = REDUX / "Object" / f"Tel_{pair}_tellspec.fits"
    tel = tio.fire_readspec(tf)
    name = CHOICES[pair]["xtellcor_frame"]
    obj = tio.readspec_jjb(REDUX / "Object" / name)
    cor, _ = xt.correct_spectrum(tel.spec, obj.spec, tel.shifts)
    idl = tio.fire_readspec(REDUX / "Object" / f"Tel_{pair}.fits").spec
    assert np.max(np.abs(cor[:, 0] - idl[:, 0])) <= 2.5e-7      # WAVE round trip: <= 1 float32 ulp
    _check(_stats(cor[:, 1], idl[:, 1], idl[:, 2]), _stats(cor[:, 2], idl[:, 2], idl[:, 2]))


@needs_bundle
@pytest.mark.parametrize("pair,frame", FRAMES)
def test_corrected_science_objstruct(pair, frame):
    """``FLUX``/``SIG``/``NOSIG`` written back into the science ``Obj_####.fits``."""
    tf = REDUX / "Object" / f"Tel_{pair}_tellspec.fits"
    shifts = np.array([0.0 if v is None else v for v in CHOICES[pair]["frames"][frame]["shifts"]])
    path = REDUX / "Object" / frame
    obj = tio.readspec_jjb(path)
    first = frame == CHOICES[pair]["xtellcor_frame"]
    if first and pair not in ("2043_2044",):      # 2040 was re-corrected later with finish
        tel = tio.fire_readspec(tf)
        cor, nn = xt.correct_spectrum(tel.spec, obj.spec, shifts)
    else:
        cor, nn, _ = xt.finish(tf, obj, shifts=shifts)
    g, _ = objstruct.read(path)
    _check(_stats(cor[:, 1], g["FLUX"], g["SIG"]), _stats(cor[:, 2], g["SIG"], g["SIG"]))
    new = xt.update_objstruct(g, cor, nn)
    sn = _stats(new["NOSIG"], g["NOSIG"], g["NOSIG"])
    assert np.all(sn[:, 0] < 5e-4) and np.all(sn[:, 1] < 3e-3), sn


@needs_bundle
@pytest.mark.parametrize("pair", ["2030_2031", "3027_3028", "1043_1044"])
def test_stdcombine(pair, tmp_path):
    """``fire_stdcombine`` vs IDL ``Obj_####_####.fits``.

    Measured: WAVE/VAR are the last exposure's (IDL quirk, reproduced exactly); FX bit-exact in
    ~96% of pixels. The rest are pixels where IDL's outlier flags differ from ours (the IDL
    flags look shifted by 1-3 pixels around strong features; not understood, see report).
    """
    from firehose_pyro.telluric.fire_telluric import fire_stdcombine
    a, b = pair.split("_")
    _, comb = fire_stdcombine([REDUX / "Object" / f"Obj_{a}.fits", REDUX / "Object" / f"Obj_{b}.fits"],
                              outfil=tmp_path / "c.fits", fix_mask=False)       # IDL mask inversion
    g, _ = objstruct.read(REDUX / "Object" / f"Obj_{pair}.fits")
    last, _ = objstruct.read(REDUX / "Object" / f"Obj_{b}.fits")
    assert np.array_equal(g["WAVE"], last["WAVE"]) and np.array_equal(comb["VAR"], g["VAR"])
    exact = np.mean(comb["FX"] == g["FX"])
    assert exact > 0.94, exact
    # default (PUNCHLIST 47 fixed): un-flagged pixels are averaged with sigma clipping, flagged ones dropped
    _, fixed = fire_stdcombine([REDUX / "Object" / f"Obj_{a}.fits", REDUX / "Object" / f"Obj_{b}.fits"],
                               outfil=tmp_path / "d.fits")
    print(pair, "fixed mask: fraction of FX equal to IDL", np.mean(fixed["FX"] == g["FX"]))
    assert not np.array_equal(fixed["FX"], comb["FX"])


def _free_kernel_fit(std, tel, info, j, nk=1001):
    """Solve the kernel (``nk`` Vega pixels, times the line scale) that reproduces IDL's model in order ``j``."""
    from firehose_pyro.telluric._numerics import linterp, redden
    from firehose_pyro.telluric.vega import load_vega
    vega = load_vega()
    wv = vega.wvega.astype(float)
    w = std.spec[j, 0].astype(float)
    zv = np.flatnonzero((wv > w.min()) & (wv < w.max()))
    nadd = nk // 2 + 1
    idx = np.arange(zv.size + 2 * nadd) + zv[0] - nadd
    fv, fc, fc2 = (a.astype(float)[idx] for a in (vega.fvega, vega.fcvega, vega.fc2vega))
    u = (fv / fc - 1) + (fc / fc2 - 1)
    sw = wv[idx] * (1 + info["vshift"] / 2.99792458e5)
    h, n = nk // 2, idx.size
    a_mat = np.zeros((w.size, nk))
    tt = np.arange(h, n - h)
    for c in range(nk):
        col = np.zeros(n)
        col[tt] = u[tt + c - h]
        a_mat[:, c] = linterp(sw, col, w)
    ebmv = max(info["bmag"] - info["vmag"], 0)
    p = linterp(sw, fc2, w) * redden(w, np.ones_like(w), ebmv) * 10 ** (-0.4 * (info["vmag"] - 0.03)) \
        * 10 ** (0.4 * 3.1 * ebmv)
    f = std.spec[j, 1].astype(float)
    ok = np.isfinite(f) & (f > 0)
    m = tel.spec[j, 1] * f
    q, *_ = np.linalg.lstsq(a_mat[ok], (m / p - 1)[ok], rcond=1e-10)
    return q.sum(), q / q.sum(), ok, m, vega


@needs_bundle
@pytest.mark.parametrize("pair", PAIRS)
def test_telluric_model_given_kernel(pair):
    """``telluric.pro`` port reproduces IDL's convolved, scaled, shifted, reddened Vega model.

    The kernel (unknown: GUI clicks) is solved by linear least squares from the IDL product in the
    kernel order (26), then the *exact* port is evaluated. Measured: p95 |ours/IDL - 1| ~ 2e-5,
    line scale (EW ratio) 0.80 for HD18407.
    """
    from firehose_pyro.telluric.tellspec import telluric
    info = CHOICES[pair]["info"]
    std = tio.readspec_jjb(REDUX / "Object" / f"Obj_{pair}.fits")
    tel = tio.fire_readspec(REDUX / "Object" / f"Tel_{pair}_tellspec.fits")
    j = 5
    s, k, ok, m, vega = _free_kernel_fit(std, tel, info, j)
    tc, te, sv = telluric(std.spec[j, 0], std.spec[j, 1], std.spec[j, 2], info["vmag"],
                          info["bmag"] - info["vmag"], k, np.full(3000, s), vega, info["vshift"])
    r = np.abs(sv[ok] / m[ok] - 1)
    assert np.percentile(r, 95) < 2e-4, np.percentile(r, 95)
    rt = np.abs(tc[ok] / tel.spec[j, 1][ok] - 1)
    assert np.percentile(rt, 95) < 2e-4


@needs_bundle
def test_construct_tellspec_all_orders_given_kernels():
    """``fire_xtellcor_contellspec`` end to end (all 21 orders) with per-order kernels solved from IDL.

    Also shows that the 2019 user kept xscalelines' defaults: one constant scale reproduces every
    order (0.804 for HD18407 in all 21 orders; measured p95 <= 2e-4 except order 31 (3e-3, where
    the fit's linearisation of the Vega continuum term is worst) and order 12 (5e-4)).
    """
    pair = "2030_2031"
    info = CHOICES[pair]["info"]
    std = tio.readspec_jjb(REDUX / "Object" / f"Obj_{pair}.fits")
    tel = tio.fire_readspec(REDUX / "Object" / f"Tel_{pair}_tellspec.fits")
    kernels, scales = [], []
    for j in range(21):
        nk = int(1001 * std.disp[j] / std.disp[5] * 1.3) // 2 * 2 + 1
        s, k, _, _, vega = _free_kernel_fit(std, tel, info, j, nk)
        kernels.append(k)
        scales.append(s)
    assert np.ptp(scales) < 0.005, scales
    sc = np.full((21, 3000), np.median(scales))
    ts, _ = xt.construct_tellspec(std, std.orders, info["bmag"], info["vmag"], kernels, sc, None, info["vshift"],
                                  vega, fix_scale_order=False)
    st = _stats(ts[:, 1], tel.spec[:, 1], tel.spec[:, 2])
    p95 = st[:, 1]
    assert np.all(p95[1:] < 1e-3) and p95[0] < 5e-3, p95
    assert np.median(p95) < 1e-4, p95


@needs_bundle
def test_fire_telluric_driver_finish_path(tmp_path):
    """``fire_telluric`` headless: combine the two A0 V exposures, find the existing ``_tellspec`` (copied
    from IDL) and correct ``Obj_3024`` through ``fire_xtellcor_finish``; FLUX matches IDL."""
    import shutil

    from firehose_pyro.io.firestrct import read_firestrct
    from firehose_pyro.telluric.fire_telluric import fire_telluric
    pair, frame = "3027_3028", "Obj_3024.fits"
    shutil.copy(REDUX / "Object" / f"Tel_{pair}_tellspec.fits", tmp_path)
    fs = read_firestrct(str(REDUX / "firestrct.fits"))
    shifts = [0.0 if v is None else v for v in CHOICES[pair]["frames"][frame]["shifts"]]
    run = fire_telluric(fs, frame, REDUX, tmp_path, shifts=shifts, fix_idl_bugs=False)
    assert Path(run.telluric).name == f"Obj_{pair}.fits"
    ours, hdr = objstruct.read(run.corrected_obj)
    g, _ = objstruct.read(REDUX / "Object" / frame)
    s = _stats(ours["FLUX"], g["FLUX"], g["SIG"])
    m = np.arange(21) != 17
    assert np.all(s[m, 0] < 5e-5) and np.all(s[:, 1] < 4e-3)
    assert any("telluric correction spectra" in str(h) for h in hdr["HISTORY"])
    # default (PUNCHLIST 49b): SKY = SKY_CTS * correction. The IDL input Obj_3024 was already corrected in
    # place (its SKY != SKY_CTS), so IDL mode corrects it a second time; the default does not.
    out2 = tmp_path / "fixed"
    out2.mkdir()
    shutil.copy(REDUX / "Object" / f"Tel_{pair}_tellspec.fits", out2)
    run2 = fire_telluric(fs, frame, REDUX, out2, shifts=shifts)
    fixed, _ = objstruct.read(run2.corrected_obj)
    np.testing.assert_array_equal(fixed["FLUX"], ours["FLUX"])
    ok = (g["SKY"] != 0) & (g["SKY_CTS"] != 0)
    corr = ours["SKY"][ok] / g["SKY"][ok]                    # the correction applied (IDL mode: SKY_in * corr)
    np.testing.assert_allclose(fixed["SKY"][ok], g["SKY_CTS"][ok] * corr, rtol=1e-5)
    assert not np.allclose(g["SKY"][ok], g["SKY_CTS"][ok])   # the input really was corrected once already


KERNEL_CHOICES = json.loads((Path(__file__).parent / "data" / "telluric_jan19_kernel_choices.json").read_text())


@needs_bundle
@pytest.mark.parametrize("pair", sorted(k for k in KERNEL_CHOICES if not k.startswith("_")))
def test_full_xtellcor_chain(pair):
    """Whole ``fire_xtellcor`` chain (normalise, xconkern, rescale kernels, xscalelines defaults,
    contellspec) vs the IDL ``_tellspec`` in all 21 orders.

    The xconkern clicks (continuum regions, degree, line region) are not recorded; they were
    recovered by searching for the choice that reproduces IDL's kernel-order model and HISTORY
    numbers (``tests/data/telluric_jan19_kernel_choices.json``). The Vega velocity is the IDL
    HISTORY value (our ``vegacorr`` gets it within 0.1 km/s from the same pixels).
    """
    from firehose_pyro.telluric.vega import load_vega
    c = KERNEL_CHOICES[pair]
    info = CHOICES[pair]["info"]
    std = tio.readspec_jjb(REDUX / "Object" / f"Obj_{pair}.fits")
    tel = tio.fire_readspec(REDUX / "Object" / f"Tel_{pair}_tellspec.fits")
    vega = load_vega()
    choice = xt.KernelChoice(linereg=tuple(c["linereg"]), normreg=[tuple(r) for r in c["normreg"]],
                             degree=c["degree"])
    kr, kernels = xt.build_kernels(std, choice, vega)
    assert kr.vshift == pytest.approx(info["vshift"], abs=0.3)
    assert kr.maxdev == pytest.approx(info["maxdev"], rel=0.01)
    assert kr.rmsdev == pytest.approx(info["rmsdev"], rel=0.01)
    sc = np.full((21, 3000), kr.scale)
    ts, _ = xt.construct_tellspec(std, std.orders, info["bmag"], info["vmag"], kernels, sc, None, info["vshift"],
                                  vega, fix_scale_order=False)
    s = _stats(ts[:, 1], tel.spec[:, 1], tel.spec[:, 2])
    e = _stats(ts[:, 2], tel.spec[:, 2], tel.spec[:, 2])
    # measured (2030_2031): median |r-1| <= 1.1e-4, p95 <= 2.5e-4 in every order
    assert np.all(s[:, 0] < c.get("tol_median", 3e-4)), s[:, 0]
    assert np.all(s[:, 1] < c.get("tol_p95", 1e-3)), s[:, 1]
    assert np.all(e[:, 1] < c.get("tol_p95", 1e-3)), e[:, 1]
