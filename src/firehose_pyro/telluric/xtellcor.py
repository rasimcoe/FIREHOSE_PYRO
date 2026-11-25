"""FIREHOSE's customised Spextool xtellcor, headless.

Port of ``Spextool/pro/fire_xtellcor.pro`` (load, construct kernel, scale lines, construct
telluric spectra, shifts, write) and ``Spextool/pro/fire_xtellcor_finish.pro`` (apply an
existing telluric spectrum to another science frame). The widget steps map to:

====================================  ===========================================
IDL button / routine                  here
====================================  ===========================================
1. Load Spectra (``_loadspec``)       :func:`firehose_pyro.telluric.io.readspec_jjb`
2. Construct Kernel (``_conkernel``)  :func:`build_kernels` (``KernelChoice``)
3. Scale Lines (``_getscales``)       :func:`firehose_pyro.telluric.scalelines.xscalelines`
   Construct Telluric (``_contellspec``) :func:`construct_tellspec`
4. Get Shift / Auto-fit All Orders    ``shifts`` argument / :func:`firehose_pyro.telluric.shift.allshift`
5. Write File (``_writefile``)        :func:`correct_spectrum` + :func:`write_products`
====================================  ===========================================

Axis order: spectra are numpy ``(norders, 3, npix)`` = IDL ``[npix, 3, norders]`` reversed.

FIREHOSE vs stock-xtellcor behaviour kept here (``# IDL:`` in the code), each matching the 2019
products:

* order bookkeeping is by *index* (orders 31..11 in file order), not by ``match`` on order
  numbers ("jjb hack"); kernels are built for every order of the standard;
* ``_contellspec`` passes ``scales[*, norders-1-z]`` to ``telluric``: the scale curve of the
  mirror order (order 31 gets order 11's curve). Harmless with the default constant scales;
  ``fix_scale_order=True`` uses the order's own curve;
* ``SHIFTnn`` header keywords are labelled ``start+index`` (see :func:`io.fire_readspec`);
* ``fire_xtellcor_finish_tellcor`` computes the error with the *corrected* flux
  (``obj[*,2] = sqrt(t^2 e^2 + (t f)^2 te^2)``) whereas ``_writefile`` uses the uncorrected
  flux. ``fix_finish_error=True`` uses the ``_writefile`` formula. (Since the correction is
  ~1e-17 in flux units, IDL's version effectively drops the telluric-error term; measured on
  Obj_2027: SIG lower by 0.02% median.)
* both writers multiply the object structure's ``SKY`` by the correction every time they run
  (re-running accumulates); ``WAVE`` is rewritten as ``float32(wave/1e4)*1e4``.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.io import fits

from firehose_pyro.echelle import objstruct
from firehose_pyro.telluric import io as tio
from firehose_pyro.telluric._numerics import interpspec
from firehose_pyro.telluric.kernel import KernelResult, order_kernels, xconkern
from firehose_pyro.telluric.scalelines import ScaleLines, apply_cutreg, xscalelines
from firehose_pyro.telluric.shift import allshift
from firehose_pyro.telluric.tellspec import telluric
from firehose_pyro.telluric.vega import VegaModel, load_hlines, load_vega

F32 = np.float32


@dataclass
class KernelChoice:
    """The user's choices in the ``xconkern`` window (not recorded by IDL).

    ``order``: physical order the kernel is measured in (IDL default: the 6th entry of the
    standard's order list = order 26 for FIRE). ``normreg``: continuum regions (microns);
    ``degree``: continuum polynomial degree (IDL droplist default 6); ``linereg``: line region.
    ``nflux``: optionally a pre-normalised spectrum instead of ``normreg``/``degree``.
    """

    linereg: tuple[float, float]
    normreg: list[tuple[float, float]] = field(default_factory=list)
    degree: int = 6
    order: int | None = None
    twf: float = 10.0
    nflux: np.ndarray | None = None


def default_kernel_order(stdorders) -> int:
    """``fire_xtellcor_event 'Construct Kernel'``: ``if stdorder eq 0 then stdorder = stdorders[5]``."""
    return int(np.asarray(stdorders)[5])


def build_kernels(std: tio.Spectrum, choice: KernelChoice, vega: VegaModel) -> tuple[KernelResult, list[np.ndarray]]:
    """``fire_xtellcor_conkernel`` (Deconvolution): kernel in one order, rescaled to all orders."""
    order = default_kernel_order(std.orders) if choice.order is None else choice.order
    idx = int(np.flatnonzero(std.orders == order)[0])
    w = std.spec[idx, 0].astype(np.float64)
    f = std.spec[idx, 1].astype(np.float64)
    res = xconkern(w, f, vega, choice.normreg, choice.linereg, degree=choice.degree, twf=choice.twf,
                   nflux=choice.nflux)
    kernels = order_kernels(res.kernel, std.disp.astype(np.float64), idx)
    return res, kernels


def construct_tellspec(std: tio.Spectrum, objorders, bmag: float, vmag: float, kernels, scales: np.ndarray,
                       cutreg, vshift: float, vega: VegaModel, fix_scale_order: bool = False):
    """``fire_xtellcor_contellspec``: telluric correction (and convolved Vega) for every order.

    Returns ``(tellspec, vegaspec)`` shaped ``(norders, 3, npix)``. Units: ``ergs s-1 cm-2 A-1``
    per DN/s (IDL default; ``fire_xtellcor_changeunits`` is the identity for it).
    """
    norders = len(objorders)
    stdidx = np.arange(std.norders)            # IDL: "jjb hack ... just going to use the same order"
    tellspec = std.spec[stdidx].astype(F32).copy()
    vegaspec = std.spec[stdidx].astype(F32).copy()
    vegaspec[:, 2, :] = 1.0
    for i in range(norders):
        z = int(np.flatnonzero(std.orders == objorders[i])[0])
        w = std.spec[z, 0].astype(np.float64)
        sc = scales[z] if fix_scale_order else scales[norders - 1 - z]    # IDL: mirror order's scales
        tc, te, sv = telluric(w, std.spec[z, 1], std.spec[z, 2], vmag, bmag - vmag, kernels[i], sc, vega, vshift)
        if cutreg and cutreg[i]:
            tc, te = apply_cutreg(w, tc, cutreg[i], te)
        tellspec[i, 1] = tc
        tellspec[i, 2] = te
        vegaspec[i, 1] = sv
    return tellspec, vegaspec


def correct_spectrum(tellspec, obj_spec, shifts, tel_index=None, finish_error: bool = False,
                     float32: bool = True):
    """Telluric-correct ``obj_spec`` (``(norders, 3, npix)``) with ``tellspec`` and pixel ``shifts``.

    ``_writefile`` (``finish_error=False``) and ``fire_xtellcor_finish_tellcor``
    (``finish_error=True``): interpolate the correction onto the object wavelengths, shift it by
    ``shifts[i]`` pixels, multiply. ``tel_index[i]``: telluric order used for object order ``i``
    (default: the same index). Returns ``(corspec, nnflux)`` where ``nnflux[i]`` is the applied
    correction (used for SKY/NOSIG).
    """
    obj_spec = np.asarray(obj_spec, dtype=F32)
    corspec = obj_spec.copy()
    nn = np.zeros((obj_spec.shape[0], obj_spec.shape[2]))
    for i in range(obj_spec.shape[0]):
        z = i if tel_index is None else tel_index[i]
        if z is None:
            continue
        nflux, nerror = interpspec(tellspec[z, 0], tellspec[z, 1], obj_spec[i, 0], yaerror=tellspec[z, 2],
                                   float32=float32)
        npix = obj_spec.shape[2]
        x = np.arange(npix, dtype=F32)
        xa = (x + F32(shifts[i])) if float32 else x.astype(np.float64) + shifts[i]
        nnflux, nnerror = interpspec(xa, nflux, x, yaerror=nerror, float32=float32)
        f, e = obj_spec[i, 1], obj_spec[i, 2]
        cf = nnflux * f
        corspec[i, 1] = cf
        ff = cf if finish_error else f        # IDL finish uses the already corrected flux
        corspec[i, 2] = np.sqrt(nnflux ** 2 * e ** 2 + ff ** 2 * nnerror ** 2)
        nn[i] = nnflux
    return corspec, nn


def update_objstruct(obj: np.ndarray, corspec, nnflux) -> np.ndarray:
    """Write the corrected spectrum back into the FIRE object structure (both IDL writers).

    ``WAVE = corspec_wave*1e4`` (float32), ``FLUX``, ``SIG``, ``SKY *= correction``,
    ``NOSIG = sqrt(NOVAR)*correction``.
    """
    out = obj.copy()
    for i in range(len(out)):
        out["WAVE"][i] = (corspec[i, 0].astype(F32) * F32(10000.0)).astype(np.float64)
        out["FLUX"][i] = corspec[i, 1]
        out["SIG"][i] = corspec[i, 2]
        out["SKY"][i] = (out["SKY"][i] * nnflux[i]).astype(F32)
        out["NOSIG"][i] = (np.sqrt(out["NOVAR"][i].astype(F32)) * nnflux[i]).astype(F32)
    return out


@dataclass
class XtellcorResult:
    tellspec: np.ndarray
    vegaspec: np.ndarray
    corspec: np.ndarray
    nnflux: np.ndarray
    shifts: np.ndarray
    kernel: KernelResult
    kernels: list
    scalelines: ScaleLines
    vshift: float
    dairmass: float
    std: tio.Spectrum = field(repr=False, default=None)
    obj: tio.Spectrum = field(repr=False, default=None)


def xtellcor(std: tio.Spectrum, obj: tio.Spectrum, bmag: float, vmag: float, kernel_choice: KernelChoice,
             shifts=None, auto_shift: bool = False, scale_edit: Callable | None = None, vega: VegaModel | None = None,
             kernel_result: KernelResult | None = None, kernels=None, fix_scale_order: bool = False,
             shift_callback: Callable | None = None) -> XtellcorResult:
    """Headless ``fire_xtellcor``: steps 1-5 with explicit choices.

    ``shifts``: per object order (index order); default zeros (IDL initial value).
    ``auto_shift``: run "Auto-fit All Orders" (``fire_xtellcor_allshift``) from ``shifts``.
    ``shift_callback(tellspec, obj_spec, shifts) -> shifts`` stands in for "Get Shift".
    ``scale_edit``: see :func:`scalelines.xscalelines`. ``kernel_result``/``kernels`` bypass
    step 2 (e.g. kernels recovered from a golden product).
    """
    vega = vega or load_vega()
    hlines, _ = load_hlines()
    if kernels is None:
        kernel_result, kernels = build_kernels(std, kernel_choice, vega)
    sl = xscalelines([std.spec[i, 0] for i in range(std.norders)], hlines, kernel_result.scale,
                     kernel_result.vshift, edit=scale_edit)
    scales = sl.scales([std.spec[i, 0] for i in range(std.norders)])
    tellspec, vegaspec = construct_tellspec(std, obj.orders, bmag, vmag, kernels, scales, sl.cutreg, sl.vshift, vega,
                                            fix_scale_order=fix_scale_order)
    sh = np.zeros(obj.norders) if shifts is None else np.asarray(shifts, dtype=np.float64)
    if auto_shift:
        sh = allshift(obj.spec, obj.orders, tellspec, sh)
    if shift_callback is not None:
        sh = np.asarray(shift_callback(tellspec, obj.spec, sh), dtype=np.float64)
    # IDL _writefile: skip object orders absent from the standard, else use tellspec[*,*,i] (same index).
    tel_index = [i if np.any(std.orders == o) else None for i, o in enumerate(obj.orders)]
    corspec, nn = correct_spectrum(tellspec, obj.spec, sh, tel_index=tel_index)
    return XtellcorResult(tellspec, vegaspec, corspec, nn, sh, kernel_result, kernels, sl, sl.vshift,
                          std.airmass - obj.airmass, std, obj)


def finish(tellspec_file: str | Path, obj: tio.Spectrum, shifts=None, fix_finish_error: bool = False):
    """Headless ``fire_xtellcor_finish`` (/QUICK path): apply an existing ``*_tellspec.fits``.

    ``shifts`` default: the ``SHIFTnn`` values stored in the file (IDL "AJB hack").
    Returns ``(corspec, nnflux, TellSpec)``.
    """
    tel = tio.fire_readspec(tellspec_file)
    sh = tel.shifts if shifts is None else np.asarray(shifts)
    telorders = list(tel.orders)
    tel_index = [telorders.index(o) if o in telorders else None for o in obj.orders]
    # IDL: ``goto, cont`` on a missing order jumps out of the loop (cont: is after it).
    if None in tel_index:
        first = tel_index.index(None)
        tel_index = tel_index[:first] + [None] * (len(tel_index) - first)
    corspec, nn = correct_spectrum(tel.spec, obj.spec, sh, tel_index=tel_index, finish_error=not fix_finish_error)
    return corspec, nn, tel


def write_products(outdir: str | Path, name: str, result: XtellcorResult, stdfile: str, stdname: str, grism: str,
                   bmag: float, vmag: float, obj_path_in: str | Path, obj_path_out: str | Path | None = None):
    """``fire_xtellcor_writefile``: ``<name>_tellspec.fits``, ``<name>.fits`` and the corrected object file.

    ``obj_path_in``: the science object structure (IDL rewrites it in place; here
    ``obj_path_out`` defaults to the same path *inside* ``outdir``).
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    start, stop = int(result.obj.orders.min()), int(result.obj.orders.max())
    hist = tio.tellspec_history(stdfile, stdname, bmag, vmag, result.vshift, "Deconvolution",
                                result.kernel.maxdev, result.kernel.rmsdev)
    hdr = tio.tellspec_header(result.tellspec, name, start, stop, grism, result.std.airmass, result.dairmass,
                              result.shifts, hist)
    tio.write_image(outdir / f"{name}_tellspec.fits", result.tellspec, hdr)
    tio.write_image(outdir / f"{name}.fits", result.corspec, hdr)
    obj, ohdr = objstruct.read(obj_path_in)
    new = update_objstruct(obj, result.corspec, result.nnflux)
    ohdr = ohdr.copy()
    ohdr.add_history("------------------------")
    for line in hist:
        ohdr.add_history(line)
    ohdr.add_history("------------------------")
    out = Path(obj_path_out) if obj_path_out else outdir / Path(obj_path_in).name
    objstruct.write(out, new, ohdr)
    return out


def write_finish(obj_path_in, corspec, nnflux, tel: tio.TellSpec, obj_path_out) -> None:
    """``fire_xtellcor_finish_tellcor`` output: the corrected object structure with the telluric HISTORY."""
    obj, ohdr = objstruct.read(obj_path_in)
    new = update_objstruct(obj, corspec, nnflux)
    ohdr = ohdr.copy()
    ohdr.add_comment("------------------------")
    for line in tel.hdr.get("HISTORY", []):
        ohdr.add_history(str(line))
    ohdr.add_comment("------------------------")
    objstruct.write(obj_path_out, new, ohdr)


def read_header(path) -> fits.Header:
    with fits.open(path, memmap=False) as h:
        return h[0].header.copy()
