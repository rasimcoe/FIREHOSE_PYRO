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
* ``fire_xtellcor_finish_tellcor`` computes the error with the *corrected* flux
  (``obj[*,2] = sqrt(t^2 e^2 + (t f)^2 te^2)``) whereas ``_writefile`` uses the uncorrected
  flux. ``fix_finish_error=True`` uses the ``_writefile`` formula. (Since the correction is
  ~1e-17 in flux units, IDL's version effectively drops the telluric-error term; measured on
  Obj_2027: SIG lower by 0.02% median.)
* ``WAVE`` is rewritten as ``float32(wave/1e4)*1e4``.

Deviations: IDL bugs fixed by default (owner decision 2026-11-27); the ``fix_*`` flags set to
False (``fire_telluric(fix_idl_bugs=False)``, ``--idl2019`` GUI, golden tests) reproduce IDL:

* (PUNCHLIST 52) ``_contellspec`` passes ``scales[*, norders-1-z]`` to ``telluric``: the scale
  curve of the mirror order (order 31 gets order 11's curve). Harmless with the default
  constant scales. ``fix_scale_order=True`` (default) uses the order's own curve;
* (49b) both writers multiply the object structure's ``SKY`` by the correction every time they
  run, so re-running on a corrected file accumulates. ``fix_sky=True`` (default) sets
  ``SKY = SKY_CTS * correction`` (``SKY_CTS`` holds the uncorrected extracted sky), which is
  idempotent;
* (49c) ``SHIFTnn`` header keywords are labelled ``start+index`` (``SHIFT11`` holds order 31).
  ``label_by_order=True`` (default) labels them by order number and records ``SHIFTLAB =
  'ORDER'``; :func:`io.fire_readspec` reads both conventions;
* (48) "Auto-fit All Orders" uses its wavelength windows (:func:`shift.allshift`).

Port addition (punch list 50): :func:`write_products` records the xconkern choice and the
xscalelines state in the tellspec header (:data:`CHOICE_KEYWORDS`: ``KCMETHOD``, ``KCORDER``,
``KCDEGREE``, ``KCTWF``, ``KCLINE1/2``, ``KCNNORM``, ``KCNnnA/B``, ``XSVSHIFT``, ``XSSCALE``,
``XSCPoo``, ``XSCUToo``); :func:`recorded_choices` reads them back (``fire_telluric`` uses them
when rebuilding with ``clobber`` and no explicit ``kernel_choice``).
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

    def to_header(self, hdr: fits.Header) -> fits.Header:
        """Record the choice in ``hdr`` (port addition, punch list 50; IDL saved none of this).

        Keywords (see :data:`CHOICE_KEYWORDS`): ``KCMETHOD``, ``KCORDER``, ``KCDEGREE``, ``KCTWF``,
        ``KCLINE1``/``KCLINE2`` and ``KCNNORM`` + ``KCNnnA``/``KCNnnB`` per continuum region.
        ``order`` must be resolved (not ``None``) and ``nflux`` is not recordable.
        """
        if self.nflux is not None:
            raise ValueError("KernelChoice.to_header: a choice given as a pre-normalised spectrum can't be recorded")
        if self.order is None:
            raise ValueError("KernelChoice.to_header: resolve the kernel order first")
        hdr["KCMETHOD"] = ("Deconvolution", "xconkern kernel method")
        hdr["KCORDER"] = (int(self.order), "xconkern: order the kernel was measured in")
        hdr["KCDEGREE"] = (int(self.degree), "xconkern: continuum polynomial degree")
        hdr["KCTWF"] = (float(self.twf), "vegaconv: window width (power-spectrum FWHMs)")
        l0, l1 = sorted(float(v) for v in self.linereg)
        hdr["KCLINE1"] = (l0, "xconkern: line region start (um)")
        hdr["KCLINE2"] = (l1, "xconkern: line region end (um)")
        hdr["KCNNORM"] = (len(self.normreg), "xconkern: number of continuum regions")
        for i, (a, b) in enumerate(self.normreg, start=1):
            hdr[f"KCN{i:02d}A"] = (float(a), f"xconkern: continuum region {i} start (um)")
            hdr[f"KCN{i:02d}B"] = (float(b), f"xconkern: continuum region {i} end (um)")
        return hdr

    @classmethod
    def from_header(cls, hdr) -> KernelChoice | None:
        """Inverse of :meth:`to_header`; ``None`` if the header has no recorded choice (IDL products)."""
        if "KCLINE1" not in hdr or "KCNNORM" not in hdr:
            return None
        normreg = [(float(hdr[f"KCN{i:02d}A"]), float(hdr[f"KCN{i:02d}B"])) for i in range(1, int(hdr["KCNNORM"]) + 1)]
        return cls(linereg=(float(hdr["KCLINE1"]), float(hdr["KCLINE2"])), normreg=normreg,
                   degree=int(hdr.get("KCDEGREE", 6)), order=int(hdr["KCORDER"]) if "KCORDER" in hdr else None,
                   twf=float(hdr.get("KCTWF", 10.0)))


#: Header keywords written by :func:`write_products` so a telluric spectrum can be rebuilt
#: exactly (port addition; ``nn`` = 01..99 region index, ``oo`` = order number).
CHOICE_KEYWORDS = {
    "KCMETHOD": "kernel method (always Deconvolution for FIRE)",
    "KCORDER": "order the xconkern kernel was measured in",
    "KCDEGREE": "xconkern continuum polynomial degree (Fit Degree)",
    "KCTWF": "vegaconv window width (twf)",
    "KCLINE1, KCLINE2": "xconkern line region (microns)",
    "KCNNORM": "number of xconkern continuum regions",
    "KCNnnA, KCNnnB": "continuum region nn (microns)",
    "XSVSHIFT": "Vega velocity shift (km/s) used for the telluric spectra (xscalelines Vshift field)",
    "XSSCALE": "initial H I line scale (EW ratio from the kernel step)",
    "XSCPoo": "xscalelines control points of order oo as 'x:y x:y ...' (only orders the user edited)",
    "XSCUToo": "xscalelines cut regions of order oo as 'w0:w1 ...' (only orders with cuts)",
}


def _fmt_pairs(pairs) -> str:
    return " ".join(f"{float(a)!r}:{float(b)!r}" for a, b in pairs)


def _parse_pairs(text: str) -> list[tuple[float, float]]:
    out = []
    for tok in str(text).split():
        a, b = tok.split(":")
        out.append((float(a), float(b)))
    return out


def scalelines_to_header(sl: ScaleLines, orders, initscale: float, hdr: fits.Header) -> fits.Header:
    """Record the xscalelines state (port addition): ``XSVSHIFT``, ``XSSCALE``, edited ``XSCPoo``, ``XSCUToo``.

    Control points are written only for orders whose points differ from the defaults
    (all ``initscale``); ``orders[i]`` labels ``sl.cpoints[i]``.
    """
    hdr["XSVSHIFT"] = (float(sl.vshift), "Vega velocity shift (km/s) used")
    hdr["XSSCALE"] = (float(initscale), "xscalelines initial H I line scale")
    for i, order in enumerate(orders):
        cp = np.asarray(sl.cpoints[i], dtype=np.float64)
        if not np.all(cp[1] == initscale):
            hdr[f"XSCP{int(order):02d}"] = (_fmt_pairs(cp.T), "xscalelines control points x:scale")
        if sl.cutreg and i < len(sl.cutreg) and sl.cutreg[i]:
            hdr[f"XSCUT{int(order):02d}"] = (_fmt_pairs(sl.cutreg[i]), "xscalelines cut regions (um)")
    return hdr


def scalelines_from_header(hdr, orders, sl: ScaleLines) -> ScaleLines:
    """Apply recorded xscalelines edits (:func:`scalelines_to_header`) on top of default ``sl``."""
    cps = [np.array(c, dtype=np.float64) for c in sl.cpoints]
    cuts = [list(c) for c in (sl.cutreg or [[] for _ in cps])]
    for i, order in enumerate(orders):
        key = f"XSCP{int(order):02d}"
        if key in hdr:
            cps[i] = np.array(_parse_pairs(hdr[key]), dtype=np.float64).T
        key = f"XSCUT{int(order):02d}"
        if key in hdr:
            cuts[i] = _parse_pairs(hdr[key])
    vshift = float(hdr["XSVSHIFT"]) if "XSVSHIFT" in hdr else sl.vshift
    return ScaleLines(cps, cuts, vshift)


def recorded_choices(hdr, orders) -> tuple[KernelChoice | None, Callable | None]:
    """``(kernel_choice, scale_edit)`` recorded in a tellspec header, for rebuilding it headless.

    ``scale_edit`` re-applies the recorded xscalelines state (``None`` if nothing was recorded);
    pass both to :func:`xtellcor`.
    """
    choice = KernelChoice.from_header(hdr)
    if "XSVSHIFT" not in hdr:
        return choice, None

    def edit(sl: ScaleLines) -> ScaleLines:
        return scalelines_from_header(hdr, orders, sl)

    return choice, edit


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
                       cutreg, vshift: float, vega: VegaModel, fix_scale_order: bool = True):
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


def update_objstruct(obj: np.ndarray, corspec, nnflux, fix_sky: bool = True) -> np.ndarray:
    """Write the corrected spectrum back into the FIRE object structure (both IDL writers).

    ``WAVE = corspec_wave*1e4`` (float32), ``FLUX``, ``SIG``, ``SKY``, ``NOSIG = sqrt(NOVAR)*correction``.
    ``fix_sky`` (default True): ``SKY = SKY_CTS*correction`` (idempotent; rows whose ``SKY_CTS`` is
    all zero fall back to ``SKY``); False: IDL's ``SKY *= correction`` (accumulates on re-runs).
    """
    out = obj.copy()
    has_cts = fix_sky and "SKY_CTS" in out.dtype.names
    for i in range(len(out)):
        out["WAVE"][i] = (corspec[i, 0].astype(F32) * F32(10000.0)).astype(np.float64)
        out["FLUX"][i] = corspec[i, 1]
        out["SIG"][i] = corspec[i, 2]
        base = out["SKY_CTS"][i] if has_cts and np.any(out["SKY_CTS"][i] != 0) else out["SKY"][i]
        out["SKY"][i] = (base * nnflux[i]).astype(F32)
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
    kernel_choice: KernelChoice | None = None     # resolved choice, recorded in the header by write_products


def xtellcor(std: tio.Spectrum, obj: tio.Spectrum, bmag: float, vmag: float, kernel_choice: KernelChoice,
             shifts=None, auto_shift: bool = False, scale_edit: Callable | None = None, vega: VegaModel | None = None,
             kernel_result: KernelResult | None = None, kernels=None, fix_scale_order: bool = True,
             shift_callback: Callable | None = None, allshift_windows: bool = True) -> XtellcorResult:
    """Headless ``fire_xtellcor``: steps 1-5 with explicit choices.

    ``shifts``: per object order (index order); default zeros (IDL initial value).
    ``auto_shift``: run "Auto-fit All Orders" (``fire_xtellcor_allshift``) from ``shifts``,
    with its wavelength windows (``allshift_windows=False``: IDL's whole-order search).
    ``fix_scale_order=False``: IDL's mirror-order line-scale curve (module docstring).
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
        sh = allshift(obj.spec, obj.orders, tellspec, sh, use_wave_window=allshift_windows)
    if shift_callback is not None:
        sh = np.asarray(shift_callback(tellspec, obj.spec, sh), dtype=np.float64)
    # IDL _writefile: skip object orders absent from the standard, else use tellspec[*,*,i] (same index).
    tel_index = [i if np.any(std.orders == o) else None for i, o in enumerate(obj.orders)]
    corspec, nn = correct_spectrum(tellspec, obj.spec, sh, tel_index=tel_index)
    return XtellcorResult(tellspec, vegaspec, corspec, nn, sh, kernel_result, kernels, sl, sl.vshift,
                          std.airmass - obj.airmass, std, obj, resolve_choice(kernel_choice, std))


def resolve_choice(choice: KernelChoice | None, std: tio.Spectrum) -> KernelChoice | None:
    """Copy of ``choice`` with the default kernel order filled in (``None`` stays ``None``)."""
    if choice is None:
        return None
    order = default_kernel_order(std.orders) if choice.order is None else int(choice.order)
    return KernelChoice(tuple(choice.linereg), [tuple(r) for r in choice.normreg], int(choice.degree), order,
                        float(choice.twf), choice.nflux)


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
                   bmag: float, vmag: float, obj_path_in: str | Path, obj_path_out: str | Path | None = None,
                   fix_sky: bool = True, label_by_order: bool = True):
    """``fire_xtellcor_writefile``: ``<name>_tellspec.fits``, ``<name>.fits`` and the corrected object file.

    ``obj_path_in``: the science object structure (IDL rewrites it in place; here
    ``obj_path_out`` defaults to the same path *inside* ``outdir``). ``fix_sky``/``label_by_order``:
    see the module docstring (False = IDL).
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    start, stop = int(result.obj.orders.min()), int(result.obj.orders.max())
    hist = tio.tellspec_history(stdfile, stdname, bmag, vmag, result.vshift, "Deconvolution",
                                result.kernel.maxdev, result.kernel.rmsdev)
    hdr = tio.tellspec_header(result.tellspec, name, start, stop, grism, result.std.airmass, result.dairmass,
                              result.shifts, hist, label_by_order=label_by_order)
    record_choices(hdr, result)
    tio.write_image(outdir / f"{name}_tellspec.fits", result.tellspec, hdr)
    tio.write_image(outdir / f"{name}.fits", result.corspec, hdr)
    obj, ohdr = objstruct.read(obj_path_in)
    new = update_objstruct(obj, result.corspec, result.nnflux, fix_sky=fix_sky)
    ohdr = ohdr.copy()
    ohdr.add_history("------------------------")
    for line in hist:
        ohdr.add_history(line)
    ohdr.add_history("------------------------")
    out = Path(obj_path_out) if obj_path_out else outdir / Path(obj_path_in).name
    objstruct.write(out, new, ohdr)
    return out


def record_choices(hdr: fits.Header, result: XtellcorResult) -> fits.Header:
    """Add the :data:`CHOICE_KEYWORDS` for ``result`` (kernel choice if known and recordable, xscalelines state)."""
    kc = result.kernel_choice
    if kc is not None and kc.nflux is None:
        kc.to_header(hdr)
    if result.scalelines is not None and result.std is not None:
        scalelines_to_header(result.scalelines, result.std.orders, result.kernel.scale, hdr)
    return hdr


def write_finish(obj_path_in, corspec, nnflux, tel: tio.TellSpec, obj_path_out, fix_sky: bool = True) -> None:
    """``fire_xtellcor_finish_tellcor`` output: the corrected object structure with the telluric HISTORY.

    ``fix_sky=False``: IDL's accumulating ``SKY *= correction`` (module docstring)."""
    obj, ohdr = objstruct.read(obj_path_in)
    new = update_objstruct(obj, corspec, nnflux, fix_sky=fix_sky)
    ohdr = ohdr.copy()
    ohdr.add_comment("------------------------")
    for line in tel.hdr.get("HISTORY", []):
        ohdr.add_history(str(line))
    ohdr.add_comment("------------------------")
    objstruct.write(obj_path_out, new, ohdr)


def read_header(path) -> fits.Header:
    with fits.open(path, memmap=False) as h:
        return h[0].header.copy()
