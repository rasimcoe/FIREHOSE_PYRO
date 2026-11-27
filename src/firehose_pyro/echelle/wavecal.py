"""FIRE echelle wavelength calibration (IDL ``Arcs/fire_arc2.pro`` and its chain).

Live IDL path
-------------
``fire_pipe`` runs with ``twodarc = 0``, so every wavelength solution comes from
``fire_arc2`` (ThAr arcs, and science frames calibrated on their own OH lines):

1. ``fire_proc`` the calibration frame (:func:`firehose_pyro.echelle.proc.proc`,
   written to ``Arcs/Arc####.fits``).
2. ``orderimg = fire_ordermask(tset_slits)`` (:func:`ordermask_from_tset`) and
   ``piximg = fire_makescipix(arc, tset_slits, ...)`` (tilt stage; *input* here).
3. ``f_fitpixarc`` (:func:`fit_pix_arc`): collapse each order onto the pixel
   image with a B-spline (``sv_aspec``), shift the archived template
   (``ThAr_guess_v6`` / ``OH_guess_v5``) by the median cross-correlation lag,
   re-centroid the template's lines, and fit wavelength vs pixel per order
   (``x_fitrej``, Chebyshev, linear Angstrom). Saved as ``Arc_sol_####.fits.idl``.
4. ``ArcImg = log10(x_calcfit(piximg, fit[order]))`` on the order footprint
   (:func:`wavelength_image`).
5. Science frames calibrated with ThAr then go through ``fire_thar_tweak``
   (:func:`thar_tweak`): a single velocity shift that aligns the sky (OH)
   spectrum of the science frame with an archived OH B-spline model; the
   image is rewritten as float64 ``log10(lambda*gamma)`` with header ``OHCORR``.

The 2D-fit chain (``fire_arc`` -> ``f_fit2darc``, ``f_echtrcarc``,
``f_fittrcarc``, ``f_mkaimg``) and ``f_fitarc`` / ``fire_wave_fix*`` are not
reachable from ``fire_pipe`` and are not ported.

Axis order: images are numpy ``[y, x]`` in the processed orientation
(``np.rot90(raw)``); spectral pixels run along axis 0. ``sv_aspec`` is
``[order_index, pixel]`` (IDL ``sv_aspec[pixel, order_index]``).

Deviation: IDL bug fixed by default (owner decision 2026-11-27, PUNCHLIST 19)
-----------------------------------------------------------------------------
* f_fitpixarc compares the order-11 template shift against
  ``median(svshft[*,1])`` before ``svshft`` has been filled, so the order-11
  shift is always replaced by -999 pixels before the median over orders is
  taken (biasing the median by one rank). ``fix_idl_bugs=True`` (default) does
  what the check evidently meant (and did when ``svshft`` was still filled
  inside the loop): order 11's shift is replaced by the median shift of the
  other orders only if it differs from it by more than 2 pixels.
  ``fix_idl_bugs=False`` (``--idl2019``, golden tests) reproduces IDL.

Kept IDL behavior (flagged for the owner)
-----------------------------------------

* The line search window is ``floor(xguess-5) .. floor(xguess+5)-1`` around
  ``xguess = template_pix + shift``, so a change of the shift by a few
  thousandths of a pixel can move a window by one pixel and change a
  centroid (OH blends) or a rejection. The shift comes from IDL ``gaussfit``
  (CURVEFIT, which stops on a 1e-3 relative chi^2 change), hence the exact
  CURVEFIT port in :mod:`firehose_pyro.echelle.arcfit`.
* The fit quality is often poor in orders with few lines (e.g. order 11
  ThAr: 3 lines, RMS ~2 A); the port reproduces it.

Validation (Jan 2019 golden bundle, all 48 ``Arc_sol``/``ArcImg`` products)
---------------------------------------------------------------------------
* Given IDL's own ``sv_aspec``, line identification and fits are identical for
  48/48 arcs (same lines, centroids to 1e-4 pix, coefficients to 1e-9).
* End to end from ``Arc####.fits`` and the recovered IDL ``piximg``: 1005 of
  1008 orders keep the same line set; per-order median |dv| of the wavelength
  image is 0 (float32 ulps, 0.165/0.329 km/s); 44/48 arcs have every order's
  95th percentile < 0.5 km/s. The rest have one order with p95 1-3.6 km/s
  (1037 o23, 2047 o18, 3049 o22, 3056 o20), traced to knife-edge decisions
  (search windows, a line kept/rejected) that depend on the recovered
  ``piximg`` below its float32 precision. (Arc 3042 order 25, 9.7 km/s before,
  was the B-spline breakpoint count: IDL computes the data range in the dtype
  of ``piximg``, double; it is now done so in ``_idl_numerics.bspline_bkpts``.)
* ``thar_tweak`` reproduces ``OHCORR`` to 3e-4 km/s (arcs 1025, 2025).

Not ported (headless pipeline never reaches them)
-------------------------------------------------
* The ``x_templarc`` fall-back that f_fitpixarc runs when fewer than two
  template lines re-centroid in an order. Here such an order keeps the
  template solution, which is what IDL does when the fall-back also fails.
* ``/INTER`` (fully manual identification). The ``/PINTER`` step (manual
  check after auto identification, ``x_identify``) is the optional
  ``interactive`` callback of :func:`fit_pix_arc`.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

from firehose_pyro.echelle.arcfit import (
    FitStr,
    IdlBSpline,
    bspline_iterfit,
    c_correlate,
    centspln,
    gaussfit,
    idl_median,
    idl_smooth,
    median3,
    x_calcfit,
    x_fitrej,
)
from firehose_pyro.echelle.ordermask import ordermask
from firehose_pyro.echelle.traceset import SlitSet, as_slitset
from firehose_pyro.paths import data_path

log = logging.getLogger(__name__)

NPIX = 2048
NSLOT = 50          # f_fitpixarc output arrays hold 50 orders
NLINE_SLOT = 200    # sv_lines pix/wv length
NREJ_SLOT = 500     # rejstr arrays length
C_KMS = 299792.458

GUESS_FILES = {"THAR": "arcs/ThAr_guess_v6.fits", "OH": "arcs/OH_guess_v5.fits"}   # fire_arc2
LINE_LISTS = {"THAR": "arcs/eso_thar_FIRE.lst", "OH": "arcs/FIRE_OH_R6000.lst"}


# ---------------------------------------------------------------------------
# Data containers and I/O
# ---------------------------------------------------------------------------
@dataclass
class ArcSolution:
    """Contents of an ``Arc_sol_####.fits.idl`` save file (or an archived guess file).

    Arrays are numpy-ordered: ``sv_aspec[order_index, pixel]``,
    ``sv_pix[order_index, line]``, etc. ``fits[i]`` is the xidl fit for
    ``guess_ordr[i]`` (wavelength in Angstrom vs spectral pixel).
    """

    guess_ordr: np.ndarray
    sv_aspec: np.ndarray
    fits: list[FitStr]
    sv_pix: np.ndarray
    sv_wv: np.ndarray
    sv_nlin: np.ndarray
    rejstr: dict[str, np.ndarray]
    shifts: np.ndarray | None = None        # per-order template cross-correlation shift (diagnostic)
    applied_shift: float | None = None      # median shift applied to the template
    notes: list[str] = field(default_factory=list)

    def lines(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """(pixel, wavelength) of the lines used in the final fit of order index ``i``."""
        n = int(self.sv_nlin[i])
        return self.sv_pix[i, :n], self.sv_wv[i, :n]

    def copy(self) -> ArcSolution:
        return ArcSolution(self.guess_ordr.copy(), self.sv_aspec.copy(), [f.copy() for f in self.fits],
                           self.sv_pix.copy(), self.sv_wv.copy(), self.sv_nlin.copy(),
                           {k: v.copy() for k, v in self.rejstr.items()},
                           None if self.shifts is None else self.shifts.copy(), self.applied_shift,
                           list(self.notes))

    def write(self, path: str | Path, overwrite: bool = False) -> None:
        """Write as FITS with the same layout as the packaged guess files."""
        hdus = [fits.PrimaryHDU()]
        nmax = max([len(f.ffit) for f in self.fits if f.valid] + [1])
        ffit = np.full((len(self.fits), nmax), np.nan)
        for i, f in enumerate(self.fits):
            if f.valid:
                ffit[i, :len(f.ffit)] = f.ffit
        af = Table({
            "func": [f.func for f in self.fits], "nord": [f.nord for f in self.fits],
            "nrm": np.array([f.nrm for f in self.fits]), "lsig": [f.lsig for f in self.fits],
            "hsig": [f.hsig for f in self.fits], "niter": [f.niter for f in self.fits],
            "minpt": [f.minpt for f in self.fits], "maxrej": [f.maxrej for f in self.fits],
            "flg_rej": [f.flg_rej for f in self.fits], "rms": [f.rms for f in self.fits],
            "ffit": ffit, "ffit_n": [len(f.ffit) if f.valid else 0 for f in self.fits]})
        hdus.append(fits.BinTableHDU(af, name="ALL_ARCFIT"))
        hdus.append(fits.ImageHDU(self.guess_ordr.astype(np.int16), name="GUESS_ORDR"))
        hdus.append(fits.BinTableHDU(Table(self.rejstr), name="REJSTR"))
        hdus.append(fits.ImageHDU(self.sv_aspec.astype(np.float32), name="SV_ASPEC"))
        hdus.append(fits.BinTableHDU(Table({"pix": self.sv_pix, "wv": self.sv_wv, "nlin": self.sv_nlin}),
                                     name="SV_LINES"))
        if self.shifts is not None:
            hdus[0].header["SHIFT"] = (self.applied_shift, "median template shift (pix)")
        fits.HDUList(hdus).writeto(path, overwrite=overwrite)


def _fitstr_from_row(func, nord, nrm, lsig, hsig, niter, minpt, maxrej, flg_rej, rms, ffit) -> FitStr:
    func = func.decode() if isinstance(func, bytes) else str(func)
    ff = None
    if ffit is not None:
        ff = np.asarray(ffit, dtype=np.float64).ravel()
        ff = ff[np.isfinite(ff)]
        if ff.size == 0:
            ff = None
    return FitStr(func.strip() or "POLY", int(nord), np.asarray(nrm, dtype=np.float64).copy(), float(lsig),
                  float(hsig), int(niter), int(minpt), int(maxrej), int(flg_rej), float(rms), ff)


def read_arc_solution(path: str | Path) -> ArcSolution:
    """Read an IDL ``Arc_sol_*.fits.idl`` / ``*_guess_v*.idl`` save file, or its FITS conversion."""
    path = Path(path)
    if path.suffix == ".idl" or path.name.endswith(".fits.idl"):
        from scipy.io import readsav
        s = readsav(str(path))
        af = s["all_arcfit"]
        fl = [_fitstr_from_row(af["func"][i], af["nord"][i], af["nrm"][i], af["lsig"][i], af["hsig"][i],
                               af["niter"][i], af["minpt"][i], af["maxrej"][i], af["flg_rej"][i], af["rms"][i],
                               af["ffit"][i]) for i in range(len(af))]
        sl, rj = s["sv_lines"], s["rejstr"]
        rejstr = {k: np.array([np.asarray(v) for v in rj[k]]) for k in ("ngdf", "gdfpt", "gdfpx", "nrej",
                                                                         "rejpt", "rejwv")}
        return ArcSolution(np.asarray(s["guess_ordr"]).astype(int), np.asarray(s["sv_aspec"], dtype=np.float32),
                           fl, np.array([np.asarray(p, dtype=np.float64) for p in sl["pix"]]),
                           np.array([np.asarray(w, dtype=np.float64) for w in sl["wv"]]),
                           np.asarray(sl["nlin"]).astype(int), rejstr)
    with fits.open(path) as h:
        af = Table.read(h["ALL_ARCFIT"])
        fl = []
        for r in af:
            n = int(r["ffit_n"])
            ff = np.asarray(r["ffit"], dtype=np.float64)[:n] if n > 0 else None
            fl.append(_fitstr_from_row(r["func"], r["nord"], r["nrm"], r["lsig"], r["hsig"], r["niter"],
                                       r["minpt"], r["maxrej"], r["flg_rej"], r["rms"], ff))
        sl = Table.read(h["SV_LINES"])
        rj = Table.read(h["REJSTR"])
        return ArcSolution(np.asarray(h["GUESS_ORDR"].data).astype(int),
                           np.asarray(h["SV_ASPEC"].data, dtype=np.float32), fl,
                           np.asarray(sl["pix"], dtype=np.float64), np.asarray(sl["wv"], dtype=np.float64),
                           np.asarray(sl["nlin"]).astype(int), {k: np.asarray(rj[k]) for k in rj.colnames})


def read_linelist(path: str | Path) -> np.ndarray:
    """Port of xidl ``x_arclist`` (wavelengths only), sorted as in f_fitpixarc."""
    waves = []
    for line in Path(path).read_text().splitlines():
        tok = line.split()
        if not tok:
            continue
        try:
            waves.append(float(tok[0]))
        except ValueError:
            continue
    return np.sort(np.asarray(waves, dtype=np.float64), kind="stable")


def read_tset_slits(path: str | Path) -> SlitSet:
    """``xmrdfits(ordrfil, 1)``: the idlutils trace set (left/right order edges) of ``Flat/Orders_*.fits``."""
    return SlitSet.read(path)


def _as_slitset(tset) -> SlitSet:
    if isinstance(tset, dict):     # {func, xmin, xmax, coeff[2, nslit, ncoeff], dims} (IDL structure tags)
        return SlitSet(np.asarray(tset["coeff"], dtype=np.float64), float(np.float32(tset["xmin"][0])),
                       float(np.float32(tset["xmax"][0])), str(tset["func"][0]).strip(),
                       tuple(int(v) for v in np.asarray(tset["dims"])[0]))
    return as_slitset(tset)


def ordermask_from_tset(tset) -> np.ndarray:
    """``fire_ordermask(tset_slits)`` (default, no ``FSR``): :func:`firehose_pyro.echelle.ordermask.ordermask`.

    Returns an int16 image (numpy ``[y, x]``) holding the echelle order number
    (31..11) on each order and 0 elsewhere; orders 31, 30, 29 are blanked at
    ``y <= 660, 317, 49``. ``tset`` is a :class:`~firehose_pyro.echelle.traceset.SlitSet`,
    a ``(left, right)`` pair or a dict of the IDL structure tags.

    Note: this is *not* the image stored in ``Orders_*.fits`` extension 0, which
    was made with ``/FSR`` trimming; ``fire_arc2`` rebuilds the mask from the
    trace set.
    """
    return ordermask(_as_slitset(tset))


@dataclass
class ArcParams:
    """Lamp-dependent settings of ``fire_arc2`` (OH vs ThAr)."""

    lamp: str
    pkwdth: float
    toler: int
    psig: np.ndarray
    fsig: np.ndarray
    sigrej: float
    saturate: float


def arc_params(lamp: str, slit: float = 0.6) -> ArcParams:
    """Settings from ``Arcs/fire_arc2.pro``. ``slit`` is the slit width in arcsec (header SLITNAME/SLIT)."""
    lamp = lamp.upper()
    if lamp == "OH":
        pk = (slit / 0.14) * 1.5
        psig = np.full(21, 10.0)
        fsig = np.full(21, 4.0)
        sat = 2.0e4
    elif lamp in ("THAR", "AR"):
        lamp = "THAR"
        pk = (slit / 0.15) * 2.0
        psig = np.full(21, 30.0)
        psig[[0, 18, 19, 20]] = 20.0
        fsig = np.full(21, 20.0)
        fsig[[0, 18, 19, 20]] = 8.0
        sat = 5.0e4
    else:
        raise ValueError("lamp must be 'OH' or 'ThAr'")
    return ArcParams(lamp, pk, int(np.floor(pk / 1.5)), psig, fsig, 2.5, sat)


def slit_width(hdr) -> float:
    """``fire_arc2``: slit width from SLITNAME, else SLIT, else 0.6 arcsec."""
    for key in ("SLITNAME", "SLIT"):
        try:
            v = float(str(hdr.get(key, "")).split("_")[0])
        except ValueError:
            v = 0.0
        if v != 0:
            return v
    return 0.6


# ---------------------------------------------------------------------------
# f_fitpixarc
# ---------------------------------------------------------------------------
def extract_arc_spectra(arcimg: np.ndarray, piximg: np.ndarray, orderimg: np.ndarray,
                        norders: int = 21) -> np.ndarray:
    """f_fitpixarc: per-order 1D arc spectra on the pixel grid (``sv_aspec``).

    For each order (31, 30, ... as in IDL's hard-coded ``ordervec``), all
    pixels of the order are taken in IDL memory order, median-filtered with
    width 3, and fit with ``bspline_iterfit`` against ``piximg`` (bkspace 0.5
    pixel for orders >= 30, else 0.25; 3-sigma rejection). The spline is
    evaluated at pixels 0..2047. The blue ends of orders 31/30/29 are zeroed.
    """
    sv = np.zeros((NSLOT, arcimg.shape[0]), dtype=np.float32)
    flat_ord = orderimg.ravel()
    flat_pix = piximg.ravel()
    flat_arc = arcimg.ravel()
    grid = np.arange(arcimg.shape[0], dtype=np.float64)
    for iord in range(norders):
        o = 31 - iord
        sel = np.nonzero(flat_ord == o)[0]
        if sel.size == 0:
            continue
        pixel = flat_pix[sel]
        arc1d = median3(flat_arc[sel])
        sset = bspline_iterfit(pixel, arc1d, bkspace=0.5 if o >= 30 else 0.25, upper=3.0, lower=3.0)
        sv[iord] = sset.value(grid).astype(np.float32)
        if o == 31:
            sv[iord, :651] = 0
        elif o == 30:
            sv[iord, :401] = 0
        elif o == 29:
            sv[iord, :51] = 0
    return sv


def _crossarc(guess: ArcSolution, cur_aspec: np.ndarray, satur: float = 30000.0):
    """Port of xidl ``Spec/Arcs/x_crossarc.pro`` as used by f_fitpixarc.

    Returns ``(guess_spec, guess_fits)``. The FFT cross-correlation only
    decides whether the dispersion direction is reversed relative to the
    template (never for FIRE); the order/row offsets it computes are unused
    by f_fitpixarc. IDL applies a *forward* FFT to the product spectrum,
    which mirrors the lag axis but leaves the peak/rms test unchanged.
    """
    guess_spec = guess.sv_aspec.astype(np.float32).copy()
    gfits = [f.copy() for f in guess.fits]
    ncol = guess_spec.shape[1]

    def ccorr(g):
        sg = idl_smooth(np.minimum(g.ravel(), satur), 5)
        cg = np.maximum(idl_smooth(np.minimum(cur_aspec.ravel(), satur), 5), 0)
        n2 = 2 * sg.size
        gf = np.fft.fft(np.concatenate([sg, 0 * sg])) / n2
        cf = np.fft.fft(np.concatenate([cg, 0 * cg])) / n2
        cc = np.real(np.fft.fft(cf * np.conj(gf))) / n2
        sm = np.roll(idl_smooth(np.roll(cc, cg.size), 4 * ncol), -cg.size)
        cc = cc - sm
        return cc.max(), np.sqrt(np.mean(cc**2))

    peak, err = ccorr(guess_spec)
    if peak < err * 100:
        rpeak, rerr = ccorr(guess_spec[:, ::-1])
        if rpeak > 10 * rerr and rpeak * err > peak * rerr:
            log.warning("x_crossarc: dispersion reversed relative to template; flipping template")
            guess_spec = guess_spec[:, ::-1].copy()
            for f in gfits:
                if f.valid:
                    f.ffit = f.ffit * (1.0 - 2.0 * (np.arange(f.ffit.size) % 2))
                    f.nrm[0] = (NPIX - 1) - f.nrm[0]
    return guess_spec, gfits


def _template_shift(sv_aspec, guess_spec, guess_ordr, orders, mxshft=100, fix_idl_bugs=True):
    """f_fitpixarc: per-order cross-correlation lag vs the template, and the median shift."""
    step = np.arange(2 * mxshft) - mxshft
    lo, hi = int(0.7 * mxshft), int(1.3 * mxshft) + 1
    shifts = np.zeros(len(orders))
    for ii, jj in enumerate(orders):
        igss = np.nonzero(guess_ordr == jj)[0]
        if igss.size == 0:
            raise ValueError(f"order {jj} missing from template")
        minc = 650 if guess_ordr[ii] == 31 else 0
        corr = c_correlate(np.minimum(sv_aspec[ii, minc:NPIX], 1000.0),
                           np.minimum(guess_spec[igss[0], minc:NPIX], 1000.0), step)
        imx = step[int(np.argmax(corr))]
        coeffs = gaussfit(step[lo:hi], corr[lo:hi], estimates=[1.0, imx, 3.0])
        shft = -coeffs[1]
        if guess_ordr[ii] == 11:
            if not fix_idl_bugs:
                # IDL: svshft is still its initial [-99, -999] here, so this always fires.
                ref = -999.0
            else:
                # evident intent: compare with the median shift of the orders measured so far
                ref = idl_median(shifts[:ii]) if ii > 0 else shft
            if abs(shft - ref) > 2:
                shft = ref
        shifts[ii] = shft
    return shifts, idl_median(shifts)


InteractiveFn = Callable[[int, np.ndarray, np.ndarray, np.ndarray, FitStr],
                         "tuple[np.ndarray, np.ndarray, FitStr] | None"]


def fit_pix_arc(arcimg: np.ndarray, piximg: np.ndarray, orderimg: np.ndarray, orders, lamp: str = "ThAr",
                guess: ArcSolution | str | Path | None = None, linelist: str | Path | None = None,
                sigrej: float = 2.5, interactive: InteractiveFn | None = None,
                fix_idl_bugs: bool = True, sv_aspec: np.ndarray | None = None) -> ArcSolution:
    """Port of ``Arcs/f_fitpixarc.pro`` (automatic path used by ``fire_arc2``; ``/NOEXTRAP``).

    Parameters
    ----------
    arcimg, piximg, orderimg
        Processed arc (or OH sky) frame, the pixel (tilt-rectified spectral
        coordinate) image and the order-number image, numpy ``[y, x]``.
    orders
        ``ordr_str.order`` (31..11).
    lamp
        ``'ThAr'`` or ``'OH'``: selects the default template and line list.
    guess, linelist
        Override the archived template / line list.
    interactive
        Optional replacement for IDL's ``/PINTER`` x_identify step. Called per
        order as ``interactive(order, spectrum, line_pix, line_wave, crude_fit)``
        with the automatically identified lines; return ``(pix, wave, fit)``
        to replace them and the fit, or None to keep the automatic result.
    sv_aspec
        Precomputed per-order spectra (skips :func:`extract_arc_spectra`).
    fix_idl_bugs
        True (default): order-11 template-shift check against the other orders' median;
        False: IDL's always-firing -999 replacement (module docstring, PUNCHLIST 19).

    Returns
    -------
    ArcSolution
        Same content as IDL's ``Arc_sol_####.fits.idl``. Orders where no fit
        could be made keep the template's fit, as in IDL.
    """
    lampkey = "THAR" if lamp.upper() in ("THAR", "AR") else "OH"
    if guess is None:
        guess = data_path(GUESS_FILES[lampkey])
    if not isinstance(guess, ArcSolution):
        guess = read_arc_solution(guess)
    lines_wave = read_linelist(linelist if linelist is not None else data_path(LINE_LISTS[lampkey]))
    orders = np.asarray(orders, dtype=int)
    nordr = orders.size

    if sv_aspec is None:
        sv_aspec = extract_arc_spectra(arcimg, piximg, orderimg, norders=nordr)
    guess_spec, guess_fits = _crossarc(guess, sv_aspec)
    for f in guess_fits:
        f.hsig = f.lsig = sigrej
        f.flg_rej, f.niter = 1, 3
    svgss = guess.guess_ordr

    # "restore, guessarc": the output starts as a copy of the template (sv_aspec kept).
    out = guess.copy()
    out.sv_aspec = sv_aspec
    shifts, shft = _template_shift(sv_aspec, guess_spec, guess.guess_ordr, orders, fix_idl_bugs=fix_idl_bugs)
    out.shifts, out.applied_shift = shifts, shft
    log.info("f_fitpixarc: applying median shift of %.3f pixels to the template", shft)

    for ii, jj in enumerate(orders):
        igss = np.nonzero(svgss == jj)[0]
        if igss.size != 1:
            out.notes.append(f"order {jj}: not in template")
            continue
        gfit = guess_fits[igss[0]]
        if not gfit.valid:
            out.notes.append(f"order {jj}: template order not valid")
            continue
        spec = sv_aspec[ii]
        flg = np.zeros(lines_wave.size, dtype=bool)
        lpix = np.zeros(lines_wave.size, dtype=np.float32)

        # First-round identification: re-centroid the shifted template lines.
        for ilin in range(int(out.sv_nlin[ii])):
            xguess = out.sv_pix[ii, ilin] + shft
            xmin = int(np.floor(max(xguess - 5, 0)))
            xmax = int(np.floor(min(xguess + 5, NPIX - 1)))
            if xmin > xmax or xguess < 0 or xguess > NPIX - 1 or xmax == xmin:
                continue
            x = xmin + np.arange(xmax - xmin)
            cent = centspln(x, spec[x])
            if abs(xguess - cent) < 4:
                out.sv_pix[ii, ilin] = cent
                mt = np.nonzero(lines_wave == out.sv_wv[ii, ilin])[0]
                if mt.size:
                    flg[mt[0]] = True
                    lpix[mt[0]] = cent
        gd = np.nonzero(flg)[0]
        if gd.size < 2:
            # IDL retries with x_templarc (not ported); if that fails the template is kept.
            log.warning("f_fitpixarc: order %d: <2 template lines found; keeping template fit", jj)
            out.notes.append(f"order {jj}: <2 lines, template kept")
            continue

        # Crude fit with the template's functional form.
        tmp_fit = gfit.copy(flg_rej=1, niter=3, maxrej=10, minpt=5, hsig=sigrej, lsig=sigrej, rms=0.0)
        fin_nord = gfit.nord
        if tmp_fit.nord >= gd.size:
            tmp_fit.nord = gd.size - 1
        r = x_fitrej(lpix[gd], lines_wave[gd], tmp_fit)
        if r is None:
            log.warning("f_fitpixarc: order %d: crude fit failed", jj)
            out.notes.append(f"order {jj}: crude fit failed, template kept")
            continue
        tmp_fit = r.fitstr
        resid = lines_wave - x_calcfit(lpix, tmp_fit)
        if np.count_nonzero(flg & (np.abs(resid) < 0.7)) < 2:
            ok = False
            rmax = 0.7
            while rmax < 5.0:
                rmax += 0.1
                if np.count_nonzero(flg & (np.abs(resid) < rmax)) >= 2:
                    ok = True
                    break
            if not ok:
                out.notes.append(f"order {jj}: crude-fit residuals too large, template kept")
                continue
        gdfit = np.nonzero(flg & (np.abs(resid) < 3.0))[0]
        ngd = gdfit.size
        fin_fit = tmp_fit.copy(nord=min(fin_nord, ngd - 1), rms=0.0)
        rej = out.rejstr
        rej["ngdf"][ii] = ngd
        rej["gdfpt"][ii, :ngd] = gdfit
        rej["gdfpx"][ii, :ngd] = lpix[gdfit]
        if ngd < 2:
            out.notes.append(f"order {jj}: <2 good lines, template kept")
            continue

        if interactive is not None:
            res = interactive(int(jj), spec, lpix[gdfit].astype(np.float64), lines_wave[gdfit], tmp_fit.copy())
        else:
            res = None
        if res is not None:      # IDL /PINTER: take the human-checked lines and fit as is
            pix_u, wv_u, fit_u = res
            n = len(pix_u)
            out.sv_nlin[ii] = n
            out.sv_pix[ii, :n] = pix_u
            out.sv_wv[ii, :n] = wv_u
            out.fits[ii] = fit_u
            rej["nrej"][ii] = 0
            continue

        r = x_fitrej(lpix[gdfit], lines_wave[gdfit], fin_fit)
        if r is None:
            fin_fit.nord -= 1
            # IDL passes ivar = sv_aspec[lines.pix] (1D index into the 2D array, i.e. order-index-0 row).
            ivar = sv_aspec.ravel()[np.clip(lpix[gdfit].astype(int), 0, sv_aspec.size - 1)]
            r = x_fitrej(lpix[gdfit], lines_wave[gdfit], fin_fit, ivar=ivar)
            if r is None:
                out.notes.append(f"order {jj}: re-fit failed, template kept")
                continue
        gdpt, rejpt = r.gdpt, r.rejpt
        n = gdpt.size
        out.sv_nlin[ii] = n
        out.sv_pix[ii, :n] = lpix[gdfit[gdpt]]
        out.sv_wv[ii, :n] = lines_wave[gdfit[gdpt]]
        rej["nrej"][ii] = rejpt.size
        if rejpt.size:
            rej["rejpt"][ii, :rejpt.size] = rejpt
            rej["rejwv"][ii, :rejpt.size] = lines_wave[gdfit[rejpt]]
        out.fits[ii] = r.fitstr
        wv = x_calcfit(np.arange(NPIX, dtype=np.float64), r.fitstr)
        dwv = abs(np.median(wv - np.roll(wv, 1)))
        log.info("f_fitpixarc: order %d NLIN=%d RMS=%.4f A (%.4f pix)", jj, n, r.fitstr.rms, r.fitstr.rms / dwv)
    return out


def wavelength_image(piximg: np.ndarray, orderimg: np.ndarray, sol: ArcSolution) -> np.ndarray:
    """``fire_arc2``: ``ArcImg = log10(x_calcfit(piximg, all_arcfit[order]))`` on the order footprint.

    float32 like IDL; zero outside the orders.
    """
    arcimg = np.zeros(piximg.shape, dtype=np.float32)
    for iord, o in enumerate(sol.guess_ordr):
        m = orderimg == o
        if m.any() and sol.fits[iord].valid:
            arcimg[m] = x_calcfit(piximg[m], sol.fits[iord])    # IDL piximg is double; stored as float
        elif m.any():
            log.warning("wavelength_image: no fit for order %d", o)
    pos = orderimg > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        arcimg[pos] = np.log10(arcimg[pos])
    return arcimg


def fire_arc2(arcframe: np.ndarray, piximg: np.ndarray, tset_slits: SlitSet | np.ndarray, orders, lamp: str,
              slit: float = 0.6, **kwargs) -> tuple[np.ndarray, ArcSolution]:
    """Port of ``Arcs/fire_arc2.pro`` after ``fire_proc``/``fire_makescipix``.

    ``tset_slits`` may be the trace set (:func:`read_tset_slits`) or an order
    image. Returns ``(log10_wavelength_image, solution)``. Extra keywords go
    to :func:`fit_pix_arc`.
    """
    orderimg = tset_slits if isinstance(tset_slits, np.ndarray) else ordermask_from_tset(tset_slits)
    par = arc_params(lamp, slit)
    sol = fit_pix_arc(arcframe, piximg, orderimg, orders, lamp=lamp, sigrej=par.sigrej, **kwargs)
    return wavelength_image(piximg, orderimg, sol), sol


# ---------------------------------------------------------------------------
# fire_thar_tweak
# ---------------------------------------------------------------------------
def read_oh_reference(order: int, path: str | Path | None = None) -> IdlBSpline:
    """Archived OH sky B-spline for an order (``Calib/FIRE_OH_BsplineSset.fits`` extension ``32-order``)."""
    path = path if path is not None else data_path("calib/FIRE_OH_BsplineSset.fits")
    row = fits.getdata(path, 32 - order)[0]
    return IdlBSpline.from_sset(row["FULLBKPT"], row["COEFF"], row["BKMASK"], int(row["NORD"]))


@dataclass
class TweakResult:
    logwave: np.ndarray           # corrected log10 wavelength image (float64), or the input if not applied
    medshift: float | None        # km/s; None if no correction was made
    dv_shift: np.ndarray          # per-order shifts that passed the correlation threshold (km/s)


def thar_tweak(logwave: np.ndarray, sky: np.ndarray, omask: np.ndarray, ref_sset: str | Path | None = None,
               ohcorr: float | None = None) -> TweakResult:
    """Port of ``Arcs/fire_thar_tweak.pro``.

    Parameters
    ----------
    logwave
        ThAr log10 wavelength image (``ArcImg``).
    sky
        ``fire_proc`` of the science frame (no flats, no bad-pixel fixing).
    omask
        ``xmrdfits(ordrfil)``, i.e. extension 0 of ``Flat/Orders_*.fits``
        (the FSR-trimmed order mask, not :func:`ordermask_from_tset`).
    ohcorr
        Existing ``OHCORR`` header value; a nonzero value means "already
        corrected" and the image is returned unchanged.

    The output, like IDL's, is float64 ``log10(10**logwave * gamma)`` on the
    *whole* image (so pixels outside the orders become ``log10(gamma)``).
    """
    if ohcorr:
        return TweakResult(logwave, None, np.zeros(0))
    tharwv = np.float32(10.0) ** logwave.astype(np.float32)
    flat_w, flat_s, flat_o = tharwv.ravel(), sky.ravel(), omask.ravel()
    dv_shift = []
    dv = np.float32(12.5 / 4.0)
    dloglam = np.float32(dv / np.float32(C_KMS))
    dlog10lam = np.float32(dloglam * np.float32(np.log10(np.exp(np.float32(1.0)))))
    lag = -50 + np.arange(100, dtype=np.float32)
    vel_offset = lag * dv
    fitwidth = 10
    for order in range(31, 10, -1):
        sel = np.nonzero((flat_o == order) & (flat_w > 7000))[0]
        if sel.size == 0:
            log.warning("thar_tweak: no good pixels in order %d; no correction", order)
            return TweakResult(logwave, None, np.asarray(dv_shift))
        sset_this = bspline_iterfit(flat_w[sel], flat_s[sel], bkspace=0.75)
        sset_arch = read_oh_reference(order, ref_sset)
        lam_min, lam_max = np.float32(flat_w[sel].min()), np.float32(flat_w[sel].max())
        npix = int(np.float32(np.log10(lam_max / lam_min)) / dlog10lam)
        xx = lam_min * np.float32(10.0) ** (np.arange(npix, dtype=np.float32) * dlog10lam)
        y_this = sset_this.value(xx)
        y_arch = sset_arch.value(xx)
        result = c_correlate(y_this, y_arch, lag)
        pk = int(np.nonzero(result == result.max())[0][0])
        if pk < fitwidth or pk > 99 - fitwidth:
            pk = 50
        if result.max() > 0.33:
            sl = slice(pk - fitwidth, pk + fitwidth + 1)
            coeffs = gaussfit(vel_offset[sl], result[sl])
            dv_shift.append(float(coeffs[1]))
    if not dv_shift:
        log.info("thar_tweak: no cross-correlation peak; wavelength solution not tweaked")
        return TweakResult(logwave, None, np.zeros(0))
    medshift = idl_median(dv_shift)
    gamma = np.sqrt((1.0 + medshift / C_KMS) / (1.0 - medshift / C_KMS))
    log.info("thar_tweak: dv = %.4f km/s", medshift)
    return TweakResult(np.log10(tharwv.astype(np.float64) * gamma), medshift, np.asarray(dv_shift))
