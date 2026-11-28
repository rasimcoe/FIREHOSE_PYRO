"""Wavelength solution for the FIRE prism: port of ``LowDispersion/fire_wavesolve_ld.pro`` and callees.

GUI "Solve Arc" (``firehose_ld.pro`` ``do_arc``) -> ``fire_wavesolve_ld`` (linelist ``NeAr_fire2.lst``):

* ``fire_proc(/maskbadpix)`` of the arc, LD orientation;
* ``fire_waveimg_ld``: the arc spectrum along the slit centre (``djs_iterstat`` mean of +-5 px per row),
  then ``fire_reidentify`` against the archived arc ``near_fed6.sav`` (``fire_wstruct_ld`` FIRE branch,
  ``REID = 1``): cross-correlation shift, a brute-force stretch (0.990-1.010), the archived line
  positions moved accordingly and re-centroided (``x_centspln``);
* ``long_wavepix``: line tilts traced across the slit, 2-D Legendre surface (:func:`long_wavepix`);
* ``long_wpix2image``: pixel image, and the wavelength image = the 1-D solution at each pixel.

Deviation (documented): in IDL ``fire_waveimg_ld`` always passes ``/ARC_INTER``, so the 1-D solution
always comes from the interactive ``x_identify`` tool, seeded with the reidentified lines and the
archived fit. Here the solution is computed automatically from the same seed: ``x_fitrej`` of the
reidentified line positions with the archived fit's settings (POLY order 10, 3 iterations, 3 sigma,
at most 10 rejected), i.e. what ``x_identify``'s fit gives if the user accepts the seed. The
interactive route is the Qt port of ``x_identify`` (:mod:`firehose_pyro.gui.arc_identify`), passed as
``fire_wavesolve_ld(identify=...)``.

Simplified (no product depends on it beyond QA and the CR-rejection PSF width): the arc-line FWHM
(``long_arc_fwhm`` + ``jfh_fit_reject``) is a Gaussian fit to each line within +-10 px and a
quadratic fit with rejection; its median is kept as ``fwhmset.MEDIAN``.

Images are LD orientation (raw layout): numpy ``[y, x]``, y = dispersion, x = across the slit.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import numpy as np
from astropy.io import fits

from firehose_pyro.echelle import _idl_numerics as idl
from firehose_pyro.echelle.arcfit import FitStr, x_calcfit, x_fitrej
from firehose_pyro.echelle.findobj import long_find_nminima
from firehose_pyro.echelle.proc import proc
from firehose_pyro.echelle.tilts import TiltSet, surf_trace2d, wpix2image
from firehose_pyro.echelle.traceset import SlitSet, xy2traceset
from firehose_pyro.longslit.slits import ld_orient
from firehose_pyro.paths import data_path

log = logging.getLogger(__name__)
F32 = np.float32

#: ``fire_wstruct_ld`` FIRE branch and ``fire_wavesolve_ld`` arguments.
WSTRUCT = dict(radius=3.0, sig_wpix=3.0, pkwdth=12.0, toler=4.0, mxshift=50.0, reid_file="longslit/near_fed6.fits")


# --------------------------------------------------------------------------- archive
@dataclass
class ArcArchive:
    arc: np.ndarray          # archived 1-D arc (2048)
    calib: FitStr            # archived 1-D fit (pixel -> Angstrom)
    wave: np.ndarray         # archived line wavelengths
    pix: np.ndarray          # archived line pixel positions
    flg_plt: np.ndarray


def load_archive(rel: str = WSTRUCT["reid_file"]) -> ArcArchive:
    """``restore, wstruct.REID_FILE`` (converted ``near_fed6.sav``): ``archive_arc``, ``calib``, ``lines``."""
    with fits.open(data_path(rel), memmap=False) as h:
        arc = np.asarray(h["ARCHIVE_ARC"].data, dtype=np.float64).ravel()
        c = h["CALIB"].data[0]
        names = [n.lower() for n in h["CALIB"].columns.names]
        ffit = np.asarray(c["ffit"], dtype=np.float64).ravel()
        if "ffit_n" in names:
            ffit = ffit[: int(c["ffit_n"])]
        calib = FitStr(func=str(c["func"]).strip(), nord=int(c["nord"]), nrm=np.asarray(c["nrm"], float),
                       lsig=float(c["lsig"]), hsig=float(c["hsig"]), niter=int(c["niter"]), minpt=int(c["minpt"]),
                       maxrej=int(c["maxrej"]), flg_rej=int(c["flg_rej"]), rms=float(c["rms"]), ffit=ffit)
        L = h["LINES"].data
        return ArcArchive(arc, calib, np.asarray(L["wave"], float), np.asarray(L["pix"], float),
                          np.asarray(L["flg_plt"], int))


# --------------------------------------------------------------------------- 1-D arc
def arc_spectrum(arcimg: np.ndarray, arcivar: np.ndarray, slits: SlitSet, box_rad: int = 5) -> np.ndarray:
    """``fire_waveimg_ld``: per row, the ``djs_iterstat`` (3 sigma) mean of the pixels within
    ``floor(trace-box_rad) .. ceil(trace+box_rad)`` that have ``ivar > 0``; trace = slit centre."""
    left, right = slits
    trace = 0.5 * (left.eval()[0] + right.eval()[0])
    ny, nx = arcimg.shape
    out = np.zeros(ny)
    for j in range(ny):
        lo, hi = max(int(np.floor(trace[j] - box_rad)), 0), min(int(np.ceil(trace[j] + box_rad)), nx - 1)
        sub, iv = arcimg[j, lo:hi + 1], arcivar[j, lo:hi + 1]
        sub = sub[iv > 0]
        out[j] = idl.djs_iterstat(sub, sigrej=3.0)[0] if sub.size else 0.0
    return out


def _convol_edge(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    """IDL ``convol(a, k, /edge_truncate)`` (centred, not normalised) for 1-D arrays."""
    m = k.size
    idx = np.clip(np.arange(a.size)[:, None] + np.arange(m)[None, :] - m // 2, 0, a.size - 1)
    return (a[idx] * k[None, :]).sum(axis=1)


def c2_correlate(x: np.ndarray, y: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """Port of xidl ``c2_correlate`` (double): normalised cross-correlation at integer lags."""
    xd, yd = x - x.mean(), y - y.mean()
    n = x.size
    out = np.empty(lags.size)
    for k, lag in enumerate(lags):
        lag = int(lag)
        out[k] = (xd[: n - lag] * yd[lag:]).sum() if lag >= 0 else (yd[: n + lag] * xd[-lag:]).sum()
    return out / np.sqrt((xd ** 2).sum() * (yd ** 2).sum())


@dataclass
class Reident:
    shift: float
    scale: float
    corr: float
    pix: np.ndarray          # reidentified, re-centroided line positions in the object arc
    wave: np.ndarray
    good: np.ndarray         # False where the re-centroid failed (IDL flg_plt = 0)
    pix_range: tuple | None = None   # (first line, last line, extrapolation) of the final solution


def fire_reidentify(arc_obj: np.ndarray, archive: ArcArchive, mxshift: int = 300) -> Reident:
    """Port of ``LowDispersion/fire_reidentify.pro`` up to the line re-centroiding (the interactive
    ``x_identify`` step is replaced by an automatic fit, see the module docstring)."""
    arc_obj = np.asarray(arc_obj, dtype=np.float64)
    arc_ref = archive.arc
    ny = arc_obj.size
    if arc_ref.size != ny and abs(arc_ref.size - ny) < 5:          # trim / pad kludge
        arc_ref = arc_ref[:ny] if arc_ref.size > ny else np.concatenate([arc_ref, np.zeros(ny - arc_ref.size)])
    step = np.arange(2 * mxshift) - mxshift
    sig_res = 4.0
    nhalf = int(sig_res) * 4
    xk = np.arange(2 * nhalf + 1) - nhalf
    kernel = np.exp(-0.5 * (xk / sig_res) ** 2) / (np.sqrt(2 * np.pi) * sig_res)   # gauss1(area=1)
    sm = lambda a: _convol_edge(idl.djs_median(a, width=60, boundary="reflect"), kernel)   # noqa: E731
    arc_obj_corr = np.minimum(arc_obj - sm(arc_obj), 1e6)
    arc_ref_corr = np.minimum(arc_ref - sm(arc_ref), 1e6)
    corr = c2_correlate(np.log10(np.maximum(arc_obj_corr, 1.0)), np.log10(np.maximum(arc_ref_corr, 1.0)), step)
    xpk = long_find_nminima(-corr, nfind=1, minsep=1, width=10)[0]          # in index units
    xpeak = float(np.interp(xpk, np.arange(step.size), step))
    ypeak = -float(np.interp(xpk, np.arange(step.size), corr))
    if xpeak > step.max() or xpeak < step.min() or ypeak > 1.0:
        max_corr, shift = 0.0, 0.0
    else:
        max_corr, shift = -ypeak, -xpeak
    if not (max_corr > 0.6 and abs(shift) <= 50.0):
        log.warning("fire_reidentify: no good correlated reference arc within 50 pixels (corr %.2f, shift %.1f)",
                    max_corr, shift)
    log.info("fire_reidentify: BEST XCORR %.2f  SHIFT=%.2f pix", max_corr, shift)

    xx = np.arange(2048, dtype=np.float64)
    scalevec = 0.99 + np.arange(21) * 0.001
    scalecor = np.zeros(scalevec.size)
    for i, s in enumerate(scalevec):
        x2 = (xx + shift - 1024) * s + 1024
        reb = np.interp(xx, x2, arc_ref_corr[:2048], left=0.0, right=0.0)    # Spextool interpspec
        scalecor[i] = (reb * arc_obj_corr[:2048]).sum()
    scale = float(scalevec[np.flatnonzero(scalecor == scalecor.max())[0]])

    pix = (archive.pix + shift - 1024) * scale + 1024
    good = np.ones(pix.size, dtype=bool)
    out = pix.copy()
    for i, g in enumerate(pix):
        gi = int(g)                                                            # IDL float subscript
        lo, hi = gi - 10, gi + 10
        if lo < 0 or hi > ny - 1:
            good[i] = False
            continue
        xn = idl.x_centspln(xx[lo:hi + 1], arc_obj_corr[lo:hi + 1])
        if xn == -1:
            good[i] = False
        else:
            out[i] = xn
    return Reident(shift, scale, max_corr, out, archive.wave.copy(), good & (archive.flg_plt == 1))


@dataclass
class LineState:
    """The line list as ``x_identify`` holds it: every list line, with its marked pixel position.

    ``marked`` is IDL ``flg_plt MOD 2 EQ 1``; ``wave_fit`` the fitted wavelength at ``pix``.
    """
    wave: np.ndarray
    name: np.ndarray
    qual: np.ndarray
    pix: np.ndarray
    marked: np.ndarray
    wave_fit: np.ndarray

    def copy(self) -> LineState:
        return LineState(*(np.array(a, copy=True) for a in (self.wave, self.name, self.qual, self.pix, self.marked,
                                                            self.wave_fit)))


def read_linelist(rel: str = "longslit/NeAr_fire2.lst") -> LineState:
    """``x_identify_PrsList`` (``readcol, FORMAT='D,I,A'``): wavelength, quality flag, name."""
    wave, qual, name = [], [], []
    for line in data_path(rel).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 3 and not line.lstrip().startswith(("#", ";")):
            wave.append(float(parts[0]))
            qual.append(int(float(parts[1])))
            name.append(parts[2])
    n = len(wave)
    return LineState(np.array(wave), np.array(name), np.array(qual, int), np.zeros(n), np.zeros(n, bool), np.zeros(n))


def seed_lines(reid: Reident, linelist: LineState | None = None, tol: float = 0.5) -> LineState:
    """``x_identify, INLIN=lines``: mark the list lines that were reidentified (matched by wavelength)."""
    st = (read_linelist() if linelist is None else linelist).copy()
    for i, w in enumerate(st.wave):
        j = np.flatnonzero(np.abs(reid.wave - w) < tol)
        if j.size and reid.good[j[0]]:
            st.pix[i], st.marked[i] = reid.pix[j[0]], True
    return st


def fit_lines(pix: np.ndarray, wave: np.ndarray, fitstr: FitStr):
    """The fit of ``x_identify``'s ``F`` key (``x1dfit``) with the current function settings: ``x_fitrej``.
    Returns the ``FitRejResult`` (None if it fails, e.g. fewer points than coefficients)."""
    return x_fitrej(np.asarray(pix, dtype=np.float64), np.asarray(wave, dtype=np.float64), fitstr.copy())


def auto_id_more(arc1d: np.ndarray, st: LineState, fitstr: FitStr, mxoff: float = 3.0, pksig: float = 5.0,
                 linpix: int = 5) -> LineState:
    """``x_identify``'s ``L`` key (find more lines given a solution), simplified from ``x_templarc``: every
    unmarked list line is predicted from the current fit, re-centroided (``x_centspln``, +-``linpix``)
    and marked if the centroid is within ``mxoff`` px of the prediction and the peak is ``pksig``
    times the local robust noise above the local median."""
    out = st.copy()
    xx = np.arange(arc1d.size, dtype=np.float64)
    wfit = x_calcfit(xx, fitstr)
    order = np.argsort(wfit)
    for i in np.flatnonzero(~out.marked):
        if not (wfit.min() < out.wave[i] < wfit.max()):
            continue
        p = float(np.interp(out.wave[i], wfit[order], xx[order]))
        lo, hi = int(round(p)) - linpix, int(round(p)) + linpix
        if lo < 0 or hi > arc1d.size - 1:
            continue
        c = idl.x_centspln(xx[lo:hi + 1], arc1d[lo:hi + 1])
        if c == -1 or abs(c - p) > mxoff:
            continue
        w0, w1 = max(int(p) - 40, 0), min(int(p) + 40, arc1d.size)
        med = np.median(arc1d[w0:w1])
        noise = 1.4826 * np.median(np.abs(arc1d[w0:w1] - med)) or 1.0
        if arc1d[int(round(c))] - med > pksig * noise:
            out.pix[i], out.marked[i] = c, True
    return out


#: Owner decision 2026-11-28: 1-D fit order 8 (the archived solution, IDL's seed, is POLY order 10; with
#: the ~37 NeAr lines order 8 fits to ~5 A rms while order 10 swings by ~800 A beyond the last line).
WAVE_NORD = 8


def solve_1d(reid: Reident, archive: ArcArchive, nord: int | None = WAVE_NORD):
    """Automatic replacement of ``x_identify``: ``x_fitrej`` of the reidentified lines with the archived
    fit's function and rejection settings, order ``nord`` (None: the archived order, 10). Returns the
    ``FitRejResult``."""
    fs = archive.calib.copy()
    if nord is not None:
        fs.nord = int(nord)
    res = x_fitrej(reid.pix[reid.good], reid.wave[reid.good], fs)
    if res is None:
        raise RuntimeError("fire_wavesolve_ld: 1-D wavelength fit failed")
    return res


def eval_wavelength(pix, fitstr: FitStr, pmin: float, pmax: float, extrapolate: str = "quadratic") -> np.ndarray:
    """The 1-D solution at pixel coordinates ``pix``, with a controlled extrapolation outside the arc
    lines' range ``[pmin, pmax]`` (owner decision 2026-11-28; IDL evaluates the polynomial everywhere):
    ``'quadratic'`` continues from each end with the fit's value, slope and curvature there (a polynomial of
    order 8-10 is unstable beyond its last point); ``'none'`` evaluates the fit everywhere (IDL)."""
    pix = np.asarray(pix, dtype=np.float64)
    lam = np.asarray(x_calcfit(pix, fitstr), dtype=np.float64)
    if extrapolate == "none":
        return lam
    h = 1.0
    for edge, sel in ((pmin, pix < pmin), (pmax, pix > pmax)):
        if not np.any(sel):
            continue
        e3 = np.asarray(x_calcfit(np.array([edge - h, edge, edge + h]), fitstr), dtype=np.float64)
        d1 = (e3[2] - e3[0]) / (2 * h)
        d2 = (e3[2] - 2 * e3[1] + e3[0]) / h ** 2
        dx = pix[sel] - edge
        lam[sel] = e3[1] + d1 * dx + 0.5 * d2 * dx ** 2
    return lam


# --------------------------------------------------------------------------- long_wavepix
def _trace_fit(yset: np.ndarray, xpos: np.ndarray, ncoeff: int, maxdev: float | None) -> np.ndarray:
    """``xy2traceset, yset, xpos, ncoeff=, yfit=, maxdev=`` on (ns, ntrace) arrays; returns yfit (ns, ntrace)."""
    _, yfit, _ = xy2traceset(yset.T.astype(np.float64), xpos.T.astype(np.float64), ncoeff=ncoeff, maxdev=maxdev)
    return yfit.T.astype(F32)


def _avg_trace(xp, xf, peak_pos0, yset, me, ncoeff, relax_from=None):
    """Average line trace of ``long_wavepix``: keep lines whose median and mid-slit deviations from their
    fits are below ``me`` (2x if fewer than 3; IDL's relaxed test uses the first-pass arrays), stack them
    relative to their start positions (``djs_avsigclip``, 2 sigma) and fit. None if <= 1 line survives."""
    ns = xp.shape[0]
    dev = np.abs(xp - xf)
    mad = np.median(dev, axis=0)
    good = (mad < me) & (dev[ns // 2] < me)
    if int(good.sum()) <= 1:
        return None
    if int(good.sum()) < 3:
        d2 = np.abs(relax_from[0] - relax_from[1]) if relax_from is not None else dev
        good = (mad < 2 * me) & (d2[ns // 2] < 2 * me)
    temp = xf[:, good].astype(np.float64) - peak_pos0[good][None, :]
    avg = idl.djs_avsigclip(temp, 1, sigrej=2.0) if good.sum() > 1 else temp[:, 0]
    return _trace_fit(yset[:, :1], np.asarray(avg, F32)[:, None], ncoeff, None)[:, 0]


def long_wavepix(arcimg: np.ndarray, slits: SlitSet, fwhm: float = 3.0, box_radius: float = 3.0,
                 pkwdth: float = 12.0, toler: float = 4.0, med_err: float = 0.1, nsig: float = 30.0,
                 arc_ncoeff: int = 3) -> TiltSet:
    """Port of xidl ``Spec/Longslit/pro/Wave/long_wavepix.pro`` (no ``PIXIMG_IN``), with the arguments of
    ``fire_wavesolve_ld`` (``fwhm=3, box_radius=wstruct.radius, sig_thresh=wstruct.sig_wpix,
    pkwdth=12, toler=4``). LD orientation; returns the per-slit 2-D tilt surfaces."""
    arc = np.asarray(arcimg, dtype=F32)
    ny, nx = arc.shape
    left, right = slits.edges()                                    # (ny, nslit)
    edge_sep = right - left
    nslit = slits.nslit
    med_width = np.median(edge_sep, axis=0)
    slit_order = np.argsort(med_width, kind="stable")[::-1]
    slit_margin, nave, fordr, maxshifte, maxshift0 = -1, 5, 9, 3.0, 3.0
    coeff2d = np.zeros((nslit, 5, 5), dtype=F32)
    nlines = np.zeros(nslit, dtype=int)
    bad: list[int] = []
    me = F32(med_err)
    for jslit in slit_order:
        jslit = int(jslit)
        nr = 2 * (int(np.ceil(med_width[jslit])) // 2)
        ns = max(nr + 2 * slit_margin + 1, 1)
        ss = ((np.arange(ns, dtype=F32) - F32(slit_margin)) / F32(nr)).astype(F32)
        xpos = left[:, jslit, None] + ss[None, :].astype(np.float64) * edge_sep[:, jslit, None]
        rect = idl.interpolate_cubic_rows(arc, xpos).T.astype(F32)              # (ns, ny)
        mid = int(np.floor(ns * 0.5 + 0.5))
        lo, hi = int(np.floor(mid - box_radius)), int(np.ceil(mid + box_radius))
        arc1d = np.array([idl.djs_iterstat(rect[lo:hi + 1, j].astype(np.float64), sigrej=2.0)[1] for j in range(ny)],
                         dtype=F32)
        fp = dict(pkwdth=pkwdth, toler=toler, thin=True, nordb=fordr, fweight=False)
        sm = idl.idl_smooth(arc1d, 3)
        peak_pos0 = idl.x_fndpeaks(sm, nsig=nsig, **fp)
        sigvec = [25.0, 20.0, 15.0, 10.0, 7.0]
        isig = 0
        while (peak_pos0.size == 0 or peak_pos0.size <= 5) and isig <= 4:
            peak_pos0 = idl.x_fndpeaks(sm, nsig=sigvec[isig], **fp)
            isig += 1
        if peak_pos0.size == 0:
            log.warning("long_wavepix: no arc lines found in slit %d", jslit + 1)
            bad.append(jslit)
            continue
        tc = dict(radius=float(fwhm), nave=nave, maxshift0=maxshift0, maxshift=maxshifte)
        peaks, yset = idl.trace_crude(rect, peak_pos0, mid, **tc)
        peakfit = peaks
        for _ in range(5):
            peaks_recenter, _ = idl.trace_fweight(rect, peakfit, yset, radius=float(fwhm))
            peakfit = _trace_fit(yset, peaks_recenter, arc_ncoeff, me)

        tracefit = _avg_trace(peaks_recenter, peakfit, peak_pos0, yset, me, arc_ncoeff)
        if tracefit is None:
            log.warning("long_wavepix: not enough lines in slit %d; skipping", jslit + 1)
            bad.append(jslit)
            continue
        xfit1 = (tracefit[:, None].astype(np.float64) + peak_pos0[None, :]).astype(F32)
        for _ in range(12):
            xpos1, _ = idl.trace_fweight(rect, xfit1, yset, radius=float(fwhm))
            xfit1 = _trace_fit(yset, xpos1, arc_ncoeff, me)
        xfit2 = xfit1
        for _ in range(12):
            xpos2, _ = idl.trace_gweight(rect, xfit2, yset, sigma=float(F32(fwhm) / F32(2.3548)))
            xfit2 = _trace_fit(yset, xpos2, arc_ncoeff, me)
        tracefit2 = _avg_trace(xpos2, xfit2, peak_pos0, yset, me, arc_ncoeff, relax_from=(peaks_recenter, peakfit))
        if tracefit2 is None:
            log.warning("long_wavepix: not enough lines in slit %d; skipping", jslit + 1)
            bad.append(jslit)
            continue
        peak_pos1 = peak_pos0
        xfit1 = (tracefit2[:, None].astype(np.float64) + peak_pos1[None, :]).astype(F32)
        yset = np.repeat(np.arange(ns, dtype=F32)[:, None], peak_pos1.size, axis=1)
        for _ in range(12):
            xpos1, _ = idl.trace_fweight(rect, xfit1, yset, radius=float(fwhm))
            xfit1 = _trace_fit(yset, xpos1, arc_ncoeff, me)
        xfit2 = xfit1
        for _ in range(12):
            xpos2, _ = idl.trace_gweight(rect, xfit2, yset, sigma=float(F32(fwhm) / F32(2.3548)))
            xfit2 = _trace_fit(yset, xpos2, arc_ncoeff, me)
        peaks_recenter, peakfit = xpos2, xfit2
        dev = np.abs(peaks_recenter - peakfit)
        mad = np.median(dev, axis=0).astype(F32)
        good = (mad < me) & (dev[ns // 2] < me)
        ng = int(good.sum())
        ncoeff = 2 if nr < 20 else 3
        wcoeff = ncoeff + 1
        if ng < wcoeff:
            log.warning("long_wavepix: not enough lines found %d < %d (slit %d)", ng, wcoeff, jslit + 1)
            bad.append(jslit)
            continue
        nlines[jslit] = ng
        xerr = np.repeat(mad[good][None, :], ns, axis=0)
        t = (2.0 * (peaks_recenter[:, good] - 0.0) / (ny - 1.0) - 1.0).astype(F32)
        y = (2.0 * np.repeat(ss[:, None], ng, axis=1) - 1.0).astype(F32)
        xcen = np.repeat(peakfit[ns // 2, good][None, :], ns, axis=0)
        res = surf_trace2d(t, y, xcen, xerr, nycoeff=ncoeff, ntcoeff=wcoeff)
        coeff2d[jslit, :wcoeff, :ncoeff] = np.asarray(res).reshape(ncoeff, wcoeff).T.astype(F32)
    return TiltSet(coeff2d=coeff2d, xmin=0.0, xmax=float(ny - 1), dims=(nx, ny), bad_slits=bad, nlines=nlines)


# --------------------------------------------------------------------------- FWHM (simplified)
def line_fwhm(arc1d: np.ndarray, pix: np.ndarray, maxsep: int = 10) -> np.ndarray:
    """Gaussian FWHM of each line within +-maxsep px (stands in for ``long_arc_fwhm``)."""
    out = np.zeros(pix.size)
    xx = np.arange(arc1d.size, dtype=np.float64)
    for i, p in enumerate(pix):
        lo, hi = max(int(round(p - maxsep)), 0), min(int(round(p + maxsep)), arc1d.size - 1)
        try:
            a = idl.gaussfit(xx[lo:hi + 1], np.asarray(arc1d[lo:hi + 1], dtype=np.float64))
            out[i] = 2.35482 * abs(float(a[2])) if np.isfinite(a[2]) and abs(a[2]) < maxsep else 0.0
        except Exception:                                   # noqa: BLE001  (no fit -> FWHM 0, as IDL)
            out[i] = 0.0
    return out


# --------------------------------------------------------------------------- driver
@dataclass
class ArcSolution:
    waveimg: np.ndarray       # Angstrom (vacuum, as the line list), 0 outside the slit
    piximg: np.ndarray
    tset2d: TiltSet
    fit: object               # FitRejResult (1-D pixel -> wavelength)
    reid: Reident
    arc1d: np.ndarray
    fwhm: np.ndarray
    fwhm_median: float
    interactive: bool = False


def fire_wavesolve_ld(arcfile: str | os.PathLike, slits: SlitSet, outfile: str | os.PathLike | None = None,
                      archive: ArcArchive | None = None, identify=None, nord: int | None = WAVE_NORD,
                      extrapolate: str = "quadratic") -> ArcSolution:
    """GUI "Solve Arc": arc -> 1-D solution -> tilts -> wavelength image.

    ``identify`` (optional; the GUI passes the Qt line-ID dialog, IDL ``x_identify``): called as
    ``identify(arc1d, lines, fitstr, fit)`` with the seeded :class:`LineState`, the archived fit
    settings and the automatic fit; returns ``(lines, fit)`` (a :class:`LineState` and a
    ``FitRejResult``) or None to keep the automatic solution. Without it the solution is automatic.

    Writes ``Arcs/ArcImg_####.fits``: ext 0 wavelength image (float64), ext 1 ``PIXSET`` (tilt
    coefficients), ext 2 ``FWHMSET`` (median FWHM), ext 3 ``LINES`` (lines used, QA), ext 4 ``FIT``.
    """
    fr = proc(str(arcfile), maskbadpix=True)
    arcimg, arcivar = ld_orient(fr.flux), ld_orient(fr.ivar)
    archive = load_archive() if archive is None else archive
    arc1d = arc_spectrum(arcimg, arcivar, slits)
    reid = fire_reidentify(arc1d, archive)
    fit = solve_1d(reid, archive, nord=nord)
    interactive = False
    if identify is not None:
        got = identify(arc1d, seed_lines(reid), archive.calib.copy(), fit)
        if got is not None:
            lines, fit = got
            m = lines.marked
            reid = Reident(reid.shift, reid.scale, reid.corr, lines.pix[m].copy(), lines.wave[m].copy(),
                           np.ones(int(m.sum()), dtype=bool))
            interactive = True
    log.info("fire_wavesolve_ld: %d lines, rms %.2f A, shift %.1f px, scale %.3f", fit.gdpt.size,
             fit.fitstr.rms, reid.shift, reid.scale)
    tset2d = long_wavepix(arcimg, slits, fwhm=3.0, box_radius=WSTRUCT["radius"], pkwdth=WSTRUCT["pkwdth"],
                          toler=WSTRUCT["toler"])
    piximg = wpix2image(tset2d, slits, fix_wpix2image_bug=True)
    from firehose_pyro.echelle.ordermask import slits2mask
    inslit = slits2mask(slits) > 0
    waveimg = np.zeros_like(piximg)
    used_pix = reid.pix[np.flatnonzero(reid.good)[fit.gdpt]]
    pmin, pmax = float(used_pix.min()), float(used_pix.max())
    waveimg[inslit] = eval_wavelength(piximg[inslit], fit.fitstr, pmin, pmax, extrapolate=extrapolate)
    reid.pix_range = (pmin, pmax, extrapolate)
    fw = line_fwhm(arc1d, reid.pix[reid.good])
    fwg = fw[fw > 0]
    fwhm_median = float(np.median(fwg)) if fwg.size else 0.0
    sol = ArcSolution(waveimg, piximg, tset2d, fit, reid, arc1d, fw, fwhm_median, interactive)
    if outfile is not None:
        write_arcimg(outfile, sol, fr.hdr)
    return sol


def read_arcimg(path: str | os.PathLike) -> tuple[np.ndarray, TiltSet, float]:
    """Read ``Arcs/ArcImg_####.fits``: ``(waveimg, tset2d, fwhm_median)``."""
    with fits.open(path, memmap=False) as h:
        waveimg = np.asarray(h[0].data, dtype=np.float64)
        p = h["PIXSET"].data
        coeff2d = np.array([np.asarray(c, dtype=F32).reshape(5, 5) for c in p["COEFF2D"]])
        ny, nx = waveimg.shape
        t = TiltSet(coeff2d=coeff2d, xmin=float(p["XMIN"][0]), xmax=float(p["XMAX"][0]), ymin=float(p["YMIN"][0]),
                    ymax=float(p["YMAX"][0]), dims=(nx, ny), nlines=np.asarray(p["NLINES"]))
        fw = float(h["FWHMSET"].data["MEDIAN"][0])
    return waveimg, t, fw


def write_arcimg(path: str | os.PathLike, sol: ArcSolution, header: fits.Header | None = None) -> None:
    hdr = fits.Header() if header is None else header.copy()
    for k in ("SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "EXTEND", "BZERO", "BSCALE"):
        hdr.remove(k, ignore_missing=True, remove_all=True)
    hdr["ARCSHIFT"] = (sol.reid.shift, "reidentify shift vs archived arc (px)")
    hdr["ARCSCALE"] = (sol.reid.scale, "reidentify stretch vs archived arc")
    hdr["ARCCORR"] = (sol.reid.corr, "cross-correlation with archived arc")
    hdr["WAVERMS"] = (sol.fit.fitstr.rms, "1-D fit rms (Angstrom)")
    hdr["NLINES"] = (int(sol.fit.gdpt.size), "lines kept in the 1-D fit")
    hdr["WAVEAUTO"] = (not sol.interactive, "T: automatic fit; F: interactive line ID")
    hdr["WAVEORD"] = (int(sol.fit.fitstr.nord), "1-D fit order")
    pr = getattr(sol.reid, "pix_range", None)
    if pr is not None:
        hdr["WAVEPMIN"] = (pr[0], "first arc line used (pixel)")
        hdr["WAVEPMAX"] = (pr[1], "last arc line used (pixel)")
        hdr["WAVEXTR"] = (pr[2], "extrapolation beyond the lines")
    t = sol.tset2d
    pix = fits.BinTableHDU.from_columns([
        fits.Column("COEFF2D", "25E", dim="(5, 5)", array=t.coeff2d.astype(np.float32)),
        fits.Column("XMIN", "E", array=np.full(t.coeff2d.shape[0], t.xmin, np.float32)),
        fits.Column("XMAX", "E", array=np.full(t.coeff2d.shape[0], t.xmax, np.float32)),
        fits.Column("YMIN", "E", array=np.full(t.coeff2d.shape[0], t.ymin, np.float32)),
        fits.Column("YMAX", "E", array=np.full(t.coeff2d.shape[0], t.ymax, np.float32)),
        fits.Column("NLINES", "J", array=np.asarray(t.nlines, np.int32))], name="PIXSET")
    fwh = fits.BinTableHDU.from_columns([fits.Column("MEDIAN", "E", array=np.array([sol.fwhm_median], np.float32))],
                                        name="FWHMSET")
    used = np.zeros(sol.reid.pix.size, dtype=bool)
    used[np.flatnonzero(sol.reid.good)[sol.fit.gdpt]] = True
    lines = fits.BinTableHDU.from_columns([
        fits.Column("WAVE", "D", array=sol.reid.wave), fits.Column("PIX", "D", array=sol.reid.pix),
        fits.Column("CENTROIDED", "L", array=sol.reid.good), fits.Column("USED", "L", array=used)], name="LINES")
    fs = sol.fit.fitstr
    fit = fits.BinTableHDU.from_columns([
        fits.Column("FUNC", "8A", array=np.array([fs.func])), fits.Column("NORD", "J", array=np.array([fs.nord])),
        fits.Column("NRM", "2D", array=np.array([fs.nrm])),
        fits.Column("FFIT", f"{len(fs.ffit)}D", array=np.array([fs.ffit])),
        fits.Column("RMS", "D", array=np.array([fs.rms]))], name="FIT")
    fits.HDUList([fits.PrimaryHDU(sol.waveimg.astype(np.float64), header=hdr), pix, fwh, lines, fit]).writeto(
        path, overwrite=True)
