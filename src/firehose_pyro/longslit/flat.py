"""Pixel flat for the FIRE prism: port of ``LowDispersion/fire_superflat_ld.pro`` and
``fire_superflat_work.pro`` (FIRE's copy of LowRedux ``long_superflat``), with LowRedux
``long_flatfield_specillum`` (J. Hennawi, D. Schlegel, S. Burles).

GUI "Make Flat" (``firehose_ld.pro`` ``do_flat``): the blue and red dome flats are blended with a
smooth weight (blue below ``splitrow``, red above; the transition is a Gaussian-smoothed step,
sigma 100 rows, reaching zero blue weight at ``splitrow + 300``), then the composite is fit, per slit,
by a spectral B-spline (in log counts, along the pixel image) times a slit-illumination B-spline
times a smooth polynomial-in-slit-position correction; the pixel flat is the composite divided by
that model (1 outside the slit and within 4 px of its edges).

Deviations (fixed by default; ``fix_idl_bugs=False`` reproduces IDL):

* (a) ``fire_superflat_ld`` tests an undefined variable (``imgarr``) before combining the flats, so the
  sigma-clipped combine never runs and IDL's array arithmetic keeps only the *first* blue and the
  *first* red flat. Fixed: each set is combined with ``djs_avsigclip`` (IDL's ``sigrej`` table).
* (g) ``long_flatfield_specillum`` multiplies the spectral model in the input pixel order by
  arrays in wavelength-sorted order (``specmodel1`` vs ``illummodel1[xs]``, ``image[xs]``), so the
  model is scrambled among pixels of similar wavelength (the slit tilt spans ~10 rows on the test
  night). Fixed: ``specmodel1[xs]``.
* Owner decision (2026-11-28): the pixel flat is 1.0 above 2.0 um (:data:`FLAT_MAX_WAVE`,
  :func:`lamp_limit`), where the dome lamp does not dominate (the flat's structure there, multiplied by
  a sky ~70x the object, wrecked the K band; IDL never noticed because its flat was applied rotated).
* Owner decision (2026-11-28): the "blue" flat is whichever set is brighter at the blue (low) rows;
  if the two inputs are the other way round they are swapped, with a warning. (IDL takes the GUI
  fields as given.)

Not ported (unreachable from the GUI call): illumination flats (``ILLUM``/``use_illum``), the
Keck/NIRSPEC flexure shift, breakpoint reuse between files (``temppillum0`` is a typo in IDL, so it
never happens), the temporary files and the ``/CHK`` plots.

LD orientation (raw layout): numpy ``[y, x]``, y = dispersion (blue at low rows), x = across the slit.
"""
from __future__ import annotations

import logging
import os
from collections.abc import Sequence

import numpy as np
from astropy.io import fits
from scipy.signal import fftconvolve

from firehose_pyro.echelle import _extract_numerics as xn
from firehose_pyro.echelle._idl_numerics import djs_avsigclip, djs_median
from firehose_pyro.echelle.ordermask import slits2mask, slits2x
from firehose_pyro.echelle.proc import ADDERR, oscan, read_raw
from firehose_pyro.echelle.tilts import TiltSet, wpix2image
from firehose_pyro.echelle.traceset import SlitSet
from firehose_pyro.longslit.slits import ld_orient

log = logging.getLogger(__name__)
F32 = np.float32


def _sigrej(n: int) -> float:
    """``fire_superflat_ld`` / ``long_superflat`` rejection threshold for ``n`` frames."""
    return {1: 1.0, 2: 1.0, 3: 1.1, 4: 1.3, 5: 1.6, 6: 1.9}.get(n, 2.0)


def blend_weight(splitrow: int, ny: int = 2048, sig: float = 100.0) -> np.ndarray:
    """``fire_superflat_ld`` blue-flat weight per row: IDL's circular FFT convolution of a step with a
    Gaussian, read back with an offset, zeroed from ``splitrow + 3 sig``, normalised to 1. In effect 1
    below ``splitrow - 3 sig``, 0.5 at ``splitrow``, 0 above ``splitrow + 3 sig``."""
    splitrow = max(int(splitrow), 600)
    n = 2 * ny
    wt = np.zeros(n)
    wt[splitrow:] = 1.0
    gs = np.exp(-(np.arange(n) - float(ny)) ** 2 / (2 * sig ** 2))
    tmp = np.fft.ifft(np.fft.fft(wt) * np.fft.fft(gs)).real
    w = tmp[(ny - splitrow) + np.arange(ny)]
    w[int(splitrow + 3.0 * sig):] = 0.0
    return w / w.max()


def _read_stack(files: Sequence[str | os.PathLike]) -> tuple[np.ndarray, fits.Header]:
    imgs, hdr = [], None
    for f in files:
        img, h = read_raw(str(f))
        imgs.append(img.astype(F32))
        hdr = h if hdr is None else hdr
    return np.array(imgs), hdr


def composite_flat(blue: Sequence[str | os.PathLike], red: Sequence[str | os.PathLike], splitrow: int = 1150,
                   fix_idl_bugs: bool = True, auto_order: bool = True) -> tuple[np.ndarray, fits.Header, dict]:
    """``fire_superflat_ld``: the blended raw flat (DN, raw layout = LD orientation) and its header.

    Returns ``(composite, header, info)``; ``info`` records the blue/red choice and the levels.
    """
    if splitrow < 600:
        log.warning("fire_superflat_ld: red/blue split reset to y=600")
    bstack, hdr = _read_stack(blue)
    rstack, _ = _read_stack(red)
    nflat = len(blue) + len(red)
    if fix_idl_bugs:
        sig = _sigrej(nflat)
        bflat = djs_avsigclip(bstack, 0, sigrej=sig) if len(blue) > 1 else bstack[0]
        rflat = djs_avsigclip(rstack, 0, sigrej=sig) if len(red) > 1 else rstack[0]
    else:                                       # IDL: the combine is skipped; only the first frame survives
        bflat, rflat = bstack[0], rstack[0]
    w = blend_weight(splitrow, bflat.shape[0])
    lo = slice(0, max(int(splitrow) - 300, 50))
    bl, rl = float(np.percentile(bflat[lo], 95)), float(np.percentile(rflat[lo], 95))   # illuminated pixels
    info = {"blue_level": bl, "red_level": rl, "swapped": False}
    if auto_order and rl > bl:
        log.warning("fire_superflat_ld: the 'red' flat is brighter at the blue rows (%.0f vs %.0f DN); "
                    "using it as the blue flat", rl, bl)
        bflat, rflat = rflat, bflat
        info["swapped"] = True
    comp = (w[:, None] * bflat + (1.0 - w[:, None]) * rflat).astype(F32)
    return comp, hdr, info


def flatfield_specillum(x, y, image, invvar, slitwidth: float, npoly: int = 7, slitsamp: float = 5.0,
                        specsmoothsamp: float = 50.0, illum_thresh: float = 0.03, xsamp: float = 0.8,
                        fix_order: bool = True) -> np.ndarray:
    """Port of LowRedux ``long_flatfield_specillum`` with ``/PIXFIT``: returns ``modelfit`` (input order).

    ``x`` = pixel image (spectral coordinate), ``y`` = slit position 0..1. ``fix_order`` = deviation (g).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    image = np.asarray(image, dtype=np.float64)
    invvar = np.asarray(invvar, dtype=np.float64)
    npix = x.size
    xrange = x.max() - x.min()
    if xrange <= 0:
        raise ValueError("long_flatfield_specillum: no range found in x")
    nxbkpt = int(xrange / xsamp) + 1
    xs = np.argsort(x, kind="stable")
    log_image = np.log(np.maximum(image, 1.0))
    good_log = (image > 1) & (invvar > 0)
    log_ivar = good_log.astype(np.float64)
    xsort = x[xs]
    these = np.flatnonzero(good_log[xs])
    fullbkpt, _ = xn.bspline_bkpts(xsort[these], nord=4, everyn=npix / nxbkpt)
    spec = xn.bspline_longslit(xsort, log_image[xs], log_ivar[xs], np.ones(npix), fullbkpt=fullbkpt, nord=4,
                               upper=0.5, lower=0.5, maxrej=5, groupbadpix=True, inmask=good_log[xs])
    specfit1 = spec.yfit
    specmodel1 = np.zeros(npix)
    specmodel1[xs] = np.exp(specfit1)

    # ---- slit illumination
    ys = np.argsort(y, kind="stable")
    npad = 10000
    yresln = slitsamp / slitwidth
    filtimg = image[ys] / np.maximum(specmodel1[ys], 1.0)
    isamp = np.arange(npix // 10) * 10
    samp_width = int(np.ceil(isamp.size * yresln))
    illumquick1 = djs_median(filtimg[isamp], width=samp_width, boundary="reflect")
    ysi = y[ys[isamp]]
    stat = (ysi > 0.1) & (ysi < 0.9)
    mean = float(np.mean(illumquick1[stat]))
    illum_max = float(np.max(np.abs(illumquick1[stat] / mean - 1.0)))
    pad_lo = -0.2 + 0.2 * np.arange(npad) / (npad - 1.0)
    pad_hi = 1.0 + np.arange(npad) / (npad - 1.0) * 0.2
    flat_illum = True
    if illum_max > illum_thresh / 3.0:
        illumquick = np.interp(y[ys], ysi, illumquick1)
        chi = (image[ys] - specmodel1[ys] * illumquick) * np.sqrt(invvar[ys])
        ifit = np.flatnonzero((invvar[ys] > 0.0) & (np.abs(chi) < 10.0))
        nmed = ifit.size
        med_width = int(np.ceil(nmed * yresln))
        normimg = djs_median(filtimg[ifit], width=med_width, boundary="reflect")
        sig_res = med_width // 15
        nhalf = int(sig_res) * 4
        if sig_res > 0:
            xk = np.arange(2 * nhalf + 1) - nhalf
            kern = np.exp(-0.5 * (xk / sig_res) ** 2) / (np.sqrt(2 * np.pi) * sig_res)
            # IDL convol(/edge_truncate): edge-padded correlation (kern is symmetric)
            h = kern.size // 2
            padded = np.pad(normimg, (h, kern.size - 1 - h), mode="edge")
            normimg = fftconvolve(padded, kern[::-1], mode="valid")
        yf = y[ys[ifit]]
        st2 = (yf > 0.1) & (yf < 0.9)
        normimg = normimg / float(np.mean(normimg[st2]))
        lmed = float(np.median(normimg[:10]))
        rmed = float(np.median(normimg[nmed - 10:nmed]))
        imask = (specmodel1[ys[ifit]] > 1) & (invvar[ys[ifit]] > 0.0) & np.isfinite(normimg)
        if float(np.max(np.abs(normimg[st2] - 1.0))) > illum_thresh:
            flat_illum = False
            yin = np.concatenate([pad_lo, yf, pad_hi])
            normin = np.concatenate([np.full(npad, lmed), normimg, np.full(npad, rmed)])
            maskin = np.concatenate([np.ones(npad), imask.astype(float), np.ones(npad)])
    if flat_illum:
        log.info("long_flatfield_specillum: no illumination function applied (fluctuations below threshold)")
        yin = np.concatenate([pad_lo, y[ys], pad_hi])
        normin = np.ones(yin.size)
        maskin = np.ones(yin.size)
    ybkpt, _ = xn.bspline_bkpts(yin, nord=4, bkspace=yresln / 10.0)
    ill = xn.bspline_longslit(yin, normin, maskin, np.ones(yin.size), fullbkpt=ybkpt, upper=5.0, lower=5.0)

    # ---- illumination + scattered light (PIXFIT)
    illummodel1 = np.zeros(npix)
    illummodel1[ys] = xn.bspline_valu(y[ys], ill.sset)
    spec_xs = specmodel1[xs] if fix_order else specmodel1          # deviation (g)
    basis = np.vander(2.0 * y[xs] - 1.0, npoly, increasing=True)    # idlutils fpoly
    model0 = spec_xs * illummodel1[xs]
    inmask = (invvar[xs] > 0.0) & (np.abs((image[xs] - model0) * np.sqrt(invvar[xs])) < 15.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        imag_norm = np.where(model0 != 0, image[xs] / model0, 0.0)
    ivar_norm = inmask / 0.01 ** 2
    sm_these = np.flatnonzero(inmask)
    if sm_these.size < 10:
        raise RuntimeError("long_flatfield_specillum: the spectral model failed (no pixels within 15 sigma)")
    bk2, _ = xn.bspline_bkpts(xsort[sm_these], nord=4, bkspace=specsmoothsamp)
    sc = xn.bspline_longslit(xsort, imag_norm, ivar_norm, basis, fullbkpt=bk2, nord=4, maxrej=10, groupbadpix=True,
                             upper=3.0, lower=3.0, inmask=inmask)
    yfit = sc.yfit if np.sum(sc.yfit) > 1e-6 else np.ones(npix)
    modelfit = np.zeros(npix)
    modelfit[xs] = yfit * model0
    return modelfit


def fire_superflat_work(comp_dn: np.ndarray, hdr: fits.Header, slits: SlitSet, tset2d: TiltSet | None,
                        npoly: int = 7, fix_idl_bugs: bool = True) -> np.ndarray:
    """``fire_superflat_work`` for one composite flat (pixel flat only): ``fire_proc`` units (electrons),
    per-slit model, flat = image / model; 1 outside the slit and on the edge mask (``TOL_EDG`` 4)."""
    flux, ivar = oscan(np.asarray(comp_dn, dtype=F32), hdr)          # fire_proc of the composite (raw DN)
    gmask = (ivar > 0).astype(F32)                                   # fire_proc's ADDERR term
    ivar = (gmask / (1.0 / (ivar + (1 - gmask)) + ADDERR ** 2 * np.abs(flux) ** 2)).astype(F32)
    image, invvar = ld_orient(flux).astype(np.float64), ld_orient(ivar).astype(np.float64)
    ny, nx = image.shape
    left, right = slits
    midwidth = right.coeff[:, 0] - left.coeff[:, 0]
    ximg, edgmask = slits2x(slits, tol_edg=4.0)
    slitmask = slits2mask(slits) * ((ximg > 0.0) & (ximg < 1.0))
    piximg = wpix2image(tset2d, slits) if tset2d is not None else np.repeat(np.arange(ny, dtype=float)[:, None],
                                                                           nx, axis=1)
    flat = np.ones((ny, nx), dtype=F32)
    for slitid in range(1, slits.nslit + 1):
        igood = np.flatnonzero(slitmask.ravel() == slitid)
        if igood.size == 0:
            continue
        npercol = max(igood.size // ny, 1)
        npo = max(min(npoly, int(np.ceil(npercol / 10.0))), 1)
        model = flatfield_specillum(piximg.ravel()[igood], ximg.ravel()[igood], image.ravel()[igood],
                                    invvar.ravel()[igood], slitwidth=float(midwidth[slitid - 1]), npoly=npo,
                                    fix_order=fix_idl_bugs)
        q = model > 0
        vals = np.where(q, image.ravel()[igood] / np.where(q, model, 1.0), 0.0)
        flat.ravel()[igood] = vals.astype(F32)
    flat[(slitmask <= 0) | edgmask] = 1.0
    return flat


#: Owner decision 2026-11-28: the pixel flat is set to 1 where the dome lamp does not dominate. On the
#: test night applying it beyond ~2.1 um made the A and B nod positions disagree by tens of percent
#: (1% flat structure x a sky 70x brighter than the object), while below 2.0 um it changed nothing
#: measurable. ``None`` applies the flat everywhere (IDL intent).
FLAT_MAX_WAVE = 2.0


def lamp_limit(flat: np.ndarray, waveimg: np.ndarray | None, max_wave_um: float | None = FLAT_MAX_WAVE) -> np.ndarray:
    """Set the pixel flat to 1 at wavelengths above ``max_wave_um`` (microns) (not IDL; see :data:`FLAT_MAX_WAVE`)."""
    if max_wave_um is None or waveimg is None:
        return flat
    out = np.array(flat, dtype=F32, copy=True)
    out[(waveimg > 0) & (waveimg / 1e4 > max_wave_um)] = 1.0
    return out


def make_flat(blue: Sequence[str | os.PathLike], red: Sequence[str | os.PathLike], slits: SlitSet,
              tset2d: TiltSet | None = None, splitrow: int = 1150, outfile: str | os.PathLike | None = None,
              fix_idl_bugs: bool = True, waveimg: np.ndarray | None = None,
              max_wave_um: float | None = FLAT_MAX_WAVE) -> tuple[np.ndarray, dict]:
    """GUI "Make Flat": composite of the blue and red flats, then the pixel flat (``Flat/PixFlat_####.fits``).

    ``waveimg`` (Angstrom) + ``max_wave_um``: the flat is 1 above that wavelength (:func:`lamp_limit`).
    """
    comp, hdr, info = composite_flat(blue, red, splitrow=splitrow, fix_idl_bugs=fix_idl_bugs)
    flat = fire_superflat_work(comp, hdr, slits, tset2d, fix_idl_bugs=fix_idl_bugs)
    flat = lamp_limit(flat, waveimg, max_wave_um)
    info["max_wave_um"] = max_wave_um if waveimg is not None else None
    if outfile is not None:
        h = hdr.copy()
        for k in ("SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "EXTEND", "BZERO", "BSCALE"):
            h.remove(k, ignore_missing=True, remove_all=True)
        h["NEXP"] = (len(blue) + len(red), "Number of exposures in this file")
        h["SPLITROW"] = (int(max(splitrow, 600)), "blue/red flat transition row")
        h["FLATSWAP"] = (bool(info["swapped"]), "blue/red inputs swapped (brighter-in-blue rule)")
        if info.get("max_wave_um") is not None:
            h["FLATMAXW"] = (float(info["max_wave_um"]), "flat set to 1 above this wavelength (um)")
        for i, f in enumerate(list(blue) + list(red)):
            h[f"FILE{i + 1:02d}"] = os.path.basename(str(f))
        fits.PrimaryHDU(flat, header=h).writeto(outfile, overwrite=True)
    return flat, info
