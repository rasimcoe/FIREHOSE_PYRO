"""Extraction for the FIRE prism: port of ``LowDispersion/fire_extract_ld.pro`` with
``fire_localskysub_ld.pro`` (= xidl ``long_localskysub``) and xidl ``long_extract_optimal``.

GUI "Extract" (``firehose_ld.pro`` ``do_extract``: ``/nohelio /chk /trcchk /noshift /nozap``, ``islit=1``):

1. read ``Final/F_####.fits`` written by "Find Object" (sci, ivar, sky, object structure), the slit and
   the arc products; ``modelivar`` starts as the inverse variance;
2. local sky + object profile (``fire_localskysub_ld``: 4 iterations of ``long_gprofile`` and a joint
   B-spline sky + object fit, uniform breakpoints ``bsp = 0.7`` from the sky pixels, rejection 3.5 sigma,
   sky polynomial order 3 across the slit, read noise = header ``ENOISE``):
   :func:`firehose_pyro.echelle.localsky.fire_localskysub` with ``lowredux=True``;
3. optimal (and boxcar, radius ``box_rad`` = 7) extraction with the final profile
   (:func:`long_extract_optimal`);
4. outputs: ``Final/F_####.fits`` rewritten (sci, model ivar, sky, object model, mask, extraction
   structure), ``Object/ObjStr_####.fits`` and the SpeX-format ``Object/Spec_####.fits`` (wavelength in
   microns, flux, sigma; the input for telluric correction).

Only the default extraction style ("Optimal Weighting") is ported so far; the two boxcar styles
(``x_extobjbox`` with or without the local sky) raise ``NotImplementedError``. No heliocentric
correction (the GUI passes ``/nohelio``), no flexure correction (no sky file is ever set).

LD orientation (raw layout): numpy ``[y, x]``, y = dispersion, x = across the slit.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import numpy as np
from astropy.io import fits
from astropy.table import Table

from firehose_pyro.echelle._extract_numerics import extract_boxcar
from firehose_pyro.echelle.localsky import fire_localskysub
from firehose_pyro.echelle.ordermask import slits2x
from firehose_pyro.echelle.tilts import TiltSet, wpix2image
from firehose_pyro.echelle.traceset import SlitSet

log = logging.getLogger(__name__)
F32 = np.float32

#: ``fire_localskysub_ld`` settings reached from the GUI (``long_reduce_params`` "unknown" + routine defaults).
LOCALSKY = dict(bsp=0.7, box_rad=7, niter=4, sigrej=3.5, sn_gauss=3.0, skysample=False)


def _interp_rows(img: np.ndarray, x: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """IDL ``interpolate(img, x, y)`` (bilinear) at fractional columns ``x`` of integer rows."""
    x0 = np.clip(np.floor(x).astype(int), 0, img.shape[1] - 2)
    f = x - x0
    return img[rows, x0] * (1 - f) + img[rows, x0 + 1] * f


def long_extract_optimal(wave, imgminsky, ivar, oprof, mask, skyimage, trace, box_rad: float = 7.0,
                         modelivar=None, varnoobj=None, rn_img=None) -> dict:
    """Port of xidl ``Spec/Longslit/pro/Extract/long_extract_optimal.pro`` (optimal and boxcar parts).

    Images numpy ``[y, x]`` (one value of ``trace`` per row). Returns a dict with the IDL structure tags
    (``WAVE_OPT``, ``FLUX_OPT``, ``SIVAR_OPT``, ``IVAR_OPT``, ``SKY_OPT``, ``RN_OPT``, ``NIVAR_OPT``,
    ``MASK_OPT``, ``FRAC_USE``, ``CHI2``, ``WAVE_BOX`` ... ``MASK_BOX``, ``MINCOL``, ``MAXCOL``, ``BOX_RAD``).
    """
    ny, nx = imgminsky.shape
    modelivar = ivar if modelivar is None else modelivar
    varnoobj = np.zeros_like(ivar) if varnoobj is None else varnoobj
    rn_img = np.zeros_like(skyimage) if rn_img is None else np.broadcast_to(rn_img, skyimage.shape)
    trace = np.asarray(trace, dtype=np.float64)
    out = {k: np.zeros(ny) for k in ("WAVE_OPT", "FLUX_OPT", "SIVAR_OPT", "IVAR_OPT", "SKY_OPT", "RN_OPT",
                                      "NIVAR_OPT", "FRAC_USE", "CHI2", "WAVE_BOX", "FLUX_BOX", "SIVAR_BOX",
                                      "IVAR_BOX", "NIVAR_BOX", "SKY_BOX", "RN_BOX")}
    out["MASK_OPT"] = np.zeros(ny, np.uint8)
    out["MASK_BOX"] = np.zeros(ny, np.uint8)
    out["BOX_RAD"] = float(box_rad)
    cols = np.flatnonzero(np.any(oprof > 0, axis=0))
    if cols.size == 0:
        log.warning("long_extract_optimal: invalid trace; skipping optimal extraction")
        out["WAVE_OPT"][:] = -1.0
        out["MINCOL"] = out["MAXCOL"] = -1
        return out
    mincol, maxcol = int(cols.min()), int(cols.max())
    sl = slice(mincol, maxcol + 1)
    f64 = lambda a: np.asarray(a, dtype=np.float64)[:, sl]           # noqa: E731
    mask_sub, ivar_sub, wave_sub, img_sub, sky_sub = (f64(a) for a in (mask, ivar, wave, imgminsky, skyimage))
    rn2_sub = f64(rn_img) ** 2
    mivar_sub = np.maximum(f64(modelivar), 0.0)
    vno_sub = np.maximum(f64(varnoobj), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = np.nansum(f64(oprof), axis=1)[:, None]
        oprof_sub = np.maximum(np.nan_to_num(f64(oprof) / norm, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    o2 = oprof_sub ** 2
    ivar_denom = np.sum(mask_sub * oprof_sub, axis=1)
    sivar_num = np.sum(mask_sub * o2 * ivar_sub, axis=1)
    sivar_opt = sivar_num / (ivar_denom + (ivar_denom == 0))
    mivar_num = np.sum(mask_sub * o2 * mivar_sub, axis=1)
    mivar_opt = mivar_num / (ivar_denom + (ivar_denom == 0))
    flux_opt = np.sum(mask_sub * oprof_sub * mivar_sub * img_sub, axis=1) / (mivar_num + (mivar_num == 0))
    nivar_num = np.sum(mask_sub * o2, axis=1)
    nn2 = nivar_num ** 2
    nvar_opt = ivar_denom * np.sum(mask_sub * o2 * vno_sub, axis=1) / (nn2 + (nn2 == 0))
    nivar_opt = 1.0 / (nvar_opt + (nvar_opt == 0))
    sky_opt = ivar_denom * np.sum(mask_sub * o2 * sky_sub, axis=1) / (nn2 + (nn2 == 0))
    rn2_opt = ivar_denom * np.sum(mask_sub * o2 * rn2_sub, axis=1) / (nn2 + (nn2 == 0))
    rn_opt = np.where(rn2_opt >= 0, np.sqrt(np.maximum(rn2_opt, 0)), 0.0)
    tot_weight = np.sum(mask_sub * oprof_sub * mivar_sub, axis=1)
    mask_opt = (tot_weight > 0.0) & (mivar_num > 0.0) & (ivar_denom > 0.0)
    frac_use = np.sum(oprof_sub * ((mask_sub * mivar_sub) > 0), axis=1)
    wave_opt = np.sum(mask_sub * o2 * mivar_sub * wave_sub, axis=1) / (mivar_num + (mivar_num == 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        bad = (mivar_num <= 0) | ~np.isfinite(wave_opt) | (wave_opt <= 0.0)
        bw = np.flatnonzero(bad)
        if bw.size:
            s1 = oprof_sub[bw].sum(axis=1)
            oo = bw[s1 > 0]
            if oo.size:
                wave_opt[oo] = np.sum(o2[oo] * wave_sub[oo], axis=1) / np.sum(o2[oo], axis=1)
            bb = bw[(np.sum(o2[bw], axis=1) <= 0) | ~np.isfinite(s1) | (wave_opt[bw] <= 0) | ~np.isfinite(wave_opt[bw])]
            if bb.size:
                wave_opt[bb] = _interp_rows(np.asarray(wave, dtype=np.float64), trace[bb], bb)
    flux_model = flux_opt[:, None] * oprof_sub
    chi2 = np.sum((img_sub - flux_model) ** 2 * mivar_sub * mask_sub, axis=1) / np.maximum(
        np.sum((mivar_sub * mask_sub) > 0, axis=1) - 1, 1)
    out.update(WAVE_OPT=wave_opt, FLUX_OPT=flux_opt * mask_opt, SIVAR_OPT=sivar_opt * mask_opt,
               IVAR_OPT=mivar_opt * mask_opt, NIVAR_OPT=nivar_opt * mask_opt, MASK_OPT=mask_opt.astype(np.uint8),
               SKY_OPT=sky_opt, RN_OPT=rn_opt, FRAC_USE=frac_use, CHI2=chi2, MINCOL=mincol, MAXCOL=maxcol)
    if not box_rad or trace.size != ny:
        return out
    yrow = np.arange(ny)
    eb = lambda img: np.asarray(extract_boxcar(np.asarray(img, dtype=F32), trace.astype(F32), yrow, box_rad),  # noqa: E731
                                dtype=np.float64)
    flux_box = eb(imgminsky)
    box_denom = eb(np.asarray(wave) > 0.0)
    wave_box = eb(wave) / (box_denom + (box_denom == 0))
    var_box = eb(1.0 / (ivar + (ivar == 0)))
    mvar_box = eb(1.0 / (modelivar + (modelivar == 0)))
    nvar_box = eb(varnoobj)
    sky_box = eb(skyimage)
    rn2_box = eb(np.asarray(rn_img) ** 2)
    rn_box = np.where(rn2_box > 0, np.sqrt(np.maximum(rn2_box, 0)), 0.0)
    pixtot = eb(np.ones_like(imgminsky))
    mask_box = eb(((modelivar * mask) == 0).astype(F32)) != pixtot
    badw = (wave_box <= 0) | ~np.isfinite(wave_box) | (box_denom == 0)
    if badw.any():
        rb = np.flatnonzero(badw)
        wave_box[rb] = _interp_rows(np.asarray(wave, dtype=np.float64), trace[rb], rb)
    out.update(WAVE_BOX=wave_box, FLUX_BOX=flux_box * mask_box, SIVAR_BOX=(1.0 / (var_box + (var_box == 0))) * mask_box,
               IVAR_BOX=(1.0 / (mvar_box + (mvar_box == 0))) * mask_box,
               NIVAR_BOX=(1.0 / (nvar_box + (nvar_box == 0))) * mask_box, MASK_BOX=mask_box.astype(np.uint8),
               SKY_BOX=sky_box, RN_BOX=rn_box)
    return out


@dataclass
class ExtractResult:
    spec: dict                 # long_extract_optimal tags
    obj: np.ndarray            # updated object structure (one row)
    skyimage: np.ndarray
    modelivar: np.ndarray
    objimage: np.ndarray
    outmask: np.ndarray
    header: fits.Header


def fire_extract_ld(finalfile: str | os.PathLike, slits: SlitSet, tset2d: TiltSet, waveimg: np.ndarray,
                    slitmask: np.ndarray | None = None, extmode: int = 0, outfile: str | os.PathLike | None = None,
                    objfile: str | os.PathLike | None = None, spexfile: str | os.PathLike | None = None
                    ) -> ExtractResult:
    """GUI "Extract" on the ``Final/F_####.fits`` of "Find Object" (see module docstring)."""
    if extmode != 0:
        raise NotImplementedError("fire_extract_ld: only 'Optimal Weighting' is ported (boxcar styles: x_extobjbox)")
    with fits.open(finalfile, memmap=False) as h:
        hdr = h[0].header.copy()
        sciimg = np.asarray(h[0].data, dtype=F32)
        sciivar = np.asarray(h[1].data, dtype=F32)
        skyimage = np.asarray(h[2].data, dtype=F32).copy()
        objimage = np.asarray(h[3].data, dtype=F32).copy()
        if len(h) < 6 or "XPOS" not in h[5].columns.names:
            raise RuntimeError(f"fire_extract_ld: no object structure in {finalfile} (run Find Object first)")
        objs = np.array(h[5].data).copy()
    ny, nx = sciimg.shape
    from firehose_pyro.echelle.ordermask import slits2mask
    slitmask = slits2mask(slits) if slitmask is None else slitmask
    ximg, edgmask = slits2x(slits)
    piximg = wpix2image(tset2d, slits)
    left, right = slits
    xx1, xx2 = left.eval()[0].astype(F32), right.eval()[0].astype(F32)
    thismask = (slitmask == 1).astype(F32)
    modelivar = sciivar.copy()
    outmask = np.zeros((ny, nx), dtype=F32)
    rn = float(hdr.get("ENOISE", 18.0 / np.sqrt(2.0)))            # fire_rdnoiseimg: FIRE -> header ENOISE
    obj = objs[0:1].copy()
    if len(objs) > 1:
        log.warning("fire_extract_ld: %d objects in the structure; extracting the first", len(objs))
    o = obj[0]
    o = _as_record(o)
    p = LOCALSKY
    pstruct = fire_localskysub(sciimg, sciivar, skyimage, piximg, waveimg, ximg, o, thismask, xx1, xx2, edgmask,
                               objimage, modelivar, outmask, bsp=p["bsp"], box_rad=p["box_rad"], niter=p["niter"],
                               sigrej=p["sigrej"], sn_gauss=p["sn_gauss"], skysample=p["skysample"],
                               lowredux=True, rn=rn)
    _write_back(obj, o)
    # varnoobj as long_localskysub leaves it: |sky - sqrt(2) rn| + rn^2 where the local sky was fitted
    varnoobj = (1.0 / (sciivar + (sciivar == 0))).astype(F32)
    fitted = thismask.astype(bool)
    varnoobj[fitted] = (np.abs(skyimage[fitted] - np.sqrt(2.0) * rn) + rn ** 2).astype(F32)
    img_minsky = (sciimg - skyimage).astype(F32)
    xarr = np.arange(nx, dtype=F32)[None, :]
    xpos = obj["XPOS"][0].astype(F32)
    objmask = (xarr >= xpos[:, None] - 2.0 * p["box_rad"]) & (xarr <= xpos[:, None] + 2.0 * p["box_rad"])
    spec = long_extract_optimal(thismask * waveimg, img_minsky, sciivar * thismask, pstruct.profile,
                                outmask * objmask, skyimage, xpos, box_rad=p["box_rad"], modelivar=modelivar * thismask,
                                varnoobj=varnoobj * thismask, rn_img=rn)
    res = ExtractResult(spec, obj, skyimage, modelivar, objimage, outmask, hdr)
    if outfile is not None:
        write_final(outfile, sciimg, res, slitmask)
    if objfile is not None:
        write_objstr(objfile, res)
    if spexfile is not None:
        write_spex(spexfile, res)
    return res


class _Rec(dict):
    """Mutable view of one structure row for :func:`fire_localskysub` (array fields stay views)."""


def _as_record(row) -> _Rec:
    r = _Rec()
    for name in row.dtype.names:
        v = row[name]
        r[name] = v if isinstance(v, np.ndarray) else v.item() if hasattr(v, "item") else v
    if "APER" not in r:
        r["APER"] = np.zeros(2, F32)
    return r


def _write_back(obj: np.ndarray, rec: _Rec) -> None:
    for name in obj.dtype.names:
        obj[name][0] = rec[name]


def _struct_table(res: ExtractResult) -> Table:
    t = Table(res.obj)
    for k, v in res.spec.items():
        a = np.asarray(v)
        t[k] = a[None, ...] if a.ndim else np.array([a])
    s = res.spec
    with np.errstate(divide="ignore", invalid="ignore"):
        spex = dict(ORDER=0, NORDERS=1, WAVE=s["WAVE_OPT"], FX=s["FLUX_OPT"], FLUX=s["FLUX_OPT"], SKY=s["SKY_OPT"],
                    SIG=np.sqrt(1.0 / s["IVAR_OPT"]), NOSIG=np.sqrt(1.0 / s["NIVAR_OPT"]), NOVAR=s["NIVAR_OPT"],
                    VAR=1.0 / s["IVAR_OPT"])
    for k, v in spex.items():
        a = np.asarray(v)
        t[k] = a[None, ...] if a.ndim else np.array([a])
    return t


def _clean(hdr: fits.Header) -> fits.Header:
    h = hdr.copy()
    for k in ("SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "EXTEND", "BZERO", "BSCALE"):
        h.remove(k, ignore_missing=True, remove_all=True)
    return h


def write_final(path, sciimg, res: ExtractResult, slitmask) -> None:
    """``Final/F_####.fits`` as ``fire_extract_ld`` rewrites it (uncompressed)."""
    ins = (slitmask > 0).astype(F32)
    hdus = [fits.PrimaryHDU(sciimg.astype(F32), header=_clean(res.header)), fits.ImageHDU(res.modelivar * ins),
            fits.ImageHDU(res.skyimage * ins), fits.ImageHDU(res.objimage * ins), fits.ImageHDU(res.outmask * ins),
            fits.BinTableHDU(_struct_table(res), name="OBJSTRUCT")]
    fits.HDUList(hdus).writeto(path, overwrite=True)


def write_objstr(path, res: ExtractResult) -> None:
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(_struct_table(res), header=_clean(res.header))]).writeto(
        path, overwrite=True)


def write_spex(path, res: ExtractResult) -> None:
    """SpeX-format ``Object/Spec_####.fits`` (``xtellcor`` input): rows wavelength (um), flux, sigma."""
    s = res.spec
    lam = s["WAVE_OPT"] / 1e4
    hh = _clean(res.header)
    x = np.arange(lam.size)
    hh["DISP"] = float(np.median(lam[x] - lam[np.maximum(x - 1, 0)]))
    hh["NORDERS"] = 1
    hh["ORDERS"] = ("0", "Placeholder, prisms don't have orders!")
    hh["NAPS"] = 1
    hh["START"] = 0
    hh["STOP"] = 0
    hh["GRAT"] = ("LDPrism", "FIRE Low dispersion mode")
    hh["XUNITS"] = ("Microns", "Microns")
    hh["XTITLE"] = ("!4l!3m", "Microns in IDL")
    with np.errstate(divide="ignore"):
        sig = 1.0 / np.sqrt(s["IVAR_OPT"])
    data = np.array([lam, s["FLUX_OPT"], sig], dtype=F32)        # IDL fltarr(2048, 3)
    fits.PrimaryHDU(data, header=hh).writeto(path, overwrite=True)
