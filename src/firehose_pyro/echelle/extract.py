"""Echelle object extraction: optimal (science) or boxcar (``/STD``: tellurics, bright stars).

Port of ``Extract/fire_echextobj.pro`` (``fire_echextobj``) and its live callees:

* ``Extract/fire_localskysub.pro`` -> :mod:`firehose_pyro.echelle.localsky`,
* ``Extract/fire_gprofile.pro`` -> :mod:`firehose_pyro.echelle.profile`,
* ``Extract/f_extobjbox.pro`` (:func:`f_extobjbox`), ``Extract/f_extapprof.pro``
  (:func:`f_extapprof`),
* xidl ``x_extobjopt`` (:func:`x_extobjopt`, ``PROFILE=`` branch), ``x_rebin2dspec``
  with the C ``rebin2dspec`` (:func:`x_rebin2dspec`), ``x_setaper`` (:func:`x_setaper`),
* the ``/HELIO_CORR`` velocity (xidl ``x_keckhelio`` + astrolib ``helio_jd``):
  replaced by astropy's barycentric correction (:func:`helio_velocity`).

Inputs/outputs (numpy ``[y, x]``; y = spectral row = IDL second index):
``sciimg``, ``sciivar``, ``skyimage`` (global sky model), ``piximg``, ``waveimg``
(linear Angstrom, i.e. ``10**ArcImg``), the order trace set, and the object
structure from ``fire_findobj`` (:mod:`firehose_pyro.echelle.objstruct` structured array).
Outputs: the updated object structure (``Obj_####.fits``: one row per order with
``WAVE/FX/VAR/NOVAR/SKY/SIG`` on a fixed log-lambda grid of 3000 pixels of 12.5 km/s,
and ``BOX_*`` for boxcar) and the 8 images of ``Final/f####.fits.gz``:
sciimg, sciivar, skyimage (*after* local sky refinement on the order pixels
for optimal extraction; the global sky for boxcar), piximg, modelivar,
objimage, outmask, prof_img (the object profile of every extracted order; IDL:
of the *last* order only, see below).

Deviations: IDL bugs fixed by default (owner decision 2026-11-27, PUNCHLIST 28).
``fix_idl_bugs=False`` (``PipelinePrefs.idl2019()``, ``--idl2019``, golden tests)
reproduces all five:

* (a) ``objstr[sci1].FWHM = box_rad/2*2.35`` (the "BOX_RAD set" branch, which
  always runs because ``box_rad`` defaults to 14) uses the stale index ``sci1``
  from the S/N loop, so order 11 (row 20) is always extracted with a 16.45-pixel
  FWHM Gaussian when its S/N is low (and its FWHM is written as 16.45). The
  branch is evidently meant for user apertures (its alternative tests
  ``n_elements(box_rad) EQ 0``). Fixed: every order keeps the measured mean FWHM;
  only a caller-supplied ``box_rad`` (interactive apertures) sets the FWHM of
  *each* order's own object to ``box_rad[order]/2*2.35``. Flagged for the owner
  (interpretation of the intent).
* (b) ``x_rebin2dspec`` in boxcar mode rebins the unweighted pixels (the
  fractional end-pixel weights computed in ``f_extobjbox`` are not used).
  Fixed: the weighted flux is rebinned, with the end-pixel variance scaled by
  the weight squared (:func:`f_extobjbox` ``fix_endpix_weights``).
* (c) ``Final`` ext 7 holds only the last order's profile. Fixed: the profile
  of every order (on that order's pixels).
* (d) ``fire_localskysub``'s ``bspline_longslit`` call applies the object mask
  ``inmask[isub]`` to the wavelength-sorted good pixels (IDL array truncation,
  so the mask lands on unrelated pixels in the first fit of each round). Fixed:
  the mask is taken at the same (good, sorted) pixels as the data
  (:func:`firehose_pyro.echelle.localsky.long_skyoptimal` ``fix_inmask``).
* (e) xidl ``x_extobjopt`` returns flux per detector row (the rows-per-bin
  factor cancels in its rebinned numerator/denominator), while ``f_extobjbox``
  (tellurics) returns flux per output bin, so telluric-corrected science spectra
  carry ``rows per bin`` (+-19% along each order: the sawtooth at the order
  junctions, PUNCHLIST 60). Fixed: the optimal spectrum is put in the boxcar's
  units (:func:`x_extobjopt` ``per_bin``).

IDL behaviour kept on purpose (see the stage report / punch list):

* ``/RELATIVE`` passed to ``bspline_iterfit`` is ignored by the idlutils used.
* the heliocentric velocity: IDL treats the header coordinates of date as J2000
  and uses the heliocentric JD as the observing time (0.01-0.12 km/s on the Jan
  2019 frames). This is *fixed* by default (``helio_mode='correct'``);
  ``helio_mode='idl'`` reproduces IDL's ``HELIO`` to 6 m/s.

Stage isolation note: ``Final`` ext 2 is the post-local-sky image, so running
from it is not the IDL input. Gaussian-profile orders are insensitive to this
(golden agreement <0.2%), but the iterative B-spline profile + sky fit of bright
objects is not (see ``tests/test_golden_extract.py``).

Only one object per order is supported (the IDL code stops for more).
Interactive plotting (``/CHK``, ``x_splot``, ``xatv``) is not ported; the
optional ``progress`` callback receives log messages.
"""
from __future__ import annotations

import gzip
import logging
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.io import fits

from firehose_pyro.echelle._extract_numerics import (
    bspline_iterfit,
    bspline_valu,
    djs_iterstat,
    djs_median_reflect,
    extract_asymbox2,
    gaussfit3,
    idl_median,
    idl_round,
)
from firehose_pyro.echelle._idl_numerics import _spl_init, _spl_interp
from firehose_pyro.echelle._objstr_io import ObjRow, read_objstr, write_objstr
from firehose_pyro.echelle.localsky import fire_localskysub
from firehose_pyro.echelle.ordermask import ordermask as fire_ordermask
from firehose_pyro.echelle.ordermask import slits2mask
from firehose_pyro.echelle.traceset import TraceSet

log = logging.getLogger(__name__)
F32 = np.float32
C_KMS = 299792.458
NORD = 21
NPIX = 3000
CDELT = 12.5 / C_KMS / np.log(10.0)
SLITWIDTH_PIX = np.array([78.1745, 76.7884, 75.4161, 74.0577, 72.7131, 71.3824, 70.0656, 68.7625, 67.4734, 66.1981,
                          64.9366, 63.6890, 62.4552, 61.2353, 60.0292, 58.8370, 57.6586, 56.4941, 55.3434, 54.2066,
                          53.0836], dtype=F32)
_CRVAL_APPROX = [8240.0, 8350.0, 8550.0, 8800.0, 9150.0, 9500.0, 9900.0, 10400.0, 10700.0, 11300.0, 11900.0, 12500.0,
                 13100.0, 13800.0, 14650.0, 15500.0, 16500.0, 17500.0, 18900.0, 20400.0, 22000.0]
ALL_COLL = np.array([[8240., 8900.], [8300., 9200.], [8900., 9600.], [9000., 9900.], [9150., 10300.],
                     [9500., 10700.], [10300., 11100.], [10400., 11550.], [10700., 12050.], [11300., 12600.],
                     [11800., 13200.], [12400., 13850.], [13100., 14600.], [13800., 15500.], [14900., 16300.],
                     [15750., 17300.], [16600., 18500.], [17850., 19700.], [19000., 21200.], [20200., 22900.],
                     [21100., 25000.]])
# astrolib observatory.pro 'lco' (Las Campanas): 70d42.1m W, 29d00.2m S, 2282 m
LCO_LON_EAST, LCO_LAT, LCO_ALT = -(70 + 42.1 / 60), -(29 + 0.2 / 60), 2282.0


def all_crval1() -> np.ndarray:
    """log10 of the start wavelength of each order's output grid (nearest point of IDL's ``tot_wave``)."""
    tot_wave = 10.0 ** (np.log10(8000.0) + np.arange(37720) * CDELT)
    return np.array([np.log10(tot_wave[np.argmin(np.abs(c - tot_wave))]) for c in _CRVAL_APPROX])


def output_wave(qq: int) -> np.ndarray:
    """The fixed output wavelength grid of order index ``qq`` (``10**(crval1 + i*cdelt)``, 3000 pixels)."""
    return 10.0 ** (all_crval1()[qq] + np.arange(NPIX) * CDELT)


def readnoise_from_header(hdr) -> float:
    """``fire_echextobj`` read noise (e-) from READMODE/NRAMP (float32 arithmetic as IDL)."""
    mode = str(hdr.get("READMODE", "SUTR")).split()
    if mode[0] == "SUTR":
        n = F32(hdr["NRAMP"])
        return float(F32(20.0) * np.sqrt(F32(12) * (n - F32(1)) / (n * (n + F32(1))) / F32(2.0)))
    return float(F32(20.0) / F32(float(mode[1])) / F32(1.34))


# ---------------------------------------------------------------------------
# Heliocentric (barycentric) velocity
# ---------------------------------------------------------------------------
def helio_velocity(hdr, mode: str = "correct") -> float:
    """Barycentric velocity correction (km/s) with astropy, as ``fire_echextobj`` applies it.

    IDL: ``helio_corr = -x_keckhelio(RA, DEC, jd=helio_jd(ACQTIME), obs='lco')``,
    i.e. the projection of the observer's barycentric velocity on the line of
    sight (astropy's ``radial_velocity_correction('barycentric')``, despite the
    name); wavelengths are multiplied by the relativistic factor of this velocity.

    ``mode='correct'`` (default): header RA/DEC in their own ``EQUINOX`` (FIRE
    headers give coordinates of date), time = header JD (``ACQTIME``, as
    ``fire_get_jd``), site = header SITELAT/SITELONG/SITEALT.
    ``mode='idl'``: reproduces the IDL value to ~6 m/s on all Jan 2019 frames:
    RA/DEC taken as J2000 (``x_keckhelio``'s default epoch; the coordinates of
    date are ~19 yr of precession off, a 0.01-0.12 km/s error), time = the
    *heliocentric* JD (IDL passes ``helio_jd(jd)`` as the observing time) and
    the astrolib ``observatory.pro`` 'lco' site.
    """
    import astropy.units as u
    from astropy.coordinates import EarthLocation, SkyCoord
    from astropy.time import Time

    from firehose_pyro.io.headers import header_jd

    t = Time(header_jd(hdr), format="jd", scale="utc")
    ra, dec = float(hdr["RA"]) * u.deg, float(hdr["DEC"]) * u.deg
    if mode == "idl":
        loc = EarthLocation.from_geodetic(LCO_LON_EAST * u.deg, LCO_LAT * u.deg, LCO_ALT * u.m)
        coord = SkyCoord(ra, dec, frame="fk5", equinox="J2000")
        th = t + t.light_travel_time(coord, "heliocentric", location=loc)
        t = Time(th.jd, format="jd", scale="utc")
    elif mode == "correct":
        if "SITELAT" in hdr:
            loc = EarthLocation.from_geodetic(float(hdr["SITELONG"]) * u.deg, float(hdr["SITELAT"]) * u.deg,
                                              float(hdr.get("SITEALT", LCO_ALT)) * u.m)
        else:
            loc = EarthLocation.from_geodetic(LCO_LON_EAST * u.deg, LCO_LAT * u.deg, LCO_ALT * u.m)
        coord = SkyCoord(ra, dec, frame="fk5", equinox=Time(float(hdr.get("EQUINOX", 2000.0)), format="jyear"))
    else:
        raise ValueError(f"mode must be 'correct' or 'idl', not {mode!r}")
    return float(coord.radial_velocity_correction("barycentric", obstime=t, location=loc).to(u.km / u.s).value)


def helio_gamma(v_kms: float) -> float:
    return float(np.sqrt((1.0 + v_kms / C_KMS) / (1.0 - v_kms / C_KMS)))


# ---------------------------------------------------------------------------
# xidl rebinning / optimal / boxcar extraction
# ---------------------------------------------------------------------------
def x_rebin2dspec(wv, fx, nwwv, gdpix=None, var=None, cr: bool = False, redblue: bool = False):
    """Port of xidl ``x_rebin2dspec`` with ``/REBINC`` (C ``rebin2dspec``).

    ``wv``/``fx``/``var`` are IDL ``[nspec, nspat]`` arrays given as numpy
    ``(nspec, nspat)`` (same element ``[i, j]``); ``gdpix`` are IDL linear
    indices (``i + nspec*j``). Returns ``(nwfx float32, nwvar float64)``.
    Each pixel ``[wvl, wvh]`` is spread over the output bins in proportion to
    the overlap. Accumulation is float64 (C: float32 for the flux).
    """
    wv = np.asarray(wv, dtype=np.float64)
    nspec, nspat = wv.shape
    if var is None:
        var = np.ones_like(wv)
    if redblue:
        wvh = (wv + np.roll(wv, 1, axis=0)) / 2.0
        wvl = (wv + np.roll(wv, -1, axis=0)) / 2.0
        wvh[0] = wv[0] + (wv[0] - wv[1]) / 2.0
        wvl[-1] = wv[-1] + (wv[-2] - wv[-1]) / 2.0
    else:
        wvl = (wv + np.roll(wv, 1, axis=0)) / 2.0
        wvh = (wv + np.roll(wv, -1, axis=0)) / 2.0
        wvl[0] = wv[0] - (wv[1] - wv[0]) / 2.0
        wvh[-1] = wv[-1] + (wv[-1] - wv[-2]) / 2.0
    wvF, wvlF, wvhF = wv.T.ravel(), wvl.T.ravel(), wvh.T.ravel()
    fxF = np.asarray(fx, dtype=F32).T.ravel().astype(np.float64)
    varF = np.asarray(var, dtype=np.float64).T.ravel()
    ntot = wvF.size
    gdpix = np.arange(ntot) if gdpix is None else np.array(gdpix, dtype=np.int64)
    a = wvF[np.maximum(gdpix - 1, 0)] * wvF[np.minimum(gdpix + 1, ntot - 1)] == 0
    gdpix[a] = -1
    gi = np.maximum(gdpix, 0)           # IDL clips subscript -1 to 0
    gdpix[wvhF[gi] <= wvlF[gi]] = -1
    nw = np.asarray(nwwv, dtype=np.float64)
    n = nw.size
    bwv = np.empty(n + 1)
    bwv[:n] = (nw + np.roll(nw, 1)) / 2.0
    bwv[0] = nw[0] - (nw[1] - nw[0]) / 2.0
    bwv[n] = nw[n - 1] + (nw[n - 1] - nw[n - 2]) / 2.0
    q = gdpix[gdpix >= 0]
    lo, hi = wvlF[q], wvhF[q]
    # non-finite edges never pass the C code's range tests usefully: drop them (they would otherwise index
    # one past the last output bin)
    ok = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(fxF[q])
    ok &= ~((hi <= bwv[0]) | (lo >= bwv[n]) | (hi * lo == 0.0))
    q, lo, hi = q[ok], lo[ok], hi[ok]
    i1 = np.where(lo < bwv[0], 0, np.searchsorted(bwv, lo, side="left") - 1)
    i2 = np.where(hi > bwv[n], n - 1, np.searchsorted(bwv, hi, side="left") - 1)
    i1 = np.clip(i1, 0, n - 1)
    nwfx = np.zeros(n)
    nwvar = np.zeros(n)
    crbad = np.zeros(n, dtype=bool)
    vq, fq = varF[q], fxF[q]
    for d in range(int(np.max(i2 - i1, initial=0)) + 1):
        kk = i1 + d
        sel = kk <= i2
        k = kk[sel]
        frac = (np.minimum(hi[sel], bwv[k + 1]) - np.maximum(lo[sel], bwv[k])) / (hi[sel] - lo[sel])
        pos = vq[sel] > 0
        np.add.at(nwfx, k[pos], frac[pos] * fq[sel][pos])
        np.add.at(nwvar, k[pos], frac[pos] * vq[sel][pos])
        if cr:
            crbad[k[vq[sel] == -1.0]] = True
    if cr:
        nwvar[crbad] = -1.0
    return nwfx.astype(F32), nwvar


@dataclass
class Spec1D:
    """``fin_spec`` of x_extobjopt / f_extobjbox."""
    wv: np.ndarray
    fx: np.ndarray
    var: np.ndarray
    novar: np.ndarray
    sky: np.ndarray
    aper: np.ndarray
    gauss_sig: float

    @property
    def npix(self) -> int:
        return self.wv.size


def _rows_per_bin(wv, profile, newwv) -> np.ndarray:
    """Detector rows per output bin, ``dlambda_bin / |dlambda/drow|``, at each output wavelength.

    The row wavelength is the profile-weighted mean of ``wv`` on each row (the wavelength at the
    object trace), smoothed with a quartic in row number; ``dlambda_bin`` is the width of the
    log-lambda output bin.  Bins outside the order's wavelength range get 0.
    """
    w = np.asarray(wv, dtype=np.float64)
    w = np.where(np.isfinite(w), w, 0.0)
    p = np.where(w > 0, np.asarray(profile, dtype=np.float64), 0.0)
    p = np.where(np.isfinite(p), p, 0.0)
    ps = p.sum(axis=1)
    rows = np.flatnonzero(ps > 0)
    out = np.zeros(newwv.size)
    if rows.size < 10:
        return out
    lam = (p[rows] * w[rows]).sum(axis=1) / ps[rows]
    fit = np.polynomial.Polynomial.fit(rows, lam, min(4, rows.size - 1))
    lam_fit = fit(rows)
    disp = np.abs(fit.deriv()(rows))
    s = np.argsort(lam_fit)
    lam_fit, disp = lam_fit[s], disp[s]
    inside = (newwv >= lam_fit[0]) & (newwv <= lam_fit[-1])
    out[inside] = np.gradient(newwv)[inside] / np.interp(newwv[inside], lam_fit, disp)
    return out


def x_extobjopt(fx, wv, var, sky, profile, crval1: float, cdelt: float = CDELT, npix: int = NPIX,
                readno: float = 5.0, rejsig: float = 7.0, prof_lim: float | None = 0.4, var_sky=None,
                per_bin: bool = False) -> Spec1D:
    """Port of xidl ``Spec/Extraction/x_extobjopt.pro`` with ``PROFILE=`` given, ``/REBINC``, ``REDBLUE=0``.

    All arrays are ``(nspec, nspat)`` (IDL ``[nspec, nspat]``, transposed order cut-outs).
    One cosmic-ray pass (``NCRITER=1``), then optimal sums rebinned onto
    ``10**(crval1 + i*cdelt)``; output bins where less than ``prof_lim`` of the
    profile is unmasked are zeroed.
    ``var_sky`` (not in xidl; nod orders, :mod:`firehose_pyro.echelle.nod`): use this instead of
    ``sky`` in the variance model (``rn**2 + P f + var_sky``); ``sky`` is then only the reported sky.

    ``per_bin`` (not in xidl; ``fix_idl_bugs``, PUNCHLIST 60): xidl rebins the optimal numerator
    and denominator separately and divides, so the rows-per-bin factor cancels and the result is
    flux per *detector row*, while the boxcar (:func:`f_extobjbox`, tellurics) rebins summed counts,
    i.e. flux per *output bin*.  The ratio (rows per bin, :func:`_rows_per_bin`) varies by about
    +-19% along each FIRE order, so science / telluric is tilted within every order (the sawtooth at
    the order junctions).  True: ``fx`` and ``sky`` are multiplied by the rows per bin and
    ``var``/``novar`` by its square, putting the optimal spectrum in the boxcar's units.
    """
    fx = np.asarray(fx, dtype=F32)
    var = np.asarray(var, dtype=F32)
    sky = np.asarray(sky, dtype=F32)
    vsky = sky if var_sky is None else np.asarray(var_sky, dtype=F32)
    P = np.asarray(profile, dtype=F32)
    bad = ~(var > 0)
    ivar = np.zeros_like(var)
    ivar[~bad] = F32(1.0) / var[~bad]
    P2 = P * P

    def _fopt(iv):
        dd = np.sum((P2 * iv).astype(F32), axis=1, dtype=np.float64)
        num = np.sum((P * fx * iv).astype(F32), axis=1, dtype=np.float64)
        f = np.zeros(fx.shape[0])
        gd = dd > 0
        f[gd] = num[gd] / dd[gd]
        return f[:, None]

    rn2 = F32(readno) ** 2
    fopt_img = _fopt(ivar)
    nwvar = rn2 + P * fopt_img + vsky
    nwvar[bad] = 0.0
    cr = (fx - P * fopt_img) ** 2 > F32(rejsig) ** 2 * nwvar
    ivar[cr] = 0.0
    fopt_img = _fopt(ivar)
    nwvar = rn2 + P * fopt_img + vsky
    good = (nwvar > 0) & (ivar > 0)
    ivar = np.zeros_like(var)
    ivar[good] = (1.0 / nwvar[good]).astype(F32)
    msk = good.astype(F32)
    fopt_num = (msk * P * fx * ivar).astype(F32)
    fopt_den = (msk * P2 * ivar).astype(F32)
    fvar_num = (msk * P).astype(F32)
    fvar_den = fopt_den
    novar = rn2 + vsky
    fnovar_den = (msk * P2).astype(F32)
    fnovar_num = (msk * P2 * novar).astype(F32)
    sopt_num = (msk * P2 * sky).astype(F32)
    newwv = 10.0 ** (crval1 + np.arange(npix) * cdelt)
    gdpix = np.flatnonzero((msk * P).T.ravel() > 0)
    rb = {name: x_rebin2dspec(wv, arr, newwv, gdpix=gdpix)[0]
          for name, arr in (("f_num", fopt_num), ("f_den", fopt_den), ("s_num", sopt_num), ("v_num", fvar_num),
                            ("v_den", fvar_den), ("nov_num", fnovar_num), ("nov_den", fnovar_den))}
    if prof_lim:
        new_p = x_rebin2dspec(wv, P, newwv, gdpix=gdpix)[0]
        new_p_nomask = x_rebin2dspec(wv, P, newwv)[0]
        frac_mask = np.zeros(npix, dtype=F32)
        gdp = new_p_nomask > 0
        frac_mask[gdp] = new_p[gdp] / new_p_nomask[gdp]
        rb["f_den"][frac_mask < prof_lim] = 0.0
    gd = rb["f_den"] > 0
    out = {k: np.zeros(npix, dtype=F32) for k in ("fx", "var", "novar", "sky")}
    with np.errstate(invalid="ignore", divide="ignore"):
        out["fx"][gd] = rb["f_num"][gd] / rb["f_den"][gd]
        out["var"][gd] = rb["v_num"][gd] / rb["v_den"][gd]
        out["novar"][gd] = rb["v_num"][gd] * rb["nov_num"][gd] / rb["nov_den"][gd] ** 2
        out["sky"][gd] = rb["v_num"][gd] * rb["s_num"][gd] / rb["nov_den"][gd] ** 2
    if per_bin:
        jac = _rows_per_bin(wv, P, newwv)
        out["fx"] *= jac
        out["sky"] *= jac
        out["var"] *= jac ** 2
        out["novar"] *= jac ** 2
        out["fx"][jac <= 0] = 0.0
        out["var"][jac <= 0] = 0.0
    return Spec1D(newwv, out["fx"], out["var"], out["novar"], out["sky"], np.zeros(2, F32), 0.0)


def x_setaper(spec, center: float, frac: float = 0.05, radius: int = 20) -> np.ndarray:
    """Port of xidl ``x_setaper`` with ``/SKYSUB``: aperture enclosing all but ``frac`` of the flux on each side."""
    spec = np.asarray(spec)
    n = spec.size
    imx = int(idl_round(center))
    rgmin = max(imx - radius, 0)
    rgmax = min(imx + radius, n - 1)
    spl_x = np.arange(rgmax - rgmin + 1, dtype=F32) + F32(rgmin)
    spl_y = spec[spl_x.astype(np.int64)].astype(np.float64)
    y2 = _spl_init(spl_x.astype(np.float64), spl_y)
    nspln = 5000
    dx = F32(rgmax - rgmin) / F32(nspln)
    xval = F32(rgmin) + dx * np.arange(nspln, dtype=F32)
    sval = _spl_interp(spl_x.astype(np.float64), spl_y, y2, xval.astype(np.float64)).astype(F32)
    cumul = np.cumsum((sval * dx).astype(F32), dtype=F32)
    tot = cumul[-1]
    imn = int(np.argmin(np.abs(cumul - tot * F32(frac))))
    imx2 = int(np.argmin(np.abs(cumul - tot * (F32(1.0) - F32(frac)))))
    aper = np.zeros(2, dtype=F32)
    aper[0] = F32(center) - (F32(rgmin) + dx * F32(imn))
    aper[1] = (F32(rgmin) + dx * F32(imx2)) - F32(center)
    return aper


@dataclass
class ApStruct:
    aper: np.ndarray
    gcoeff: np.ndarray
    flg_smsh: int
    sv_cen: float = 0.0
    spln_area: float = 0.0
    ax: np.ndarray = field(default_factory=lambda: np.zeros(1))
    ay: np.ndarray = field(default_factory=lambda: np.zeros(1))
    splin: np.ndarray = field(default_factory=lambda: np.zeros(1))


def f_extapprof(fx, wv, var, tot_trc, collmnx, radius: int = 10, frac: float = 0.025,
                sig_coll: float = 2.5) -> ApStruct | None:
    """Port of ``Extract/f_extapprof.pro`` with ``TOT_TRC`` given: aperture and spatial profile of a bright trace.

    Arrays are ``(nspec, nspat)``. Returns ``None`` when no pixels fall in
    ``collmnx`` (IDL ``FLG_APER=-1``).
    """
    fx = np.asarray(fx, dtype=F32)
    nspec, nspat = fx.shape
    rnd = idl_round(tot_trc)
    rows = np.arange(nspec)
    wtr = wv[rows, np.clip(rnd, 0, nspat - 1)]
    collpix = np.flatnonzero((wtr > collmnx[0]) & (wtr < collmnx[1]) & (rnd < nspat))
    ncoll = collpix.size
    if ncoll == 0:
        return None
    pad_img = np.zeros((ncoll, nspat + 200), dtype=F32)
    pad_var = np.zeros((ncoll, nspat + 200), dtype=F32)
    pad_img[:, 100:nspat + 100] = fx[collpix]
    pad_var[:, 100:nspat + 100] = np.maximum(var[collpix], 0.0)
    coll_img = np.empty((ncoll, nspat), dtype=F32)
    coll_var = np.empty((ncoll, nspat), dtype=F32)
    for i in range(ncoll):
        yshft = -int(idl_round(tot_trc[collpix[i]] - tot_trc[collpix[0]]))
        coll_img[i] = np.roll(pad_img[i], yshft)[100:nspat + 100]
        coll_var[i] = np.roll(pad_var[i], yshft)[100:nspat + 100]
    c0 = int(idl_round(tot_trc[collpix[0]]))
    ymn, ymx = max(c0 - radius, 0), min(c0 + radius, nspat - 1)
    sum_cimg = np.sum(coll_img[:, ymn:ymx + 1], axis=1, dtype=F32)
    sum_cvar = np.sum(coll_var[:, ymn:ymx + 1], axis=1, dtype=F32)
    sn_coll = np.zeros(ncoll, dtype=F32)
    a = sum_cvar > 0
    sn_coll[a] = sum_cimg[a] / np.sqrt(sum_cvar[a])
    gd_coll = np.flatnonzero(sn_coll > sig_coll)
    if gd_coll.size < ncoll // 20:
        return ApStruct(np.array([5.0, 5.0], F32), np.zeros(3), 0)
    smsh = np.median(coll_img[gd_coll], axis=0).astype(F32)
    aper = x_setaper(smsh, float(tot_trc[collpix[0]]), frac, radius=radius)
    sv_cen = float(tot_trc[collpix[0]])
    amin = max(int(idl_round(sv_cen - aper[0] - 1)), 0)
    amax = min(int(idl_round(sv_cen + aper[1] + 1)), smsh.size - 1)
    ax = amin + np.arange(amax - amin + 1, dtype=np.float64)
    ay = smsh[amin:amax + 1].astype(np.float64)
    splin = _spl_init(ax, ay)
    dx = F32(amax - amin) / F32(500.0)
    tx = (F32(amin) + np.arange(500, dtype=F32) * dx).astype(np.float64)
    spln_area = float(np.sum(_spl_interp(ax, ay, splin, tx) * float(dx)))
    gcoeff = gaussfit3(ax, ay)
    return ApStruct(aper, gcoeff, 1, sv_cen, spln_area, ax, ay, splin)


def f_extobjbox(fx, wv, var, tot_trc, crval1: float, collmnx, cdelt: float = CDELT, npix: int = NPIX,
                wvmnx=(8000.0, 26000.0), rej_cr: bool = False, rejsig: float = 7.0, radius: int = 10,
                nocrrej: bool = False, bkaper=None, fix_endpix_weights: bool = True) -> Spec1D:
    """Port of ``Extract/f_extobjbox.pro`` (boxcar extraction with ``TOT_TRC`` given, ``/REBINC``).

    ``var`` is modified in place (cosmic rays set to -1), as in IDL.
    ``fix_endpix_weights`` (default True): rebin the flux with the fractional aperture-end weights
    (variance scaled by the weight squared); False reproduces IDL, which computes the weights but
    rebins the unweighted ``fx`` (PUNCHLIST 28b).
    """
    fx = np.asarray(fx, dtype=F32)
    nspec, nspat = fx.shape
    tot_trc = np.asarray(tot_trc, dtype=F32)
    ap = f_extapprof(fx, wv, var, tot_trc, collmnx, radius=radius)
    if ap is None:
        raise RuntimeError("f_extobjbox: failure with f_extapprof (no pixels in the collapse range)")
    if ap.flg_smsh != 1:
        ap.aper = np.asarray(bkaper, dtype=F32) if bkaper is not None else np.array([5.0, 5.0], F32)
    a0, a1 = F32(ap.aper[0]), F32(ap.aper[1])
    fx_img = fx.copy()
    wt_img = np.ones((nspec, nspat), dtype=F32)      # end-pixel weights (fix_endpix_weights)
    msk = np.zeros((nspec, nspat), dtype=bool)
    for i in range(nspec):
        if not np.any((wv[i] > wvmnx[0]) & (wv[i] < wvmnx[1])):
            continue
        t = tot_trc[i]
        lmin = max(min(nspat - 1, int(np.trunc(t - a0 - F32(0.5))) + 1), 0)
        lmax = max(0, min(int(np.trunc(t + a1 + F32(0.5))), nspat - 1))
        msk[i, lmin:lmax + 1] = True
        if (lmin - 0.5) < t - a0:
            wt_img[i, lmin] = F32(1.0) - (t - a0 - F32(lmin) + F32(0.5))
            fx_img[i, lmin] = fx[i, lmin] * wt_img[i, lmin]
        if lmax > t + a1:
            wt_img[i, lmax] = t + a1 + F32(0.5) - F32(lmax)
            fx_img[i, lmax] = fx[i, lmax] * wt_img[i, lmax]
        seg = fx_img[i, lmin:lmax + 1]
        tot = np.sum(seg, dtype=F32)
        if tot > 0 and not nocrrej and ap.flg_smsh == 1:
            xpix = lmin + np.arange(lmax - lmin + 1, dtype=np.float64) - float(t) + ap.sv_cen
            spval = _spl_interp(ap.ax, ap.ay, ap.splin, xpix) / ap.spln_area
            with np.errstate(invalid="ignore", divide="ignore"):
                nsig = np.abs(seg / tot - spval) / (np.sqrt(var[i, lmin:lmax + 1]) / tot)
                rej = (nsig > rejsig) & (np.abs(seg / tot / spval) > 2)
            var[i, lmin + np.flatnonzero(rej)] = -1.0
    gdpix = np.flatnonzero(msk.T.ravel())
    newwv = 10.0 ** (crval1 + np.arange(npix) * cdelt)
    # wavelength direction test (f_extobjbox: REDBLUE not set)
    mid = nspec // 2
    rb_idx = mid
    if tot_trc[mid] < 0 or tot_trc[mid] > nspat - 1:
        mxt = np.flatnonzero((tot_trc > 0) & (tot_trc < nspat - 1))
        rb_idx = mxt[np.argmin(np.abs(mid - mxt))]
    tr = np.clip(np.trunc(tot_trc).astype(np.int64), 0, nspat - 1)
    redblue = wv[rb_idx, tr[rb_idx]] > wv[rb_idx + 1, tr[rb_idx + 1]]
    if fix_endpix_weights:
        rvar = np.where(var > 0, var * wt_img.astype(np.float64) ** 2, var)
        newfx, newvar = x_rebin2dspec(wv, fx_img, newwv, gdpix=gdpix, var=rvar, cr=rej_cr, redblue=bool(redblue))
    else:   # IDL: the unweighted fx is rebinned
        newfx, newvar = x_rebin2dspec(wv, fx, newwv, gdpix=gdpix, var=var, cr=rej_cr, redblue=bool(redblue))
    return Spec1D(newwv, newfx, newvar.astype(F32), np.zeros(npix, F32), np.zeros(npix, F32),
                  np.asarray(ap.aper, F32), float(ap.gcoeff[2]))


# ---------------------------------------------------------------------------
# Order geometry helpers
# ---------------------------------------------------------------------------
def slits2x(tset_slits: tuple[TraceSet, TraceSet], tol_edg: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Port of xidl ``long_slits2x``: fractional slit position ``ximg`` (float32) and ``edgmask``."""
    left, right = tset_slits
    nx, ny = left.dims
    xx1, xx2 = left.eval(), right.eval()        # (nslit, ny) float32
    ximg = np.zeros((ny, nx), dtype=F32)
    pixleft = np.zeros((ny, nx), dtype=F32)
    pixright = np.zeros((ny, nx), dtype=F32)
    colf = np.arange(nx, dtype=F32)[None, :]
    for s in range(left.ntrace):
        x1, x2 = xx1[s][:, None], xx2[s][:, None]
        xsize = x2 - x1
        ix1 = np.minimum(np.maximum(np.ceil(x1), 0), nx - 1)
        ix2 = np.maximum(np.minimum(np.floor(x2), nx - 1), 0)
        sel = (colf >= ix1) & (colf <= ix2)
        lft = np.broadcast_to(colf - x1, sel.shape)
        ximg[sel] = (lft / xsize)[sel]
        pixleft[sel] = lft[sel]
        pixright[sel] = np.broadcast_to(x2 - colf, sel.shape)[sel]
    slitmask = slits2mask(tset_slits)
    edgmask = (slitmask > 0) & ((pixleft < tol_edg) | (pixright < tol_edg))
    return ximg, edgmask


# ---------------------------------------------------------------------------
# fire_echextobj
# ---------------------------------------------------------------------------
@dataclass
class ExtractResult:
    objstr: np.ndarray
    sciimg: np.ndarray
    sciivar: np.ndarray
    skyimage: np.ndarray
    piximg: np.ndarray
    modelivar: np.ndarray
    objimage: np.ndarray
    outmask: np.ndarray
    prof_img: np.ndarray
    header: fits.Header
    helio: float | None
    ordr_s2n: np.ndarray
    ordr_fwhm: np.ndarray
    ave_fwhm: float
    extract_order: list[int]

    def images(self) -> list[np.ndarray]:
        return [self.sciimg, self.sciivar, self.skyimage, self.piximg, self.modelivar, self.objimage,
                self.outmask, self.prof_img]


def _sn_and_fwhm(sciimg, skyimage, var, sciivar, waveimg, omask, ximg, rnd_edg, objrow, qq, sn_box_rad, lslite=3,
                 detail: dict | None = None):
    """S/N^2 and profile FWHM (slit fraction) of one object on one order (the pre-pass of fire_echextobj).

    ``detail``: if a dict, it is filled with what IDL plotted here (``fire_echextobj.pro`` ~l.457):
    a subsample of the normalised profile points (``xx``, ``yy``, \\|xx\\| < 0.25, \\|yy\\| < 0.8),
    the binned median (``xbin``, ``ybin``) and the Gaussian fit (``gfit``)."""
    ny, nx = sciimg.shape
    objcen = np.asarray(objrow["TRACE"][:ny], dtype=F32)
    left = np.maximum(objcen - F32(sn_box_rad), (rnd_edg[0][:, qq] + lslite).astype(F32))
    right = np.minimum(objcen + F32(sn_box_rad), (rnd_edg[1][:, qq] - lslite).astype(F32))
    snmask = (omask == 31 - qq) & (sciivar > 0.0) & (waveimg > 0.0)
    smf = snmask.astype(F32)
    fx = extract_asymbox2((sciimg - skyimage) * smf, left, right)
    fvar = extract_asymbox2(var * smf, left, right)
    pixtot = extract_asymbox2(np.ones((ny, nx), F32), left, right)
    mask_box = extract_asymbox2((~snmask).astype(F32), left, right) != pixtot
    fi = mask_box / (fvar + (fvar == 0))
    box_denom = extract_asymbox2((waveimg > 0.0).astype(F32), left, right)
    wave = extract_asymbox2(waveimg, left, right) / (box_denom + (box_denom == 0))
    flux_sm = djs_median_reflect(fx, 5)
    fluxivar_sm = djs_median_reflect(fi, 5) * (fi > 0.0)
    indsp = np.flatnonzero((wave > 800.0) & (wave < 3.0e4) & np.isfinite(flux_sm) & (flux_sm < 5.0e5)
                           & (flux_sm > -1000.0) & (fluxivar_sm > 0.0))
    if indsp.size == 0:
        return None, None
    kw = dict(everyn=1.5, upper=5, lower=5, groupbadpix=True, maxrej=1)
    _, _, bmask, _ = bspline_iterfit(wave[indsp], flux_sm[indsp], invvar=fluxivar_sm[indsp], **kw)
    b_answer, spline_flux, bmask2, _ = bspline_iterfit(wave[indsp], flux_sm[indsp],
                                                       invvar=fluxivar_sm[indsp] * bmask, **kw)
    sn2 = np.maximum(spline_flux * np.sqrt(np.maximum(fluxivar_sm[indsp], 0)) * bmask2, 0) ** 2
    sn2 = sn2.astype(F32)
    nz = sn2 > 0
    med_sn2 = float(djs_iterstat(sn2[nz])[1]) if nz.any() else 0.0

    # profile FWHM in slit-fraction units from a Gaussian fit to the stacked normalised profile
    sel = omask == 31 - qq
    xx = (ximg[sel] - F32(objrow["XFRACPOS"])).astype(F32)
    norm = np.broadcast_to(bspline_valu(wave, b_answer)[:, None], (ny, nx))[sel]
    with np.errstate(invalid="ignore", divide="ignore"):
        yy = ((sciimg - skyimage)[sel] / norm).astype(F32)
    xbin = (F32(-0.25) + F32(0.5) * np.arange(50, dtype=F32) / F32(50.0)).astype(F32)
    ybin = np.zeros(50, dtype=F32)
    for ib in range(1, 50):
        d = np.abs(xx - xbin[ib])
        if np.count_nonzero(d < F32(0.5) / F32(50.0)) > 10:
            ybin[ib] = idl_median(yy[d < F32(1.0) / F32(50.0)])
    c = gaussfit3(xbin.astype(np.float64), ybin.astype(np.float64), estimates=[0.5, 0.0, 0.1])
    if detail is not None:
        use = np.flatnonzero((np.abs(xx) < 0.25) & (np.abs(yy) < 0.8))
        if use.size > 4000:                       # plotting only: an even subsample
            use = use[np.linspace(0, use.size - 1, 4000).astype(np.int64)]
        xb = xbin.astype(np.float64)
        gfit = c[0] * np.exp(-0.5 * ((xb - c[1]) / c[2]) ** 2) if c[2] != 0 else np.zeros_like(xb)
        detail.update(xx=xx[use].astype(np.float64), yy=yy[use].astype(np.float64), xbin=xb,
                      ybin=ybin.astype(np.float64), gfit=gfit)
    return med_sn2, float(F32(c[2]) * F32(2.35))


def _object_profile_points(img, sky, profile, mask, trace, sl, npts: int = 4000) -> dict | None:
    """Data vs model spatial profile of an optimal extraction (what ``fire_gprofile`` plotted):
    per row, flux ``f = sum(d p) / sum(p^2)``; points ``(col - trace, d / f)`` and the model
    ``(col - trace, p)`` for rows with a well-measured flux. For plotting only."""
    d = ((img - sky) * mask)[:, sl].astype(np.float64)
    p = (profile * mask)[:, sl].astype(np.float64)
    den = (p * p).sum(axis=1)
    f = np.where(den > 0, (d * p).sum(axis=1) / np.where(den > 0, den, 1), 0.0)
    good = np.flatnonzero(f > 0)
    if good.size < 10:
        return None
    good = good[f[good] > np.percentile(f[good], 25)]   # skip the faintest rows
    cols = np.arange(sl.start, sl.stop, dtype=np.float64)
    xrel = cols[None, :] - np.asarray(trace, dtype=np.float64)[good, None]
    yd = d[good] / f[good, None]
    pm = p[good]
    keep = (pm > 0) | (np.abs(yd) > 0)
    xr, yd, pm = xrel[keep], yd[keep], pm[keep]
    if xr.size > npts:
        idx = np.linspace(0, xr.size - 1, npts).astype(np.int64)
        xr, yd, pm = xr[idx], yd[idx], pm[idx]
    order = np.argsort(xr)
    return {"x": xr, "data": yd, "x_model": xr[order], "model": pm[order]}


#: slit-fraction step of the mean profile of :func:`borrowed_profile`
BORROW_DU = 0.0025


def borrowed_profile(src_profile, src_mask, src_trace, src_l, src_r, dst_mask, dst_trace, dst_l, dst_r,
                     du: float = BORROW_DU) -> np.ndarray | None:
    """Object profile for one order built from another order's fitted profile (not in IDL; PUNCHLIST 59).

    ``src_profile``: the full-image profile of the source order (``fire_localskysub``; unit sum per
    row), used on ``src_mask`` pixels. Per row it is expressed as a density in slit fraction
    relative to the trace, ``u = (col - trace) / (right - left)``, interpolated onto a ``du`` grid,
    and the median over the rows with a profile is the mean profile ``p(u)``. Slit fraction
    rescales the profile by the ratio of the slit widths in pixels (the slit is the same on the
    sky in every order). For each row of the destination order (``dst_mask``) the profile is
    ``p((col - dst_trace) / (dst_r - dst_l))``, clipped at 0 and normalised to unit sum.
    ``*_trace``, ``*_l``, ``*_r``: one value per row. Returns a float32 image (zero off
    ``dst_mask``), or None if the source has no usable profile.
    """
    ny, nx = src_mask.shape
    cols = np.arange(nx, dtype=np.float64)
    ugrid = np.arange(-0.5, 0.5 + du / 2, du)
    stack = []
    for y in range(ny):
        c = np.flatnonzero(src_mask[y])
        if c.size < 3:
            continue
        p = np.asarray(src_profile[y, c], dtype=np.float64)
        s = p.sum()
        w = float(src_r[y] - src_l[y])
        if not (s > 0 and w > 0 and np.all(np.isfinite(p))):
            continue
        u = (cols[c] - float(src_trace[y])) / w
        stack.append(np.interp(ugrid, u, p / s * w, left=0.0, right=0.0))
    if len(stack) < 10:
        return None
    dens = np.median(np.asarray(stack), axis=0)
    if not dens.max() > 0:
        return None
    out = np.zeros((ny, nx), dtype=F32)
    for y in range(ny):
        c = np.flatnonzero(dst_mask[y])
        if c.size == 0:
            continue
        w = float(dst_r[y] - dst_l[y])
        if not w > 0:
            continue
        p = np.maximum(np.interp((cols[c] - float(dst_trace[y])) / w, ugrid, dens, left=0.0, right=0.0), 0.0)
        s = p.sum()
        if s > 0:
            out[y, c] = (p / s).astype(F32)
    return out


def _extraction_sequence(srt_s2n, borrow: dict[int, int] | None) -> list[int]:
    """Order indices in S/N order (IDL), but with every profile-borrowing order moved to just after
    the order it borrows from (``borrow``: order number -> source order number)."""
    seq = [int(q) for q in srt_s2n]
    for dst, src in (borrow or {}).items():
        qd, qs = 31 - int(dst), 31 - int(src)
        if qd in seq and qs in seq and seq.index(qd) < seq.index(qs):
            seq.remove(qd)
            seq.insert(seq.index(qs) + 1, qd)
    return seq


def fire_echextobj(sciimg, sciivar, scihdr, skyimage, piximg, waveimg, tset_slits, objstr: np.ndarray,
                   std: bool = False, box_rad=None, helio_corr: bool = True, helio_kms: float | None = None,
                   helio_mode: str = "correct",
                   ave_fwhm: float | None = None, archive_shift="auto", orders=None,
                   profile_input=None, progress=None, fix_idl_bugs: bool = True,
                   plot: Callable[[str, dict], None] | None = None,
                   order_progress: Callable[[int, int], None] | None = None,
                   localsky_mode: str = "joint",
                   localsky_npoly: dict[int, int] | None = None, nod=None,
                   borrow_profile: dict[int, int] | None = None) -> ExtractResult:
    """Port of ``Extract/fire_echextobj.pro`` (``fire_echextobj``) for one exposure, one object.

    ``waveimg``: linear wavelengths (``10**ArcImg``). ``std=True``: boxcar
    extraction (IDL ``/STD``). ``helio_kms``: use this velocity instead of
    computing it (stage isolation against IDL's ``HELIO`` keyword); ``helio_mode``:
    see :func:`helio_velocity`.
    ``ave_fwhm``: override the measured mean profile FWHM (slit fraction)
    that seeds the profile widths. ``orders``: extract only these order indices
    (0 = order 31; for testing; the S/N pre-pass still uses all orders).
    ``profile_input``: IDL ``PROFILE_INPUT`` (the ``PROF_IMG`` of an interactive
    ``fire_findobj`` profile fit), passed to ``fire_localskysub``.
    ``fix_idl_bugs`` (default True): the five extraction bugs of the module docstring are fixed;
    False reproduces IDL. Inputs are not modified.
    ``plot(event, payload)``: optional live-plot hook (the IDL plot windows; PUNCHLIST F1).
    Events: ``'profile'`` per order in the S/N pre-pass (``order``, ``fwhm_arcsec``, ``xx``, ``yy``,
    ``xbin``, ``ybin``, ``gfit``), ``'fwhm'`` after it (``orders``, ``fwhm``, ``s2n``, ``measured``,
    all FWHM in slit fraction), and ``'objprofile'`` per optimally extracted order (``order``,
    ``x``, ``data``, ``x_model``, ``model``). Errors in the hook are logged and ignored.
    ``order_progress(k, n)``: called after each extracted order (``k`` of ``n`` done; progress
    display, not in IDL). ``Exception``-s in it are logged and ignored; a ``BaseException`` (a
    cancel request) stops the extraction.
    ``localsky_npoly`` (not in IDL): ``{order number: n}`` Legendre order of the local sky in slit
    position for those orders (``fire_localskysub(sky_npoly=)``; used for nod-subtracted orders).
    ``nod`` (not in IDL): a :class:`firehose_pyro.echelle.nod.NodExtraction` for the nod-subtracted
    orders, where ``sciimg`` is ``A - B`` and ``skyimage`` its residual sky. There the variance
    models of ``fire_localskysub`` and ``x_extobjopt`` use ``nod.var_sky`` (both frames' sky and
    read noise) instead of the sky image, the data cuts (``> -200``, ``-1000 .. 5e5``) apply to
    ``A - B + sky_A``, and the outputs report frame A's sky ``nod.report_sky``: ``SKY``/``SKY_CTS``,
    ``skyimage`` (``Final`` ext 2) and ``sciimg`` (ext 0, ``= A - B - local sky + sky_A``).
    ``borrow_profile`` (not in IDL; PUNCHLIST 59): ``{order: source order}``; the object profile of
    ``order`` is :func:`borrowed_profile` of the source order's fitted profile (passed to
    ``fire_localskysub`` as ``profile_input``), and ``order`` is extracted right after the source.
    Optimal extraction only; ignored with a user ``profile_input``.
    """
    say = progress or (lambda msg: log.info(msg))

    def emit(event, payload):
        if plot is None:
            return
        try:
            plot(event, payload)
        except Exception:                 # noqa: BLE001 - a plotting problem must never stop a reduction
            log.debug("extraction plot hook failed (%s)", event, exc_info=True)
    sciimg = np.asarray(sciimg, dtype=F32)
    sciivar = np.asarray(sciivar, dtype=F32)
    skyimage = np.array(skyimage, dtype=F32, copy=True)
    piximg = np.asarray(piximg, dtype=F32)
    waveimg = np.array(waveimg, copy=True)
    objstr = objstr.copy()
    hdr = scihdr.copy()
    ny, nx = sciimg.shape
    boxcar = bool(std)
    rej_cr = not std
    rejsig = 5.0 if std else 7.0
    sn_gauss = 3.5
    lslite = rslite = 3
    prof_lim = 0.40
    user_box_rad = box_rad is not None
    box_rad = np.full(NORD, 14, dtype=np.int64) if box_rad is None else np.broadcast_to(box_rad, (NORD,))
    sn_box_rad = (box_rad / 2.0).astype(F32)
    rdnoise = readnoise_from_header(hdr)
    crval = all_crval1()

    left, right = tset_slits
    slit_l, slit_r = left.eval(), right.eval()            # (norders, ny) float32
    rnd_edg = (idl_round(slit_l).T, idl_round(slit_r).T)   # (ny, norders)
    max_hwidth = np.max(slit_r - slit_l, axis=1).astype(F32)
    omask = fire_ordermask(tset_slits, fsr=True, archive_shift=archive_shift)
    ximg, edgmask = slits2x(tset_slits, tol_edg=3)
    nobj = len(objstr) // NORD
    if nobj != 1:
        raise NotImplementedError("fire_echextobj: only one object per order is supported (IDL stops too)")
    alpha = ["a", "b", "c", "d", "e", "f"][:nobj]
    var = ((sciivar > 0.0) / (sciivar + (sciivar == 0.0))).astype(F32)
    outmask = np.zeros((ny, nx), dtype=F32)
    modelivar = (sciivar * (omask > 0)).astype(F32)
    objimage = np.zeros((ny, nx), dtype=F32)
    prof_img = np.zeros((ny, nx), dtype=F32)
    with np.errstate(invalid="ignore"):
        if np.median(waveimg[waveimg > 0.0]) <= 10.0:
            with np.errstate(over="ignore"):
                waveimg = np.where(waveimg > 0, 10.0 ** waveimg, waveimg)
    nonfin = ~np.isfinite(waveimg)
    if nonfin.any():
        # a failed or wild wavelength solution (NaN, or 10**x overflowing): treat as "no wavelength", which
        # every step below already masks (waveimg > 0), instead of letting NaN reach x_rebin2dspec
        per_order = {31 - q: int(np.sum(nonfin & (omask == 31 - q))) for q in range(NORD)}
        bad = ", ".join(f"{o}: {n}" for o, n in per_order.items() if n)
        log.warning("fire_echextobj: %d pixels with non-finite wavelengths set to 0 (masked); per order %s",
                    int(nonfin.sum()), bad or "(none on an order)")
        waveimg = np.where(nonfin, 0.0, waveimg)

    helio = None
    if helio_corr:
        helio = helio_velocity(hdr, helio_mode) if helio_kms is None else float(helio_kms)
        waveimg = waveimg.astype(np.float64) * helio_gamma(helio)
        msg = f"Helio corr (NO vacuum) applied for {hdr.get('OBJECT', '')}, helio = {helio:.6f} km/s"
        say(msg)
        hdr.add_history(msg)
        hdr["HELIO"] = (f"{helio:.6f}", "km/s")

    def row_of(iobj, qq):
        return int(np.flatnonzero((objstr["OBJ_ID"] == alpha[iobj]) & (objstr["ORDER"] == qq))[0])

    # ---- pre-pass: S/N and FWHM per order
    ordr_s2n = np.zeros((NORD, nobj), dtype=F32)
    ordr_fwhm = np.zeros((NORD, nobj), dtype=F32)
    med_prev = 0.0
    sci1 = 0
    for iobj in range(nobj):
        for qq in range(NORD):
            sci1 = row_of(iobj, qq)
            objstr["OBJID"][sci1] = iobj + 1
            objstr["SLITID"][sci1] = 31 - qq
            detail = {} if plot is not None else None
            med, fw = _sn_and_fwhm(sciimg, skyimage, var, sciivar, waveimg, omask, ximg, rnd_edg,
                                   ObjRow(objstr, sci1), qq, sn_box_rad[qq], lslite, detail=detail)
            if med is None:
                ordr_s2n[qq, iobj] = med_prev
                continue
            med_prev = med
            ordr_s2n[qq, iobj] = med
            ordr_fwhm[qq, iobj] = fw
            if detail:
                emit("profile", dict(detail, order=31 - qq, object=alpha[iobj], fwhm=fw,
                                     fwhm_arcsec=fw * 6.0, s2n=float(np.sqrt(max(med, 0.0)))))
    gd = np.flatnonzero(ordr_s2n[:, 0] > 3.0)
    measured = float(idl_median(ordr_fwhm[gd, 0])) if gd.size > 3 else 0.7 / 6.0
    ave = measured if ave_fwhm is None else float(ave_fwhm)
    say(f"fire_echextobj: mean profile FWHM = {measured:.5f} of the slit (used {ave:.5f})")
    emit("fwhm", dict(orders=31 - np.arange(NORD), fwhm=ordr_fwhm[:, 0].astype(np.float64),
                      s2n=np.sqrt(np.maximum(ordr_s2n[:, 0], 0)).astype(np.float64), measured=measured, used=ave,
                      good=gd))
    objstr["FWHM"][:] = (F32(ave) * SLITWIDTH_PIX[objstr["ORDER"]]).astype(F32)

    s2n_bar = ordr_s2n.sum(axis=0)
    ibright = int(np.argsort(s2n_bar, kind="stable")[::-1][0])
    srt_s2n = np.argsort(ordr_s2n[:, ibright], kind="stable")[::-1]

    svaper = None
    exptime = float(hdr.get("EXPTIME", 0) or 0)
    order_done = []
    n_todo = sum(1 for q in srt_s2n if orders is None or int(q) in orders)
    borrow = {} if (boxcar or profile_input is not None or not borrow_profile) else dict(borrow_profile)
    seq = _extraction_sequence(srt_s2n, borrow) if borrow else srt_s2n
    src_profiles: dict[int, tuple[np.ndarray, np.ndarray]] = {}     # order -> (profile image, trace)
    nod_orders = set() if nod is None else {int(o) for o in nod.orders}
    if nod_orders:
        onnod = np.isin(omask, list(nod_orders))
        sciimg = np.array(sciimg, dtype=F32, copy=True)              # ext 0 gets sky_A back in the nod orders
        cutimg = sciimg.copy()
        cutimg[onnod] = sciimg[onnod] + np.asarray(nod.report_sky, dtype=F32)[onnod]
        sci_in = sciimg.copy()
    else:
        cutimg = sciimg

    def tick():
        if order_progress is None:
            return
        try:
            order_progress(len(order_done), n_todo)
        except Exception:                 # noqa: BLE001 - a progress display must never stop a reduction
            log.debug("order progress hook failed", exc_info=True)
    tick()
    for iorder in seq:
        qq = int(iorder)
        if orders is not None and qq not in orders:
            continue
        ordnum = 31 - qq
        isnod = ordnum in nod_orders
        ordind = np.flatnonzero(objstr["ORDER"] == qq)
        objstr["MASKWIDTH"][ordind] = max_hwidth[qq] / F32(2.0)
        thismask = (omask == 31 - qq) & (waveimg > 0.0) & ((cutimg if isnod else sciimg) > -200.0)
        if not fix_idl_bugs:
            objstr["FWHM"][sci1] = F32(box_rad[0] / 2.0 * 2.35)      # IDL: stale index sci1 (see module doc)
        elif user_box_rad:
            for iobj in range(nobj):
                objstr["FWHM"][row_of(iobj, qq)] = F32(box_rad[qq] / 2.0 * 2.35)
        pstruct = None
        if not boxcar:
            r = ObjRow(objstr, int(ordind[0]))
            prof_in = profile_input
            if ordnum in borrow:
                src = int(borrow[ordnum])
                if src in src_profiles:
                    sp, strc = src_profiles[src]
                    qs = 31 - src
                    prof_in = borrowed_profile(sp, omask == src, strc, slit_l[qs], slit_r[qs], omask == ordnum,
                                               np.asarray(objstr["XPOS"][int(ordind[0])], dtype=np.float64),
                                               slit_l[qq], slit_r[qq])
                    if prof_in is not None:
                        say(f"fire_echextobj: order {ordnum} uses the profile of order {src}")
                if prof_in is None:
                    log.warning("fire_echextobj: no profile from order %d for order %d; fitting its own", src,
                                ordnum)
            pstruct = fire_localskysub(sciimg, sciivar, skyimage, piximg, waveimg, ximg, r, thismask,
                                       slit_l[qq], slit_r[qq], edgmask, objimage, modelivar, outmask, bsp=0.7,
                                       box_rad=float(box_rad[qq]), sigrej=10.0, sn_gauss=sn_gauss,
                                       profile_input=prof_in, fix_inmask=fix_idl_bugs,
                                       localsky_mode=localsky_mode,
                                       sky_npoly=(localsky_npoly or {}).get(31 - qq),
                                       var_sky=nod.var_sky if isnod else None,
                                       cut_img=cutimg if isnod else None)
            if ordnum in set(borrow.values()):          # profile centred on the re-fitted XPOS
                src_profiles[ordnum] = (pstruct.profile.copy(),
                                        np.asarray(objstr["XPOS"][int(ordind[0])], dtype=np.float64))
        for iobj in range(nobj):
            sci2 = row_of(iobj, qq)
            say(f"fire_echextobj: extracting order {31 - qq}, object {alpha[iobj]}")
            if not boxcar:
                mincol, maxcol = pstruct.mincol, pstruct.maxcol
            else:
                lhs = np.maximum(rnd_edg[0][:, qq] + lslite, 0)
                rhs = np.minimum(rnd_edg[1][:, qq] - rslite, nx - 1)
                mincol, maxcol = int(lhs.min()), int(rhs.max())
            sl = slice(mincol, maxcol + 1)
            tmf = thismask.astype(F32)
            timg = (sciimg * tmf)[:, sl]
            tarc = (waveimg * thismask)[:, sl]
            tsky = (skyimage * tmf)[:, sl]
            trc = objstr["TRACE"][sci2][:ny]
            if not boxcar:
                modelvar = ((modelivar > 0.0) / (modelivar + (modelivar <= 0.0))).astype(F32)
                tvar = (modelvar * outmask)[:, sl].copy()
                tvar[tarc == 0.0] = -1.0
                tprof = (pstruct.profile * tmf)[:, sl]
                if fix_idl_bugs:                     # every order's profile on its own pixels
                    onord = omask == 31 - qq
                    prof_img[onord] = pstruct.profile[onord]
                else:                                # IDL: the last order's profile only
                    prof_img = pstruct.profile.copy()
                if isnod:                            # sky_A reported; both frames' sky in the variance
                    spec = x_extobjopt(timg - tsky, tarc, tvar, (nod.report_sky * tmf)[:, sl], tprof, crval[qq],
                                       readno=rdnoise, prof_lim=prof_lim, var_sky=(nod.var_sky * tmf)[:, sl],
                                       per_bin=fix_idl_bugs)
                else:
                    spec = x_extobjopt(timg - tsky, tarc, tvar, tsky, tprof, crval[qq], readno=rdnoise,
                                       prof_lim=prof_lim, per_bin=fix_idl_bugs)
                if plot is not None:
                    pts = _object_profile_points(sciimg, skyimage, pstruct.profile, tmf, trc, sl)
                    if pts is not None:
                        emit("objprofile", dict(pts, order=31 - qq, object=alpha[iobj]))
            else:
                tvar = var[:, sl].copy()
                tvar[tarc == 0.0] = -1.0
                spec = f_extobjbox(timg - tsky, tarc, tvar, np.maximum(trc - F32(mincol), F32(0.0)), crval[qq],
                                   ALL_COLL[qq], rej_cr=rej_cr, rejsig=rejsig, radius=int(box_rad[qq]),
                                   nocrrej=False, bkaper=svaper, fix_endpix_weights=fix_idl_bugs)
                svaper = spec.aper
            n = spec.npix
            objstr["NPIX"][sci2] = n
            objstr["WAVE"][sci2][:n] = spec.wv
            objstr["FX"][sci2][:n] = spec.fx
            objstr["VAR"][sci2][:n] = spec.var
            objstr["SIG"][sci2][:n] = np.where(spec.var > 0, np.sqrt(np.maximum(spec.var, 0)), 0.0)
            objstr["NOVAR"][sci2][:n] = spec.novar
            objstr["SKY"][sci2][:n] = spec.sky
            objstr["SKY_CTS"][sci2][:n] = spec.sky
            if boxcar:
                objstr["BOX_WV"][sci2][:n] = spec.wv
                objstr["BOX_FX"][sci2][:n] = spec.fx
                objstr["BOX_VAR"][sci2][:n] = spec.var
            objstr["APER"][sci2] = spec.aper
            objstr["GAUSS_SIG"][sci2] = spec.gauss_sig
            objstr["FLG_ANLY"][sci2] = 1
            if exptime != 0:
                objstr["EXP"][sci2] = exptime
        if isnod:                                    # Final ext 2 = sky_A, ext 0 - ext 2 = A - B - local sky
            onord = omask == ordnum
            rep = np.asarray(nod.report_sky, dtype=F32)[onord]
            sciimg[onord] = (sci_in[onord] - skyimage[onord] + rep).astype(F32)
            skyimage[onord] = rep
        order_done.append(qq)
        tick()
    for name in ("IMG_FIL", "ARC_FIL", "UT"):
        if name in objstr.dtype.names and objstr[name][0] == "":
            objstr[name][0] = " "
    return ExtractResult(objstr, sciimg, sciivar, skyimage, piximg, modelivar, objimage, outmask, prof_img, hdr,
                         helio, ordr_s2n, ordr_fwhm, measured, order_done)


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def write_final(result: ExtractResult, path, compress: bool = True) -> Path:
    """Write ``Final/f####.fits`` (8 float32 images, header on ext 0) and gzip it, as fire_echextobj does."""
    path = Path(path)
    if path.suffix == ".gz":
        path = path.with_suffix("")
    hdus = [fits.PrimaryHDU(result.images()[0].astype(F32), header=_image_header(result.header))]
    hdus += [fits.ImageHDU(im.astype(F32)) for im in result.images()[1:]]
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList(hdus).writeto(path, overwrite=True)
    if not compress:
        return path
    gz = path.with_name(path.name + ".gz")
    with open(path, "rb") as fi, gzip.open(gz, "wb") as fo:
        shutil.copyfileobj(fi, fo)
    path.unlink()
    return gz


def _image_header(hdr: fits.Header) -> fits.Header:
    out = fits.Header()
    for card in hdr.cards:
        if card.keyword in ("SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "EXTEND", "END"):
            continue
        out.append(card, end=True)
    return out


def write_obj(result: ExtractResult, path) -> None:
    """Write ``Object/Obj_####.fits`` (mwrfits layout; the science header goes on the table extension)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    write_objstr(result.objstr, path, header=_image_header(result.header))


def read_final(path) -> dict[str, np.ndarray]:
    """Read the 8 images of ``Final/f####.fits.gz`` (numpy ``[y, x]``, native float32) and the header."""
    names = ["sciimg", "sciivar", "skyimage", "piximg", "modelivar", "objimage", "outmask", "prof_img"]
    with fits.open(path) as h:
        out = {n: np.asarray(h[i].data, dtype=F32) for i, n in enumerate(names)}
        out["header"] = h[0].header.copy()
    return out


def objstr_for_extraction(idl_obj: np.ndarray, aper=(10.0, 10.0)) -> np.ndarray:
    """Recover the ``fire_findobj`` object structure from an IDL ``Obj_####.fits`` written *after* extraction.

    Resets what ``fire_echextobj`` overwrites: ``XPOS <- TRACE`` (findobj sets
    both from the same trace), ``APER`` to the findobj default (``APERV`` = 10
    for science, ``APERS`` = 20 for ``/STD``; only used for the local-sky object
    mask), and clears the extracted spectra.
    """
    t = idl_obj.copy()
    t["XPOS"][:] = t["TRACE"]
    t["APER"][:] = np.asarray(aper, dtype=F32)
    for name in ("WAVE", "FX", "VAR", "NOVAR", "SKY", "SKY_CTS", "SIG", "BOX_WV", "BOX_FX", "BOX_VAR"):
        if name in t.dtype.names:
            t[name][:] = 0
    return t


__all__ = ["fire_echextobj", "x_extobjopt", "x_rebin2dspec", "f_extobjbox", "f_extapprof", "x_setaper",
           "helio_velocity", "helio_gamma", "write_final", "write_obj", "read_final", "read_objstr",
           "objstr_for_extraction", "output_wave"]
