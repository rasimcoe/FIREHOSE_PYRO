"""Nod-partner (A-B) sky subtraction for selected orders (not in IDL FIREHOSE).

**Port deviation (owner decision 2026-11-27, PUNCHLIST 59).** IDL FIREHOSE models the sky of
every order from the science frame alone (``fire_skymodel`` + ``fire_localskysub``). In order
11 (K band, ~22800-25200 A) the thermal sky is 2000-6000 counts/px, 5-20x a faint quasar, and the
object's wings fill most of the short slit, so a single-frame sky model cannot pin down the sky
under the object: reasonable modelling choices move the order-11 flux by a factor ~3, and the
order 12/11 junction jumps. All FIRE science sequences are nodded along the slit (ABBA), so for
the orders in ``PipelinePrefs.nod_orders`` (default ``(11,)``; ``()`` with ``--idl2019``, which is
the IDL behaviour) the pipeline subtracts the nod partner instead. The owner keeps the sky model
everywhere else, because A-B costs sqrt(2) in noise in the read-noise-limited orders.

Partner selection (:func:`nod_candidates`, :func:`verify_partner`): candidates are the SCIENCE
records of the same OBJECT with EXPTIME within 1% from the same night (JD within 0.5 d),
excluding the frame itself (and ``USE = 0`` frames when ``honor_use``), ordered by distance in
frame number (ties: the later frame). Each candidate is processed exactly like the science frame
(same pixel and illumination flats), and the difference ``D = sci - partner`` is collapsed along
the slit in order 15 (good S/N, low sky): the median of ``D`` in 40 bins of slit fraction. The
candidate is accepted if the most negative interior bin ``x_neg`` is more than 0.15 of the slit
from the science object's ``XFRACPOS`` and below ``-3 sigma``, the object itself is still above
``5 sigma`` at ``x_obj`` and keeps at least 0.6 of its peak in the science frame's own ``sci -
sky`` profile (a same-position frame cancels most of it), and the negative trace is at least
half as deep as the object's peak (baseline = median of the bins more than 0.12 from both traces;
sigma = the statistical error of a bin median, or the scatter of those background bins if larger,
up to 3x). The header keyword SLITPOS is not used
(it is unreliable: e.g. 3050 says B but is at A). The first accepted candidate wins; if none,
the frame keeps the sky model in all orders (``NODPART = 'NONE'``).

Substitution (:func:`nod_substitute`), on the pixels of the nod orders of the FSR order mask only,
before ``fire_echextobj`` (which is unchanged):

* The sky change between the two exposures (a few % of the sky, ~130 counts in order 11 of
  J0439 1029-1030) is fitted in ``D`` away from both traces (:func:`difference_background`) and
  removed: ``D <- D - dS``.
* ``sciimg' = D + Svar`` and ``skyimage' = Svar`` with ``Svar = 2 * sky_A + rn**2`` (the science
  frame's global sky model stands in for ``sky_A + sky_B``; ``rn`` = the frame's read noise from
  READMODE/NRAMP). Then ``sciimg' - skyimage' = D`` is the data, while the variance models of
  ``fire_localskysub`` and ``x_extobjopt`` (built from the "sky" image plus one read-noise term)
  include the sky and read noise of both frames. The local sky fit of ``fire_localskysub`` then
  only models a small residual, as a constant across the slit (the pipeline passes
  ``localsky_npoly={order: 1}`` to ``fire_echextobj``: with the partner's trace masked, IDL's
  linear term (order 11 spans >100 columns) was extrapolated over the masked half of the slit).
* ``sciivar' = 1 / (1/ivar_A + 1/ivar_B)`` (0 where either is 0), and 0 within
  ``max(2 FWHM, aperture)`` pixels of the partner's negative trace, capped at half the distance to
  the object (``trace_B = trace_A + (x_neg - x_obj) * slit width``, row by row).

Consequences: in the nod orders the ``Final`` sky image (ext 2) and the ``SKY`` column of the
object file hold ``Svar`` (about twice the sky), not the sky, and ``Final`` ext 0 holds
``D + Svar``; ``sciimg - skyimage`` is the sky-subtracted frame as everywhere. Provenance goes in
the ``Final`` and ``Obj`` headers (:func:`provenance_cards`): ``NODPART``, ``NODORDS``,
``NODXNEG`` and a HISTORY line. Tellurics are not nod-subtracted (short exposures, sky negligible).

Images are numpy ``[y, x]`` (spectral row, spatial column), as in the rest of the pipeline.
"""
from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from firehose_pyro.io.naming import fitnum

log = logging.getLogger(__name__)

VERIFY_ORDER = 15            # order used to verify a partner (good S/N, low sky)
MIN_SEPARATION = 0.15        # |x_neg - x_obj| (slit fraction) for an opposite-nod partner
MIN_SIGNIFICANCE = 3.0       # negative peak below -3 sigma of the collapsed profile
MIN_DEPTH = 0.5              # ... and at least this fraction of the object's peak in the profile
MIN_KEPT = 0.6               # ... and keep at least this fraction of its peak in the science frame
MIN_PEAK_SIG = 5.0          # the object itself must remain in the difference (not cancelled by the partner)
BG_EXCLUDE = 0.12            # profile bins this close to either trace are left out of baseline/noise
EXPTIME_TOL = 0.01           # relative EXPTIME match
MAX_GAP_DAYS = 0.5           # candidates from the same night only (|JD difference|)
NBIN = 40                    # slit-fraction bins of the collapsed profile
EDGE = 0.05                  # slit-fraction bins this close to an edge are not searched


def _frame_number(name: str) -> int | None:
    n = fitnum(str(name))
    try:
        v = int(n)
    except ValueError:
        return None
    return v if v >= 0 else None


def nod_candidates(fs, rec, honor_use: bool = True) -> list[str]:
    """Possible nod partners of science record ``rec`` in FireStruct ``fs``: ``FITSFILE`` names of
    the SCIENCE records of the same OBJECT with EXPTIME within 1% taken within 0.5 d (same night;
    when both JDs are known), excluding ``rec`` itself (and ``USE = 0`` records when
    ``honor_use``), nearest frame number first (ties: the later frame)."""
    me = _frame_number(rec.fitsfile)
    obj = rec.object.strip()
    t0 = float(rec.exptime)
    out = []
    for r in fs:
        if r.exptype.strip().upper() != "SCIENCE" or r.object.strip() != obj:
            continue
        n = _frame_number(r.fitsfile)
        if n is None or n == me or r.fitsfile.strip() == rec.fitsfile.strip():
            continue
        if honor_use and int(getattr(r, "use", 1)) == 0:
            continue
        t = float(r.exptime)
        if t0 <= 0 or abs(t - t0) > EXPTIME_TOL * t0:
            continue
        if float(rec.jd) > 0 and float(r.jd) > 0 and abs(float(r.jd) - float(rec.jd)) > MAX_GAP_DAYS:
            continue                                     # another night (other calibrations, flexure)
        out.append((abs(n - me) if me is not None else n, -n, r.fitsfile.strip()))
    return [name for _, _, name in sorted(out)]


@dataclass
class PartnerCheck:
    """Result of :func:`verify_partner`."""
    ok: bool
    x_neg: float          # slit fraction of the most negative bin of the collapsed difference
    signif: float         # (profile minimum - median) / sigma (negative for a real negative trace)
    separation: float     # |x_neg - x_obj|
    reason: str = ""
    fwhm: float = np.nan  # object FWHM (slit fraction) in the collapsed profile (accepted partners)


def collapse_profile(diff: np.ndarray, good: np.ndarray, ximg: np.ndarray, nbin: int = NBIN,
                     with_errors: bool = False):
    """Median of ``diff[good]`` in ``nbin`` bins of slit fraction ``ximg``: (bin centres, profile; NaN if
    empty) and, with ``with_errors``, the statistical error of each bin's median
    (``1.2533 * 1.4826 * MAD / sqrt(n)``)."""
    x = ximg[good]
    d = diff[good]
    b = np.clip((x * nbin).astype(np.int64), 0, nbin - 1)
    order = np.argsort(b, kind="stable")
    b, d = b[order], d[order]
    edges = np.searchsorted(b, np.arange(nbin + 1))
    prof = np.full(nbin, np.nan)
    err = np.full(nbin, np.nan)
    for i in range(nbin):
        n = edges[i + 1] - edges[i]
        if n > 0:
            v = d[edges[i]:edges[i + 1]]
            prof[i] = np.median(v)
            err[i] = 1.2533 * 1.4826 * np.median(np.abs(v - prof[i])) / np.sqrt(n)
    xc = (np.arange(nbin) + 0.5) / nbin
    return (xc, prof, err) if with_errors else (xc, prof)


def verify_partner(diff: np.ndarray, good: np.ndarray, ximg: np.ndarray, x_obj: float,
                   min_sep: float = MIN_SEPARATION, min_sig: float = MIN_SIGNIFICANCE,
                   nbin: int = NBIN, obj_peak: float | None = None) -> PartnerCheck:
    """Is the difference image ``diff = sci - partner`` that of an opposite-nod partner?

    ``good``: the pixels of the verification order (order 15 of the FSR mask, good in both
    frames); ``ximg``: slit fraction (``slits2x``); ``x_obj``: the science object's ``XFRACPOS``.
    ``obj_peak``: the object's peak in the science frame's own collapsed ``sci - sky`` profile
    (:func:`object_peak`); A-B must keep at least ``MIN_KEPT`` of it (a same-position frame
    cancels most of a bright object, leaving a residual that is still many sigma).
    """
    xc, prof, err = collapse_profile(diff, good, ximg, nbin, with_errors=True)
    ok = np.isfinite(prof)
    if ok.sum() < 5:
        return PartnerCheck(False, np.nan, 0.0, 0.0, "too few pixels in the verification order")
    search = ok & (xc > EDGE) & (xc < 1.0 - EDGE)
    if not search.any():
        return PartnerCheck(False, np.nan, 0.0, 0.0, "no interior bins")
    i = int(np.flatnonzero(search)[np.argmin(prof[search])])
    x_neg = float(xc[i])
    # baseline from the bins away from both traces; noise = statistical error of a bin's median, or
    # the scatter of those background bins if larger (sky residuals)
    bg = ok & (np.abs(xc - x_neg) > BG_EXCLUDE) & (np.abs(xc - float(x_obj)) > BG_EXCLUDE)
    if bg.sum() < 5:
        bg = ok
    med = float(np.median(prof[bg]))
    sig_stat = float(np.median(err[ok]))
    sig_bg = 1.4826 * float(np.median(np.abs(prof[bg] - med))) if bg.sum() >= 5 else 0.0
    sig = max(sig_stat, min(sig_bg, 3.0 * sig_stat))
    signif = (float(prof[i]) - med) / sig if sig > 0 else (-np.inf if prof[i] < med else 0.0)
    sep = abs(x_neg - float(x_obj))
    near = ok & (np.abs(xc - float(x_obj)) <= 1.0 / nbin + 1e-9)
    peak = float(np.max(prof[near])) - med if near.any() else 0.0
    if sep <= min_sep:
        return PartnerCheck(False, x_neg, signif, sep, f"negative peak at {x_neg:.2f}, same position as the object")
    if not signif < -min_sig:
        return PartnerCheck(False, x_neg, signif, sep, f"negative peak at {x_neg:.2f} not significant "
                                                       f"({signif:.1f} sigma)")
    if not (sig > 0 and peak / sig > MIN_PEAK_SIG):
        return PartnerCheck(False, x_neg, signif, sep, f"object not in the difference image (peak "
                                                       f"{peak / sig if sig > 0 else 0:.1f} sigma): same position")
    if obj_peak is not None and obj_peak > 0 and peak < MIN_KEPT * obj_peak:
        return PartnerCheck(False, x_neg, signif, sep, f"object partly cancelled ({peak / obj_peak:.2f} of its peak "
                                                       "kept): same position")
    if med - float(prof[i]) < MIN_DEPTH * peak:
        return PartnerCheck(False, x_neg, signif, sep, f"negative peak at {x_neg:.2f} too shallow "
                                                       f"({(med - prof[i]) / peak:.2f} of the object peak)")
    return PartnerCheck(True, x_neg, signif, sep, fwhm=_fwhm(xc, prof - med, float(x_obj), nbin))


def _fwhm(xc: np.ndarray, prof: np.ndarray, x0: float, nbin: int) -> float:
    """Full width at half maximum (slit fraction) of the positive peak of ``prof`` nearest ``x0``."""
    p = np.nan_to_num(prof, nan=0.0)
    i = int(np.argmin(np.abs(xc - x0)))
    lo, hi = max(i - 1, 0), min(i + 2, nbin)
    i = lo + int(np.argmax(p[lo:hi]))
    half = 0.5 * p[i]
    if not half > 0:
        return np.nan
    a = i
    while a > 0 and p[a - 1] > half:
        a -= 1
    b = i
    while b < nbin - 1 and p[b + 1] > half:
        b += 1
    return (b - a + 1) / nbin


def object_peak(img_minsky: np.ndarray, good: np.ndarray, ximg: np.ndarray, x_obj: float, nbin: int = NBIN) -> float:
    """Peak of the object in the collapsed ``sci - sky`` profile (above the median of the bins more
    than ``BG_EXCLUDE`` away from it)."""
    xc, prof = collapse_profile(img_minsky, good, ximg, nbin)
    ok = np.isfinite(prof)
    near = ok & (np.abs(xc - x_obj) <= 1.0 / nbin + 1e-9)
    bg = ok & (np.abs(xc - x_obj) > BG_EXCLUDE) & (xc > EDGE) & (xc < 1 - EDGE)
    if not near.any() or bg.sum() < 3:
        return np.nan
    return float(np.max(prof[near]) - np.median(prof[bg]))


def order_row(objstr: np.ndarray, order: int) -> int:
    """Row of the (first) object in ``objstr`` for echelle order ``order`` (``ORDER`` = 31 - order)."""
    return int(np.flatnonzero(objstr["ORDER"] == 31 - order)[0])


def object_xfrac(objstr: np.ndarray, slit_l: np.ndarray, slit_r: np.ndarray, order: int = VERIFY_ORDER) -> float:
    """The object's slit fraction in ``order``: ``XFRACPOS`` from ``fire_findobj``, or (if that is
    not set, e.g. hand-placed apertures) the median of ``(TRACE - left) / (right - left)``."""
    r = order_row(objstr, order)
    xf = float(objstr["XFRACPOS"][r])
    if xf > 0:
        return xf
    qq = 31 - order
    ny = slit_l.shape[1]
    trc = np.asarray(objstr["TRACE"][r][:ny], dtype=np.float64)
    return float(np.median((trc - slit_l[qq]) / (slit_r[qq] - slit_l[qq])))


@dataclass
class NodPartner:
    """The accepted partner: name, processed frame, verification."""
    name: str
    flux: np.ndarray
    ivar: np.ndarray
    check: PartnerCheck
    x_obj: float


def select_partner(candidates: Sequence[str], load: Callable[[str], tuple[np.ndarray, np.ndarray]],
                   sciimg: np.ndarray, sciivar: np.ndarray, omask: np.ndarray, ximg: np.ndarray, x_obj: float,
                   order: int = VERIFY_ORDER, label: str = "", skyimage: np.ndarray | None = None
                   ) -> NodPartner | None:
    """First candidate that :func:`verify_partner` accepts (``load(name) -> (flux, ivar)``
    processes it like the science frame); None if none does. Only one candidate frame is held at
    a time. ``skyimage``: the science frame's sky model, for the object's own peak (``obj_peak``)."""
    obj_peak = None
    if skyimage is not None:
        obj_peak = object_peak(sciimg - skyimage, (omask == order) & (sciivar > 0) & (ximg > 0), ximg, x_obj)
    for name in candidates:
        try:
            flux, ivar = load(name)
        except Exception as e:            # noqa: BLE001 - a bad candidate just isn't a partner
            log.warning("%snod candidate %s could not be processed (%s: %s)", label, name, type(e).__name__, e)
            continue
        good = (omask == order) & (sciivar > 0) & (ivar > 0) & (ximg > 0)
        chk = verify_partner(sciimg - flux, good, ximg, x_obj, obj_peak=obj_peak)
        if chk.ok:
            return NodPartner(name, flux, ivar, chk, float(x_obj))
        log.info("%snod candidate %s rejected: %s", label, os.path.basename(name), chk.reason)
    return None


def negative_trace_mask(objstr: np.ndarray, slit_l: np.ndarray, slit_r: np.ndarray, orders: Sequence[int],
                        dx: float, nx: int, fwhm_frac: float | None = None) -> np.ndarray:
    """Pixels within ``max(2 FWHM, aperture)`` of the partner's negative trace in ``orders``, but
    never more than half-way to the object (FIRE's nod throw is only ~0.35 of the slit).

    ``slit_l``/``slit_r``: order edges, ``(norders, ny)`` (trace index ``31 - order``); the
    negative trace is ``TRACE + dx * (right - left)`` row by row (``dx`` in slit fraction).
    ``fwhm_frac``: FWHM in slit fraction (measured in the verification order); default: ``FWHM``
    of ``objstr`` (pixels).
    """
    ny = slit_l.shape[1]
    mask = np.zeros((ny, nx), dtype=bool)
    cols = np.arange(nx)[None, :]
    for o in orders:
        r = order_row(objstr, o)
        qq = 31 - o
        trc = np.asarray(objstr["TRACE"][r][:ny], dtype=np.float64)
        width = (slit_r[qq] - slit_l[qq]).astype(np.float64)
        neg = trc + dx * width
        if fwhm_frac is not None and fwhm_frac > 0:
            fwhm = fwhm_frac * width
        else:
            fwhm = float(objstr["FWHM"][r])
            if not fwhm > 0:
                fwhm = 0.12 * width
        hw = np.maximum(2.0 * fwhm, float(np.max(objstr["APER"][r])))
        hw = np.minimum(hw, 0.5 * abs(dx) * width)      # never past the midpoint towards the object
        mask |= np.abs(cols - neg[:, None]) <= np.broadcast_to(hw, (ny,))[:, None]
    return mask


def difference_background(diff: np.ndarray, ivar: np.ndarray, piximg: np.ndarray, tset, omask: np.ndarray,
                          orders: Sequence[int], x_obj: float, x_neg: float, fwhm_frac: float,
                          bsp: float = 1.0) -> np.ndarray:
    """The sky change between the two exposures in ``diff = A - B`` (typically a few % of the sky).

    A b-spline in the tilted pixel coordinate ``piximg`` (as ``fire_skymodel``: xidl
    ``long_skysub``) fitted, order by order, to the pixels of ``diff`` away from both traces
    (more than ``1.2 FWHM``, at least 0.1 of the slit; at least 3 px from the slit edges). Without
    it, the local sky fit of ``fire_localskysub`` (constant or linear in slit position) can't
    separate this pedestal from the object's wings on FIRE's short slit, where most of the slit is
    covered by the two traces: on J0439 1029 the extracted order-11 flux came out 2x too high.
    Returns a float32 image, zero outside the nod orders.
    """
    from firehose_pyro.echelle.ordermask import slits2mask, slits2x
    from firehose_pyro.echelle.sky import skysub
    ximg, edg = slits2x(tset, tol_edg=3)
    slitmask = slits2mask(tset)
    out = np.zeros(diff.shape, dtype=np.float32)
    ny = diff.shape[0]
    for o in orders:
        on = (omask == o) & (ivar > 0) & ~edg & (ximg > 0)
        w = max(1.2 * fwhm_frac, 0.1) if np.isfinite(fwhm_frac) else 0.2
        while True:
            bgm = on & (np.abs(ximg - x_obj) > w) & (np.abs(ximg - x_neg) > w)
            if bgm.sum() >= 3 * ny or w <= 0.1:
                break
            w = max(0.8 * w, 0.1)
        if bgm.sum() < 10:
            log.warning("nod: no background pixels in order %d; sky change between the exposures not removed", o)
            continue
        slit = 32 - o                                   # slit index (1-based) of order o
        sm = np.where(slitmask == slit, slitmask, 0)
        bg = skysub(diff, ivar * bgm, piximg, sm, skymask=bgm, bsp=bsp, islit=slit)
        sel = omask == o
        out[sel] = bg[sel]
    return out


def nod_substitute(sciimg: np.ndarray, sciivar: np.ndarray, skyimage: np.ndarray, partner_img: np.ndarray,
                   partner_ivar: np.ndarray, omask: np.ndarray, orders: Sequence[int], readnoise: float,
                   neg_mask: np.ndarray | None = None, background: np.ndarray | None = None
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(sciimg', sciivar', skyimage')`` with the nod orders replaced (module docstring); other pixels untouched.
    ``background``: the sky change between the exposures (:func:`difference_background`), removed from ``D``."""
    sel = np.isin(omask, [int(o) for o in orders])
    sci = np.array(sciimg, dtype=np.float32, copy=True)
    ivar = np.array(sciivar, dtype=np.float32, copy=True)
    sky = np.array(skyimage, dtype=np.float32, copy=True)
    svar = 2.0 * np.asarray(skyimage, dtype=np.float64)[sel] + float(readnoise) ** 2
    d = np.asarray(sciimg, dtype=np.float64)[sel] - np.asarray(partner_img, dtype=np.float64)[sel]
    if background is not None:
        d = d - np.asarray(background, dtype=np.float64)[sel]
    sci[sel] = d + svar
    sky[sel] = svar
    a = np.asarray(sciivar, dtype=np.float64)[sel]
    b = np.asarray(partner_ivar, dtype=np.float64)[sel]
    good = (a > 0) & (b > 0)
    comb = np.zeros(a.shape)
    comb[good] = 1.0 / (1.0 / a[good] + 1.0 / b[good])
    if neg_mask is not None:
        comb[neg_mask[sel]] = 0.0
    ivar[sel] = comb
    return sci, ivar, sky


def provenance_cards(hdr, partner: NodPartner | None, orders: Sequence[int]) -> None:
    """Record the pairing in ``hdr`` (the science header that ``Final`` and ``Obj`` files get)."""
    ords = ",".join(str(o) for o in orders)
    if partner is None:
        hdr["NODPART"] = ("NONE", "no nod partner found")
        hdr["NODORDS"] = (ords, "orders meant for nod subtraction")
        hdr.add_history(f"Nod subtraction: no valid partner found; sky model used in order(s) {ords}")
        return
    name = os.path.basename(partner.name)
    hdr["NODPART"] = (name, "nod partner subtracted in NODORDS")
    hdr["NODORDS"] = (ords, "orders sky-subtracted by A-B")
    hdr["NODXNEG"] = (round(partner.check.x_neg, 4), f"partner slit position in order {VERIFY_ORDER}")
    hdr["NODXOBJ"] = (round(partner.x_obj, 4), f"object slit position in order {VERIFY_ORDER}")
    hdr.add_history(f"Nod subtraction: {name} subtracted in order(s) {ords} (partner at slit fraction "
                    f"{partner.check.x_neg:.2f}, object at {partner.x_obj:.2f})")


__all__ = ["nod_candidates", "verify_partner", "collapse_profile", "select_partner", "negative_trace_mask",
           "nod_substitute", "provenance_cards", "NodPartner", "PartnerCheck"]
