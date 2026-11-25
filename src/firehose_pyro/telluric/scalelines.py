"""H I line-strength scale factors (EW scaling of the Vega lines) per order.

Port of the numerics of ``Spextool/pro/xscalelines.pro``:

* ``xscalelines_initcommon``: one set of control points per order, at the order ends and at
  every H I line inside the order (or at the order centre if there is none -- "JJB hack"),
  all starting at ``initscale`` (the EW ratio from the kernel step);
* ``xscalelines_makescale`` / the final loop of ``xscalelines``: the scale curve is IDL
  ``SPLINE(x, y, wave, tension=10)`` through the control points;
* ``xscalelines_estimatescale`` (key ``e``): fit a Lorentzian to the line in a region and set
  the control points inside it so that the line divides out;
* ``xscalelines_maketelluric`` / "Fix" (key ``f``): replace the correction inside cut regions
  by a straight line between the region ends.

In the GUI the user drags control points; here the edited control-point values are an
explicit argument (:class:`ScaleLines` holds them) and the Phase 6 Qt panel will edit them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from firehose_pyro.telluric._numerics import (
    idl_spline,
    linterp,
    mpfitpeak,
    poly,
    poly_fit1d,
    redden,
    tabinv,
)
from firehose_pyro.telluric.kernel import idl_round
from firehose_pyro.telluric.vega import VegaModel

TENSION = 10.0


def initial_control_points(std_wave_orders, hlines, initscale: float) -> list[np.ndarray]:
    """``xscalelines_initcommon``: control points ``cp[i]`` of shape ``(2, n)`` (x, scale) per order."""
    out = []
    for w in std_wave_orders:
        wmin, wmax = float(np.min(w)), float(np.max(w))
        pts = [(wmin, initscale)]
        z = (hlines > wmin) & (hlines < wmax)
        if z.any():
            pts += [(float(h), initscale) for h in hlines[z]]
        else:
            pts.append(((wmax + wmin) / 2.0, initscale))   # IDL "JJB hack"
        pts.append((wmax, initscale))
        arr = np.array(pts, dtype=np.float64).T
        out.append(arr[:, np.argsort(arr[0], kind="stable")])
    return out


def make_scale(cpoints: np.ndarray, std_wave, tension: float = TENSION) -> np.ndarray:
    """``xscalelines_makescale``: ``spline(cp_x, cp_y, std_wave, tension)``.

    A constant set of control points gives a constant curve exactly (shortcut taken so the
    default path does not depend on the tension-spline arithmetic).
    """
    cpoints = np.asarray(cpoints, dtype=np.float64)
    if np.all(cpoints[1] == cpoints[1, 0]):
        return np.full(np.asarray(std_wave).size, cpoints[1, 0])
    return idl_spline(cpoints[0], cpoints[1], std_wave, tension)


def apply_cutreg(wave, tellcor, cutreg, tellcor_error=None):
    """Interpolate the correction linearly across the cut regions (``fire_xtellcor_contellspec``).

    ``cutreg``: list of ``(w0, w1)``; the end pixels are ``round(tabinv(wave, w))``. With
    ``tellcor_error`` the error is interpolated the same way (contellspec; maketelluric does
    not touch errors). Returns new arrays.
    """
    wave = np.asarray(wave, dtype=np.float64)
    t = np.array(tellcor, dtype=np.float64)
    e = None if tellcor_error is None else np.array(tellcor_error, dtype=np.float64)
    for reg in cutreg or []:
        idx = idl_round(tabinv(wave, np.asarray(reg, dtype=np.float64))).astype(int)
        i0, i1 = idx[0], idx[1]
        x = np.array([wave[i0], wave[i1]])
        coeff = poly_fit1d(x, np.array([t[i0], t[i1]]), 1)
        t[i0:i1 + 1] = poly(wave[i0:i1 + 1], coeff)
        if e is not None:
            coeffe = poly_fit1d(x, np.array([e[i0], e[i1]]), 1)
            e[i0:i1 + 1] = poly(wave[i0:i1 + 1], coeffe)
    return t if e is None else (t, e)


@dataclass
class ScaleLines:
    """The state xscalelines returns: control points per order, cut regions per order, vshift.

    ``cpoints[i]`` and ``cutreg[i]`` are indexed like the standard's orders (31..11 for FIRE).
    """

    cpoints: list[np.ndarray]
    cutreg: list[list[tuple[float, float]]] = field(default_factory=list)
    vshift: float = 0.0

    def scales(self, std_wave_orders, tension: float = TENSION) -> np.ndarray:
        """The final loop of ``xscalelines``: ``scales[i, :]`` on each order's wavelengths."""
        return np.array([make_scale(cp, w, tension) for cp, w in zip(self.cpoints, std_wave_orders, strict=True)])


def xscalelines(std_wave_orders, hlines, initscale: float, vshift: float, edit=None) -> ScaleLines:
    """Headless ``xscalelines``: default control points (all ``initscale``), no cuts.

    ``edit``: optional callback ``edit(ScaleLines) -> ScaleLines`` standing in for the GUI
    (drag points, estimate, cut, change vshift); return ``None`` to cancel (raises).
    """
    sl = ScaleLines(initial_control_points(std_wave_orders, hlines, initscale),
                    [[] for _ in std_wave_orders], float(vshift))
    if edit is not None:
        sl = edit(sl)
        if sl is None:
            raise RuntimeError("xscalelines cancelled")
    return sl


def estimate_scale(cpoints: np.ndarray, std_wave, std_flux, tellcor, ereg, hlines, kernel, vega: VegaModel,
                   stdmag: float, stdbmv: float, vshift: float) -> np.ndarray:
    """Port of ``xscalelines_estimatescale`` (key ``e``): new control points for the region ``ereg``.

    ``tellcor`` is the current correction of the order. Fits a Lorentzian + line to
    ``1/tellcor`` around the H I line in ``ereg`` and sets the control points inside
    ``ereg`` to ``(smooth(std)/(mag * continuum * reddened Vega continuum) - 1) / conv(Vega line)``.
    """
    std_wave = np.asarray(std_wave, dtype=np.float64)
    std_flux = np.asarray(std_flux, dtype=np.float64)
    tel_flux = 1.0 / np.asarray(tellcor, dtype=np.float64)
    cp = np.array(cpoints, dtype=np.float64)
    z = (std_wave > ereg[0]) & (std_wave < ereg[1])
    hz = (hlines > ereg[0]) & (hlines < ereg[1])
    if not hz.any():
        return cp
    wguess = hlines[hz]
    idx = tabinv(std_wave, wguess).astype(int)    # IDL subscripts with a float index: truncation
    idlo = int(tabinv(std_wave, ereg[0])[0])
    idhi = int(tabinv(std_wave, ereg[1])[0])
    fguess = tel_flux[idx] - 0.5 * (tel_flux[idlo] + tel_flux[idhi])
    sguess = (ereg[1] - ereg[0]) / 5.0
    cguess = poly_fit1d(std_wave[z], tel_flux[z], 1)
    mguess = (tel_flux[idlo] - tel_flux[idhi]) / (std_wave[idlo] - std_wave[idhi])
    est = np.concatenate([np.atleast_1d(fguess)[:1], np.atleast_1d(wguess)[:1], [sguess], cguess[:1], [mguess]])
    gcoeff, _ = mpfitpeak(std_wave[z], tel_flux[z], nterms=5, kind="lorentzian", estimates=est)
    wvega = vega.wvega.astype(np.float64) * (1 + vshift / 2.99792458e5)
    wmin, wmax = np.nanmin(std_wave), np.nanmax(std_wave)
    zv = np.flatnonzero((wvega > wmin) & (wvega < wmax))
    nkern = len(kernel)
    nadd = int(idl_round(nkern / 2.0))
    vidx = np.arange(zv.size + 2 * nadd) + (zv[0] - nadd)
    magscale = 10.0 ** (-0.4 * (stdmag - 0.03))
    ebmv = max(stdbmv, 0.0)
    redfact = 10.0 ** (0.4 * 3.10 * ebmv)
    from firehose_pyro.telluric._numerics import convol
    nfvconv = convol(vega.fvega[vidx].astype(np.float64) / vega.fcvega[vidx] - 1.0, kernel)
    rnfvconv = linterp(wvega[vidx], nfvconv, std_wave)
    rfcvega = linterp(wvega, vega.fcvega.astype(np.float64), std_wave)
    rrfcvega = redden(std_wave, rfcvega, ebmv)
    s = _poly_smooth(std_flux, 5) / (redfact * magscale * poly(std_wave, gcoeff[3:5]) * rrfcvega) - 1.0
    s = s / rnfvconv
    zc = (cp[0] > ereg[0]) & (cp[0] < ereg[1])
    if zc.any():
        cp[1, zc] = s[tabinv(std_wave, cp[0, zc]).astype(int)]
    return cp


def _poly_smooth(y, width: int, degree: int = 2) -> np.ndarray:
    """IDL ``POLY_SMOOTH(y, width)`` (Savitzky-Golay, degree 2); approximated with scipy."""
    from scipy.signal import savgol_filter
    w = width if width % 2 == 1 else width + 1
    return savgol_filter(np.asarray(y, dtype=np.float64), w, degree, mode="nearest")
