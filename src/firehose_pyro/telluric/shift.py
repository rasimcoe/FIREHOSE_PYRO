"""Pixel shift between the telluric correction and the science spectrum.

Port of the numerics of ``Spextool/pro/fire_xfindshift.pro``:

* ``fire_xfindshift_setup``: normalise the object by its mean;
* ``fire_xfindshift_shiftspec``: shift the correction by ``shift`` pixels (``interpspec`` on
  ``findgen(n)+shift``) and multiply;
* ``fire_xfindshift_autofind`` ("Auto Find"): RMS of the corrected spectrum over the search
  range for 151 shifts ``shift0 - 1.5 ... shift0 + 1.5`` (step 0.02), then the vertex of a
  parabola through the 11 points around the minimum;
* ``fire_xfindshift_noninteractive`` + ``fire_xtellcor_allshift`` /
  ``fire_xtellcor_finish_allshift`` ("Auto-fit All Orders").

Deviation (IDL bug fixed by default, owner decision 2026-11-27, PUNCHLIST 48):
``fire_xfindshift_noninteractive`` accepts ``minwv``/``maxwv`` but never uses them, so IDL
searches the whole order. ``allshift(use_wave_window=True)`` (default) applies the windows
(then it agrees with pySpextool ``find_shift``); ``False`` (``--idl2019`` GUI, golden tests)
reproduces IDL.
"""
from __future__ import annotations

import numpy as np

from firehose_pyro.telluric._numerics import interpspec, moments, poly_fit1d

#: ``fire_xtellcor_allshift`` correlation windows (microns) for orders 31..11 (0 = skip).
ALLSHIFT_MINWV = [0, 0, 0, 0, 0.945, 0, 0, 1.095, 1.110, 1.160, 0, 1.31, 0, 1.42, 0, 0, 1.75, 0, 1.95, 0, 0]
ALLSHIFT_MAXWV = [0, 0, 0, 0, 0.970, 0, 0, 1.110, 1.160, 1.200, 0, 1.33, 0, 1.49, 0, 0, 1.80, 0, 2.05, 0, 0]


def shift_spec(telflux, shift: float) -> np.ndarray:
    """``fire_xfindshift_shiftspec``: the correction resampled at ``x - shift`` (float32, as IDL)."""
    n = np.asarray(telflux).size
    x1 = np.arange(n, dtype=np.float32) + np.float32(shift)
    x2 = np.arange(n, dtype=np.float32)
    y, _ = interpspec(x1, telflux, x2, float32=True)
    return y


def autofind(objwave, objflux, telflux, initshift: float = 0.0, srange=None) -> float:
    """``fire_xfindshift_setup`` + ``fire_xfindshift_autofind``. Returns the best shift (pixels).

    ``telflux`` is the correction already interpolated onto ``objwave``. ``srange``: search
    range in microns (IDL default and noninteractive: the whole order).
    """
    objwave = np.asarray(objwave, dtype=np.float64)
    objflux = np.asarray(objflux, dtype=np.float64)
    mean, _, _ = moments(objflux)
    objflux = objflux / mean
    if srange is None:
        srange = (np.nanmin(objwave), np.nanmax(objwave))
    z = np.flatnonzero((objwave > srange[0]) & (objwave < srange[1]))
    shifts = (np.arange(151, dtype=np.float32) / np.float32(50.0) + np.float32(initshift - 1.5)).astype(np.float64)
    divspec = objflux * shift_spec(telflux, initshift)
    t = divspec[z]
    tsort = np.sort(t)                     # IDL sort puts NaNs last
    npix = tsort.size
    ymin = tsort[max(int(0.01 * npix), 0)]
    if np.isnan(ymin):
        ymin = np.nanmin(t)
    ymax = tsort[min(int(0.99 * npix), npix - 1)]
    if np.isnan(ymax):
        ymax = np.nanmax(t)
    ydiff = ymax - ymin
    good = (t <= ymax + ydiff) & (t >= ymin - ydiff)
    z = z[good]
    rms = np.zeros(151)
    for i, s in enumerate(shifts):
        rms[i] = moments((objflux * shift_spec(telflux, s))[z])[2]
    minidx = int(np.nanargmin(rms))
    npts, d = shifts.size, 5
    if minidx - d < 0:
        lo, hi = 0, 2 * d
    elif minidx + d > npts - 1:
        lo, hi = npts - 1 - 2 * d, npts - 1
    else:
        lo, hi = minidx - d, minidx + d
    coeff = poly_fit1d(shifts[lo:hi + 1], rms[lo:hi + 1], 2)
    if coeff[2] != 0.0:
        return float(-coeff[1] / 2.0 / coeff[2])
    return float(shifts[-1] if coeff[1] >= 0.0 else shifts[0])


def allshift(obj_spec, objorders, tel_spec, shifts, use_wave_window: bool = True) -> np.ndarray:
    """``fire_xtellcor_allshift``: auto shift for the orders with a window, keep the others.

    ``obj_spec``/``tel_spec``: ``(norders, 3, npix)``; the telluric order is taken at the
    object's order index (IDL "hack by jjb"). Returns updated ``shifts`` (per object order).
    ``use_wave_window=False`` reproduces IDL's whole-order search (module docstring).
    """
    shifts = np.array(shifts, dtype=np.float64)
    objorders = list(objorders)
    for ctr, iorder in enumerate(range(31, 10, -1)):
        if iorder not in objorders or ALLSHIFT_MINWV[ctr] <= 0:
            continue
        z = objorders.index(iorder)
        ow, of = obj_spec[z, 0], obj_spec[z, 1]
        nf, _ = interpspec(tel_spec[z, 0], tel_spec[z, 1], ow, float32=True)
        srange = (ALLSHIFT_MINWV[ctr], ALLSHIFT_MAXWV[ctr]) if use_wave_window else None
        shifts[z] = autofind(ow, of, nf, initshift=shifts[z], srange=srange)
    return shifts
