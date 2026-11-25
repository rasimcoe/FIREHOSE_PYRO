"""Combine the exposures of one target order by order: ``Flux/fire_combspec.pro`` + ``fire_esi_echcombspec.pro``.

``fire_guicombine`` calls ``fire_combspec``, which makes a ``{firefspecstrct}``
(``Flux/firefspecstrct__define.pro``) and calls ``fire_esi_echcombspec, iref=1``. Despite
its name, that is the live combiner on the echelle path (``fire_echcombspec.pro`` is never
called). Per physical order 31..11:

* one exposure: copy ``FLUX``, ``SIG^2``, ``NOSIG^2``, ``SKY``;
* several: divide by the hard-coded ``medflux = 1.1e-16`` (IDL comment: "Check this hack"),
  combine with :func:`~firehose_pyro.combine.longcombspec.fire_long_combspec`
  (``/MEDSCALE``, ``IREF=1``, ``NOSHIFT``), multiply back. An order where no exposure has a
  positive flux is skipped (its ``wave`` stays 0, its ``phys_ordr`` is set).

Every exposure is put on the *first* exposure's wavelength vector (``REFO = 0``) without
resampling; in FIRE all ``Obj`` files share one log-lambda grid, so this is exact.

The per-order ``(S/N)`` of each exposure (``snr_out[order_index, exposure]``, IDL
``fltarr(nexp, 21)``) is what ``fire_esi_echcombspec`` writes to ``snr_array.fits`` in the
current directory, if any order had several exposures.

Layout: :class:`FSpec` arrays are numpy ``[130, 5000]`` indexed by physical order (IDL
``wave[5000, 130]``); ``fx`` float32, ``wave``/``var``/``novar``/``sky`` float64 as in
``firefspecstrct``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from firehose_pyro.combine.longcombspec import fire_long_combspec

NORD_MAX = 130
NPIX_MAX = 5000
MEDFLUX = np.float32(1.1e-16)   # fire_esi_echcombspec hard-coded scale


@dataclass
class FSpec:
    """The parts of ``{firefspecstrct}`` that the combine path fills (numpy ``[order, pixel]``)."""

    nexp: int = 0
    texp: np.ndarray = field(default_factory=lambda: np.zeros(100))
    phys_ordr: np.ndarray = field(default_factory=lambda: np.zeros(NORD_MAX, dtype=np.int64))
    wave: np.ndarray = field(default_factory=lambda: np.zeros((NORD_MAX, NPIX_MAX)))
    fx: np.ndarray = field(default_factory=lambda: np.zeros((NORD_MAX, NPIX_MAX), dtype=np.float32))
    var: np.ndarray = field(default_factory=lambda: np.zeros((NORD_MAX, NPIX_MAX)))
    novar: np.ndarray = field(default_factory=lambda: np.zeros((NORD_MAX, NPIX_MAX)))
    sky: np.ndarray = field(default_factory=lambda: np.zeros((NORD_MAX, NPIX_MAX)))
    field_: str = ""
    obj_id: str = ""
    snr_out: np.ndarray | None = None      # [21, nexp]
    comb: dict = field(default_factory=dict)  # physical order -> CombResult (diagnostics)


def fire_esi_echcombspec(allobj: np.ndarray, iref: int = 1, refo: int = 0, ordrs=(11, 31),
                         user_weights=None) -> FSpec:
    """Port of ``Flux/fire_esi_echcombspec.pro`` (with ``fire_combspec.pro``'s setup).

    ``allobj``: concatenated object structures (21 rows per exposure, exposures in
    ``firestrct`` order), as read by :func:`firehose_pyro.echelle.objstruct.read`.
    """
    nspec = len(allobj) // 21
    if nspec == 0:
        raise ValueError("fire_esi_echcombspec: nexp == 0")
    fs = FSpec(nexp=nspec)
    snr_out = np.zeros((ordrs[1] - ordrs[0] + 1, nspec), dtype=np.float32)
    all_zero = np.flatnonzero(allobj["ORDER"] == 11)
    if all_zero.size != nspec:
        raise ValueError("fire_esi_echcombspec: inconsistent number of order-11 rows")
    fs.texp[:nspec] = allobj["EXP"][all_zero]
    fs.field_ = str(allobj["FIELD"][0])
    fs.obj_id = str(allobj["OBJ_ID"][0])
    for qq in range(ordrs[1], ordrs[0] - 1, -1):
        rows = allobj[np.flatnonzero(allobj["ORDER"] == 31 - qq)]
        fs.phys_ordr[qq] = qq
        npix = int(rows["NPIX"][refo])
        flux = rows["FLUX"][:, :npix].astype(np.float32)
        sig = rows["SIG"][:, :npix].astype(np.float32)
        nosig = rows["NOSIG"][:, :npix].astype(np.float32)
        sky = rows["SKY"][:, :npix].astype(np.float32)
        if nspec == 1:
            fs.wave[qq, :npix] = rows["WAVE"][0, :npix]
            fs.fx[qq, :npix] = flux[0]
            fs.var[qq, :npix] = sig[0] ** 2
            fs.novar[qq, :npix] = nosig[0] ** 2
            fs.sky[qq, :npix] = sky[0]
            continue
        if not (flux > 0).any():
            continue
        m2 = np.float64(MEDFLUX * MEDFLUX)
        influx = flux / MEDFLUX
        with np.errstate(over="ignore", invalid="ignore"):
            var = (sig ** 2).astype(np.float64) / m2
            var[~np.isfinite(var)] = 0.0
            novar = (nosig ** 2).astype(np.float64) / m2
            mask = (var > 0) & np.isfinite(var)
            inivar = mask / (var + (var == 0))
            innivar = mask / (novar + (novar == 0))
        inloglam = np.log10(rows["WAVE"][refo, :npix].astype(np.float64))
        insky = sky / MEDFLUX
        res = fire_long_combspec(influx, inivar, inloglam, insky=insky, innivar=innivar, iref=iref,
                                 medscale=True, user_weights=user_weights)
        if user_weights is None:
            snr_out[31 - qq] = res.snr_out
        fs.comb[qq] = res
        fvar = res.newmask / (res.newivar + (res.newivar == 0))
        fnovar = res.newmask / (res.newnivar + (res.newnivar == 0))
        fvar[~res.newmask] = 0.0
        fnovar[~res.newmask] = 0.0
        md = np.float64(MEDFLUX)
        fs.wave[qq, :npix] = rows["WAVE"][refo, :npix]
        fs.fx[qq, :npix] = (md * res.newflux).astype(np.float32)
        fs.var[qq, :npix] = np.float64(MEDFLUX * MEDFLUX) * fvar
        fs.novar[qq, :npix] = np.float64(MEDFLUX * MEDFLUX) * fnovar
        fs.sky[qq, :npix] = md * res.newsky
    fs.snr_out = snr_out
    return fs


def fire_combspec(allobj: np.ndarray, user_weights=None) -> FSpec:
    """Port of ``Flux/fire_combspec.pro``: ``fire_esi_echcombspec`` with ``iref=1``."""
    return fire_esi_echcombspec(allobj, iref=1, user_weights=user_weights)
