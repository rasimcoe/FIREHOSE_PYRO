"""Packaged Spextool telluric data: Vega model, atmospheric transmission, H I line list.

Replaces the ``restore, 'lvega5.sav'`` / ``restore, 'atrans.sav'`` / ``readfmt, 'HI.dat'``
calls in ``Spextool/pro/fire_xtellcor.pro`` (``fire_xtellcor`` main program and
``fire_xtellcor_loadspec``). The ``.sav`` files were converted to FITS by
``scripts/convert_idl_assets.py``; see ``data/MANIFEST.json`` for provenance.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
from astropy.io import fits

from firehose_pyro.paths import data_path


@dataclass(frozen=True)
class VegaModel:
    """Kurucz Vega model on a linear wavelength grid (microns).

    ``fvega`` is the full model, ``fcvega`` the continuum, ``fc2vega`` the "second"
    (smoothed) continuum, as in Spextool's ``lvega5.sav`` (``fvin``, ``fcvin``, ``fc2vin``).
    float32, as stored by IDL.
    """

    wvega: np.ndarray
    fvega: np.ndarray
    fcvega: np.ndarray
    fc2vega: np.ndarray

    @property
    def dispersion(self) -> float:
        """Vega pixel size in microns (``vdisp = 1.49774e-5`` hard-coded in ``fire_xtellcor_conkernel``)."""
        return VDISP


#: ``vdisp`` of ``fire_xtellcor_conkernel`` (Vega model sampling in microns per pixel).
VDISP = 1.49774e-5


@cache
def load_vega(name: str = "lvega5") -> VegaModel:
    """Load ``lvega5`` (used by FIRE; 1.5e-5 um sampling) or ``lvega99`` (SpeX LowRes15) with wavelengths in microns.

    ``fire_xtellcor_loadspec``: ``wvega = wvin/10000.`` (float32 arithmetic, as IDL).
    """
    with fits.open(data_path(f"telluric/{name}.fits"), memmap=False) as h:
        w = np.asarray(h["WVIN"].data, dtype=np.float32) / np.float32(10000.0)
        return VegaModel(w, np.asarray(h["FVIN"].data, dtype=np.float32),
                         np.asarray(h["FCVIN"].data, dtype=np.float32),
                         np.asarray(h["FC2VIN"].data, dtype=np.float32))


@cache
def load_atrans() -> tuple[np.ndarray, np.ndarray]:
    """Atmospheric transmission ``(awave [um], atrans)`` (``atrans.sav``; display only in IDL)."""
    with fits.open(data_path("telluric/atrans.fits"), memmap=False) as h:
        return np.asarray(h["AWAVE"].data), np.asarray(h["ATRANS"].data)


@cache
def load_hlines() -> tuple[np.ndarray, list[str]]:
    """H I lines ``(wavelength [um, vacuum], names)`` from ``HI.dat``.

    IDL: ``readfmt, 'HI.dat', 'F9.7,4x,A12', hlines, hnames, SKIPLINE=3``; read as float32.
    """
    waves, names = [], []
    lines = data_path("telluric/HI.dat").read_text().splitlines()[3:]
    for ln in lines:
        if not ln.strip():
            continue
        waves.append(float(ln[:9]))
        names.append(ln[13:25].rstrip())
    return np.asarray(waves, dtype=np.float32), names
