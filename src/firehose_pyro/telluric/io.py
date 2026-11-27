"""Readers and writers for the xtellcor products.

* :func:`readspec_jjb`: port of ``Spextool/pro/readspec_jjb.pro`` (FIRE object structure ->
  Spextool ``spc[npix, 3, norders]`` array). Here ``spec`` is numpy ``(norders, 3, npix)``,
  i.e. the IDL array with its axes reversed, exactly as the FITS image is stored on disk.
* :func:`fire_readspec`: port of ``Spextool/pro/fire_readspec.pro`` (reads ``Tel_*_tellspec.fits``
  including the ``SHIFTnn`` keywords).
* :func:`write_tellspec` / :func:`write_corspec`: the two images written by
  ``fire_xtellcor_writefile`` (``Tel_####_####_tellspec.fits`` and ``Tel_####_####.fits``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.io import fits

from firehose_pyro.echelle import objstruct

F32 = np.float32


@dataclass
class Spectrum:
    """A Spextool-style echelle spectrum: ``spec[iorder, {wave um, flux, error}, ipix]`` (float32)."""

    spec: np.ndarray
    orders: np.ndarray
    hdr: fits.Header
    airmass: float = 0.0
    disp: np.ndarray = field(default=None)
    slitw_arc: float = 0.6
    slitw_pix: float = 4.0
    exptime: float = 1.0

    @property
    def norders(self) -> int:
        return self.spec.shape[0]


def readspec_jjb(path: str | Path) -> Spectrum:
    """Port of ``readspec_jjb.pro``: wave/1e4 (um), ``fx/exptime``, ``sqrt(var)/exptime``.

    ``exptime`` = ``EXP`` of the first row, else header ``EXPTIME``, else 1. ``disp[i]`` =
    ``wave[1501]-wave[1500]`` (microns). ``slitw_arc`` is hard-coded to 0.6 (IDL hack) and
    ``slitw_pix = 0.6/SCALE``. Orders are ``SLITID`` (31..11 for FIRE). One aperture.
    """
    obj, hdr = objstruct.read(path)
    exptime = float(obj["EXP"][0])
    if exptime == 0:
        exptime = float(hdr.get("EXPTIME", 0.0))
    if exptime == 0:
        exptime = 1.0
    norders = len(obj)
    npix = obj["WAVE"].shape[1]
    spec = np.zeros((norders, 3, npix), dtype=F32)
    disp = np.zeros(norders, dtype=F32)
    for i in range(norders):
        wave = np.asarray(obj["WAVE"][i], dtype=np.float64)
        spec[i, 0] = wave / 10000.0
        spec[i, 1] = np.asarray(obj["FX"][i], dtype=F32) / F32(exptime)
        spec[i, 2] = np.sqrt(np.asarray(obj["VAR"][i], dtype=F32)) / F32(exptime)
        disp[i] = wave[1501] / 10000.0 - wave[1500] / 10000.0
    slitw_arc = 0.6
    scale = float(hdr.get("SCALE", 0.15))
    return Spectrum(spec, np.asarray(obj["SLITID"], dtype=int), hdr, float(hdr.get("AIRMASS", 0.0)), disp,
                    slitw_arc, slitw_arc / scale, exptime)


@dataclass
class TellSpec:
    """A ``*_tellspec.fits`` product as read by ``fire_readspec``."""

    spec: np.ndarray        # (norders, 3, npix)
    hdr: fits.Header
    start: int
    stop: int
    shifts: np.ndarray      # shifts[i] = SHIFT(start+i): *index* order of the object, see below
    airmass: float

    @property
    def orders(self) -> np.ndarray:
        """``fire_xtellcor_finish_loadspec``: ``telorders = stop - indgen(stop-start+1)`` (31..11)."""
        return self.stop - np.arange(self.stop - self.start + 1)


#: Header keyword recording how ``SHIFTnn`` is labelled: ``'ORDER'`` (port default since
#: 2026-11-27: ``SHIFTnn`` is the shift of order nn) or ``'INDEX'`` (IDL: ``SHIFT<start+i>``
#: holds the shift of the i-th order in the file). Absent (IDL products) means ``'INDEX'``.
SHIFT_LABEL_KEY = "SHIFTLAB"


def fire_readspec(path: str | Path) -> TellSpec:
    """Port of ``fire_readspec.pro`` for ``*_tellspec.fits``; ``shifts[i]`` belongs to ``spec[i]``.

    Reads both labelling conventions of the ``SHIFTnn`` keywords (:data:`SHIFT_LABEL_KEY`):

    * ``'INDEX'`` (IDL ``fire_xtellcor_writefile``; assumed when the keyword is absent):
      ``SHIFTnn`` is written as ``shift[nn-start]``, i.e. ``SHIFT11`` holds the shift of the
      *first* order in the file (order 31), not of order 11. Reading back with the same index
      convention (as ``fire_xtellcor_finish`` does) undoes it: ``shifts[i] = SHIFT<start+i>``.
    * ``'ORDER'`` (port default, PUNCHLIST 49c): ``SHIFTnn`` is the shift of order nn; the
      file's orders run ``stop, stop-1, ...``, so ``shifts[i] = SHIFT<stop-i>``.
    """
    with fits.open(path, memmap=False) as h:
        spec = np.asarray(h[0].data, dtype=F32)
        hdr = h[0].header.copy()
    start, stop = int(hdr["START"]), int(hdr["STOP"])
    norders = int(hdr["NORDERS"])
    by_order = str(hdr.get(SHIFT_LABEL_KEY, "INDEX")).strip().upper() == "ORDER"
    keys = [f"SHIFT{stop - i}" if by_order else f"SHIFT{start + i}" for i in range(norders)]
    shifts = np.array([float(hdr.get(k, 0.0)) for k in keys], dtype=F32)
    return TellSpec(spec, hdr, start, stop, shifts, float(hdr.get("AIRMASS", 0.0)))


def _splittext(text: str, width: int = 70) -> list[str]:
    """``mc_splittext``: split on spaces into lines of at most ``width`` characters."""
    lines, cur = [], ""
    for word in text.split(" "):
        if cur and len(cur) + 1 + len(word) > width:
            lines.append(cur)
            cur = word
        else:
            cur = word if not cur else cur + " " + word
    if cur:
        lines.append(cur)
    return lines


def tellspec_history(stdfile: str, stdname: str, bmag: float, vmag: float, vshift: float, method: str,
                     maxdev: float = 0.0, rmsdev: float = 0.0) -> list[str]:
    """The HISTORY text of ``fire_xtellcor_writefile`` (IDL ``strtrim`` of floats -> ``%g``-like)."""
    def fs(v):  # IDL strtrim(float): 6 significant digits, trailing zeros kept (9.02000, 27.1651)
        return f"{float(np.float32(v)):#.6g}"

    text = (f"These telluric correction spectra were constructed from the spectra {stdfile.strip()}.  "
            f"The B and V magnitudes of {stdname.strip()} are {fs(bmag)}, and {fs(vmag)} respectively.  "
            f"The velocity shift of Vega is {fs(vshift)} km s-1.")
    if method == "Deconvolution":
        text += ("  The Vega model was modified using the deconvolution method.  The maximum deviation and "
                 "rms deviation between the modified Vega model and the data over the kernel wavelength range "
                 f"are {fs(maxdev * 100.0)} % and {fs(rmsdev * 100.0)} %, respectively.")
    else:
        text += " The Vega model was modified using the IP method."
    return _splittext(text, 70)


def tellspec_header(tellspec: np.ndarray, name: str, start: int, stop: int, grism: str, stdairmass: float,
                    dairmass: float, shifts, history: list[str], units: str = "ergs s-1 cm-2 A-1",
                    nytitle: str = "!5f!D!7k!N!5 (ergs s!E-1!N cm!E-2!N !5!sA!r!u!9 %!5!n!E-1!N",
                    label_by_order: bool = True) -> fits.Header:
    """FITS header of ``fire_xtellcor_writefile`` for ``<name>_tellspec.fits`` (also reused for ``<name>.fits``).

    ``label_by_order`` (default True, PUNCHLIST 49c): ``SHIFTnn`` = shift of order nn (``shifts[i]``
    belongs to order ``stop - i``) and ``SHIFTLAB = 'ORDER'``; False reproduces IDL's index labels
    (``SHIFT<start+i> = shifts[i]``) and writes ``SHIFTLAB = 'INDEX'``. :func:`fire_readspec` reads both.
    """
    hdr = fits.PrimaryHDU(np.asarray(tellspec, dtype=F32)).header
    hdr["IRAFNAME"] = (f"{name}_tellspec.fits", "")
    hdr["ORDERS"] = (f"{start},{stop}", "Range of order numbers")
    hdr["NORDERS"] = (stop - start + 1, "Number of orders")
    hdr["START"] = (start, "starting order")
    hdr["STOP"] = (stop, "stopping order")
    hdr["OBJECT"] = ("Telluric Correction Spectrum", "")
    hdr["GRAT"] = (grism, "Observing Mode")
    hdr["NAPS"] = (1, " Number of apertures")
    hdr["AIRMASS"] = (float(np.float32(stdairmass)), "Average airmass")
    hdr["DAIRMASS"] = (float(np.float32(dairmass)), " Average airmass difference between std/obj.")
    hdr["XUNITS"] = ("Angstroms", "X units")
    hdr["XTITLE"] = ("!7k!5 (Angstroms)", "IDL X Title")
    hdr["YUNITS"] = (units.replace(" ", "") + "/DNs-1", " Units of the Y axis")
    for i in range(stop - start + 1):
        # IDL quirk (label_by_order=False): SHIFT<start+i> holds shift[i] (index order 31..11)
        order = stop - i if label_by_order else start + i
        hdr[f"SHIFT{order}"] = (float(np.float32(shifts[i])), "")
    hdr[SHIFT_LABEL_KEY] = ("ORDER" if label_by_order else "INDEX",
                            "SHIFTnn: ORDER=order nn, INDEX=nn-START")
    hdr["YTITLE"] = (nytitle + " / DN s!U-1!N)", "IDL Y title")
    for line in history:
        hdr.add_history(line)
    return hdr


def write_image(path: str | Path, data: np.ndarray, hdr: fits.Header) -> None:
    """``writefits``: float32 primary image."""
    fits.PrimaryHDU(np.asarray(data, dtype=F32), header=hdr).writeto(path, overwrite=True)
