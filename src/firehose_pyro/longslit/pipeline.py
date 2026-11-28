"""Headless driver of the FIRE low-dispersion (prism) mode: one function per ``firehose_ld.pro`` button.

The GUI (:mod:`firehose_pyro.gui.ld_window`) and scripts call these. File names follow ``firehose_ld.pro``:
the frame number is the last ``_``-separated part of the raw name (``fire_0008.fits`` -> ``0008.fits``):

====================  ============================================  ==========================================
button                inputs                                        output
====================  ============================================  ==========================================
Trace Slit            first red flat                                ``Flat/Slit_<redflat>``
Solve Arc             arc, slit                                     ``Arcs/ArcImg_<arc>``
Make Flat             blue + red flats, slit, arc                   ``Flat/PixFlat_<redflat>``
Find Object           object (+ optional sky), slit, arc, flat      ``Final/F_<object>``
Extract               ``Final/F_<object>``, slit, arc               ``Final/F_<object>``, ``Object/ObjStr_<object>``,
                                                                    ``Object/Spec_<object>`` (SpeX format)
Combine (new)         several ``Final/F_*`` files                   ``Object/coadd_<name>.fits``
Telluric (new)        standard + object spectra, B, V               ``Final/<name>_tellcor*.fits``
====================  ============================================  ==========================================

Preferences mirror ``firehose_ld_setprefs`` (IDL defaults: arc 1 = User Reidentify, flat 1 = User Inspect,
splitrow 1150, objects 1 = Inspect Results, extraction 0 = Optimal) plus the port's options.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.io import fits

from firehose_pyro.longslit import combine as C
from firehose_pyro.longslit import extract as X
from firehose_pyro.longslit import findobj as FO
from firehose_pyro.longslit import flat as FL
from firehose_pyro.longslit import slits as SL
from firehose_pyro.longslit import telluric as T
from firehose_pyro.longslit import wavecal as W

ARC_OPTIONS = ["Fully Automated", "User Reidentify"]
FLAT_OPTIONS = ["Fully Automated", "User Inspect"]
OBJ_OPTIONS = ["Fully Automated", "Inspect Results", "User Specify", "User Initial Guess"]
EXT_OPTIONS = ["Optimal Weighting", "Boxcar (with local skysub)", "Boxcar (no local skysub)"]


@dataclass
class LDPrefs:
    """``firehose_ld`` COMMON-block preferences (IDL defaults) and the port's options."""
    arcmode: int = 1
    flatmode: int = 1
    splitrow: int = 1150
    objmode: int = 1
    extmode: int = 0
    clobber: bool = False
    fix_idl_bugs: bool = True
    flat_max_wave: float | None = FL.FLAT_MAX_WAVE      # microns; None = flat everywhere
    wave_nord: int | None = W.WAVE_NORD
    wave_extrapolate: str = "quadratic"
    tell_fwhm: float = T.DEFAULT_FWHM                  # microns
    tell_vrot: float = 0.0


@dataclass
class LDSetup:
    """The file fields of the ``firehose_ld`` window."""
    rawdir: str = ""
    reduxdir: str = ""
    object: str = ""
    sky: str = ""
    arc: str = ""
    blueflats: list[str] = field(default_factory=list)
    redflats: list[str] = field(default_factory=list)

    def raw(self, name: str) -> Path:
        return Path(self.rawdir) / name

    def red(self, *parts: str) -> Path:
        return Path(self.reduxdir).joinpath(*parts)

    @staticmethod
    def num(name: str) -> str:
        """IDL ``strsplit(name, '_')`` last part (``fire_0008.fits`` -> ``0008.fits``)."""
        return os.path.basename(str(name)).split("_")[-1]

    def slitfile(self) -> Path:
        return self.red("Flat", f"Slit_{self.num(self.redflats[0])}")

    def arcfile(self) -> Path:
        return self.red("Arcs", f"ArcImg_{self.num(self.arc)}")

    def pixflatfile(self) -> Path:
        return self.red("Flat", f"PixFlat_{self.num(self.redflats[0])}")

    def finalfile(self, name: str | None = None) -> Path:
        return self.red("Final", f"F_{self.num(name or self.object)}")

    def objstrfile(self) -> Path:
        return self.red("Object", f"ObjStr_{self.num(self.object)}")

    def spexfile(self) -> Path:
        return self.red("Object", f"Spec_{self.num(self.object)}")


def split_list(text: str) -> list[str]:
    """File-list fields: names separated by commas, spaces or semicolons (IDL used a ``'s'``-split kludge)."""
    return [t for t in text.replace(";", " ").replace(",", " ").split() if t]


def _need(path: Path, what: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{what} not found: {path} (run the earlier step first)")
    return path


def trace_slit(s: LDSetup):
    """"Trace Slit": ``fire_slitmask`` on the first red flat."""
    if not s.redflats:
        raise ValueError("Trace Slit: give the red flat file(s)")
    s.red("Flat").mkdir(parents=True, exist_ok=True)
    tset, mask = SL.trace_slit(s.raw(s.redflats[0]), s.slitfile())
    return tset, mask, s.slitfile()


def solve_arc(s: LDSetup, p: LDPrefs, identify: Callable | None = None):
    """"Solve Arc": ``fire_wavesolve_ld`` (``identify`` = the interactive line-ID dialog when
    ``arcmode`` is "User Reidentify")."""
    if not s.arc:
        raise ValueError("Solve Arc: give the arc file")
    _, slits = SL.read_slits(_need(s.slitfile(), "slit file"))
    s.red("Arcs").mkdir(parents=True, exist_ok=True)
    return W.fire_wavesolve_ld(s.raw(s.arc), slits, s.arcfile(), identify=identify if p.arcmode == 1 else None,
                               nord=p.wave_nord, extrapolate=p.wave_extrapolate)


def make_flat(s: LDSetup, p: LDPrefs):
    """"Make Flat": ``fire_superflat_ld`` (blue + red flats; flat 1.0 above ``flat_max_wave``)."""
    if not s.blueflats or not s.redflats:
        raise ValueError("Make Flat: give both the blue and the red flat file(s)")
    _, slits = SL.read_slits(_need(s.slitfile(), "slit file"))
    waveimg, tset2d, _ = W.read_arcimg(_need(s.arcfile(), "arc solution"))
    return FL.make_flat([s.raw(f) for f in s.blueflats], [s.raw(f) for f in s.redflats], slits, tset2d,
                        splitrow=p.splitrow, outfile=s.pixflatfile(), fix_idl_bugs=p.fix_idl_bugs, waveimg=waveimg,
                        max_wave_um=p.flat_max_wave)


def find_object(s: LDSetup, p: LDPrefs):
    """"Find Object": ``fire_findobj_ld`` (optional "Sky" frame = A-B)."""
    if not s.object:
        raise ValueError("Find Object: give the object file")
    _, slits = SL.read_slits(_need(s.slitfile(), "slit file"))
    _, tset2d, fwhm = W.read_arcimg(_need(s.arcfile(), "arc solution"))
    pix = fits.getdata(s.pixflatfile()).astype(np.float32) if s.pixflatfile().exists() else None
    s.red("Final").mkdir(parents=True, exist_ok=True)
    return FO.fire_findobj_ld(s.raw(s.object), slits, tset2d, pixflat=pix, fwhm_arc=fwhm,
                              skyfile=s.raw(s.sky) if s.sky else None, fix_idl_bugs=p.fix_idl_bugs,
                              outfile=s.finalfile())


def extract(s: LDSetup, p: LDPrefs):
    """"Extract": ``fire_extract_ld`` on ``Final/F_<object>``."""
    slitmask, slits = SL.read_slits(_need(s.slitfile(), "slit file"))
    waveimg, tset2d, _ = W.read_arcimg(_need(s.arcfile(), "arc solution"))
    s.red("Object").mkdir(parents=True, exist_ok=True)
    return X.fire_extract_ld(_need(s.finalfile(), "Find Object output"), slits, tset2d, waveimg, slitmask=slitmask,
                             extmode=p.extmode, outfile=s.finalfile(), objfile=s.objstrfile(), spexfile=s.spexfile())


def combine(files: Sequence[str | os.PathLike], outfile: str | os.PathLike):
    """"Combine" (new; IDL: ``fire_coadd_ld`` / ``fire_xcombspec``)."""
    Path(outfile).parent.mkdir(parents=True, exist_ok=True)
    return C.fire_coadd_ld(list(files), outfile=outfile)


def _spectrum(path: str | os.PathLike) -> T.LDSpectrum:
    """A combined spectrum (``coadd_*.fits``), an extraction (``F_*``/``ObjStr_*``) or a SpeX file (``Spec_*``)."""
    with fits.open(path, memmap=False) as h:
        if h[0].data is not None and np.ndim(h[0].data) == 2 and h[0].data.shape[0] == 3:      # SpeX layout
            return T.read_spex(path)
        if len(h) >= 3 and h[0].data is not None and np.ndim(h[0].data) == 1:               # coadd
            w, f, sig, hdr = C.read_coadd(path)
            return T.spectrum_from_arrays(w, f, sig, hdr)
    rec, hdr = C.read_extraction(path)
    iv = rec["IVAR_OPT"]
    err = np.where(iv > 0, 1 / np.sqrt(np.where(iv > 0, iv, 1)), 0)
    return T.spectrum_from_arrays(rec["WAVE_OPT"], rec["FLUX_OPT"], err, hdr)


def telluric(stdfile, objfile, out_base, bmag: float, vmag: float, p: LDPrefs, shift: float = 0.0,
             scale_edit=None):
    """"Telluric" (new; IDL: the separate ``fire_xtellcor_ld``): returns ``(result, files)``."""
    std, obj = _spectrum(stdfile), _spectrum(objfile)
    res = T.fire_xtellcor_ld(std, obj, bmag, vmag, fwhm=p.tell_fwhm, vrot=p.tell_vrot, shift=shift,
                             scale_edit=scale_edit)
    Path(out_base).parent.mkdir(parents=True, exist_ok=True)
    return res, T.write_ld_products(str(out_base), res, obj, std, telluric_out=True, vega_out=True)
