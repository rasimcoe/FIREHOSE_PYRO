"""Per-target reduction driver: wavelength solution, tilts, sky, object finding, extraction, tellurics.

Port of ``Utils/fire_pipe.pro`` (``fire_pipe``) and ``Utils/fire_match_skies.pro``
(``fire_match_skies``, non-interactive), plus the pipeline preferences of the GUI
(``firehose.pro``: ``fire_pipe_setprefs`` and the ``COMMON share`` variables), which become
:class:`PipelinePrefs`. No GUI imports: every interactive hook is an optional callback in
:class:`PipelineCallbacks`, and with none given the driver runs headless.

Flow for each target (``targets``) and each of its SCIENCE records, as in IDL:

1. **Wavelength calibration.** Own OH lines when ``OH_CAL = 1`` (and
   ``prefs.oh_from_struct``), otherwise the ThAr arc (``ARCS``) followed by
   ``fire_thar_tweak`` against the science frame's OH lines. ``fire_arc2`` runs only if the
   ``Arcs/ArcImg####.fits.gz`` product is missing or ``clobber`` is set
   (:func:`firehose_pyro.echelle.calibrate.run_arc`).
2. **Extraction** (skipped if ``Object/Obj_####.fits`` exists and not ``clobber``):
   ``fire_proc`` (pixel flat, illumination flat, bad pixels) -> per-exposure slit tilts
   ``fire_makescipix`` (ThAr frame: on the arc itself; OH frame: on the science frame with the
   last ThAr of ``ARCS`` as ``arc2``) -> sky model (``fire_skymodel`` on the frame itself, or the
   separate-sky branch with a matched SKY exposure) -> ``fire_findobj`` (``chkobj`` modes
   0-4) -> ``fire_echextobj`` (optimal, or boxcar with ``bright``/``box_rad``) -> writes
   ``Object/Obj_####.fits`` and ``Final/f####.fits.gz``.
3. **Tellurics** (``TFILES``; each telluric only once per run): ThAr solution of ``TARCS[0]``
   (OH lines of that frame if its lamp is off), ThAr tilts (``/THAR``), sky model,
   ``fire_findobj(/STD)``, boxcar ``fire_echextobj(/STD)``.

Products keep the IDL names (``FireRecord.get``, IDL ``fire_get``), relative to the
reduction directory. FireStruct fields are updated as IDL's ``fire_get`` side effects do
(derived product names are stored on the record; telluric names are not).

Errors that IDL handles with ``fire_siren, "... Skipping this exposure"`` + ``continue``
are raised here as :class:`SkipExposure`, logged, reported in the returned
:class:`PipelineResult`, and the loop moves on; unexpected exceptions are treated the same
way (``prefs.raise_errors=True`` re-raises them, for debugging). Where IDL ``stop``-s for a
post-mortem (missing reference-star file, ``box_rad < 1``, unknown wavelength mode) the
exposure is skipped instead, or a callback decides.

GUI widget calls (``fire_pipe_widget_status``, ``fire_siren, WIDGET=``) become log records
(logger ``firehose_pyro.echelle.pipeline``) plus ``callbacks.status`` / ``callbacks.siren``.

Deviations from the IDL source (all flagged for the owner):

* ``scistruct.OH_cal = 0 ; Temporary hack!`` is NOT applied by default (owner decision
  2026-11-26, PUNCHLIST 18): ``OH_CAL`` comes from the FireStruct (``fire_mkstrct``: OH for science
  frames >= 300 s in IDL, 500 s here), as in the Jan 2019 run. ``oh_from_struct=False`` reproduces the
  source hack (ThAr everywhere; IDL then also stores ``OH_CAL = 0`` back into the struct).
* ``prefs.min_time_for_oh`` (500 s, owner decision 2026-12-01, PUNCHLIST 18): science frames shorter
  than this use their ThAr arc even when the struct says ``OH_CAL = 1`` (structs made with IDL's
  300 s cut); shorter frames have too few OH lines for the slit tilts. ``0`` (``--idl2019``) lets
  the struct decide, as in IDL.
* ``prefs.apply_illumflat`` / ``apply_illumflat_telluric``: the source applies the
  ``ILLUMFLATFILE`` in every ``fire_proc``. In the Jan 2019 ``Final`` files, ext 0 of every
  *science* frame is reproduced bit-exactly only *without* it, and of every *telluric* only
  *with* it (the IDL code path is the same, so the science frames were probably extracted
  before the illumination flat existed or with an empty ``ILLUMFLATFILE``).
* Separate-sky branch: IDL's ``fire_proc, skyfil, ..., hdr=scihdr`` overwrites the science
  header with the sky frame's (so extraction used the sky frame's coordinates, time and
  exposure time); the science header is kept here. The flexure search warns and uses 0 for
  ``|shift| > 2`` pix where IDL ``stop``-s.
* ``fire_match_skies``: the GUI list is replaced by ``callbacks.match_skies`` or, with
  ``prefs.auto_match_skies``, the nearest SKY exposure in time; IDL's
  ``reset_sky_match``/``reset_sky_matches`` keyword-name mix-up (harmless) is not copied.
* Product paths stored in the FireStruct as absolute paths from another machine (e.g.
  ``/data/fire/jan19/redux//Flat/Pixflat_3004to3011.fits``) are re-rooted onto the reduction
  directory when they don't exist; raw frames are taken from ``rawdir`` when given.
* The ``twodarc`` (``fire_arc``) branch is dead code in IDL (``twodarc = 0``) and not ported.
* The order-11 trace overwrite (``last_order_xfrac_offset``), the heliocentric correction
  mode (``helio_mode``), the gain fix (``fix_gain``), ``archive_shift`` and ``tweak_level``
  are port options; :meth:`PipelinePrefs.idl2019` bundles the values of the Jan 2019 run.
* Known IDL bugs are fixed by default (``prefs.fix_idl_bugs``, owner decision 2026-11-27):
  passed to ``fire_makescipix`` (tilts), ``fire_arc2`` (wavelengths), ``fire_skymodel``
  (breakpoint creep) and ``fire_echextobj`` (extraction). ``PipelinePrefs.idl2019()`` /
  ``--idl2019`` sets it False and reproduces the 2019 products, bugs included.
* Nod-partner subtraction (not in IDL; owner decision 2026-11-27, PUNCHLIST 59): in
  ``prefs.nod_orders`` (default order 11; ``()`` with :meth:`PipelinePrefs.idl2019`) the sky is
  removed by subtracting the verified opposite-nod frame of the same target, between object finding
  and extraction (:meth:`FirePipe._nod_subtract`, :mod:`firehose_pyro.echelle.nod`). The pairing
  is recorded in the ``Final``/``Obj`` headers (``NODPART``, ``NODORDS``, ...). The residual sky
  of ``A - B`` is modelled and passed to ``fire_echextobj`` as its sky, with the variance of both
  frames supplied explicitly (``fire_echextobj(nod=)``).
* Profile borrowing (not in IDL; PUNCHLIST 59): ``prefs.profile_from_order`` (default ``{11: 12}``;
  ``{}`` with :meth:`PipelinePrefs.idl2019`) builds order 11's object profile from order 12's fit
  (``fire_echextobj(borrow_profile=)``), science frames only.
"""
from __future__ import annotations

import dataclasses
import logging
import os
import shutil
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.io import fits

from firehose_pyro.echelle import calibrate as C
from firehose_pyro.echelle import extract as X
from firehose_pyro.echelle import findobj as FO
from firehose_pyro.echelle import nod as NOD
from firehose_pyro.echelle import sky as S
from firehose_pyro.echelle import tilts as T
from firehose_pyro.echelle.flat import TWEAK_LEVEL
from firehose_pyro.echelle.proc import proc
from firehose_pyro.echelle.traceset import read_orders
from firehose_pyro.io.firestrct import FireRecord, FireStruct
from firehose_pyro.io.naming import fitnum, is_empty

log = logging.getLogger(__name__)

IDL_OH_WARN_TIME = 307.0         # fire_pipe: OH wavelength solutions on shorter exposures get a warning
PRODUCT_DIRS = ("Flat", "Arcs", "Final", "Object", "FSpec", "Raw")
NORD = 21

#: ``PipelineCallbacks.progress`` steps that are not a reduction step: ``'queued'`` (sent for every
#: selected frame when a run starts), ``'start'``, and the final status of a frame.
PROGRESS_QUEUED = "queued"
PROGRESS_START = "start"
PROGRESS_FINAL = ("done", "exists", "skipped", "failed", "cancelled")
SCIENCE_SHARE = 0.7              # share of a frame's progress bar for the science frame (rest: tellurics)


def parse_nod_orders(value) -> tuple[int, ...]:
    """``PipelinePrefs.nod_orders`` from a tuple/list, an int, ``"11,12"``/``"11 12"``, or None/``"none"``/``""``."""
    if value is None:
        return ()
    if isinstance(value, str):
        s = value.strip().lower()
        if s in ("", "none", "off"):
            return ()
        value = [v for v in s.replace(",", " ").split()]
    elif isinstance(value, (int, np.integer)):
        value = [value]
    out = tuple(sorted({int(v) for v in value}))
    bad = [o for o in out if not 11 <= o <= 31]
    if bad:
        raise ValueError(f"nod_orders: not FIRE echelle orders (11-31): {bad}")
    return out


def parse_profile_from(value) -> dict[int, int]:
    """``PipelinePrefs.profile_from_order`` from a dict (keys may be strings, as in TOML), pairs,
    ``"11:12"``/``"11:12,13:12"``, or None/``"none"``/``""`` (= ``{}``)."""
    if value is None:
        return {}
    if isinstance(value, str):
        s = value.strip().lower()
        if s in ("", "none", "off"):
            return {}
        pairs = []
        for item in s.replace(",", " ").split():
            if ":" not in item:
                raise ValueError(f"profile_from_order: expected ORDER:SOURCE, not {item!r}")
            a, b = item.split(":", 1)
            pairs.append((a, b))
    elif isinstance(value, dict):
        pairs = list(value.items())
    else:
        pairs = list(value)
    out = {int(a): int(b) for a, b in pairs}
    bad = [o for kv in out.items() for o in kv if not 11 <= o <= 31]
    if bad or any(a == b for a, b in out.items()):
        raise ValueError(f"profile_from_order: not a map between different FIRE echelle orders (11-31): {out}")
    return dict(sorted(out.items()))


def default_nworkers() -> int:
    """Default number of parallel workers: ``min(6, os.cpu_count())``."""
    return max(1, min(6, os.cpu_count() or 1))


# ---------------------------------------------------------------------------
# preferences and callbacks
# ---------------------------------------------------------------------------
@dataclass
class PipelinePrefs:
    """Pipeline settings: the IDL GUI preferences (``COMMON share``) plus port options.

    GUI preferences (``firehose.pro``: ``fire_pipe_setprefs``; defaults from its initialisation):

    * ``clobber`` (``fire_pipe_clobber``, 0): redo wavelength solutions and extractions that exist.
    * ``chkwpix`` (``wpixmode``: 0 Silent, 1 Inspect results, 2 Debug): slit-tilt display;
      with a nonzero value ``callbacks.tilts_chk`` is passed to ``fire_makescipix``.
    * ``chkarc`` (``arcmode``: 0 No plots, 1 Inspect, 2 Interactive): arc-fit display. The
      interactive identification (``PINTER``) is not ported; 2 behaves like 1.
    * ``chkobj`` (``findmode``): 0 Automated, 1 Inspect results (``callbacks.findobj_chk``),
      2 Interactive/User fit and 3 Interpolation table (``callbacks.findobj_inter``; without one
      the automated finder is used), 4 Reference star (trace on the sky-subtracted
      ``OBJTRACEFILE`` frame).
    * ``chkext`` (``extverb``): extraction display level (only forwarded to ``callbacks``).
    * ``bright`` (``extmode``: 0 Optimal (faint objects), 1 Boxcar (bright objects)).
    * ``sep_sky_exp`` (``skymode``: 0 Derive from science frame, 1 Use separate file).
    * ``reset_sky_matches`` (``skyreset``): re-match SKY exposures even if all are set.
    * ``verbose`` (``fire_pipe_verbose``, 1): log the per-exposure file summaries.

    Port options (not in the IDL GUI; owner decisions of 2026-11-27, PUNCHLIST 5, 14 and the
    IDL-bug rows):

    * ``fix_idl_bugs``: fix the known IDL bugs (True, default; False = reproduce them, as
      :meth:`idl2019` does): slit tilts (``long_wpix2image`` coefficient counts, stale global
      ``ncoeff`` in ``fire_wavepix``; PUNCHLIST 9, 10), the ``f_fitpixarc`` -999 template-shift
      median (19), the sky breakpoint-spacing creep (24) and the extraction bugs (28). The
      GUI's telluric and combine steps take it from the same preference (47, 48, 49b/c, 52, 40).
    * ``oh_from_struct``: use ``OH_CAL`` from the FireStruct (True, default and Jan 2019;
      False = the source's hack, ThAr everywhere).
    * ``archive_shift``: ``fire_ordermask(/FSR)`` archive shift for object finding and
      extraction and for ``calibrate_night`` (``'auto'``, default and 2019: 44 + measured drift;
      34 = reference source).
    * ``tweak_level``: flat-edge tweak threshold for ``calibrate_night`` (0.8, default and 2019;
      reference source: 0.9).
    * ``last_order_xfrac_offset``: order-11 trace overwrite of the 2019 IDL (None; 2019: 0.05).
    * ``helio_mode``: ``'correct'`` (default) or ``'idl'`` (2019 IDL velocities).
    * ``fix_gain``: use gain 1.34 e-/DN where the header says 1.2 (True, default: the owner confirmed
      1.34, PUNCHLIST 1; False = IDL and 2019, which never applied its own correction). Science,
      telluric and their arc/sky frames; flats and order tracing keep the header gain (normalised
      products; their saturation cut stays as in IDL).
    * ``apply_illumflat``: divide science frames (and their arcs, sky and reference-star frames)
      by the illumination flat in ``fire_proc`` (True = source; 2019: False).
    * ``apply_illumflat_telluric``: the same for telluric frames and their arcs (True = source
      and 2019).
    * ``auto_match_skies``: with ``sep_sky_exp`` and no ``match_skies`` callback, match each
      unmatched exposure to the nearest SKY frame in time.
    * ``save_global_sky``: also write the global sky model as ``Final/gsky####.fits.gz``
      (not an IDL product; ``Final`` ext 2 holds the local sky for optimal extractions).
    * ``honor_use``: skip records with ``USE = 0`` (True; IDL ignored the flag; PUNCHLIST 37).
    * ``row_cuts``: hard-wired row cuts of orders 29–31 in the non-FSR order masks: ``'auto'``
      (default, derived from the traces, robust to detector shifts) or ``'idl'`` (rows 49/317/660;
      PUNCHLIST 13b). On 2019 data the two differ by 1–2 rows.
    * ``nod_orders``: orders whose sky is removed by subtracting the nod partner (A-B) instead of
      the sky model (``(11,)``, default; ``()`` = sky model everywhere, IDL and 2019; owner decision
      2026-11-27, PUNCHLIST 59; :mod:`firehose_pyro.echelle.nod`). Accepts a list, an int, a
      string like ``"11,12"`` or ``"none"``.
    * ``nod_resid_npoly``: Legendre order in slit position of the residual sky model of ``A - B`` in
      the nod orders (1 = constant across the slit, default; :func:`firehose_pyro.echelle.nod.residual_sky_model`).
    * ``profile_from_order``: ``{order: source order}``; the object profile of ``order`` is the
      fitted profile of the source order, recentred on its trace and rescaled by the slit widths
      (``{11: 12}``, default; ``{}`` = every order fits its own, IDL and 2019; PUNCHLIST 59:
      ``fire_gprofile``'s order-11 profile is much broader than the data on faint objects).
      Accepts a dict, ``"11:12"`` or ``"none"``.
    * ``min_time_for_oh``: science frames shorter than this use their ThAr arc even when ``OH_CAL = 1``
      (500 s, owner decision 2026-12-01; 0 = the struct decides, as in IDL and ``--idl2019``).
      OH solutions on exposures under 307 s still get IDL's warning.
    * ``raise_errors``: re-raise unexpected exceptions instead of skipping the exposure.

    Parallel reduction (PUNCHLIST 38/F2; :mod:`firehose_pyro.echelle.parallel`; products are the
    same as serial):

    * ``parallel``: reduce science frames (+ their tellurics) as Ray tasks (False = the serial loop).
    * ``nworkers``: frames reduced at once (default ``min(6, os.cpu_count())``).
    * ``ray_address``: None starts a local Ray; ``'auto'`` joins a running cluster (Slurm, docs/SLURM.md).
    """
    clobber: bool = False
    chkwpix: int = 0
    chkarc: int = 0
    chkobj: int = 0
    chkext: int = 0
    bright: bool = False
    sep_sky_exp: bool = False
    reset_sky_matches: bool = False
    verbose: bool = True
    fix_idl_bugs: bool = True
    oh_from_struct: bool = True
    archive_shift: int | str = "auto"
    tweak_level: float = TWEAK_LEVEL
    last_order_xfrac_offset: float | None = None
    helio_mode: str = "correct"
    fix_gain: bool = True               # gain 1.34 e-/DN (owner 2026-11-28, PUNCHLIST 1)
    apply_illumflat: bool = True
    apply_illumflat_telluric: bool = True
    auto_match_skies: bool = False
    save_global_sky: bool = False
    honor_use: bool = True
    row_cuts: str = "auto"
    localsky_mode: str = "joint"        # experimental 'skyfirst' (PUNCHLIST 59)
    sky_spatial_npoly: int = 0          # experimental: global sky with a slit-position term (PUNCHLIST 59)
    nod_orders: tuple[int, ...] = (11,)  # orders sky-subtracted with the nod partner (A-B; PUNCHLIST 59)
    nod_resid_npoly: int = 1             # slit-position Legendre order of the A-B residual sky model
    profile_from_order: dict[int, int] = field(default_factory=lambda: {11: 12})   # PUNCHLIST 59
    min_time_for_oh: float = C.MIN_TIME_FOR_OH
    raise_errors: bool = False
    parallel: bool = False
    nworkers: int = field(default_factory=default_nworkers)
    ray_address: str | None = None

    IDL2019 = dict(fix_idl_bugs=False, oh_from_struct=True, archive_shift="auto", tweak_level=0.8,
                   last_order_xfrac_offset=0.05, helio_mode="idl", fix_gain=False, apply_illumflat=False,
                   apply_illumflat_telluric=True, honor_use=False, row_cuts="idl", nod_orders=(),
                   profile_from_order={}, min_time_for_oh=0.0)

    def __post_init__(self):
        self.nod_orders = parse_nod_orders(self.nod_orders)
        self.profile_from_order = parse_profile_from(self.profile_from_order)
        if int(self.nod_resid_npoly) < 1:
            raise ValueError("nod_resid_npoly must be at least 1")
        self.nod_resid_npoly = int(self.nod_resid_npoly)

    @classmethod
    def idl2019(cls, **overrides) -> PipelinePrefs:
        """Settings that reproduce the Jan 2019 IDL reduction, IDL bugs included (``docs/PUNCHLIST.md`` 1, 5, 9, 10,
        14, 18, 19, 22, 24, 27, 28)."""
        return cls(**{**cls.IDL2019, **overrides})

    def replace(self, **kw) -> PipelinePrefs:
        return dataclasses.replace(self, **kw)

    def update_from_mapping(self, d: dict) -> PipelinePrefs:
        names = {f.name for f in dataclasses.fields(self)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown pipeline preference(s): {', '.join(sorted(unknown))}")
        return self.replace(**d)

    @classmethod
    def from_toml(cls, path: str | os.PathLike, base: PipelinePrefs | None = None) -> PipelinePrefs:
        """Read preferences from a TOML file (top level or a ``[pipeline]`` table); ``"none"`` -> None."""
        with open(path, "rb") as f:
            d = tomllib.load(f)
        d = d.get("pipeline", d)
        d = {k: (None if isinstance(v, str) and v.lower() == "none" else v) for k, v in d.items()}
        return (base or cls()).update_from_mapping(d)


@dataclass
class PipelineCallbacks:
    """Optional hooks for a GUI. All default to None (headless).

    * ``status(msg)``: progress messages (IDL ``fire_pipe_widget_status``).
    * ``siren(msg)``: errors/warnings (IDL ``fire_siren``).
    * ``match_skies(objs, skies) -> {index_in_objs: sky_fitsfile}``: interactive sky matching
      (IDL ``fire_match_skies`` GUI); ``objs``/``skies`` are FireRecords. Return None to cancel.
    * ``findobj_inter``: ``fire_findobj``'s ``inter`` callable for ``chkobj`` 2 (hand apertures)
      and 3 (profile table); called as ``findobj_inter(img, waveimg, tset, box_rad, title, mode)``
      with ``mode`` ``'xy'`` or ``'proftable'``.
    * ``findobj_chk(image, objstr)``: ``chkobj = 1`` display.
    * ``tilts_chk``: passed as ``chk`` to ``fire_makescipix``/``fire_wavepix`` when ``chkwpix`` > 0.
    * ``box_rad_fix(box_rad) -> box_rad``: called when an interactive aperture is < 1 pix (IDL
      ``stop``-s and lets the user edit ``box_rad``); without it the exposure is skipped.
    * ``extract_progress(msg)``: ``fire_echextobj`` progress messages (default: log).
    * ``extract_chk(skysub, resid, objstr)``: ``fire_echextobj, CHK=chkext`` display of a science
      extraction when ``chkext`` > 0: ``skysub = (sciimg - skyimage) * (ordermask > 0)`` and the
      residual ``resid = (sciimg - skyimage - objimage) * sqrt(modelivar) * (ordermask > 0)``
      (IDL showed them at -50..200 and -6..6). As in IDL, not for the boxcar-with-profile branch
      (its ``CHK`` is commented out) nor for tellurics.
    * ``extract_plot(event, payload)``: live extraction plots (``fire_echextobj(plot=...)``; the
      IDL profile/FWHM plot windows, PUNCHLIST F1), for science frames and tellurics. Not used
      in parallel runs.
    * ``progress(frame, step, fraction)``: structured progress of each science frame (not in
      IDL): ``frame`` is the science frame number, ``step`` a short text (``'wavelength
      calibration'``, ``'sky model'``, ``'object finding'``, ``'extraction order 5 of 21'``,
      ``'telluric 2049: sky model'``, ...) or one of :data:`PROGRESS_QUEUED`, :data:`PROGRESS_START`,
      :data:`PROGRESS_FINAL`; ``fraction`` (0-1) is the frame's progress including its tellurics.
      Called at step boundaries and once per extracted order, in serial and parallel runs.
    """
    status: Callable[[str], None] | None = None
    siren: Callable[[str], None] | None = None
    match_skies: Callable | None = None
    findobj_inter: Callable | None = None
    findobj_chk: Callable | None = None
    tilts_chk: Callable | None = None
    box_rad_fix: Callable | None = None
    extract_progress: Callable[[str], None] | None = None
    extract_chk: Callable | None = None
    extract_plot: Callable[[str, dict], None] | None = None
    progress: Callable[[str, str, float], None] | None = None


class SkipExposure(Exception):
    """An IDL ``fire_siren, "... Skipping this exposure"`` + ``continue``."""


def extract_check_images(ext, ordermask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The two ``fire_echextobj`` CHK images (``Extract/fire_echextobj.pro``, end of routine).

    ``(sciimg - skyimage) * (ordermask > 0)`` and the residual
    ``(sciimg - skyimage - objimage) * sqrt(modelivar) * (ordermask > 0)``; ``ext`` is an
    :class:`~firehose_pyro.echelle.extract.ExtractResult` (sky = the refined sky it returns).
    """
    inord = (np.asarray(ordermask) > 0).astype(np.float32)
    skysub = (ext.sciimg - ext.skyimage) * inord
    resid = (ext.sciimg - ext.skyimage - ext.objimage) * np.sqrt(np.maximum(ext.modelivar, 0)) * inord
    return skysub.astype(np.float32), resid.astype(np.float32)


@dataclass
class ExposureResult:
    frame: str                     # raw frame number, e.g. '3050'
    kind: str                      # 'science' or 'telluric'
    status: str                    # 'done', 'exists', 'skipped', 'failed'
    message: str = ""
    products: dict[str, Path] = field(default_factory=dict)
    science: str | None = None     # for tellurics: the science frame that requested it


@dataclass
class PipelineResult:
    exposures: list[ExposureResult] = field(default_factory=list)
    cancelled: bool = False        # a parallel run stopped by the user (frames not listed were not finished)

    def by_status(self, status: str) -> list[ExposureResult]:
        return [e for e in self.exposures if e.status == status]

    @property
    def ok(self) -> bool:
        return not any(e.status in ("skipped", "failed") for e in self.exposures)

    def summary(self) -> str:
        lines = [f"{e.kind:9s} {e.frame:>6s} {e.status:8s} {e.message}" for e in self.exposures]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# frame selection
# ---------------------------------------------------------------------------
def science_targets(fs: FireStruct) -> list[str]:
    """Distinct objects of the SCIENCE records, in struct order (the GUI target list)."""
    out: list[str] = []
    for r in fs:
        if r.exptype.strip().upper() == "SCIENCE" and r.object.strip() not in out:
            out.append(r.object.strip())
    return out


def _frame_set(frames: Sequence[str | int]) -> set[int]:
    """Frame numbers from ``['3050', 3051, '3023-3025', 'fire_3030.fits']``."""
    out: set[int] = set()
    for f in frames:
        s = str(f).strip()
        if "-" in s and all(p.strip().isdigit() for p in s.split("-", 1)):
            lo, hi = (int(p) for p in s.split("-", 1))
            out.update(range(lo, hi + 1))
        elif s.isdigit():
            out.add(int(s))
        else:
            n = fitnum(s)
            if n == "-1":
                raise ValueError(f"not a frame number or FIRE file name: {f!r}")
            out.add(int(n))
    return out


def select_frames(fs: FireStruct, targets: Sequence[str] | None = None,
                  frames: Sequence[str | int] | None = None, honor_use: bool = True) -> list[tuple[str, list[int]]]:
    """``[(target, [record indices])]`` in the order ``fire_pipe`` reduces them.

    IDL: for each target, ``where(strtrim(fire.object) EQ strtrim(target) AND
    strupcase(strtrim(fire.exptype)) EQ 'SCIENCE')``. IDL ignores the ``USE`` flag; by default
    (owner decision 2026-11-27, PUNCHLIST 37) records with ``USE = 0`` are skipped unless
    named explicitly in ``frames`` (``honor_use=False`` = IDL).
    ``targets=None``: all science objects (the GUI's "Reducing ALL objects"). ``frames``
    restricts to these frame numbers (ranges ``'3023-3055'`` allowed); with ``frames`` and no
    ``targets`` the targets are those of the selected frames.
    """
    want = None if frames is None else _frame_set(frames)
    if targets is None:
        if want is None:
            targets = science_targets(fs)
        else:
            targets = []
            for r in fs:
                if (r.exptype.strip().upper() == "SCIENCE" and _safe_num(r.fitsfile) in want
                        and r.object.strip() not in targets):
                    targets.append(r.object.strip())
    out = []
    for t in targets:
        idx = [i for i, r in enumerate(fs)
               if r.object.strip() == t.strip() and r.exptype.strip().upper() == "SCIENCE"
               and (want is None or _safe_num(r.fitsfile) in want)
               and (not honor_use or want is not None or int(r.use) != 0)]   # named frames override USE
        out.append((t, idx))
    return out


def _safe_num(name: str) -> int:
    n = fitnum(name)
    return int(n) if n.lstrip("-").isdigit() else -1


# ---------------------------------------------------------------------------
# fire_match_skies (non-interactive)
# ---------------------------------------------------------------------------
def skies_all_set(objs: Sequence[FireRecord], skies: Sequence[FireRecord]) -> bool:
    """IDL ``fire_match_skies_all_set``: every object has a SKYMODFILE that is one of the SKY frames."""
    sky_nums = {_safe_num(s.fitsfile) for s in skies}
    return all(not is_empty(o.skymodfile) and _safe_num(o.skymodfile) in sky_nums for o in objs)


def match_skies(fs: FireStruct, targets: Sequence[str] | None = None, no_tell_matches: bool = True,
                reset: bool = False, matcher: Callable | None = None, auto: bool = False,
                fitsname: str | os.PathLike | None = None) -> int:
    """Port of ``Utils/fire_match_skies.pro``: set ``SKYMODFILE`` of science (and telluric) records.

    Returns IDL's ``flag``: 0 = all matched, 1 = error (no SKY frames, no objects, target not
    found, or not all matched). Without ``reset`` and with everything already matched it returns
    at once. Matching: ``matcher(objs, skies) -> {i: sky_fitsfile}`` (the GUI; None = cancel),
    else with ``auto`` the SKY frame nearest in ``JD`` (port addition). ``fitsname``: save the
    struct afterwards, as IDL does.
    """
    sky_idx = fs.skies()
    if not sky_idx:
        log.error("fire_match_skies: ERROR! No exposures marked as 'SKY'! Exiting without matching!")
        return 1
    obj_idx = fs.scis() + ([] if no_tell_matches else fs.tells())
    if not obj_idx:
        log.error("fire_match_skies: ERROR! No exposures marked as 'SCIENCE' or 'TELL'!")
        return 1
    if targets:
        use = []
        for t in targets:
            hits = [i for i in obj_idx if fs[i].object == t]
            if not hits:
                log.error("fire_match_skies: ERROR! Could not find %s in firestrct! Skipping this target!", t)
            use += hits
        if not use:
            log.error("fire_match_skies: ERROR! Could not find any input targets in firestrct! Exiting!")
            return 1
        obj_idx = [i for i in obj_idx if i in set(use)]
    objs = [fs[i] for i in obj_idx]
    skies = [fs[i] for i in sky_idx]
    if not reset and skies_all_set(objs, skies):
        return 0
    if matcher is not None:
        ans = matcher(objs, skies)
        if ans is not None:
            for i, name in ans.items():
                objs[i].skymodfile = os.path.basename(str(name).strip())
    elif auto:
        for o in objs:
            if reset or not skies_all_set([o], skies):
                best = min(skies, key=lambda s: abs(float(s.jd) - float(o.jd)))
                o.skymodfile = best.fitsfile.strip()
                log.info("fire_match_skies: %s -> sky %s", o.fitsfile, o.skymodfile)
    if not skies_all_set(objs, skies):
        log.error("fire_match_skies: ERROR! Not all exposures matched to sky exposures! Exiting without saving!")
        return 1
    if fitsname:
        fs.write(str(fitsname))
        log.info("fire_match_skies: saved FIRE structure to %s after matching with sky exposures", fitsname)
    return 0


# ---------------------------------------------------------------------------
# the driver
# ---------------------------------------------------------------------------
class FirePipe:
    """``fire_pipe`` for one FireStruct. State that IDL keeps across exposures of a run (the
    telluric files done, an interactive ``box_rad``, the separate-sky ``shiftpix``) lives on the
    instance; :meth:`run` may be called repeatedly."""

    def __init__(self, fs: FireStruct, reduxdir: str | os.PathLike, rawdir: str | os.PathLike | None = None,
                 prefs: PipelinePrefs | None = None, callbacks: PipelineCallbacks | None = None,
                 fitsname: str | os.PathLike | None = None):
        self.fs = fs
        self.reduxdir = Path(reduxdir)
        self.rawdir = Path(rawdir) if rawdir is not None else None
        self.prefs = prefs or PipelinePrefs()
        self.cb = callbacks or PipelineCallbacks()
        self.fitsname = fitsname
        self.tellsdone: list[str] = []
        self.box_rad = None
        self.shiftpix = 0.0
        self.prof_tabinput = False
        #: wavelength solutions built before a parallel fan-out (resolved ArcImg path -> None, or the
        #: error message if building it failed); empty in serial runs
        self.prebuilt_arcs: dict[str, str | None] = {}
        #: nod-partner candidates computed by the coordinator of a parallel run (FITSFILE -> names);
        #: a task's FireStruct holds only its own record
        self.nod_candidates_given: dict[str, list[str]] = {}
        self._pframe = ""                 # progress: current science frame, label prefix, range
        self._pprefix = ""
        self._prange = (0.0, 1.0)

    # ------------------------------------------------------------ progress
    def _progress(self, step: str, fraction: float = 0.0) -> None:
        """``callbacks.progress`` for the current frame; ``fraction`` is within the current item
        (science frame or one telluric)."""
        if self.cb.progress is None or not self._pframe:
            return
        lo, hi = self._prange
        self.cb.progress(self._pframe, self._pprefix + step, lo + (hi - lo) * min(max(fraction, 0.0), 1.0))

    def _order_progress(self, lo: float, hi: float) -> Callable[[int, int], None] | None:
        """``fire_echextobj(order_progress=...)``: 'extraction order k of n' over [lo, hi] of the item."""
        if self.cb.progress is None:
            return None

        def cb(k: int, n: int) -> None:
            self._progress(f"extraction order {k} of {n}", lo + (hi - lo) * (k / n if n else 1.0))
        return cb

    # ------------------------------------------------------------ messaging
    def status(self, msg: str) -> None:
        log.info(msg)
        if self.cb.status is not None:
            self.cb.status(msg)

    def siren(self, msg: str, level: int = logging.ERROR) -> None:
        log.log(level, msg)
        if self.cb.siren is not None:
            self.cb.siren(msg)

    # ------------------------------------------------------------ paths
    def raw(self, rec: FireRecord, name: str) -> str:
        """Raw file path: ``rawdir`` (if given) + basename, else as stored (``rawpath`` + name)."""
        if self.rawdir is not None:
            return str(self.rawdir / os.path.basename(name.strip()))
        if os.path.isabs(name) or "/" in name:
            return name
        return str(Path(rec.get("rawpath") or ".") / name)

    def product(self, name: str | None) -> Path | None:
        """Product path: relative names are under ``reduxdir``; absolute paths that don't exist
        are re-rooted at their ``Flat/``, ``Arcs/``, ... component under ``reduxdir``."""
        if is_empty(name):
            return None
        p = Path(str(name).strip())
        if not p.is_absolute():
            return self.reduxdir / p
        try:
            p.relative_to(self.reduxdir)
            return p
        except ValueError:
            pass
        if p.exists():
            return p
        parts = [s for s in p.parts if s not in ("", "/")]
        for i in range(len(parts) - 1, -1, -1):
            if parts[i] in PRODUCT_DIRS:
                return self.reduxdir.joinpath(*parts[i:])
        return p

    def _proc(self, path: str, pixflat: Path | None, illum: Path | None, maskbadpix: bool = True,
              telluric: bool = False):
        if not os.path.isfile(path):
            raise SkipExposure(f"raw file {path} does not exist")
        pf = str(pixflat) if pixflat is not None else None
        use_illum = self.prefs.apply_illumflat_telluric if telluric else self.prefs.apply_illumflat
        il = str(illum) if (illum is not None and use_illum) else None
        for f in (pf, il):
            if f is not None and not os.path.isfile(f):
                raise SkipExposure(f"flat {f} does not exist")
        return proc(path, pixflat=pf, illumflat=il, maskbadpix=maskbadpix, fix_gain=self.prefs.fix_gain)

    def _makescipix(self, arcimg, slits, arc2, thar: bool = False) -> np.ndarray:
        chk = self.cb.tilts_chk if self.prefs.chkwpix else None
        fix = self.prefs.fix_idl_bugs
        return T.makescipix(arcimg, slits, arc2=arc2, thar=thar, chk=chk, fix_wpix2image_bug=fix,
                            fix_global_ncoeff=fix).piximg

    def nod_candidates(self, rec: FireRecord) -> list[str]:
        """Nod-partner candidates of a science record (:func:`firehose_pyro.echelle.nod.nod_candidates`)."""
        key = rec.fitsfile.strip()
        if key in self.nod_candidates_given:
            return list(self.nod_candidates_given[key])
        return NOD.nod_candidates(self.fs, rec, honor_use=self.prefs.honor_use)

    def _nod_subtract(self, rec: FireRecord, frame: str, sciimg, sciivar, skyimage, scihdr, objstr, tset,
                      pixflat, illum, piximg):
        """A-B in ``prefs.nod_orders`` (:mod:`firehose_pyro.echelle.nod`): find the partner, swap
        the nod-order pixels of the images (``A - B``, its residual sky model, combined ivar), record
        the pairing in a copy of the header. Returns ``(sciimg, sciivar, skyimage, scihdr, nod)``
        with ``nod`` the :class:`~firehose_pyro.echelle.nod.NodExtraction` for ``fire_echextobj``;
        unchanged images, ``nod = None`` (and ``NODPART = 'NONE'``) if no partner is found."""
        from firehose_pyro.echelle.ordermask import ordermask, slits2x
        p = self.prefs
        orders = tuple(p.nod_orders)
        ords = ",".join(str(o) for o in orders)
        hdr = scihdr.copy()
        cands = self.nod_candidates(rec)
        partner = None
        if cands:
            omask = ordermask(tset, fsr=True, archive_shift=p.archive_shift)    # = fire_echextobj's mask
            ximg, _ = slits2x(tset, tol_edg=3)
            left, right = tset
            x_obj = NOD.object_xfrac(objstr, left.eval(), right.eval(), NOD.VERIFY_ORDER)

            def load(name):
                f = self._proc(self.raw(rec, name), pixflat, illum)
                return f.flux, f.ivar
            partner = NOD.select_partner(cands, load, sciimg, sciivar, omask, ximg, x_obj, label=f"[{frame}] ",
                                         skyimage=skyimage)
        NOD.provenance_cards(hdr, partner, orders)
        if partner is None:
            self.siren(f"[{frame}] order {ords}: no valid nod partner among {len(cands)} candidate(s) "
                       f"({', '.join(fitnum(c) for c in cands) or 'none'}); using the sky model", logging.WARNING)
            return sciimg, sciivar, skyimage, hdr, None
        ab = "A" if partner.check.x_neg < 0.5 else "B"
        self.status(f"[{frame}] order {ords}: nod partner {os.path.splitext(os.path.basename(partner.name))[0]} "
                    f"({ab} at {partner.check.x_neg:.2f}; object at {x_obj:.2f}, {partner.check.signif:.1f} sigma)")
        dx = partner.check.x_neg - x_obj
        fw = partner.check.fwhm
        sl, sr = left.eval(), right.eval()
        nx = sciimg.shape[1]
        neg = NOD.negative_trace_mask(objstr, sl, sr, orders, dx, nx, fwhm_frac=fw)
        # residual sky of A - B, fitted away from both traces (the object's own trace in each nod order)
        traces = neg | NOD.negative_trace_mask(objstr, sl, sr, orders, dx, nx, fwhm_frac=fw, shift=0.0)
        good = (sciivar > 0) & (partner.ivar > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            civar = np.where(good, 1.0 / (1.0 / sciivar + 1.0 / partner.ivar), 0.0)
        _, edg = slits2x(tset, tol_edg=3)
        resid = NOD.residual_sky_model(sciimg - partner.flux, civar.astype(np.float32), piximg, ximg, omask, orders,
                                       traces, edgmask=edg, spatial_npoly=p.nod_resid_npoly)
        sci2, ivar2, sky2, nodx = NOD.nod_inputs(sciimg, sciivar, skyimage, partner.flux, partner.ivar, omask,
                                                 orders, X.readnoise_from_header(scihdr), neg_mask=neg,
                                                 residual=resid)
        return sci2, ivar2, sky2, hdr, nodx

    def _archive_shift_findobj(self):
        a = self.prefs.archive_shift
        return a if a == "auto" else (int(a), 0)

    # ------------------------------------------------------------ run
    def run(self, targets: Sequence[str] | None = None, frames: Sequence[str | int] | None = None) -> PipelineResult:
        """Reduce the science frames of ``targets`` (default all) and their tellurics."""
        from firehose_pyro.echelle.ordermask import use_row_cuts
        with use_row_cuts(self.prefs.row_cuts):
            return self._run(targets, frames)

    def _run(self, targets, frames) -> PipelineResult:
        result = PipelineResult()
        selection = select_frames(self.fs, targets, frames, honor_use=self.prefs.honor_use)
        names = [t for t, _ in selection]
        if self.prefs.sep_sky_exp:
            self.status("fire_pipe: Matching science exposures with sky exposures...")
            flag = match_skies(self.fs, targets=names, no_tell_matches=True, reset=self.prefs.reset_sky_matches,
                               matcher=self.cb.match_skies, auto=self.prefs.auto_match_skies,
                               fitsname=self.fitsname)
            if flag != 0:
                self.siren("fire_pipe: ERROR! Unable to match sky exposures! Exiting!")
                return result
        log.info("fire_pipe: Starting Reduction loop")
        self.status(f"fire_pipe:  Will run pipeline on {len(names)} object{'s' if len(names) != 1 else ''}:")
        for t in names:
            self.status("    " + t)
        if self.cb.progress is not None:
            for _, idx in selection:
                for i in idx:
                    self.cb.progress(fitnum(self.fs[i].fitsfile), PROGRESS_QUEUED, 0.0)
        for itarg, (target, idx) in enumerate(selection):
            if not idx:
                log.warning("No frames found for this target (%s)", target)
                continue
            self.status(f"fire_pipe: Running pipeline on object {target}")
            for iframe, i in enumerate(idx):
                rec = self.fs[i]
                self.status(f"  Analyzing exposure {rec.fitsfile} (file {iframe + 1} of {len(idx)} for object "
                            f"{itarg + 1} of {len(names)})")
                self.reduce_frame(result, rec)
        return result

    def reduce_frame(self, result: PipelineResult, rec: FireRecord) -> ExposureResult | None:
        """One science frame and then its tellurics (the body of IDL ``fire_pipe``'s exposure loop).

        The same function runs in the serial loop and in each parallel task. Returns the science
        frame's :class:`ExposureResult`; all results are appended to ``result``.
        """
        frame = fitnum(rec.fitsfile)
        self._pframe, self._pprefix, self._prange = frame, "", (0.0, SCIENCE_SHARE)
        if self.cb.progress is not None:
            self.cb.progress(frame, PROGRESS_START, 0.0)
        sci = self._guard(result, rec, "science", lambda rec=rec: self.reduce_science(rec))
        if sci is None or sci.status not in ("skipped", "failed"):
            self._tellurics(result, rec)       # IDL 'continue' skips the tellurics of a skipped frame
        if self.cb.progress is not None:
            self.cb.progress(frame, sci.status if sci is not None else "failed", 1.0)
        self._pframe = ""
        return sci

    def _guard(self, result: PipelineResult, rec: FireRecord, kind: str, fn, science: str | None = None):
        frame = fitnum(rec.fitsfile) if kind == "science" else ""
        try:
            res = fn()
        except SkipExposure as e:
            res = ExposureResult(frame, kind, "skipped", str(e), science=science)
            self.siren(f"fire_pipe: ERROR! {e}  Skipping this exposure...")
        except Exception as e:                      # noqa: BLE001 - IDL keeps going; so do we
            if self.prefs.raise_errors:
                raise
            res = ExposureResult(frame, kind, "failed", f"{type(e).__name__}: {e}", science=science)
            log.exception("fire_pipe: unexpected error on %s", rec.fitsfile)
            self.siren(f"fire_pipe: ERROR processing {rec.fitsfile} ({type(e).__name__}: {e})!  "
                       "Skipping this exposure...")
        if res is not None:
            result.exposures.append(res)
        return res

    # ------------------------------------------------------------ science exposure
    def wavecal_mode(self, rec: FireRecord) -> str:
        """``'OH'`` or ``'ThAr'`` (IDL: ``scistruct.OH_cal = 0 ; Temporary hack!`` unless ``oh_from_struct``)."""
        if not self.prefs.oh_from_struct:
            rec.oh_cal = 0
        if C.use_oh(rec, self.prefs.oh_from_struct, self.prefs.min_time_for_oh):
            return "OH"
        if int(rec.oh_cal) == 1:
            log.info("fire_pipe: %s: EXPTIME %.0f s < %.0f s, using the ThAr arc instead of OH lines",
                     str(rec.fitsfile).strip(), float(rec.exptime), self.prefs.min_time_for_oh)
        return "ThAr"

    def reduce_science(self, rec: FireRecord) -> ExposureResult:
        p = self.prefs
        self._progress("wavelength calibration", 0.0)
        s = self._science_setup(rec)
        scifil1, scifil, frame, pixflat, illum = s.scifil1, s.scifil, s.frame, s.pixflat, s.illum
        oh, wcfile, wcimg, omask_fsr, slits = s.oh, s.wcfile, s.wcimg, s.omask_fsr, s.slits
        tset = (slits.left, slits.right)

        # ---- arc solution
        self._science_arc(s)
        if not wcimg.is_file():
            raise SkipExposure(f"Wavelength calibration image ({wcimg}) does not exist!  fire_arc FAILED!")
        waveimg = fits.getdata(wcimg).astype(np.float64)

        objstrfil = self.product(rec.get("objstrfile"))
        outfil = self.product(rec.get("echextfile"))
        res = ExposureResult(frame, "science", "done", products={"arcimg": wcimg, "obj": objstrfil,
                                                                 "final": _gz(outfil)})
        if objstrfil.is_file() and not p.clobber:
            log.info("fire_pipe: File %s already extracted (object structure file = %s) and /clobber not passed!  "
                     "Skipping...", scifil, objstrfil)
            res.status, res.message = "exists", "already extracted"
            self.status("    ...done extracting object")
            return res

        # ---- process, tilts
        self._progress("slit tilts", 0.12)
        sci = self._proc(scifil, pixflat, illum)
        sciimg, sciivar, scihdr = sci.flux, sci.ivar, sci.hdr
        skyimg = skyivar = None
        if p.sep_sky_exp:
            if is_empty(rec.skymodfile):
                raise SkipExposure(f"no sky exposure matched to {scifil1}")
            sk = self._proc(self.raw(rec, rec.skymodfile), pixflat, illum)
            skyimg, skyivar = sk.flux, sk.ivar        # IDL also overwrote scihdr here (bug, not copied)
        if not oh:
            arcimg = self._proc(wcfile, pixflat, illum).flux
            piximg = self._makescipix(arcimg, slits, arc2=arcimg)
        else:
            thar = rec.get("arcs")
            if not thar:
                raise SkipExposure("'ARCFILE' not in firestrct (needed for slit tilt map)!  Edit firestrct and try "
                                   "again later.")
            arcimg = self._proc(self.raw(rec, thar[-1]), pixflat, illum).flux
            piximg = self._makescipix(sciimg, slits, arc2=arcimg)

        # ---- sky
        self._progress("sky model", 0.2)
        if not p.sep_sky_exp:
            skyimage = S.fire_skymodel(sciimg, sciivar, piximg, tset, bkspace_creep=not p.fix_idl_bugs,
                                       spatial_npoly=p.sky_spatial_npoly)
            self.status("    ...done creating sky model")
        else:
            sky_piximg = self._makescipix(skyimg, slits, arc2=arcimg)
            log.info("Cross-correlating blank-sky and science frames to measure flexure")
            skyimage, self.shiftpix = S.separate_sky_model(skyimg, skyivar, sky_piximg, sciimg, tset,
                                                           waveimg=10.0 ** waveimg,
                                                           bkspace_creep=not p.fix_idl_bugs)
            log.info("Applied best-fit flexure correction of %.2f pixels", self.shiftpix)
        if p.save_global_sky:
            res.products["gsky"] = _write_gz_image(outfil.parent / f"gsky{frame}.fits", skyimage)

        # ---- object finding
        self._progress("object finding", 0.3)
        objfindimage = sciimg - skyimage
        chkobj = int(p.chkobj)
        inter = None
        chk = self.cb.findobj_chk if chkobj == 1 else None
        if chkobj in (2, 3):
            if chkobj == 3:
                self.prof_tabinput = True
            mode_s = "proftable" if chkobj == 3 else "xy"
            if self.cb.findobj_inter is not None:
                f = self.cb.findobj_inter

                def inter(img, wave, ts, box_rad, title, _f=f, _m=mode_s):
                    return _f(img, wave, ts, box_rad, title, _m)
            else:
                log.warning("fire_pipe: chkobj=%d needs an interactive callback; using automated object finding",
                            chkobj)
        if chkobj == 4:
            refstar = self.raw(rec, rec.objtracefile) if not is_empty(rec.objtracefile) else ""
            if not refstar or not os.path.isfile(refstar):
                raise SkipExposure("you are asking to use a reference star to trace the object location, but the "
                                   "reference star file (OBJTRACEFILE) of this science frame is not set or missing")
            log.info("Using trace reference star: %s (sky-subtracting it first)", rec.objtracefile)
            ref = self._proc(refstar, pixflat, illum)
            refsky = S.fire_skymodel(ref.flux, ref.ivar, piximg, tset, shiftpix=self.shiftpix,
                                     bkspace_creep=not p.fix_idl_bugs)
            objfindimage = ref.flux - refsky
            chk = None
        found = FO.fire_findobj(objfindimage, sciivar, 10.0 ** waveimg, tset, nfind=1,
                                box_rad=self.box_rad, archive_shift=self._archive_shift_findobj(),
                                last_order_xfrac_offset=p.last_order_xfrac_offset, inter=inter, chk=chk,
                                title=f"Object finding for frame: {scifil1}")
        if found is None:
            raise SkipExposure(f"fire_findobj failed (output not of correct type) for science file {scifil}!")
        if found.box_rad is not None and np.any(np.asarray(found.box_rad) != 0):
            self.box_rad = found.box_rad
        self.status("    ...done finding object")

        # ---- nod-partner subtraction in prefs.nod_orders (not in IDL; PUNCHLIST 59)
        nodx = None
        if p.nod_orders:
            self._progress("nod subtraction", 0.32)
            sciimg, sciivar, skyimage, scihdr, nodx = self._nod_subtract(rec, frame, sciimg, sciivar, skyimage,
                                                                         scihdr, found.objstr, tset, pixflat, illum,
                                                                         piximg)

        # ---- extraction
        self._progress("extraction", 0.35)
        kw = dict(helio_corr=True, helio_mode=p.helio_mode, archive_shift=p.archive_shift,
                  progress=self.cb.extract_progress, fix_idl_bugs=p.fix_idl_bugs, plot=self.cb.extract_plot,
                  localsky_mode=p.localsky_mode)
        oprog = self._order_progress(0.35, 1.0)
        if oprog is not None:
            kw["order_progress"] = oprog
        if nodx is not None:
            kw["localsky_npoly"] = {o: 1 for o in nodx.orders}       # constant residual sky (nod.py)
            kw["nod"] = nodx
        if p.profile_from_order:
            kw["borrow_profile"] = dict(p.profile_from_order)          # e.g. order 11 <- order 12 (PUNCHLIST 59)
        chk_ext = bool(p.chkext) and self.cb.extract_chk is not None
        if p.bright:
            ext = X.fire_echextobj(sciimg, sciivar, scihdr, skyimage, piximg, 10.0 ** waveimg, tset, found.objstr,
                                   std=True, **kw)
        elif self.box_rad is not None:
            box_rad = np.atleast_1d(np.asarray(self.box_rad, dtype=np.float64))
            if box_rad.size < NORD:
                box_rad = np.full(NORD, box_rad[0])
            if box_rad[0] < 1:
                if self.cb.box_rad_fix is None:
                    raise SkipExposure("Boxcar radius selected is smaller than one pixel")
                box_rad = np.broadcast_to(np.asarray(self.cb.box_rad_fix(box_rad), dtype=np.float64), (NORD,))
            self.box_rad = box_rad
            ext = X.fire_echextobj(sciimg, sciivar, scihdr, skyimage, piximg, 10.0 ** waveimg, tset, found.objstr,
                                   box_rad=box_rad, profile_input=found.prof_img, **kw)
            chk_ext = False                          # IDL: CHK=chkext commented out in this call
        else:
            ext = X.fire_echextobj(sciimg, sciivar, scihdr, skyimage, piximg, 10.0 ** waveimg, tset, found.objstr,
                                   **kw)
        if chk_ext:
            self.cb.extract_chk(*extract_check_images(ext, omask_fsr), ext.objstr)
        X.write_obj(ext, objstrfil)
        res.products["final"] = X.write_final(ext, outfil)
        self.status("    ...done extracting object")
        return res

    def _science_setup(self, rec: FireRecord) -> _SciSetup:
        """File names, wavelength-calibration mode and order traces of a science frame (the head of
        IDL ``fire_pipe``'s exposure loop; ``fire_get`` side effects on ``rec`` as in IDL)."""
        p = self.prefs
        scifil1 = rec.get("fitsfile", donotcalc=True).strip()
        scifil = self.raw(rec, scifil1)
        frame = fitnum(scifil1)
        pixflat = self.product(rec.get("pixflatfile"))
        illum = self.product(rec.get("illumflatfile"))
        rec.get("tfiles")
        ordrfil = self.product(rec.get("orderfile"))
        rec.get("ordr_str_file")
        objname = f"{rec.get('object')} ({frame})"
        log.info("********************************************")
        log.info("Reducing object file: %s", scifil1)
        log.info("********************************************")

        mode = self.wavecal_mode(rec)
        oh = mode == "OH"
        if oh:
            wcfiles = [scifil]
        else:
            wcfiles = [self.raw(rec, a) for a in rec.get("arcs")]
        self._reset_stale_arc_names(rec, oh)
        wcfits = self.product(rec.get("arcfits", oh=oh, thar=not oh))
        wcimg = self.product(rec.get("arcimgfits", oh=oh, thar=not oh))
        if not wcfiles:
            raise SkipExposure(f"wavelength calibration file for science file {scifil} does not exist!")
        if len(wcfiles) > 1:
            log.warning("fire_pipe: %d arcs listed for %s; using the last (%s)", len(wcfiles), scifil1, wcfiles[-1])
        wcfile = wcfiles[-1]
        if p.verbose:
            log.info("WAVELENGTH CALIBRATION: science %s, use %s, wavecal file %s, pixflat %s, illumflat %s%s, "
                     "orders %s -> %s, %s; clobber=%s", scifil, mode, wcfile, pixflat, illum,
                     "" if p.apply_illumflat else " (not applied)", ordrfil, wcfits, wcimg, p.clobber)
        if ordrfil is None or not ordrfil.is_file():
            raise SkipExposure(f"Order mask {ordrfil} does not exist")
        omask_fsr, slits = read_orders(ordrfil)
        return _SciSetup(scifil1, scifil, frame, pixflat, illum, objname, oh, wcfile, wcfits, wcimg, omask_fsr,
                         slits, rec)

    def _science_arc(self, s: _SciSetup) -> None:
        """Wavelength solution of a science frame (``fire_arc2`` [+ ``fire_thar_tweak``]) unless it
        exists (and no ``clobber``) or was built before a parallel fan-out (:attr:`prebuilt_arcs`)."""
        p = self.prefs
        rec, frame, oh, wcfile, wcimg, scifil = s.rec, s.frame, s.oh, s.wcfile, s.wcimg, s.scifil
        key = arc_key(wcimg)
        if key in self.prebuilt_arcs:
            if self.prebuilt_arcs[key]:
                raise SkipExposure(self.prebuilt_arcs[key])
            log.info("fire_pipe: Using the arc solution built before the parallel fan-out: %s", wcimg)
            self.status("    ...done with wavelength calibration")
        elif not wcimg.is_file() or p.clobber:
            if oh:
                exptime = float(rec.get("exptime"))
                if exptime < IDL_OH_WARN_TIME:
                    self.siren(f"fire_pipe: WARNING: Attempting an OH wavecal for exptime < {IDL_OH_WARN_TIME:g} "
                               "sec.  The lines are faint, you should consider ThAr.  Caveat emptor!",
                               logging.WARNING)
                job = C.ArcJob(frame, wcfile, "OH")
            else:
                lamp = str(fits.getheader(wcfile).get("LAMP", "")).strip()
                if lamp not in ("ThAr", "Ar"):
                    raise SkipExposure(f"Arc solution requested for {wcfile} but the lamps are not on!")
                job = C.ArcJob(fitnum(wcfile), wcfile, "ThAr", tweak_with=scifil)
            self._run_arc(job, s.slits, s.omask_fsr, wcimg, s.wcfits, s.objname)
            self.status("    ...done with wavelength calibration")
        else:
            log.info("fire_pipe: Using existing arc solution (no /clobber): %s", wcimg)
            self.status("    ...done with wavelength calibration")

    @staticmethod
    def _reset_stale_arc_names(rec: FireRecord, oh: bool) -> None:
        """Product names stored in the struct are reused as-is (IDL ``fire_get``). If ``ARCFITS``/
        ``ARCIMGFITS`` still hold the names derived for the *other* calibration mode (e.g. a struct
        saved after a ThAr run, reduced again with OH), re-derive them; otherwise every OH frame
        of a target would write its wavelength image over the same ThAr ``ArcImg`` file. Names set
        by hand (matching neither mode) are kept."""
        for name in ("arcfits", "arcimgfits"):
            stored = str(getattr(rec, name, "") or "").strip()
            if not stored:
                continue
            other = rec._derived_filename(name, "", std=0, oh=not oh, thar=oh, onearc=False)
            if isinstance(other, str) and os.path.basename(stored) == os.path.basename(other):
                setattr(rec, name, "")
                log.info("fire_pipe: %s %s was derived for %s calibration; re-deriving for %s",
                         name.upper(), stored, "ThAr" if oh else "OH", "OH" if oh else "ThAr")

    def _run_arc(self, job: C.ArcJob, slits, omask_fsr, wcimg: Path, wcfits: Path | None, objname: str) -> None:
        """``fire_arc2`` (+ ``fire_thar_tweak``) via :func:`calibrate.run_arc`; products renamed to the struct names."""
        (self.reduxdir / "Arcs").mkdir(parents=True, exist_ok=True)
        log.info("fire_arc2: %s solution for %s from %s", job.lamp, objname, job.arcraw)
        chk = self.cb.tilts_chk if self.prefs.chkwpix else None
        try:
            prod = C.run_arc(job, slits, omask_fsr, self.reduxdir, chk=chk, fix_idl_bugs=self.prefs.fix_idl_bugs)
        except SkipExposure:
            raise
        except Exception as e:                               # IDL: result EQ -1
            if self.prefs.raise_errors:
                raise
            raise SkipExposure(f"Wavelength calibration FAILED ({type(e).__name__}: {e})!") from e
        for src, dst in ((prod.arcimg, wcimg), (prod.arcfits, wcfits)):
            if dst is not None and Path(src).resolve() != Path(dst).resolve():
                Path(dst).parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))

    # ------------------------------------------------------------ tellurics
    def _tellurics(self, result: PipelineResult, rec: FireRecord) -> None:
        tells = rec.get("tfiles")
        sci_frame = fitnum(rec.fitsfile)
        if not tells or (len(tells) == 1 and tells[0].strip().lower() == "unknown"):
            self.siren("No tellurics matched to this exposure!", logging.WARNING)
            return
        self.status(f"  Extracting {len(tells)} telluric files for this exposure "
                    f"({', '.join(fitnum(t) for t in tells)})")
        lo, hi = self._prange[1], 1.0
        for itel, telfile in enumerate(tells):
            tfr = fitnum(telfile)
            if not self._claim_telluric(telfile):
                self.status(f"    ...Skipping telluric file {tfr} ({itel + 1} of {len(tells)}; already visited for "
                            "this pipeline run.)")
                continue
            self.status(f"    Analyzing telluric file {self.raw(rec, telfile)} ({itel + 1} of {len(tells)})...")
            self._pprefix = f"telluric {tfr}: "
            self._prange = (lo + (hi - lo) * itel / len(tells), lo + (hi - lo) * (itel + 1) / len(tells))

            def fn(itel=itel, telfile=telfile, tfr=tfr):
                r = self.reduce_telluric(rec, itel, telfile)
                r.frame, r.science = tfr, sci_frame
                return r
            tr = None
            try:
                tr = self._guard(result, rec, "telluric", fn, science=sci_frame)
            finally:
                self._release_telluric(telfile, tr)
            if tr is not None:
                tr.frame = tr.frame or tfr
        self._pprefix = ""

    def _claim_telluric(self, telfile: str) -> bool:
        """May this run reduce ``telfile`` now? Serial: unless already reduced in this run (IDL
        ``tellsdone``). Parallel tasks ask the run's coordinator instead (no telluric is extracted
        by two tasks at once)."""
        return telfile not in self.tellsdone

    def _release_telluric(self, telfile: str, res: ExposureResult | None) -> None:
        """Called after each telluric attempt (serial: nothing to do)."""

    def _telluric_setup(self, rec: FireRecord, itel: int, telfile: str) -> _TelSetup:
        """File names of telluric ``itel`` (0-based) of a science record (``fire_get``, as in IDL)."""
        p = self.prefs
        std = itel + 1
        tfr = fitnum(telfile)
        tarcs = rec.get("tarcs")
        tarc = self.raw(rec, tarcs[0]) if tarcs else None
        pixflat = self.product(rec.get("pixflatfile"))
        illum = self.product(rec.get("illumflatfile"))
        ordrfil = self.product(rec.get("orderfile"))
        twcfits = self.product(rec.get("arcfits", thar=True, std=std, donotset=True))
        twcimg = self.product(rec.get("arcimgfits", thar=True, std=std, donotset=True))
        tobjname = f"{rec.get('tellname')} ({tfr})"
        telraw = self.raw(rec, telfile)
        if p.verbose:
            log.info("TELLURIC: %s, arc %s, pixflat %s, orders %s -> %s, %s", telraw, tarc, pixflat, ordrfil,
                     twcfits, twcimg)
        objstrfil = self.product(rec.get("objstrfile", std=std))
        outfil = self.product(rec.get("echextfile", std=std))
        return _TelSetup(itel, tfr, tarc, pixflat, illum, ordrfil, twcfits, twcimg, tobjname, telraw, objstrfil,
                         outfil)

    def _telluric_orders(self, t: _TelSetup):
        if t.ordrfil is None or not t.ordrfil.is_file():
            raise SkipExposure("Order mask not found.")
        return read_orders(t.ordrfil)

    def reduce_telluric(self, rec: FireRecord, itel: int, telfile: str) -> ExposureResult:
        p = self.prefs
        self._progress("wavelength calibration", 0.0)
        t = self._telluric_setup(rec, itel, telfile)
        tfr, tarc, pixflat, illum, twcimg = t.tfr, t.tarc, t.pixflat, t.illum, t.twcimg
        telraw, objstrfil, outfil = t.telraw, t.objstrfil, t.outfil
        res = ExposureResult(tfr, "telluric", "done", products={"arcimg": twcimg, "obj": objstrfil,
                                                               "final": _gz(outfil)})
        if objstrfil.is_file() and not p.clobber:
            log.info("fire_pipe: File %s already exists, /clobber not passed!  Skipping...", objstrfil)
            self.status(f"    ...done extracting telluric file {tfr} ({itel + 1}) (already extracted)")
            res.status, res.message = "exists", "already extracted"
            return res
        omask_fsr, slits = self._telluric_orders(t)
        tset = (slits.left, slits.right)

        self._telluric_arc(t, slits, omask_fsr)
        if not twcimg.is_file():
            raise SkipExposure(f"Telluric wavelength calibration image ({twcimg}) does not exist!  fire_arc FAILED!")
        waveimg = fits.getdata(twcimg).astype(np.float64)

        self._progress("slit tilts", 0.12)
        sci = self._proc(telraw, pixflat, illum, telluric=True)
        if tarc is None:
            # IDL: tilts from the science frame's wavelength-calibration frame (no /THAR)
            mode = self.wavecal_mode(rec)
            wc = self.raw(rec, rec.get("fitsfile", donotcalc=True)) if mode == "OH" else \
                self.raw(rec, rec.get("arcs")[-1])
            a = self._proc(wc, pixflat, illum, telluric=True).flux
            piximg = self._makescipix(a, slits, arc2=a)
        else:
            a = self._proc(tarc, pixflat, illum, telluric=True).flux    # always ThAr: the sky is too faint in ~1 s
            piximg = self._makescipix(a, slits, arc2=a, thar=True)
        self._progress("sky model", 0.25)
        skyimage = S.fire_skymodel(sci.flux, sci.ivar, piximg, tset, bkspace_creep=not p.fix_idl_bugs)
        if p.save_global_sky:
            res.products["gsky"] = _write_gz_image(outfil.parent / f"gsky{tfr}.fits", skyimage)
        self._progress("object finding", 0.45)
        found = FO.fire_findobj(sci.flux - skyimage, sci.ivar, 10.0 ** waveimg, tset, std=True,
                                box_rad=self.box_rad, archive_shift=self._archive_shift_findobj(),
                                last_order_xfrac_offset=p.last_order_xfrac_offset)
        if found is None:
            raise SkipExposure(f"fire_findobj failed for telluric {telfile}")
        self._progress("extraction", 0.5)
        kw = {}
        oprog = self._order_progress(0.5, 1.0)
        if oprog is not None:
            kw["order_progress"] = oprog
        ext = X.fire_echextobj(sci.flux, sci.ivar, sci.hdr, skyimage, piximg, 10.0 ** waveimg, tset, found.objstr,
                               std=True, helio_corr=True, helio_mode=p.helio_mode, archive_shift=p.archive_shift,
                               progress=self.cb.extract_progress, fix_idl_bugs=p.fix_idl_bugs,
                               plot=self.cb.extract_plot, **kw)
        X.write_obj(ext, objstrfil)
        res.products["final"] = X.write_final(ext, outfil)
        self.tellsdone.append(telfile)
        self.status(f"    ...done extracting telluric file {tfr} ({itel + 1})")
        return res

    def _telluric_arc(self, t: _TelSetup, slits, omask_fsr) -> None:
        """Wavelength solution of a telluric's arc (``TARCS[0]``) unless it exists (and no ``clobber``)
        or was built before a parallel fan-out (:attr:`prebuilt_arcs`)."""
        p = self.prefs
        tarc, twcimg = t.tarc, t.twcimg
        key = arc_key(twcimg)
        if key in self.prebuilt_arcs:
            if self.prebuilt_arcs[key]:
                raise SkipExposure(self.prebuilt_arcs[key])
            self.status("    ...done with telluric wavelength calibration (built before the parallel fan-out)")
        elif twcimg.is_file() and not p.clobber:
            self.status("    ...done with telluric wavelength calibration (already existed, /clobber not passed)")
        else:
            if tarc is None:
                raise SkipExposure("No arc matched to telluric calibrator!")
            if not os.path.isfile(tarc):
                raise SkipExposure("Matched arcfile does not exist!")
            lamp = str(fits.getheader(tarc).get("LAMP", "")).strip()
            if lamp in ("ThAr", "Ar"):
                job = C.ArcJob(fitnum(tarc), tarc, "ThAr")
            else:
                self.siren(f"Lamp not on for telluric wavelength calibration file ({tarc})!  Will attempt to use OH "
                           "lines.  Check your results!", logging.WARNING)
                job = C.ArcJob(fitnum(tarc), tarc, "OH")
            self._run_arc(job, slits, omask_fsr, twcimg, t.twcfits, t.tobjname)
            self.status("    ...done with telluric wavelength calibration")


@dataclass
class _SciSetup:
    scifil1: str
    scifil: str
    frame: str
    pixflat: Path | None
    illum: Path | None
    objname: str
    oh: bool
    wcfile: str
    wcfits: Path | None
    wcimg: Path
    omask_fsr: np.ndarray
    slits: object
    rec: FireRecord


@dataclass
class _TelSetup:
    itel: int
    tfr: str
    tarc: str | None
    pixflat: Path | None
    illum: Path | None
    ordrfil: Path | None
    twcfits: Path | None
    twcimg: Path | None
    tobjname: str
    telraw: str
    objstrfil: Path
    outfil: Path


def arc_key(path) -> str:
    """Key of a wavelength-solution product in :attr:`FirePipe.prebuilt_arcs` (resolved path)."""
    return "" if path is None else str(Path(path).resolve())


def prebuild_shared_arcs(pipe: FirePipe, records: Sequence[FireRecord]) -> dict[str, str | None]:
    """Build, once and in serial order, the wavelength solutions that several reductions of a
    parallel run would write (a ThAr ``ArcImg`` shared by science frames, a telluric arc
    ``TARCS[0]`` shared by several telluric frames), so that no two tasks write the same file.

    Each shared solution is built as the serial loop builds it for its first user (``clobber``
    or missing: ``fire_arc2`` [+ ``fire_thar_tweak`` with that first science frame]; otherwise
    the existing file is used). Solutions used by one reduction only (OH solutions of each
    science frame) are left to the frame's task. Returns ``{arc_key: None or error message}``
    for :attr:`FirePipe.prebuilt_arcs`. Runs on the coordinator; ``fire_get`` side effects go to
    the real records, as in a serial run.

    Deviation (documented in docs/RUNNING.md): with ``clobber`` the serial loop re-runs a shared
    ThAr solution for each science frame (``fire_thar_tweak`` with that frame; the file ends up
    with the last frame's tweak); here it is built once, tweaked with the first frame, which is
    what the serial loop does without ``clobber``.
    """
    users: dict[str, list] = {}
    for rec in records:
        try:
            s = pipe._science_setup(rec)
            users.setdefault(arc_key(s.wcimg), []).append(("science", s))
        except Exception as e:                       # noqa: BLE001 - the task reports it
            log.debug("prebuild: no science arc for %s (%s)", rec.fitsfile, e)
        tells = rec.get("tfiles")
        if not tells or (len(tells) == 1 and tells[0].strip().lower() == "unknown"):
            continue
        for itel, telfile in enumerate(tells):
            try:
                t = pipe._telluric_setup(rec, itel, telfile)
            except Exception as e:                   # noqa: BLE001
                log.debug("prebuild: no telluric arc for %s (%s)", telfile, e)
                continue
            if t.twcimg is None:
                continue
            lst = users.setdefault(arc_key(t.twcimg), [])
            if not any(k == "telluric" and u.telraw == t.telraw for k, u in lst):
                lst.append(("telluric", t))
    out: dict[str, str | None] = {}
    for key, lst in users.items():
        if len(lst) < 2 or not key:
            continue
        kind, u = lst[0]
        try:
            if kind == "science":
                pipe._science_arc(u)
                path = u.wcimg
            else:
                omask_fsr, slits = pipe._telluric_orders(u)
                pipe._telluric_arc(u, slits, omask_fsr)
                path = u.twcimg
            out[key] = None if Path(path).is_file() else \
                f"Wavelength calibration image ({path}) does not exist!  fire_arc FAILED!"
        except Exception as e:                       # noqa: BLE001 - every user of this arc skips
            if pipe.prefs.raise_errors and not isinstance(e, SkipExposure):
                raise
            out[key] = str(e) if isinstance(e, SkipExposure) else f"{type(e).__name__}: {e}"
            pipe.siren(f"fire_pipe: ERROR! shared wavelength solution {Path(key).name}: {out[key]}")
        log.info("fire_pipe: shared wavelength solution %s (%d users) %s", Path(key).name, len(lst),
                 "ready" if out[key] is None else "FAILED")
    return out


def _gz(path: Path) -> Path:
    return path if path.name.endswith(".gz") else path.with_name(path.name + ".gz")


def _write_gz_image(path: Path, img: np.ndarray) -> Path:
    import gzip
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(np.asarray(img, dtype=np.float32)).writeto(path, overwrite=True)
    gz = _gz(path)
    with open(path, "rb") as fi, gzip.open(gz, "wb") as fo:
        shutil.copyfileobj(fi, fo)
    path.unlink()
    return gz


def fire_pipe(fs: FireStruct, reduxdir: str | os.PathLike, targets: Sequence[str] | None = None,
              frames: Sequence[str | int] | None = None, rawdir: str | os.PathLike | None = None,
              prefs: PipelinePrefs | None = None, callbacks: PipelineCallbacks | None = None,
              fitsname: str | os.PathLike | None = None) -> PipelineResult:
    """Port of ``Utils/fire_pipe.pro``: reduce ``targets`` (default: all science objects) of ``fs``.

    ``fs`` is updated in place (IDL passes ``fire`` by reference). See :class:`FirePipe`.
    """
    return FirePipe(fs, reduxdir, rawdir=rawdir, prefs=prefs, callbacks=callbacks, fitsname=fitsname).run(
        targets=targets, frames=frames)


# ---------------------------------------------------------------------------
# calibrations needed by a run
# ---------------------------------------------------------------------------
@dataclass
class CalibNeed:
    orderfile: Path
    pixflatfile: Path | None
    illumflatfile: Path | None
    pixflats: list[str]
    illumflats: list[str]
    records: list[int]

    def missing(self, need_illum: bool = True) -> list[Path]:
        files = [self.orderfile, self.pixflatfile] + ([self.illumflatfile] if need_illum else [])
        return [f for f in files if f is not None and not f.is_file()]


def calibration_sets(pipe: FirePipe, indices: Sequence[int]) -> list[CalibNeed]:
    """Distinct (Orders, Pixflat, Illumflat) sets used by the given science records (resolved paths)."""
    out: dict[tuple, CalibNeed] = {}
    for i in indices:
        rec = pipe.fs[i]
        key = (pipe.product(rec.get("orderfile")), pipe.product(rec.get("pixflatfile")),
               pipe.product(rec.get("illumflatfile")))
        if key not in out:
            out[key] = CalibNeed(key[0], key[1], key[2], [pipe.raw(rec, f) for f in rec.get("flats")],
                                 [pipe.raw(rec, f) for f in rec.get("illums")], [])
        out[key].records.append(i)
    return list(out.values())


def ensure_calibrations(pipe: FirePipe, indices: Sequence[int], tilt_arc: str | None = None,
                        trace_flat: str | None = None, clobber: bool = False) -> list[C.CalibResult]:
    """Run :func:`calibrate.calibrate_night` (orders, tilts, flats) for calibration sets with missing products.

    The trace flat defaults to the frame number in the ``Orders_NNNN.fits`` name; the slit-tilt
    frame isn't recorded by IDL (punch list 12) and must be given (``tilt_arc``) when needed.
    Wavelength solutions are made by the pipeline itself, per exposure, as in ``fire_pipe``.
    """
    done = []
    for need in calibration_sets(pipe, indices):
        missing = need.missing(need_illum=pipe.prefs.apply_illumflat or pipe.prefs.apply_illumflat_telluric)
        if not missing and not clobber:
            continue
        tf = trace_flat
        if tf is None:
            n = need.orderfile.stem.split("_")[-1]
            if not n.isdigit():
                raise ValueError(f"cannot infer the trace flat from {need.orderfile.name}; pass trace_flat")
            tf = f"fire_{int(n):04d}.fits"
        if tilt_arc is None:
            raise ValueError("calibrations missing (" + ", ".join(str(m) for m in missing) + "): the slit-tilt arc "
                             "frame (tilt_arc / --tilt-arc) is required")
        rawdir = pipe.rawdir or Path(os.path.dirname(need.pixflats[0]) if need.pixflats else ".")
        log.info("calibrate: building %s with trace flat %s and tilt arc %s", ", ".join(str(m) for m in missing),
                 tf, tilt_arc)
        res = C.calibrate_night(pipe.fs, rawdir, pipe.reduxdir, tf, tilt_arc, pixflats=need.pixflats,
                                illumflats=need.illumflats, steps=("trace", "tilts", "flats"),
                                archive_shift=pipe.prefs.archive_shift, tweak_level=pipe.prefs.tweak_level,
                                oh_from_struct=pipe.prefs.oh_from_struct, orderfile=need.orderfile,
                                min_time_for_oh=pipe.prefs.min_time_for_oh,
                                row_cuts=pipe.prefs.row_cuts,
                                fix_idl_bugs=pipe.prefs.fix_idl_bugs)
        for made, want in ((res.pixflatfile, need.pixflatfile), (res.illumflatfile, need.illumflatfile)):
            if made is not None and want is not None and Path(made).resolve() != Path(want).resolve():
                log.warning("calibrate: %s written, but the FireStruct names %s; copying", made, want)
                Path(want).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(made, want)
        done.append(res)
    return done


__all__ = ["PipelinePrefs", "PipelineCallbacks", "PipelineResult", "ExposureResult", "SkipExposure", "FirePipe",
           "fire_pipe", "select_frames", "science_targets", "match_skies", "skies_all_set", "calibration_sets",
           "ensure_calibrations"]
