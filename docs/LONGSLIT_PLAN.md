# Port plan: FIRE low-dispersion (prism) mode

Phase 7 of `docs/MODERNIZATION_PLAN.md`. Written 2026-11-28 from a reading of the IDL code
(legacy repo `rasimcoe/FIREHOSE` at `650b720`: `firehose_ld.pro` and `LowDispersion/`) and of
PypeIt 3.0's `magellan_fire_long`. Test data: `~/DATA/FIRE/prism_test/Raw` (read only).

## Summary

* **The IDL LD mode is small and simple.** A five-button GUI (Trace Slit, Solve Arc, Make Flat,
  Find Object, Extract) works on one science frame at a time, typed in by the user. The science
  code is about 3,000 lines, mostly thin FIRE wrappers around XIDL's LowRedux (`long_*`)
  routines. The rest of `LowDispersion/` is the display tool `xatv_xy` (6.5k lines, replaced by
  ds9), the line-ID tool `x_identify` (1.4k lines) and unwired or leftover code.
* **About half of the LowRedux callees are already ported** for echelle (B-splines, `long_objfind`,
  `long_skysub`, `long_skyoptimal`, `long_wpix2image`, `long_extract_optimal`, `extract_boxcar`,
  `trace_*`, `djs_*`, `fire_proc`). The new numerical work is slit tracing (`long_slitmask`), the
  flat (`long_superflat`), arc reidentification (`long_reidentify` with an archived arc), the LD
  local sky subtraction and the boxcar `x_extobjbox`.
* **IDL LD has no telluric correction or fluxing in the GUI.** Extraction writes a SpeX-format
  `Spec_####.fits` for the user to feed to Spextool's `xtellcor` by hand. The port already has a
  faithful `xtellcor`, so it can offer telluric correction inside FIREHOSE: a real improvement.
* **Estimate:** about the same size as Phase 3 (echelle science) plus a small GUI: roughly
  10–20 owner hours, as in the modernization plan, most of it reviewing spectra.
* **Biggest risk: validation.** There is no IDL reduction of the test night yet (requested from the
  user who sent the data). Without it, stages can only be checked for self-consistency and against
  PypeIt's own reduction of the night.

## 1. How the IDL LD mode works

### The GUI (`firehose_ld.pro`, 634 lines)

The window has text fields for Raw and Redux directories, Object file, Sky file (optional),
Arc file, Blue flat file(s) and Red flat file(s), then five buttons. Preferences (`firehose_ld_setprefs`):
arc interaction (Fully Automated / User Reidentify), flat interaction (Automated / User Inspect)
and the **red/blue transition row** (`splitrow`, default 1150), object finding (Automated / Inspect /
User Specify / User Initial Guess), extraction (Optimal / Boxcar with local sky / Boxcar without),
Clobber. Menus: File ▸ Quit, Options ▸ Preferences, Help (help texts mostly empty).

| Button | Calls | Writes |
|---|---|---|
| Trace Slit (`do_trace`, l.152) | `fire_slitmask` on the first red flat (`minslit=50, nmed=5, y1=500, y2=2000, nfind=1`), then shows it in `xatv` | `Flat/Slit_####.fits` (slit mask image + `tset_slits` traceset) |
| Solve Arc (`do_arc`, l.218) | `fire_wavesolve_ld` with `linelist='NeAr_fire2.lst'`, `/chk` | `Arcs/ArcImg_####.fits` (wavelength image, `pixset` tilts, `fwhmset`) + `.ps` QA |
| Make Flat (`do_flat`, l.171) | `fire_superflat_ld` (blue + red flats, `splitrow`) → `fire_superflat_work` | `Flat/PixFlat_####.fits`; also `flat_composite.fits` in the current directory |
| Find Object (`do_findobj`, l.246) | `fire_findobj_ld` (`/nohelio /trcchk /noshift`, optional `skyframe`, `interactive`) | `Final/F_####.fits.gz`: sci, ivar, sky, 0, 0, object structure |
| Extract (`do_extract`, l.319) | `fire_extract_ld` (`/nohelio /chk /trcchk /noshift /nozap`, `islit=1`, boxcar/nolocal from prefs) | rewrites `Final/F_####.fits.gz` (sci, model ivar, sky, object model, mask, extraction structure); `Object/ObjStr_####.fits`; `Object/Spec_####.fits` (SpeX format: λ in µm, flux, σ) |

### The science routines

* **`fire_slitmask`** (701 lines; a FIRE copy of LowRedux `long_slitmask` by D. Schlegel): edge
  detection on the flat, `trace_crude`/`trace_fweight`, a traceset per edge.
* **`fire_superflat_ld`** (78) blends the blue and red dome flats with a smooth weight that switches
  from blue to red at `splitrow` (Gaussian-smoothed step, σ = 100 rows), then calls
  **`fire_superflat_work`** (364; FIRE copy of `long_superflat`: spectral B-spline of the flat
  along `piximg`, slit illumination, pixel flat).
* **`fire_wavesolve_ld`** (100): `fire_proc` the arc → **`fire_waveimg_ld`** (186: extract the arc
  along the slit centre, `x_arclist`, then `fire_reidentify` against the archived arc
  `near_fed6.sav`, or `long_autoid`) → `long_wavepix` (tilts from arc lines) → `long_wpix2image`.
  Parameters from **`fire_wstruct_ld`** (706, a copy of `long_wstruct`): the FIRE branch (l.680)
  uses Chebyshev order 6, reidentification against `near_fed6.sav`, `NeNeAr_fire.lst` (the GUI
  overrides with `NeAr_fire2.lst`), `pkwdth` 12, `toler` 4, `mxshift` 50.
* **`fire_findobj_ld`** (437): `fire_proc` (with pixel flat) → optional sky frame → `long_objfind`
  (first pass) → global sky `long_skysub` (or the sky frame) → optional ds9-style clicks
  (`xatv_xy`) → CR rejection `psf_reject_cr` → `long_objfind` on the sky-subtracted frame → global
  sky again.
* **`fire_extract_ld`** (354): either boxcar without local sky (`x_extobjbox` onto a log grid
  8200–25000 Å, 2048 px) or **`fire_localskysub_ld`** (500; FIRE copy of `long_localskysub`:
  local sky + optimal or boxcar extraction), then `long_helio` (off from the GUI), and the
  SpeX-format file for `xtellcor`.
* **`fire_rdnoiseimg`** (137): read-noise image (a copy of `long_rdnoiseimg`).

`long_reduce_params` (XIDL) has no FIRE/Baade branch, so the LD code runs with LowRedux's
"unknown telescope" defaults: `box_rad` 7, B-spline spacing `bsp` 0.7, `NOSHIFT`, no sky-line
tracing.

### Not wired into the GUI (dead or stand-alone)

`fire_ld_reduce.pro` / `ld_reduce.pro` (two versions of the same scripted driver),
`fire_reduce_work.pro`, `fire_sensfunc_ld` and `fire_fluxcal_ld` (LowRedux-style flux calibration),
`fire_coadd_ld` (co-add), `fire_combspec_ld`, `fire_xtell`, `fire_calibstd_ld`, `fire_flux_ld`
(6–14-line stubs), `fire_fndoh` (OH finder), `x_identify` (interactive line ID, used only by the
"User Reidentify" path). Leftover files: `temp*-fire_0033.fits`, `slittest.fits`, `test.ps`,
`grb.ps`, `arc1d.ps`, `NeNeAr.ps`, `wave.ps`, `pixflat.fits`, `wave.fits`.

## 2. External callees and their status in the port

| Routine (source) | Port status |
|---|---|
| `fire_proc`, `djs_avsigclip`, `djs_iterstat`, `djs_median`, `trace_crude`, `trace_fweight`, `traceset2xy`/`xy2traceset`, `bspline_iterfit`/`bspline_bkpts`, `x_centspln`, `x_calcfit` | done (echelle) |
| `long_objfind`, `long_skysub`, `long_skyoptimal`, `long_skybkpts`, `long_find_nminima`, `long_slits2x`, `long_slits2mask`, `long_wpix2image`, `long_extract_optimal`, `extract_boxcar`, `long_gprofile` | done (echelle; check the LowRedux vs FIRE-echelle variants) |
| `long_wavepix`, `long_rdnoiseimg`, `long_autoid`, `x_arclist` | partial (echelle versions) |
| `heliocentric` / `long_helio` | astropy (echelle) |
| `psf_reject_cr` (idlutils) | not ported; PypeIt's `lacosmic` is already in `pypeit_adapter.py` |
| `long_slitmask` (`fire_slitmask`) | new |
| `long_superflat` (`fire_superflat_work`), `long_slitillum`, `long_flatfield_specillum` | new |
| `long_reidentify` (`fire_reidentify`), `long_arc_fwhm`, `long_witerfit`, `long_waveqa` | new |
| `long_localskysub` (`fire_localskysub_ld`) | new (close to the echelle `fire_localskysub` port) |
| `x_extobjbox` | new (the echelle has `x_extobjopt`/`f_extobjbox`) |
| `long_xcorr_slits`, `long_flexure` | only behind options the GUI turns off; port later if needed |
| `xatv`, `xatv_xy` | ds9 via XPA (echelle display layer), click-to-place apertures as in the echelle aperture tool |
| `x_identify` | Qt line-ID tool (only for "User Reidentify"; can come last) |
| `x_splot` | the existing Qt spectrum viewer |

## 3. Proposed Python layout

```
src/firehose_pyro/longslit/
    __init__.py
    slits.py        fire_slitmask (long_slitmask)            -> Flat/Slit_####.fits
    flat.py         fire_superflat_ld + fire_superflat_work  -> Flat/PixFlat_####.fits
    wavecal.py      fire_wavesolve_ld, fire_waveimg_ld, fire_reidentify, fire_wstruct_ld
    findobj.py      fire_findobj_ld (+ fire_obj_create)
    localsky.py     fire_localskysub_ld (long_localskysub)
    extract.py      fire_extract_ld, x_extobjbox, SpeX-format writer
    pipeline.py     headless driver: one frame (IDL behaviour) or a list of frames
src/firehose_pyro/gui/ld_window.py   firehose_ld GUI (same layout and labels)
src/firehose_pyro/data/longslit/     converted line lists + archived arc (MANIFEST.json entries)
tests/test_longslit_*.py              synthetic unit tests; golden tests when IDL data exist
```

Reused as is: `echelle/proc.py` (frame processing; the header gain, 3.8 e⁻/DN for these frames,
is used directly), the B-spline / trace / object-finding numerics, `telluric/` (xtellcor on a
one-"order" spectrum), the ds9 layer, the spectrum viewer, the job runner and the sleep guard.

Data files to convert with `scripts/convert_idl_assets.py`: `NeAr_fire2.lst`, `NeNeAr_fire.lst`
(and the other `.lst`/`.dat` line lists), `near_fed6.sav` (archived arc for reidentification),
`LD_initguess.fits`, `NeNeAr_archive_fit.fits`, the OH files if OH calibration is kept.

## 4. GUI

A separate window, `firehose-ld` (and File ▸ Low dispersion… from the main GUI), with the IDL
layout: the seven file fields with Browse buttons, the five buttons, Options ▸ Preferences with the
same rows. Native style and ds9 display, as in the echelle GUI. Possible additions (owner's
choice, question 4): a frame table that reads the night's headers (FIRE labels all LD frames by
`OBJECT`, e.g. `Domeflat_2.1`, `NeNeAr`; the `EXPTYPE` header says "FluxStd" for the dome flats),
batch reduction of all science frames, and a Telluric button.

## 5. Stages, validation and effort

Owner time is hands-on review; agent time is not shown (it is the bulk). With an IDL reduction,
each stage gets a golden regression test like echelle (inputs from the IDL products, outputs
compared at agreed tolerances). Without one, each stage gets synthetic unit tests, physical checks
and a comparison with PypeIt.

| # | Stage | Check (with IDL redux / without) | Risk | Owner |
|---|---|---|---|---|
| 1 | Slit tracing | edges < 0.05 px / edges vs PypeIt `EdgeTraceSet`, visual in ds9 | low | 0.5 h |
| 2 | Arc solution + tilts | wavelength image vs IDL (< 0.1× IDL RMS) / line residuals, sky-line positions in the science frames, PypeIt `full_template` solution | **medium**: reidentification against an archived arc is fragile at R≈300, and the prism dispersion is very non-linear | 2–3 h |
| 3 | Flat (blue/red blend) | pixel flat vs IDL / flat-fielded flat is flat; illumination profile | low–medium (IDL bug a) | 1 h |
| 4 | Object finding + global sky | traces < 0.1 px / residuals in sky-subtracted frames | low | 1 h |
| 5 | Local sky + extraction | extracted flux within 1% / A vs B consistency, S/N vs noise model, PypeIt extraction | medium | 2 h |
| 6 | Telluric correction (new for LD) | the echelle xtellcor port on a single order; compare with Spextool run by hand | medium (resolution kernel at R≈300) | 2–3 h |
| 7 | GUI | click-through on the test night | low | 2 h |
| 8 | Combine / flux (optional) | coadd of the 6 science frames | low | 1 h |

Total owner time ≈ 12–15 h, in line with the plan's 10–20 h.

**PypeIt as a cross-check.** PypeIt supports this mode as `magellan_fire_long` ("long-slit /
high-throughput", gain 3.8, read noise 6 e⁻, 0.15″/px). Its wavelength calibration uses
`full_template` with an archived template (`magellan_fire_long.fits`, downloaded on first use) and
MOSFIRE Ar/Ne line lists; edges, tilts, global and local sky, optimal extraction and IR
sensitivity functions are its standard longslit code. How well it does on FIRE prism data is
unknown (we found no FIRE-prism test reductions in the package). Running PypeIt's full reduction
on the test night is cheap (one command, a separate output directory) and gives an independent
spectrum to compare against at every stage. Its primitives could also replace some of the "new"
rows above if their results agree with IDL, but the project rule is to match IDL first.

## 6. IDL quirks found while reading (fix behind `fix_idl_bugs`, as for echelle)

* **(a) Flats are not combined.** `fire_superflat_ld` tests `size(imgarr)`, an undefined variable,
  so the `djs_avsigclip` combine never runs. With several flats per lamp the blend
  `wimg*blueflat` mixes a 2-D weight with a 3-D stack; IDL truncates to the smaller array, so in
  effect only the first blue and first red flat are used (to confirm on data). The composite is also
  written to `flat_composite.fits` in the current directory.
* **(b) No illumination correction.** The GUI passes `illumflatfile`, which is never defined, so
  `slit_illum = 1` everywhere.
* **(c) Sky-frame (A−B) variance.** With a sky frame, `fire_findobj_ld` subtracts it but keeps the
  science frame's variance only (noise underestimated by ~√2); `skyiivar` is a typo, unused.
* **(d)** File lists are split with `strsplit(..., 's')+'s'` ("kludge"), which relies on names ending
  in `.fits`.
* **(e)** More than one object on the slit stops IDL (`if n_elements(objstruct) GT 1 then stop`).
* **(f)** Parameters fall back to LowRedux's "unknown telescope" defaults (no FIRE branch in
  `long_reduce_params`).

## 7. Owner decisions (2026-11-28)

* **Flat lamps:** 1.7 and 2.1 are lamp voltages; 2.1 V is hotter, the owner's guess is that it is the
  "blue" flat, to be checked. Test-night levels (median of 3 frames, illuminated pixels): 2.1 V is
  2–4× brighter in every row band (rows 0–400: 143 vs 36 DN; rows 1500–1800: 7169 vs 3268 DN) and
  neither setting comes near saturation (peaks below 10,000 DN). The 2.1/1.7 ratio is largest at
  low rows, which for a hotter lamp suggests the shorter wavelengths are there, while IDL applies
  the "blue" flat at rows above `splitrow`. Settle with the wavelength solution (stage 2) before
  building the flat.
* **IDL quirks (a)–(c): fix by default**, reproducible as for echelle.
* **GUI: keep the IDL windows as they were**; batch reduction as a later option.
* **Telluric correction inside FIREHOSE for LD: yes** (the ported xtellcor).
* **Frame 0025** was left out on purpose.
* **Wavelengths from the arc lamps** (as IDL); add a check against OH sky lines in the science
  frames for consistency and time-dependent offsets (flexure).

## 8. Open questions for the owner

1. **IDL reduction of the test night** (asked of the user): needed for golden tests.
2. **`splitrow = 1150`:** still the right blue/red transition row? (Check with the wavelength solution.)
3. **Fluxing/co-adding:** `fire_sensfunc_ld`, `fire_fluxcal_ld`, `fire_coadd_ld` exist but were never
   wired. Include them with the telluric step, or later?
4. **Nodded pairs:** keep the manual "Sky" field as in IDL (the GUI stays as it was); automatic A/B
   pairing could come with batch mode.
