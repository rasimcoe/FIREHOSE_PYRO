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
| 7 | GUI (**done**) | click-through on the test night | low | 2 h |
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

## Status and findings (2026-11-28)

* **Stage 1 (slit tracing) done:** `longslit/slits.py`. Test night: one slit, left edge x ≈ 955,
  right edge x ≈ 1196 (241 px), nearly straight; the 1.7 V and 2.1 V flats agree to ~1 px.
  LD images are the raw frame layout (IDL `reverse(transpose(.))` undoes `fire_proc`'s rotation).
  IDL's `cmask EQ 0` test is applied with a tolerance (the sharpness kernel sums to 0 only up to
  rounding; an exact test zeroes the whole image).
* **Stage 2 (arc solution) done:** `longslit/wavecal.py`, archived arc converted to
  `data/longslit/near_fed6.fits`. Arcs 0015/0022/0027: shift +41 px and stretch 0.992 relative to the
  archive (cross-correlation 0.41–0.43, below IDL's 0.6 "good" threshold; IDL then uses the best
  correlation, as here), 34–36 lines, rms 2.5–3.1 Å, the three arcs agree to a few Å over most of the
  detector. Wavelength runs from ~8000 Å at row 0 to ~27000 Å at row 2047 (**blue at low rows**);
  the lines cover rows 122–1955 (8265–24365 Å), so the solution is extrapolated outside that.
  Tilt ≈ 10 px across the slit, traced on 22–25 lines. Line FWHM ≈ 7.5–8 px.
* **Finding: IDL LD wavelengths are always interactive.** `fire_waveimg_ld` hard-codes
  `/ARC_INTER`, so every IDL solution went through `x_identify` (the "Arc interaction" preference is
  never passed). The port fits the reidentified lines automatically (same seed, archived fit
  settings) by default. **Interactive tool done (owner request 2026-11-28):** `gui/arc_identify.py`,
  a Qt port of `x_identify` with the same case-sensitive keys (m/M mark, d/D delete, F fit, L auto-ID
  more, f flip, l/r/b/t limits, s region, z zoom, [ ] pan, W reset, q done), the `x1dfit` fit as a
  residual panel (click a point to reject/restore it), and function/order/rejection fields; plugged
  in with `fire_wavesolve_ld(identify=identify_callback())`. Not ported: IDL's `A` key (template
  auto-ID from a typed dispersion) and the template "shift/stretch" match controls. It will be
  reached from "Solve Arc" when the LD window is built (Preferences ▸ Arc interaction ▸ "User
  Reidentify", which IDL never wired).
* **Correction (2026-11-28): the IDL flat blend is the right way round.** Reading the code suggested
  the "blue" flat went above `splitrow`; evaluating it shows IDL's circular FFT convolution flips the
  step: blue weight 1 below row ~850, 0.5 at `splitrow` (1150 ≈ 12,400 Å), 0 from row 1450. Owner
  decision: the blue flat is whichever set is brighter at the low rows (swapped with a warning if
  entered the other way round); on the test night that is 2.1 V.
* **Stage 3 (pixel flat) done:** `longslit/flat.py` (`fire_superflat_ld`, `fire_superflat_work`,
  `long_flatfield_specillum`). Test night (blue 0001–0007 at 2.1 V, red 0008–0014 at 1.7 V): pixel
  flat median 1.000 in the slit, robust scatter 1.2% (3.6% in rows 0–300 where the lamps are faint,
  0.8% in rows 900–1800); reproducing IDL gives 2.5% (9% in rows 0–300). Two IDL bugs fixed by
  default: (a) only the first flat of each lamp was used (the combine tested an undefined variable);
  (g) `long_flatfield_specillum` multiplied the spectral model in input order by arrays in
  wavelength-sorted order. No illumination correction is applied on this night (slit profile flat
  to < 3%). Runtime 3.4 s (was ≈ 5 min before the 2026-11-28 vectorisation).
* **Stage 4 (object finding + global sky) done:** `longslit/findobj.py` (`fire_findobj_ld`) and
  `longslit/crreject.py` (idlutils `psf_reject_cr`); `long_objfind` and `long_skysub` are the echelle
  ports. Test night, 0016–0021: the object is found in every frame at slit fraction 0.346 (A, x ≈ 1039)
  or 0.670 (B, x ≈ 1117) in the pattern ABBAAB, FWHM 4.5–5.0 px; ~2 s per frame. Fixed IDL bugs:
  **(h) the pixel flat was applied rotated by 90°** (`fire_superflat_work` writes it in LD orientation,
  `fire_proc` divides it in its own rotated orientation; no error because both are 2048×2048), so IDL
  LD reductions were in effect not flat-fielded except for a misregistered square; (c) the A−B
  variance now includes the sky frame; (e) several objects no longer stop the reduction (brightest
  kept).
* **Noise model (owner, later):** A−B residuals away from the traces have scatter 1.54× the noise
  model at rows 0–500 (sky ~34 e⁻), 1.1× at rows 1000–1500, 1.4× at the bright thermal end. The
  faint-sky excess implies an effective read noise of ~14 e⁻ vs the 8 e⁻ that `fire_oscan`'s SUTR
  formula gives (NRAMP 13); IDL used the same formula. `psf_reject_cr` flags ~21–25k pixels per
  frame with the sky model, half outside the slit and only ~1.6k with A−B: mostly static hot pixels
  not in the bad-pixel mask, which is the right outcome. The FIRE headers carry `ENOISE = 15.00`,
  which the extraction step (`fire_rdnoiseimg`) uses and which matches the measured ~14 e⁻.
* **Stage 5 (local sky + extraction) done:** `longslit/extract.py` (`fire_extract_ld`, xidl
  `long_extract_optimal` with optimal and boxcar parts); the local sky is the echelle
  `fire_localskysub` with `lowredux=True` (LowRedux `long_localskysub`: sky polynomial order 3/2/1,
  `long_gprofile`, mask width from the measured FWHM, no aperture mask; read noise = `ENOISE`),
  `fire_gprofile(lowredux=True)` for `long_gprofile`. Outputs: Final (rewritten), `Object/ObjStr_####`,
  SpeX-format `Object/Spec_####` (µm, flux, sigma). Test night: 11–14 s per frame; S/N per pixel
  J ≈ 16–20, H ≈ 8–13, K ≈ 4–8; optimal/boxcar(r = 7 px) = 1.06–1.19; A−B (0016−0017) consistent
  with the sky-model extraction; frame-to-frame flux ratios 0.88–1.09 (seeing/slit losses). Only the
  "Optimal Weighting" style is ported (the two boxcar styles use `x_extobjbox`). The profile FWHM
  after the local-sky iterations (7–9 px) agrees with a direct Gaussian fit to the sky-subtracted
  object (7.5–8.5 px); `long_objfind`'s first estimate (4.5–5 px) is low, and the extraction refines it.
* **Telluric + combine done (2026-11-28):** `longslit/telluric.py` ports `Spextool/pro/fire_xtellcor_ld.pro`
  (A. Burgasser's 2011 FIRE-LD xtellcor: Gaussian kernel of a user FWHM, default 0.012 µm, optional
  `v sin i` via `add_rotation`, no H I deconvolution; then the shared `xscalelines`/`telluric`/shift/write
  code); `longslit/combine.py` ports `fire_coadd_ld` with xidl `long_combspec`'s resampling branch
  (added to the shared `fire_long_combspec`; the echelle path is unchanged, golden combine passes).
  Bug fixed by default: **(i) IDL never divided by the exposure time**, so prism spectra corrected with
  a short standard came out `EXPTIME_sci/EXPTIME_std` (126.8× here) too bright. Port additions: B/V of
  the standard from the packaged catalog (HD16636: B 10.18, V 10.13). Deviations: median scaling and no
  cross-correlation shift in the combine (IDL: polynomial ratio + shift). Test night: standards
  0023/0024/0026 (arc 0027) and the six science frames combined; corrected 2026nur S/N ≈ 57 / 44 / 27 / 18
  at 0.95–1.1 / 1.15–1.3 / 1.5–1.75 / 2.05–2.3 µm.
* **Open: profile fit collapses on standard 0024** (bright, B position): the first B-spline model of the
  normalised profile in `fire_gprofile`/`long_gprofile` comes out ~0, the FWHM collapses to 0.3 px
  and the optimal flux to 11% of the boxcar, although the global sky, trace, 1-D flux and masks are
  fine (the real FWHM is ~8 px, as for 0023/0026). Not caused by the solver speedup (same with the old
  loops), nor by cosmic-ray masking, nor specific to the LowRedux variant. The combine down-weights it
  (scale factor 4.2), but the standard should be rerun once fixed. To investigate next; a guard (fall
  back to a Gaussian profile when the fitted FWHM is far below the object-finding FWHM) is a candidate.
* **Speed (shared with echelle):** the B-spline least squares (`bspline_workit`) built its band matrix
  with `bw(bw+1)/2` weighted histograms over all pixels and solved it with a Python Cholesky loop;
  now one small matrix product per breakpoint interval and LAPACK `pbtrf`/`pbtrs` (same sums, different
  order of addition; regression test against the old loops). LD extraction 120 s → 10 s per frame;
  echelle golden extraction/sky tests unchanged.
* **GUI done:** `gui/ld_window.py` (`firehose-ld [--raw DIR] [--redux DIR] [--display ds9|none]`), with
  the IDL layout: the seven file fields with Browse, the buttons Trace Slit / Solve Arc / Make Flat /
  Find Object / Extract, File ▸ Quit, Options ▸ Preferences (the IDL rows plus an "Advanced" box: fix IDL
  bugs, flat wavelength cut, wavelength order and extrapolation, telluric FWHM and v sin i), Help ▸ About and
  Help with Sections. Additions: a "Post-processing" box with Combine (choose `Final/F_*` files) and
  Telluric (standard + object spectra, B/V filled from the catalog by the header `OBJECT`), a log console,
  and a status bar with Cancel; steps run on a worker thread. Interactive hooks: "User Reidentify" opens the
  arc line-ID window; "User Inspect" shows the pixel flat in ds9 (0.9–1.1); "Inspect Results" shows the
  sky-subtracted frame with the trace; Extract opens the spectrum viewer. The science is in the headless
  driver `longslit/pipeline.py` (one function per button, IDL file names). Not yet: "User Specify" /
  "User Initial Guess" (ds9 clicks; they fall back to "Inspect Results") and the two boxcar styles.
  Click-through of the whole test night with the window (offscreen): products identical to the scripted run.
* **Speed (2026-11-28):** Make Flat 333 s → 3.4 s, bit-identical pixel flat: `djs_avsigclip` (unmasked,
  shared with echelle tilts/object finding) is vectorised over pixels (same float32 steps; the per-pixel
  loop is kept as a test reference), and the Gaussian smoothing in `long_flatfield_specillum` is an
  edge-padded FFT convolution instead of an `nmed × nkernel` index matrix.
* **Open (deferred to after user testing, owner 2026-11-28): two-row pattern in H/K.** Error bars match
  the scatter between same-nod exposures to 10–20%, and J-band S/N (55 vs IDL 31) is real. In H and K a
  fixed pattern with a period of two detector rows, identical in same-nod exposures, present in the
  sky-subtracted 2-D frames and not removed by A−B, adds ~15% (H) / ~30% (K) of the object flux per pixel
  that σ does not include (scripts `noise_check*.py` in the working area). The owner thinks it may be a
  red herring; the leading candidate for the K-band shape difference is the flat field (1.0 above 2.0 µm
  here, vs IDL's flat, applied rotated). Documented as a known issue in `docs/LONGSLIT.md`.
* The default line list of `fire_wstruct_ld` (`NeNeAr_fire.lst`) is not in the legacy repo; the
  GUI always passes `NeAr_fire2.lst`, and in any case `fire_reidentify` replaces the list with the
  archived lines (`restore`).

## 8. Open questions for the owner

1. **IDL reduction of the test night** (asked of the user): needed for golden tests.
2. **Flat blend direction and `splitrow = 1150`:** IDL applies the "blue" flat above row 1150, which
   is the red half (see Status). Which lamp (2.1 V or 1.7 V) should cover the blue (low) rows, and is
   1150 (≈ 12,400 Å) the right transition?
3. **Fluxing/co-adding:** `fire_sensfunc_ld`, `fire_fluxcal_ld`, `fire_coadd_ld` exist but were never
   wired. Include them with the telluric step, or later?
4. **Nodded pairs:** keep the manual "Sky" field as in IDL (the GUI stays as it was); automatic A/B
   pairing could come with batch mode.
