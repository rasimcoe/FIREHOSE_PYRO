# Punch-list triage (2026-11-27)

Groups the 57 items + F1–F5 of `PUNCHLIST.md` by the kind of attention they need, in the
recommended order. Numbers refer to `PUNCHLIST.md`. `--idl2019` keeps reproducing the 2019
products whatever the new defaults are, so the golden tests stay valid.

## 1. Close: informational or already resolved (no owner time)
4 (divideflat verified), 17 (night 1–2 illumflats, local IDL tweaks), 18 (OH/ThAr, resolved),
21 (dead 2D arc chain, not needed), 32 (niters quirk), 39 (pySpextool plan, done), 43 (P083+11
re-corrected in May 2019), 44 + 54c (ds9 tested; `file` command), 50 + 53c (kernel choices now
recorded), 12 (record tilt frame in header: just do it), 6 (adaptive edges work; no other
hard-coded positions found).

## 2. Quick decisions: IDL bugs with a fix already behind a flag
Recommendation: **fix all by default**; `--idl2019` keeps the bugs.
**Done 2026-11-27** (owner decision; branch `punchlist-defaults`): 9, 10, 19, 24, 28, 40, 47, 48, 49b/c, 52
fixed by default; group 3 items 5 (archive shift `auto`) and 14 (tweak 0.8) set as defaults.
| # | Bug | Effect of fixing |
|---|---|---|
| 9 | `long_wpix2image` drops cubic tilt terms | tilt maps change slightly; re-check sky residuals |
| 10 | stale `ncoeff` → 3×2 tilt surface | same as 9 (do together) |
| 19 | −999 in order-11 template-shift median | tiny wavelength shift change |
| 24 | breakpoint spacing creeps 1.0→1.01 | ~0.03σ in sky model |
| 28 | extraction: order-11 FWHM reset, boxcar weights, ext 7, mask length | faint-object order 11 fixed |
| 40 | overlap σ overestimated √2 in combine | correct errors in overlaps |
| 47 | stdcombine mask inverted | ~4% of A0V pixels |
| 48 | allshift ignores its windows | matches pySpextool |
| 49b,c | SKY re-multiplied on every telluric re-run; SHIFTnn mislabelled | re-runs safe |
| 52 | mirror-order line-scale curve | only matters with per-order scales |
| 2, 27, 55 | already fixed (flat region, helio, aperture xprof) | confirm |

## 3. Quick decisions: canonical defaults (moving away from the 2019 IDL)
**Done 2026-11-27**: decisions recorded at the end of `PUNCHLIST.md` ("Owner decisions").
| # | Setting | Recommendation |
|---|---|---|
| 5 | archive shift 34 → `auto` (measured, 44 + drift) | **auto** (34 is wrong for 2019-era data) |
| 14 | edge-tweak threshold 0.9 vs 0.8 | 0.8 (code comment says 80%; 2019 used it) |
| 22 | order-11 position = order 12 + 0.05 | owner: was this a deliberate fix? |
| 33 | illumination flat on science frames? | owner (2019: tellurics only) |
| 36 | write global-sky product `gsky####` | on (cheap, useful for diagnosis) |
| 13 | tracing options (a) ignore failed edges, (b) auto row cuts | (b) on; (a) off |
| 30 | apertures 10 px science / 20 px standards | confirm |
| 37 | headless sky matching; `USE` flag ignored | honour `USE` |
| 45, 56a | GUI: port options in Preferences? viewer opens after Combine | add a Preferences section; keep viewer |
| 53a,b, 54a,b | telluric Quick / Done-without-Write; own ds9 left open | keep as is |
| 3 | license | owner (MIT is in the repo) |

## 4. Owner research (instrument knowledge)
1 (gain 1.2 vs 1.34 — affects S/N by 12%), 57 (night-1 order-23 dome-flat profile),
5 (which epoch used archive shift 34), 51 (5 km/s H I line RV difference vs pySpextool),
56b (FIRE wavelengths vacuum?).

## 5. Fixes that affect day-to-day use (do next)
- **15 + 7: re-running Make Flat tweaks the already-tweaked Orders file** (edges creep inward
  each run). Write the tweaked edges to a separate product, or always tweak from `OStr`.
- F1 live extraction plots; F5 prevent sleep during reductions.
- 38 / F2 performance: parallel frames (process pool first, Slurm array / Ray later).

## 6. Science/robustness improvements (schedule after 2–5)
16 scattered-light fit robustness; 20 wavelength-fit stability (orders 11, 14, 27–29);
8 + 31 tilts in order 11 and a few OH orders; 25 sky-fit object mask; 34 + 35 faint-object
FWHM and the profile/default-FWHM knife edge; 41 `medflux` hack; 42 per-order rescaling and
one `snr_array` per target; 26 separate-sky OH correction; 23 + 29 tighter validation;
11 private numerics vs PypeIt; 46 GUI deviations review; 56c debug check plots.

## 7. Features
F3 live telluric tree (after F2), F4 model-atmosphere telluric correction.
