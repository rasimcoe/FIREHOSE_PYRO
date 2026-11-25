# FIREHOSE_PYRO: Modernization Plan

*Based on a scan of `github.com/rasimcoe/FIREHOSE` @ `650b720` (cloned to `./FIREHOSE`). 2026-11-24.*

## Goals

1. Port the whole pipeline from IDL to Python, echelle first and longslit (prism) second. Rebuild the GUIs in PyQt6 (native widget style) with the same layout, tabs, menus, hot keys and workflow. New repo: `FIREHOSE_PYRO`.
2. Remove the dependencies on idlutils, xidl, the GSFC astrolib, the Coyote library and Spextool. In particular, remove the 32-bit C shared libraries that idlutils/xidl load through `call_external`.
3. Use PypeIt (and numpy/scipy/astropy) as the numerical base, so that the package installs with a plain `pip install` on 64-bit macOS (Intel and Apple Silicon), Linux and Windows.
4. Keep the science behavior. A user who reduces the same night with old and new FIREHOSE should get the same results within agreed tolerances.

---

## 1. What is in the repo

| Area | Files | IDL lines | Lines reachable from the GUIs* | Notes |
|---|---|---|---|---|
| `firehose.pro` (echelle GUI) | 1 | 1,927 | 1,927 | Event loop, 8 tabs, menu bar, COMMON-block state |
| `firehose_ld.pro` (prism GUI) | 1 | 634 | 634 | Low-dispersion GUI |
| `Utils/` | 82 | 8,907 | 6,621 | `fire_pipe` driver, `firestrct` (56 fields), catalog I/O, helpers |
| `Proc/` | 5 | 388 | 248 | Basic processing, bad pixels, cosmic rays |
| `Flat/` | 17 | 4,103 | 3,771 | Slit/order tracing, flats, tilt/pixel image (`fire_wavepix`) |
| `Arcs/` | 13 .pro + data | 5,146 | 5,100 | OH/ThAr wavelength solution, 2D arc fit |
| `Extract/` | 15 | 5,020 | 3,439 | Sky model, object finding, optimal echelle extraction |
| `Flux/` | 19 | 4,963 | 2,076 | Telluric driver, combining, 1D output |
| `LowDispersion/` | 60 | 13,054 | 11,737 | Prism-mode pipeline (incl. 6.5k-line `xatv_xy` viewer and 1.4k-line `x_identify`) |
| `Spextool/pro` | 171 | 73,196 | 12,404 | Vendored Spextool; only about 40 of 171 files are used (xtellcor, xfindshift, xscalelines, xconkern, ...) |
| `Spextool/markwardt` | 29 | 12,313 | 4,326 | MPFIT, replaced by scipy |
| **Total** | **~360** | **~130k** | **~52k** | |

\*From a static call graph rooted at the two GUI entry points. It counts whole files, so it slightly overestimates. **About 60% of the codebase (≈77k lines) is dead code** (mostly unused Spextool, `*_old.pro`, `*.pro~`, backups). None of it needs porting.

**Data assets to convert** (one-time conversion with `scipy.io.readsav`, then stored as FITS or ECSV):
- IDL save files: `Arcs/*_guess_v*.idl`, `Calib/fire_wvguess2.idl`, `LowDispersion/*.sav`, `Spextool/data/{atrans,lvega5,lvega99,lc_coeff}.sav`, `Utils/magcat_template.sav`
- Files already in FITS or text form (`fire_badpix`, `FIRE_OH_BsplineSset`, line lists, `FIRE_tellurics.cat`, ...) carry over as they are.

### The C/32-bit problem

The repo has no `call_external` calls of its own. The compiled code is reached through idlutils and xidl routines that FIREHOSE calls in its hot paths:

| C-backed routine (lib) | Used by | Python replacement |
|---|---|---|
| `djs_median` (idlutils) | sky model, flats, extraction | `scipy.ndimage.median_filter`, `pypeit.utils.fast_running_median` |
| `extract_asymbox2`, `extract_boxcar` (idlutils) | flats, extraction, wavepix | `pypeit.core.moment.moment1d`, `pypeit.core.extract.extract_boxcar` |
| `trace_fweight`, `trace_gweight` (idlutils) | order and object tracing | `pypeit.core.moment.moment1d` (uniform/gaussian weights), `pypeit.core.trace.fit_trace` |
| `bspline_iterfit` stack (idlutils) | sky model, flats, telluric | `pypeit.core.bspline.BSpline` / `pypeit.core.fitting.iterative_bspline_fit` (pure Python in PypeIt 3.0) |
| `spheregroup` (idlutils) | catalog matching | `pypeit.core.pydl.spheregroup` (pure Python) or `astropy.coordinates.match_coordinates_sky` |

Once these are swapped, nothing compiled needs to be shipped. **PypeIt 3.0 itself has no compiled extensions**, so the whole stack is pure Python (verified 2026-11-24).

### External IDL dependencies actually called (live code only)

| Library | Count | Representative calls → replacement |
|---|---|---|
| **idlutils** (bspline, traceset, struct, FITS) | ~42 | `bspline_*` → `pypeit.core.bspline.BSpline`, `iterative_bspline_fit`; `traceset2xy`/`xy2traceset` → one `PypeItFit` per order (PypeIt 3.0 has no `TraceSet`); `djs_reject/avsigclip/iterstat` → `astropy.stats.sigma_clip`, `pypeit.core.fitting.robust_fit`; `mrdfits/mwrfits/sxpar` → `astropy.io.fits`; `struct_*` → dataclasses / `astropy.table` |
| **xidl** `x_*` | ~37 | `x_fndpeaks` → `pypeit.core.arc.detect_lines`; `x_fitrej/x_calcfit` → `pypeit.core.fitting.robust_fit`; `x_extobjopt` → `pypeit.core.extract.extract_optimal`; `x_keckhelio/x_setjdate` → `astropy.time` + `SkyCoord.radial_velocity_correction`; `xatv` → **ds9** (see §4); `x_splot`, `x_specpan` → new Qt viewers |
| **xidl LowRedux** `long_*` | ~35 | `long_objfind` → `pypeit.core.findobj_skymask.objs_in_slit`; `long_skysub`/`long_skyoptimal` → `pypeit.core.skysub.global_skysub`/`local_skysub_extract`; `long_slits2mask/slits2x` → `pypeit.slittrace.SlitTraceSet`; `long_autoid/long_witerfit` → `pypeit.core.wavecal.autoid`; `long_flexure/long_helio` → `pypeit.core.flexure`/`pypeit.core.wave` |
| **astrolib** (GSFC) | ~20 | `precess`, `euler`, `helio_jd`, `xy2ad` → `astropy.coordinates`/`astropy.wcs`; `airtovac` → `pypeit.core.wave.airtovac`; `readcol`/`repstr` → stdlib/astropy |
| **Spextool** | ~40 files | `xtellcor` family → **direct port** (see §3.5); `poly_fit1d/2d`, `robustpoly1d` → numpy/`PypeItFit`; `mpfit*` → `scipy.optimize.least_squares` |
| **Coyote** | few | `fsc_color`, `tvimage`, `cw_field` → Qt/matplotlib, no port needed |

PypeIt was largely written as a Python descendant of the idlutils/xidl/LowRedux stack (the same authors were involved), so most of these mappings are close to one-to-one. PypeIt also has a `magellan_fire` (echelle) and a `magellan_fire_long` (prism) spectrograph class, which supply detector parameters, the bad pixel mask and header keywords.

> **Verified against PypeIt 3.0.0 (2026-11-24).** The authoritative, tested mapping is `src/firehose_pyro/pypeit_adapter.py`, guarded by `tests/test_pypeit_api.py`. PypeIt's internal API changes between releases, so every PypeIt call goes through that adapter, and later upgrades only touch one place.

---

## 2. The key architectural decision

The PypeIt integration could go one of three ways:

| Option | Description | Effort | Science fidelity |
|---|---|---|---|
| **A. Thin GUI over `run_pypeit`** | The FIREHOSE GUI writes a `.pypeit` file and calls PypeIt's pipeline end to end | Low (~1–2 months) | Results change: PypeIt's echelle object finding, sky subtraction and quasar-tuned telluric replace FIREHOSE's. This is the reason the README sends users to FIREHOSE in the first place. |
| **B. Port FIREHOSE algorithms on PypeIt building blocks** (recommended) | Keep FIREHOSE's own flow (firestrct-driven, per-target, OH-based wavelength solution, xtellcor A0V telluric) and use PypeIt core functions as the numerical library | Medium (~5–8 months, one developer) | Highest. Every stage can be regression-tested against IDL outputs. |
| **C. Pure re-implementation** in numpy/scipy | No PypeIt dependency | High | High, but duplicates code that PypeIt already maintains |

**Recommendation: B**, with PypeIt's full pipeline available later as an optional backend for individual stages (for example, `EdgeTraceSet` for order tracing if it proves more robust). Stages where PypeIt is clearly better can be adopted after validation.

---

## 3. Target architecture

```
firehose/                         # new repo, e.g. github.com/<org>/firehose-py
├── pyproject.toml                # PEP 621; deps: numpy, scipy, astropy, pypeit, PyQt6, pyqtgraph, matplotlib
├── src/firehose/
│   ├── __init__.py
│   ├── config.py                 # paths (replaces $FIRE_DIR), defaults, user prefs (TOML)
│   ├── data/                     # converted calib assets (FITS/ECSV), packaged via importlib.resources
│   ├── io/
│   │   ├── firestrct.py          # 56-field table model; reads AND writes legacy firestrct.fits
│   │   ├── catalog.py            # Magellan obs catalog reader (fire_read_cat, fire_match_mag_cat)
│   │   ├── headers.py            # header access, file naming (fire_####.fits), JD/helio
│   │   └── products.py           # Object/, Final/, Flat/, Arcs/ product writers (legacy-compatible)
│   ├── pypeit_adapter.py         # the ONLY module that imports pypeit.core.*
│   ├── echelle/
│   │   ├── proc.py               # fire_proc, badpix, oscan, CR rejection
│   │   ├── trace.py              # fire_findslits / fire_traceorders / ordermask
│   │   ├── flat.py               # fire_makeflat, superflat, scattered light, illum
│   │   ├── tilts.py              # fire_wavepix / makescipix (slit tilt → pixel image)
│   │   ├── wavecal.py            # fire_arc/arc2, f_fit*arc, OH & ThAr reidentification
│   │   ├── sky.py                # fire_skymodel, skysub, skyshift, localskysub
│   │   ├── findobj.py            # fire_findobj, echjoefind
│   │   ├── extract.py            # fire_echextobj (optimal + boxcar)
│   │   └── pipeline.py           # fire_pipe: per-target orchestration, no GUI imports
│   ├── telluric/
│   │   ├── xtellcor.py           # port of Spextool xtellcor (Vacca+03 A0V method)
│   │   ├── kernel.py             # xconkern, xscalelines math
│   │   └── shift.py              # xfindshift math
│   ├── combine/                  # fire_combspec, echcombspec, multispec, 1dspec
│   ├── lowdisp/                  # prism pipeline (fire_ld_*), largely PypeIt longslit primitives
│   ├── gui/
│   │   ├── main_window.py        # firehose.pro, echelle GUI
│   │   ├── ld_window.py          # firehose_ld.pro
│   │   ├── prefs_dialog.py       # fire_pipe_setprefs
│   │   ├── strct_editor.py       # fire_editstrct, play_with_firestrct
│   │   ├── sky_matcher.py        # fire_match_skies dialog
│   │   ├── telluric_gui.py       # fire_xtellcor + _finish
│   │   ├── kernel_gui.py         # xconkern / xscalelines / xfindshift interactive panels
│   │   ├── display.py            # xatv replacement: ds9 via XPA (subprocess xpaset/xpaget), headless no-op backend
│   │   ├── spec_viewer.py        # x_splot / f_splot / x_specpan replacement
│   │   ├── arc_identify.py       # x_identify (LD)
│   │   ├── log_console.py        # "Output from FIREHOSE" text pane + logging handler
│   │   └── worker.py             # QThread runner so pipeline jobs don't freeze the GUI
│   └── cli.py                    # `firehose`, `firehose-ld`, plus headless `firehose-run strct.fits --targets ...`
├── scripts/convert_idl_assets.py # one-time .sav/.idl → FITS/ECSV converter (kept for provenance)
├── tests/
│   ├── unit/                     # per-function tests with synthetic data
│   └── regression/               # stage-by-stage comparison vs IDL golden outputs
└── docs/                         # Sphinx/MkDocs; port of the Confluence wiki + cookbook
```

Design rules:
- **No GUI code in the science modules.** The IDL code mixes widget calls and `xatv` into algorithms (`fire_pipe`, `fire_makeflat`, ...). In Python, interactive checks go through a callback/`interactive=` hook that the GUI layer provides. The pipeline can then also run headless (batch, notebooks, remote machines).
- **COMMON blocks → explicit state objects** (`PipelinePrefs` dataclass, `FireStruct` table).
- **Legacy I/O compatibility.** The new code reads existing `firestrct.fits` files and existing reduced products, so users can pick up half-finished reductions.
- **Logging.** `fire_siren` and `print` become the `logging` module, with a Qt handler that feeds the GUI console.

### 3.5 Telluric correction

The FIRE telluric correction (`fire_xtellcor` → Spextool xtellcor: Vega model convolved to the A0V's line profile, H-line scaling, velocity shift, airmass matching) is the main reason people use FIREHOSE over PypeIt. It should be **ported faithfully**, not swapped out. The math is self-contained (about 4–5k IDL lines across xtellcor, xconkern, xscalelines, xfindshift and helpers). It needs only numpy/scipy plus the converted `lvega*.sav`/`atrans` data. PypeIt's `telluric` module can be offered as an alternate backend later.

---

## 4. GUI: PyQt6 with the same look and feel

**Main window** (`firehose.pro`) maps directly onto Qt:

| IDL | PyQt6 |
|---|---|
| `widget_base(/Col, MBAR=bar)` | `QMainWindow` + `QMenuBar` |
| Menus File / Options (Run ▸) / Display (Contents ▸) / Help, with accelerators (Ctrl+L/S/Q/E/T/1, Ctrl+Shift+C, Ctrl+D) | `QMenu` + `QAction` with the same shortcuts |
| "Output from FIREHOSE" `WIDGET_TEXT` (60×20, scroll, wrap) | `QPlainTextEdit` (read-only) fed by a logging handler |
| `widget_tab`: Setup, Trace, Flats, Structure, Extract, Telluric, Combine, Quicklook | `QTabWidget` with the same tab order and contents |
| Setup: raw/redux directory fields + Browse + "Set to default", catalog list, FIRE logo button | `QLineEdit` + `QFileDialog`, `QListWidget`, `QPushButton` with icon |
| Structure: 3 multi-select lists (Pixel Flats, Illum Flats, Order Masks), Verbose/Loud/No-catalog checkboxes | `QListWidget(ExtendedSelection)`, `QCheckBox` |
| Extract: large "Run Pipeline" button (350×150) + target multi-list + Preferences | Same sizes, `QDialog` for prefs |
| Telluric: `WIDGET_TREE` of targets → tellurics | `QTreeWidget` |
| `dialog_message`, `dialog_pickfile` | `QMessageBox`, `QFileDialog` |
| `xmanager, /no_block` | Qt event loop + `QThread` workers for long jobs (the IDL GUI froze during "go get lunch" runs) |

To keep the IDL look, reproduce the widget hierarchy, labels, sizes and tooltip text exactly, and use a stable cross-platform style (`Fusion`) so it looks the same on macOS and Linux. The FIRE logo carries over. The few known IDL GUI quirks (e.g. the freeze during runs) should be fixed rather than copied.

**Interactive tools.** These are the hardest part of the GUI work:

| IDL tool | Lines | Replacement |
|---|---|---|
| `xatv` (echelle QA display: scale limits, histeq, trace/object overlays, wavelength/sigma readout, `/block`) | xidl | **ds9 via XPA**, driven through a small `display.py` layer that calls `xpaset`/`xpaget` with `subprocess`: images written to temporary FITS files and loaded with `xpaset -p ds9 fits <file>`; `scale limits`/`scale histequ` for the stretch; trace/object overlays sent as region text on stdin (`xpaset ds9 regions`); wave/sigma images in extra frames with `lock crosshair image`. `/block` becomes a "Continue" prompt. A headless backend skips display in batch runs. |
| `xatv_xy` (LD, 6.5k lines, interactive) | 6.5k | ds9 for display; any click-driven LD interaction is handled in Phase 7 |
| `x_splot` / `f_splot` / `x_specpan` (spectrum plotting, key-driven zoom/fit) | ~0.6k + xidl | `pyqtgraph.PlotWidget` with the same key bindings |
| `fire_xtellcor` + `_finish`, `xconkern`, `xscalelines`, `xfindshift` | ~6.8k | Qt dialogs with embedded plots, one per Spextool panel |
| `x_identify` (LD arc line ID) | 1.4k | Qt plot panel. PypeIt's `pypeit_identify` (matplotlib) is a usable reference |
| `fire_editstrct`, `fire_match_skies`, `fire_guinum`, prefs | ~0.9k | `QTableView` on the firestrct model, plus simple dialogs |

---

## 5. Phased work plan (agent-driven, part-time)

Coding agents do the translation, testing and debugging. Your role is to supply reference data, review results and make scientific calls. The numbers below are **your hands-on hours**. Calendar time depends mostly on how often you can check in; at a few hours a week, expect roughly **2–4 months to an echelle release**.

What lets agents work without hand-holding is an **objective target at every step**: the saved IDL intermediates (§6). An agent can port a stage, run it on the IDL inputs, compare with the IDL outputs and iterate until it is within tolerance, without you. Where there is no such target (GUI feel, interactive tools, "is this sky subtraction good enough?"), your time goes up.

| Phase | Agents do | You do | Your time |
|---|---|---|---|
| **0. Foundations** | Create the `FIREHOSE_PYRO` repo and CI, pin PypeIt and verify the API mapping, convert the IDL save files, write a script that dumps IDL intermediates | **Run the IDL pipeline on 2–3 nights and save every intermediate** (needs a working IDL + xidl machine); pick the nights | 6–12 h |
| **1. Data model & I/O** | `FireStruct`, catalog reader, header utilities, product writers, edit-script parser; round-trip tests on your real `firestrct.fits` files | Spot-check | 1–2 h |
| **2. Echelle calibrations** | proc → order tracing → flats → tilts → OH/ThAr wavelength solution, each regression-tested against IDL | Judge discrepancies the agent can't resolve (IDL bug vs. port bug); look at QA plots | 6–12 h |
| **3. Echelle science** | sky model, sky matching, object finding, extraction, pipeline orchestration, headless CLI | Same; run on a night of your own | 6–12 h |
| **4. Telluric & combine** | Faithful port of the xtellcor numerics (tested headless against IDL output), combine/multispec | Review telluric-corrected spectra; this is where your scientific judgment matters most | 4–8 h |
| **5. Main GUI** | Translate `firehose.pro` widget-by-widget into PyQt6 (native style), threaded runner, log console, prefs, structure editor; agents can screenshot it | Click through a real reduction and report what feels wrong | 3–6 h |
| **6. Interactive tools** | ds9 display layer, spectrum viewer, xtellcor/xconkern/xscalelines/xfindshift dialogs | Hands-on testing; these need a human with a mouse | 5–10 h |
| **Echelle release (v1.0)** | | | **≈ 30–65 h** |
| **7. Longslit (prism) mode** | `fire_ld_*` on PypeIt longslit primitives (`magellan_fire_long`), LD GUI, x_identify; same regression approach | Prism golden data, review | 10–20 h |
| **8. Docs & release** | Port wiki/cookbook, packaging (PyPI/conda-forge), Zenodo DOI | Review, announce | 2–4 h |

The range is wide because the main uncertainty is numerical drift that agents can't close on their own. Examples are bspline breakpoint conventions, sigma-clipping details and IDL float32 vs. numpy float64. Most stages should go through on the first or second pass. One or two will likely need a real investigation, and your judgment on which answer is right.

Suggested milestones:
- **v0.1:** headless echelle pipeline that reproduces IDL outputs (Phases 0–3). Usable from scripts.
- **v0.5:** telluric, combine and the main GUI (Phases 4–5). Parity for typical echelle users.
- **v1.0:** interactive tools and docs (Phase 6, echelle part of 8).
- **v1.x:** longslit (prism) mode (Phase 7).

---

## 6. Validation strategy

Validation is the part most likely to be skipped, and the part that decides whether people trust the port.

1. **Golden data:** choose 2–3 representative nights (echelle: an A0V plus faint and bright science targets; one prism night). Reduce them with the current IDL FIREHOSE and **save every intermediate product**: order traces/tset_slits, pixel flat, illum flat, piximg/tilts, wavelength image, sky model, object traces, extracted per-order spectra, telluric-corrected spectra, combined 1D. This needs a machine where IDL + xidl still work, so do it early, while one exists.
2. **Stage-level regression tests** compare the Python output of each stage against the IDL output, using the IDL *inputs* for that stage. This isolates errors to one stage. Store the data in Git LFS or a Zenodo bundle that tests download on demand.
3. **Tolerances agreed in advance**, for example: trace centers < 0.05 pix, wavelength solution RMS < 0.1× the IDL RMS difference, extracted flux within 1% median per order, telluric-corrected spectra within the noise.
4. **Known IDL bugs:** where the Python port disagrees because the IDL code was wrong, document the change and update the golden file. Don't copy the bug.

---

## 7. Risks

| Risk | Mitigation |
|---|---|
| PypeIt API churn or heavy dependency pins clash with PyQt6 | All PypeIt calls go through `pypeit_adapter.py`; pin a version; CI tests against the pinned version and the latest release |
| Behavioral drift in subtle numerics (bspline breakpoints, sigma-clipping conventions, IDL float32 vs numpy float64, column-major vs row-major indexing) | Stage-level regression tests; port array-orientation conventions deliberately (IDL `[x,y]` is numpy `[y,x]`) |
| Interactive tools are larger than they look (`xatv_xy` alone is 6.5k lines) | Use ds9 for image display instead of cloning xatv; build only the 1D/telluric tools natively |
| ds9 and the XPA tools aren't pip-installable; XPA can fail on machines with odd network setups | Document the ds9 + XPA install; default `XPA_METHOD=local` (Unix sockets, avoids network problems); check with `xpaaccess ds9` at startup and fall back to the headless backend with a clear message; no `pyds9` (it is a compiled C extension) |
| Loss of an IDL-capable machine before golden data exists | Phase 0, first task |
| Scope creep into rewriting algorithms | Rule: Phase 2–4 code must match IDL first; improvements go behind flags afterwards |

---

## 8. Decisions

**Settled (2026-11-24):**
1. Architecture: Option B. FIREHOSE algorithms built on PypeIt, **except telluric correction, which keeps the existing xtellcor code path** (ported faithfully).
2. Order: **echelle first, longslit (prism) second.**
3. GUI: same layout and labels as IDL, **native macOS/Linux widget style**.
4. Repo name: **`FIREHOSE_PYRO`**.
5. Work model: agent-driven, part-time; see §5.
6. Image display: **ds9 via XPA** (not SAMP), replacing xatv. Driven by calling the `xpaset`/`xpaget` command-line tools; no compiled Python bindings. 1D spectrum and telluric tools stay native Qt.

**Still open:**
1. Golden data: which nights/programs, and is there still a working IDL + xidl install?
2. GitHub org/owner and license (the current repo has none; PypeIt is BSD-3). Credit the original FIREHOSE authors and Spextool (Cushing/Vacca) for the ported telluric code.

---


## Appendix: reproduction

The dependency and reachability numbers come from a static call-graph scan (regex-based IDL parser: procedure/function calls, plus string-dispatched `event_pro`/`xmanager` handlers), rooted at `firehose.pro` and `firehose_ld.pro`. The scan is approximate. It may miss routines called through `execute()` strings, and it counts whole files as reachable when any routine in them is reachable.
