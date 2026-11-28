# GUI map: `firehose.pro` → `firehose_pyro.gui`

Widget inventory of the IDL echelle GUI (`firehose.pro`, plus `fire_pipe_setprefs`,
`Utils/fire_editstrct.pro`, `Utils/play_with_firestrct.pro`, `Utils/fire_help.pro`) and its Qt
equivalent. "Handler" is the method on `FirehoseWindow` (`gui/main_window.py`) unless stated;
IDL `uvalue`s are the keys of `FirehoseWindow.actions` for menu items.

Status: **wired** = calls the ported science code; **stub** = shows "not available yet" or a
log warning, with a marked hook for a later phase; **GUI** = GUI-only behaviour.

Package layout:

| File | Contents |
|---|---|
| `gui/app.py` | `firehose` entry point (`main`), command-line options |
| `gui/main_window.py` | `FirehoseWindow`: menus, log pane, the eight tabs, all `fire_event` cases |
| `gui/prefs_dialog.py` | `PrefsDialog` (`fire_pipe_setprefs`), `GuiPrefs` → `PipelinePrefs` |
| `gui/strct_editor.py` | `StructEditor` (`fire_editstrct`), `FireStructModel`, `PlayConsole` (`play_with_firestrct`) |
| `gui/dialogs.py` | `SkyMatchDialog` (`fire_match_skies` GUI) |
| `gui/log_console.py` | `LogConsole` (the "Output from FIREHOSE" pane), `QtLogHandler` (thread-safe logging → pane) |
| `gui/worker.py` | `Job` (QThread), `JobManager`, `CancelToken`/`JobCancelled`, `GuiBridge` (GUI-thread calls) |
| `gui/display.py` | `Display` interface, `NullDisplay` (headless), `XPADisplay` (ds9 via `xpaset`/`xpaget`), region builders/parser, program discovery, the `xatv` adapters |
| `gui/aperture_tool.py` | `ApertureDialog` + helpers: interactive object apertures (`xatv_xy` for `fire_findobj /INTER`, `PROF_TABINPUT`) |
| `gui/edge_editor.py` | `EdgeEditDialog` + helpers: slit-edge seed editing (`fire_traceorders /INTER`) |
| `gui/help_text.py` | `fire_help` and preference help texts, verbatim |
| `gui/spec_viewer.py` | 1D spectrum viewer (`x_splot`/`x_specplot`/`f_splot`): `SpectrumViewer` widget, `SpectrumWindow`, `open_spectrum`, `firehose-view` CLI |
| `gui/spec_data.py` | Qt-free loaders (FSpec, Obj, Tel, any 1-D FITS, arrays) and viewer numerics (smooth, decimate, stats) |

No Qt import exists outside `gui/` (CLAUDE.md rule 2).

## Main window

| IDL | Qt | Handler / Python | Status |
|---|---|---|---|
| `widget_base(/Col, Title='FIREHOSE', MBAR=bar)` | `QMainWindow`, title "FIREHOSE", `QMenuBar` | `FirehoseWindow` | wired |
| `WIDGET_LABEL 'Output from FIREHOSE'` | `QLabel` | | wired |
| `WIDGET_TEXT(XSIZE=60, ysize=20, /wrap, /scroll)`, `'Welcome, '+whoami` | `LogConsole` (read-only `QPlainTextEdit`, 60×20 chars, fixed-pitch font) | `say`, `siren`; `QtLogHandler` on logger `firehose_pyro` | wired |
| `fire_siren, msg, widget=` | star-boxed text | `siren`; log records ≥ ERROR are boxed the same way | wired |
| `fire_str_time()` | `" (Wed Nov 25 10:00:00 2026[; Elapsed time: ... sec])"` | `log_console.str_time` | wired |
| `widget_tab` Setup/Trace/Flats/Structure/Extract/Telluric/Combine/Quicklook | `QTabWidget`, same order | `TAB_TITLES` | wired |
| (none) | status bar: "Running: <job>" + **Cancel** button | `on_cancel_job` | GUI (new) |

## Menus and hot keys

On macOS Qt maps `Ctrl` to the Command key (native convention).

| Menu item (IDL `uvalue`) | Shortcut | Handler | Status |
|---|---|---|---|
| File ▸ Load saved firestrct (`load_struct`) | Ctrl+L | `on_load_struct` → `FireStruct.read` | wired |
| File ▸ Save firestrct (`write_struct`) | Ctrl+S | `on_write_struct` → `FireStruct.write` | wired |
| File ▸ Quit (`quit`) | Ctrl+Q | `on_quit` ("Extinguish fire (quit firehose)?") | wired |
| Options ▸ Clear Output from FIREHOSE (`clear`) | Ctrl+Shift+C | `on_clear` ("All clear...") | wired |
| Options ▸ Set Title... (`firehose_label`) | | `on_firehose_label` (`QInputDialog`; IDL read the IDL terminal) | wired |
| Options ▸ Play with firestrct (`play`) | | `on_play` → `PlayConsole` (Python console; IDL `stop`) | wired |
| Options ▸ Run... ▸ Extraction pipeline (`go_pipe`) | Ctrl+E | `on_go_pipe` | wired |
| Options ▸ Run... ▸ Telluric correction (`go_sensfunc`) | Ctrl+T | `on_go_sensfunc` | stub (Phase 4) |
| Options ▸ Run... ▸ Combine to 1D (`go_combine`) | Ctrl+1 | `on_go_combine` | stub (Phase 4) |
| Display ▸ Current working directory (`pwd`) | | `on_pwd` | wired |
| Display ▸ Current Raw data directory (`raw`) | Ctrl+D | `on_raw` | wired |
| Display ▸ Object IDs (`show_objids`) | | `on_show_objids` | wired |
| Display ▸ Contents ▸ Arcs/ Final/ Flat/ Object/ (`arcsdir`…) | | `on_contents` | wired |
| Display ▸ Time firestrct last saved (`timesaved`) | | `on_timesaved` | wired |
| Help ▸ About FIREHOSE (`about`) | | `on_about` (`QMessageBox.about`, IDL text) | wired |
| Help ▸ FIRE website (`website`) | | `on_website` | wired |
| Help ▸ Help with Sections ▸ Setup … Quicklook (`setup help`…) | | `help_text.SECTIONS` (port of `fire_help`) | wired |
| Help ▸ Hot keys list (`hot keys`) | | `help_text.SECTIONS['hotkeys']` | wired |

The Structure-tab buttons "Load Structure"/"Save Structure" had the same accelerators in IDL;
in Qt the shortcuts live only on the menu actions (one key, one action).

## Setup tab

| IDL | Qt | Handler | Status |
|---|---|---|---|
| `Raw Directory` `WIDGET_TEXT(/editable, xsize=25)` (`rawdir`) | `QLineEdit` | `on_rawdir` (validates; resets to default with a siren) | wired |
| Browse (`raw_pick`) | `QPushButton` → `QFileDialog.getExistingDirectory` | `on_raw_pick` | wired |
| Set to default (`default_raw`) | | `on_default_raw` (`../Raw/` if it exists, else cwd) | wired |
| `Redux Directory` + Browse + Set to default (`reduxdir`, `redux_pick`, `default_redux`) | same | `on_reduxdir`, `on_redux_pick`, `on_default_redux` | wired |
| `Observing Catalog` `WIDGET_LIST(xsize=25, ysize=3)` + Browse (`cat_pick`, multiple files) | `QListWidget` + `QFileDialog.getOpenFileNames` | `on_cat_pick`; used as `objcats` by Generate Structure | wired |
| FIRE logo `WIDGET_BUTTON(VALUE=CVTTOBM(read_bmp(...)), 125×125)` (`fire_logo`) | `QPushButton` 125×125 with `data/gui/fire_logo.bmp` (two-colour, as `CVTTOBM`) | `on_website` | wired |

## Trace tab

| IDL | Qt | Handler | Status |
|---|---|---|---|
| `Trace Flat` `WIDGET_TEXT(xsize=40, ysize=4, /scroll)` + Browse (`trace_pick`) | `QPlainTextEdit` (one file per line) + `QFileDialog` | `on_trace_pick` | wired |
| Trace Orders (`go_trace`) | `QPushButton` | `on_go_trace` → `echelle.trace.findslits` (worker); several flats are combined with `echelle.flat.combine_flats` first; writes `Flat/Orders_N.fits`, `Flat/OStr_fire_N.fits`; with ds9 the traces are shown (`FirehoseWindow.trace_chk` → `Display.show_orders`) and a Continue prompt replaces "press q" | wired |
| Interactive (`trace_inter_tog`) | `QCheckBox` | passes `FirehoseWindow.trace_edit_hook` (= `edit_edges` → `EdgeEditDialog`) as `edit_edges` | wired (see "Interactive tools") |

## Flats tab

| IDL | Qt | Handler | Status |
|---|---|---|---|
| Flat Field Files (40×4) + Browse (`flat_pick`) | `QPlainTextEdit` + `QFileDialog` | `on_flat_pick` | wired |
| Illum Flat Files (40×4) + Browse (`illum_flat_pick`) | same | `on_illum_flat_pick` | wired |
| Slit Tilt File (40×1) + Browse (`pix_arc_pick`) | `QLineEdit` + `QFileDialog` | `on_pix_arc_pick` | wired |
| Order Mask (40×1) + Browse (`omsk_pick`, filter `Orders*.fits` in `redux/Flat`) | same | `on_omsk_pick` | wired |
| Make Flat Field (`go_flat`) | `QPushButton` | `on_go_flat` → `echelle.calibrate.calibrate_night(steps=('tilts','flats'), orderfile=<Order Mask>)` (worker): slit tilts (`fire_makescipix`), illumination flat with the Orders rewrite, pixel flat | wired |
| Interactive (`flat_inter_tog`) | `QCheckBox` | `calibrate_night(flat_chk=FirehoseWindow.flat_chk)`: during the run ds9 shows each normalized pixel-flat frame (`fire_superflat`, 0.9..1.1), the illumination flat (0.5..1.5) and the pixel flat (0.9..1.1), each with a Continue / "Stop showing these" prompt; headless: the products are recorded afterwards | wired (the per-order illumination-fit plots are not images; not shown) |

## Structure tab

| IDL | Qt | Handler | Status |
|---|---|---|---|
| Structure Filename `WIDGET_TEXT` (`strctname`) | `QLineEdit` | `on_strctname` (appends `.fits`, says whether the file exists) | wired |
| Generate Structure (`make_struct`) | `QPushButton` | `on_make_struct` → `io.mkstrct.build_firestrct` (worker); no catalog and "Do not use Catalog" off → Yes/No question (IDL `stop`) | wired |
| Load Structure (`load_struct`) | | `on_load_struct` | wired |
| Edit (and Save) Structure (`edit_struct`) | | `on_edit_struct` → `StructEditor` | wired |
| Run Script (and Save) (`edit_script`) | tooltip "Run precomposed firestrct edit script" | `on_edit_script` → `io.edit_script.run_script(rawpath=<redux dir>)`, then saves | wired |
| Save Structure (`write_struct`) | | `on_write_struct` | wired |
| Pixel Flats / Illum Flats / Order Masks `WIDGET_LIST(/multiple, 30×5)` | `QListWidget` (ExtendedSelection) | `refresh_flat_lists` (relisted on tab change, redux change, after jobs); `flat_selection` (none selected = all; OStr paired by index as in IDL) | wired |
| Verbose? / Loud? / Do not use Catalog (`fire_mkstrct_verbose`, `_loud`, `fire_no_cat`) | `QCheckBox` (IDL tooltips) | log level of `firehose_pyro.io` (WARNING / INFO / DEBUG) | wired |

## Extract tab

| IDL | Qt | Handler | Status |
|---|---|---|---|
| Run Pipeline (`go_pipe`, 350×150) | `QPushButton` 350×150 | `on_go_pipe` → `echelle.pipeline.FirePipe(...).run(targets)` (worker), prefs from `GuiPrefs.to_pipeline_prefs(base_prefs)`; nothing selected → "Reducing ALL objects.  Proceed?". With Preferences ▸ Parallel processing on: `echelle.parallel.run_pipeline` (Ray tasks; the job is still named `fire_pipe`, so the sleep guard and Cancel work the same) | wired |
| Reduce ONLY these objects `WIDGET_LIST(/multiple, 50×8)` | `QListWidget` | `refresh_targets` (`target_list`: objects by `obj_id >= 0`, sorted by id) | wired |
| Preferences (`fire_pipe_preferences`) | `QPushButton` | `on_fire_pipe_preferences` → `PrefsDialog` | wired |
| (IDL `if (0)` block: Interactive/Clobber/Boxcar/Verbose/Make Plots buttons) | not built (dead code in IDL) | | — |
| (new) "Extraction progress" panel below Preferences | `gui/progress_panel.py` `ExtractProgressPanel` (`extract_progress`): overall `QProgressBar` "k of N frames finished" + "done · skipped · failed · running" counts; one row per running frame: frame number, current step (wavelength calibration, slit tilts, sky model, object finding, extraction order k of n, `telluric NNNN: ...`) and a small bar | fed by `PipelineCallbacks.progress` → thread-safe `ProgressModel`; a 10 Hz GUI timer redraws only on change (no Qt calls from worker threads). Serial and parallel runs. A finished frame refreshes the Telluric tree (PUNCHLIST F3) | wired (not in IDL) |

Pipeline callbacks (`FirehoseWindow.pipeline_callbacks`):

| `PipelineCallbacks` field | GUI implementation | Status |
|---|---|---|
| `status` | cancel check (`CancelToken.check`); the message itself arrives through logging | wired |
| `siren` | not needed (pipeline sirens are ERROR log records → boxed in the pane) | — |
| `match_skies` | `SkyMatchDialog` on the GUI thread (`GuiBridge`) | wired |
| `findobj_chk` (Inspect results) | `FirehoseWindow.findobj_chk` → `Display.findobj_chk` (-70..70, traces/apertures as regions) + Continue prompt | wired |
| `findobj_inter` (Interactive/User Fit, Interpolation Table) | `findobj_inter_hook` = `FirehoseWindow.findobj_inter` → `aperture_tool.make_findobj_inter` (ds9 + `ApertureDialog`) | wired |
| `tilts_chk` (slit-tilt Inspect/Debug) | `FirehoseWindow.tilts_chk` → `Display.tilts_chk` ("traces" stage: rectified order, line fits) + Continue / "Stop showing these"; only with ds9 | wired |
| `extract_chk` (new; `chkext`) | `FirehoseWindow.extract_chk` → `Display.extract_chk` (frames 1/2) + Continue / "Stop showing these"; only with ds9 | wired |
| `box_rad_fix` | `QInputDialog.getDouble` on the GUI thread | wired |
| `extract_plot` (live plots, F1) | `FirehoseWindow.extract_plot` via `GuiBridge`; `None` in parallel runs | wired |
| `progress` (new) | `ProgressModel.update` (no Qt); serial runs also check the cancel token here, i.e. between extracted orders | wired |

Parallel runs (`pipeline_callbacks(token, parallel=True)`): the Ray workers get no GUI callbacks;
their progress/status/siren events are forwarded by the coordinator (on the job thread) to
`progress` and to the log pane. Interactive checks (tilt/extraction inspection, interactive object
finding) make the run fall back to serial, with a message.

## Preferences dialog (`fire_pipe_setprefs`)

Non-modal, changes apply immediately (as the IDL `COMMON share` variables), "Exit Prefs" closes.

| IDL frame / widget | Values | `PipelinePrefs` field |
|---|---|---|
| Slit Tilt Mapping: User Interaction (`wpix_dropbox`) + ? | Silent / Inspect Results (slow) / Debug | `chkwpix` 0/1/2 |
| Wavelength Calibration: User interaction (`arc_dropbox`) + ? | No Plots / Inspect Results / Interactive | `chkarc` 0/1/2 |
| Wavelength Calibration: Verbosity (`arcverb_dropbox`) | Silent / Verbose / LOUD | none (IDL: no event case); GUI: log level of wavecal/arcfit |
| Sky Model: Sky model calculation (`sky_dropbox`) + ? | Derive from sci frame / Use separate file | `sep_sky_exp` |
| Sky Model: Reset matched sky exposures (`sky_dropbox2`) + ? | No / Yes | `reset_sky_matches` |
| Object/Aperture Finding: User interaction (`find_dropbox`) + ? | Automated / Inspect Results / Interactive/User Fit / Interpolation Table / Reference Star | `chkobj` 0–4 |
| Object/Aperture Finding: Verbosity (`findverb_dropbox`) | Silent / Verbose / LOUD | none (IDL: no event case); GUI: log level of findobj |
| Spectral Extraction: Extraction Method (`ext_dropbox`) | Optimal (Faint objs) / Boxcar (Bright objs) | `bright` |
| Overwrite existing extractions (slow)?: Clobber (`set_clob`, tooltip "Delete files.") | | `clobber` |
| (`extverb`, no widget in IDL) | port adds Spectral Extraction ▸ "User interaction": Automated / Inspect Results | `chkext` 0/1 |
| "?" buttons (`x_helpwidg`) | non-modal `QMessageBox`, IDL text | |
| Exit Prefs (`quit_prefs`) | closes | |
| (new) "Show live extraction plots (profile, FWHM; serial runs)" in Spectral Extraction | `FirehoseWindow.live_extract_plots` (on) → `gui/extract_plots.py` window; disabled (tooltip says why) while parallel processing is on | IDL's `fire_echextobj`/`fire_gprofile` plot windows (PUNCHLIST F1) |
| (new) "Parallel processing (not in IDL FIREHOSE)" frame: "Reduce frames in parallel (Ray)" checkbox + "Workers (frames at once)" spin box | `PipelinePrefs.parallel` (off), `nworkers` (default min(6, CPUs)); the spin box is enabled only when parallel is on; without Ray a note says the run will be serial | PUNCHLIST 38/F2 |
| (new) "Save global sky model" in Spectral Extraction | `PipelinePrefs.save_global_sky` (off) | not in IDL (PUNCHLIST 36) |
| (new) "Advanced (not in IDL FIREHOSE)" frame | IDL-bug fixes, archive shift, tweak level, row cuts, illumination flat, OH/ThAr, USE flag, order-11 offset, "Order 11 sky" (Nod subtraction (A−B) → `nod_orders = (11,)`, default; Sky model (IDL) → `()`; PUNCHLIST 59), "Order 11 profile" (From order 12 → `profile_from_order = {11: 12}`, default; Own fit (IDL) → `{}`; PUNCHLIST 59), heliocentric mode, gain → `PipelinePrefs` | not in IDL (PUNCHLIST 45); `--idl2019` preselects the 2019 values |

Port options not in the IDL dialog (`oh_from_struct`, `archive_shift`, `tweak_level`, ...) come
from `firehose --idl2019` / `--prefs prefs.toml` (`FirehoseWindow.base_prefs`); the dialog sets
the IDL fields on top.

## Telluric tab

| IDL | Qt | Handler | Status |
|---|---|---|---|
| Correct Tellurics (`go_sensfunc`, 350×100) | `QPushButton` 350×100 | `on_go_sensfunc` → lazy `firehose_pyro.telluric.fire_telluric` (or `run_telluric`) | wired |
| Choose targets to calibrate tellurics `WIDGET_TREE(ysize=140)` | `QTreeWidget` (height 140): object folders, `Obj_NNNN.fits` leaves | `populate_telluric_tree` / `extracted_tree`; also rebuilt (selection kept) each time a frame finishes during a pipeline run (PUNCHLIST F3) | wired |
| double-click on a leaf (`telluric_leaf`, `ev.clicks EQ 2`) | `itemDoubleClicked` | `on_telluric_leaf` → `on_go_sensfunc` | wired (IDL passed undefined `clobber`/`quick`/`rawpath` here; the checkbox values are used) |
| right-click on a leaf (new) | context menu "View spectrum" / "Correct Tellurics" | `on_telluric_menu` → `view_objstr` (the `Obj_####.fits`, all orders, with its `Tel_*_tellspec.fits` overlaid when `tellspec_for` finds it) | wired |
| Reset Telluric Correction (`xtell_clobber`) / Quick (`xtell_quick`) | `QCheckBox` (IDL tooltips) | `clobber=` / `quick=` | wired |
| Rebuild Telluric File Tree (`rebuild_telluric_tree`) | `QPushButton` | `on_rebuild_telluric_tree` | wired |
| xtellcor interactive panels | `telluric_interactive_hook` = `gui.telluric_panels.TelluricInteractive(self, self.bridge)` passed as `interactive=` | panels open on the GUI thread via `GuiBridge` while `fire_telluric` waits on the worker | wired (Phase 6) |

Call: `fire_telluric(fs, objstrfile=, clobber=, quick=, name=, rawpath=, reduxdir=, outdir=, interactive=)`.
A cancelled panel returns `TelluricRun(cancelled=True)` and nothing is written.

### xtellcor panels (`gui/telluric_panels/`, Phase 6)

| IDL widget | Qt | Notes |
|---|---|---|
| `fire_telluric` exposure chooser (View Extraction / Cancel / Continue, `/MULTIPLE` list) | `ChooseTelluricsDialog` | View Extraction overplots ≤2 exposures (x_splot) |
| `fire_xtellcor` (steps 1–5, Done, Help) | `XtellcorPanel` | IP method shown disabled; only default units; output-format/aperture widgets omitted; Write = accept, `fire_telluric` writes |
| `xconkern` (Window radio, Fit Degree 1–15, Fit Continuum, Clear, Construct Kernel, Retry, Accept) | `XconkernPanel` | keys n s m x y z i o w c; vegaconv result plot in window 2 |
| `xscalelines` (Vshift, Reset Control Points, Spectrum/Order/Atmosphere, X/Y Min/Max, Accept) | `XscalelinesPanel` | drag control points; keys e f u x y z i o w c; + Point/Scale numeric edit |
| `fire_xfindshift` (Auto Find, Shift, RMS, two plots + min/max fields, Accept) | `XfindshiftPanel` | + Order droplist, slider/spin box (live), Copy to All, Auto-fit All; keys s x y z i o w c |
| `fire_xtellcor_finish` (Load, Get Shift, Apply to All Orders, Correct Spectrum) | `FinishPanel` | loads on opening; "Apply to All Orders" runs the auto-fit (as IDL) |

The kernel choices and the xscalelines state are recorded in the tellspec header
(`KC*`, `XS*`; `telluric.xtellcor.CHOICE_KEYWORDS`).

## Combine tab

| IDL | Qt | Handler | Status |
|---|---|---|---|
| Combine to 1D (`go_combine`, 350×150) | `QPushButton` 350×150 | `on_go_combine` → lazy `firehose_pyro.combine.fire_guicombine` (or `combine_targets`) | stub until Phase 4 lands |
| Choose targets to combine : `WIDGET_LIST(/multiple, 50×8)` | `QListWidget` | filled by `populate_telluric_tree` | wired |
| Write out individual orders (`multispec_out`) | `QCheckBox` | `orders=` | wired |
| spectrum display (new; IDL `fire_guicombine` showed none) | after the job, each result's `FSpec/<target>_F.fits` opens in the viewer (`show_combined`, through `spectrum_viewer_hook`) | wired |
| double-click on a target (new) | `on_combine_view`: view `FSpec/<target>_F.fits` | wired |

Expected Phase-4 call: `fire_guicombine(fs, targs=, orders=, reduxdir=, viewer=)`.

## Quicklook tab

| IDL | Qt | Handler | Status |
|---|---|---|---|
| Quicklook Target (40) + Browse (`ql_file_pick`) | `QLineEdit` + `QFileDialog` | `on_ql_file_pick` | wired |
| Quicklook (`go_ql`) | `QPushButton` | `on_go_ql`: a 1D product (`spec_data.looks_like_spectrum`: 1-D image, Spextool cube, wave/flux table, objstruct) opens in the spectrum viewer; anything else: siren "Quick look not yet implemented!" (as IDL), and with ds9 the raw frame is also shown | wired |

## Structure editor (`fire_editstrct`)

| IDL | Qt | Python | Status |
|---|---|---|---|
| window title `fire_editstrct` | `StructEditor` (`QDialog`) | | wired |
| toolbar: Change ObjID / Change Type / Change Name / Change Telluric / Change Arc / Done | same buttons, same order (+ Cancel) | `change_objid`, `change_type` (`x_guilist` LD/FLAT/SCIENCE/ARC/TELL/Unknown/SKY), `change_name` (adopts an existing `obj_id`), `change_telluric` (`TFILES` + `TARCS`), `change_arc` (`ARCFILE`/`ARCS`, TELL → users' `TARCS`) | wired |
| `WIDGET_LIST(/MULTIPLE, xsize=120, ysize<=30)` with columns Index Filename Object Type Exp. Slit Obj.ID Telluric.Frames Arc | `QTableView` on `FireStructModel`, same columns; "Show all fields" shows every FireStruct field; cells editable in place | `FireStructModel.setData` → `FireRecord.set` | wired |
| on exit: `update_firestrct_flat_arc_info`, `update_firestrct_tell_info`, `mwrfits` to `fitsname` | Done | `finish_edits` | wired |

## Spectrum viewer (`x_splot`, `x_specplot`, `f_splot`)

IDL FIREHOSE opened xidl `x_splot` (`Flux/fire_telluric`, `fire_stdcombine`, `fire_echcombspec`,
`fire_1dspec /CHK`, `fire_long_combspec`, `Extract/fire_skymodel`, `fire_skyshift`, `f_extechopt`,
`fire_echextobj`) and its own copy `Utils/f_splot.pro`; `x_specpan`/`x_speczoom`/`xgetx_plt` are
also used by `Flux/fire_echfittell.pro`. The port is `gui/spec_viewer.py`:

| IDL | Qt / Python |
|---|---|
| `x_splot, x, y, YTWO=, /BLOCK, TITLE=` | `open_spectrum(src, second=, block=, title=)`; `src` = path, `SpecData`, or arrays `(wave, flux[, err])` |
| draw window | `SpectrumViewer` (embeddable `QWidget`): `FigureCanvasQTAgg`, control row (order, All orders, flux column, overlays, line, z, ?), cursor readout, message line |
| `state.xymnx` / `svxymnx` | `SpectrumViewer.xymnx` / `svxymnx` |
| keys `l r b t Z T/N z i o [ ] { } w W h H M space S U s u L * & P q` | same keys (see `HELP_TEXT`, shown with H or ?) |
| LMB / MMB / RMB = left / top / right (`f_splot`) | same; wheel zooms about the cursor (new) |
| (no orders in x_splot) | `.`/`,` or PageDown/PageUp next/previous order, `A` all-orders overview, `e k x 2` overlays (error, sky, telluric, 2nd), `f` objstruct flux column, `y` rescale y, `m` line markers, `M`/`C`/`F` mark Mg II / C IV / Fe II absorption systems at the cursor (`d`/`D` delete nearest / all; cleared by pan, order change, reset), `a a` stats (x_splot `M M`) |
| `x_helpwidg, state.help` | non-modal help dialog |
| `P` → `idl.ps` | `P` → file dialog (PNG/PDF/SVG/EPS) |
| `firehose-view <file>` (new) | `python -m firehose_pyro.gui.spec_viewer`; `--err --second --telluric --order --order-number --column --overview --screenshot` |

Main-window hook: `FirehoseWindow.spectrum_viewer_hook` (default `default_spectrum_viewer` →
`open_spectrum`; set to `None` to disable, or to any `callable(src, **kw)`), used by
`show_spectrum` (Combine results and double-click, Quicklook, telluric-tree "View spectrum").

Viewer deviations from IDL: the y autoscale (initial view, `[`/`]`, `y`) uses the 0.5–99.5
percentiles of the visible flux, ignoring pixels whose error is > 5× the median (IDL: min/max,
which order-edge spikes dominate); the initial x range is the span of non-zero flux; pixels with
flux 0 (or 1e-30) and no error are drawn as gaps; histogram drawing is the default (`h` toggles);
not ported: EW/AODM/Gaussian tools and the template overplots of `x_specplot`, the `a`/`d`
point editing of `f_splot` (fit-point editing belongs to the telluric panels).

## Image display (ds9 via XPA)

Tested against ds9 8.7 (macOS app bundle) with the XPA tools of a conda environment
(`tests/test_ds9_real.py`, marker `ds9`; screenshots in `~/DATA/FIRE/jan19_pyro/work/ds9/screenshots/`).

| IDL | Python (`gui/display.py`) |
|---|---|
| `xatv, img` | `Display.show_image` → temp FITS (numpy order unchanged) + `xpaset -p firehose file <path>` + `zoom to fit` |
| `xatv, min=, max=` / `/histeq` | `scale_args`: `scale linear` + `scale limits lo hi`; `scale mode zscale`; `scale histequ` + `scale mode minmax` |
| overlays (`xatvplot`, traces burned in at -10000) | region text → `xpaset firehose regions` (stdin): `edge_regions`, `trace_regions`/`objstr_regions`, `tilt_regions`, `seed_regions`, `point_regions` (open curves are `segment(...)`: ds9 has no `polyline`) |
| cursor input (`xatv_xy` SPACE, `f_splot` clicks) | `get_regions` (`xpaget firehose regions -format ds9 -system image`, parsed by `parse_regions`), `crosshair` (`crosshair image`), `imexam` (`imexam key coordinate image`, blocks until a key) |
| wave/sigma readout frames | `frame frameno N`, `lock crosshair image`, `lock frame image` |
| `/block` ("press q to continue") | `FirehoseWindow.prompt_continue` / `prompt_more` (Qt, GUI thread) |
| batch / no display | `NullDisplay` |

Programs: XPA tools from `--xpa-dir` / `$FIREHOSE_XPA_DIR`, then `PATH`, then `sys.prefix/bin`
and `$CONDA_PREFIX/bin`, then `/opt/homebrew/bin`, `/usr/local/bin`, the conda `fire_reduce`
env and other conda envs; ds9 from `--ds9` / `$FIREHOSE_DS9`, `PATH`, then
`/Applications/SAOImageDS9.app/Contents/MacOS/ds9`. `XPA_METHOD=local` is set for every
subprocess. ds9 is started as `ds9 -title firehose`, so the XPA name is `firehose` and a ds9
opened by the user (XPA name `ds9`) is never driven. `firehose --display auto` (default) uses
ds9 when the tools and ds9 are found; the first image starts ds9 if none is listening (and a new
one if the user closed it).

Loading: ds9 8.7 accepts `fits <path>` and `file <path>` with `xpaset -p` (both tested);
`LOAD_CMD = 'file'`, the command documented for file names in every ds9 version.

Orientation: processed frames (`np.rot90` of the raw frame) appear as in `xatv`: orders
vertical, order 31 at the left, blue at the bottom; numpy `img[j, i]` is ds9 pixel `(i+1, j+1)`
(checked pixel by pixel with `xpaget data image`).

### IDL `xatv` calls and their ds9 equivalents

| IDL call | Range | Hook → display |
|---|---|---|
| `fire_traceorders` `/CHK`: `xatv, tmp, /histeq` (edges burned in) | histeq | `trace.traceorders(chk=)` → `FirehoseWindow.trace_chk` → `Display.show_orders` (zscale; edges green/red curves, order numbers) |
| `fire_makeflat`: `xatv, illumflat, min=0.5, max=1.5`; `xatv, flat, min=0.9, max=1.1` | as IDL | `flat.makeflat(chk=)` `'display'` events → `FirehoseWindow.flat_chk` → `Display.flat_chk` |
| `fire_superflat` `/CHK`: `xatv, thismask*image, min=0.9, max=1.1` per flat | as IDL | `flat.superflat(chk=)` `'display'` (new event, same hook) |
| `fire_wavepix` check: `xatv, waveqa, min=-100, max=200` (1000 for the 2 narrowest orders), rectified arc with traced lines | as IDL | `tilts.wavepix(chk=)` stage `'traces'` → `FirehoseWindow.tilts_chk` → `Display.tilts_chk` (rectified order, x zoom to fit, y stretched; green fits, red measured points) |
| `fire_findobj` `CHK`: `xatv, tmp, min=-70, max=70` (traces/apertures burned in) | as IDL | `findobj.fire_findobj(chk=)` → `FirehoseWindow.findobj_chk` → `Display.findobj_chk` (+ trace/aperture curves, labels `a31`…) |
| `fire_findobj` `/INTER`/`PROF_TABINPUT`: `xatv_xy, img_minsky, min=-100, max=100, tset_slits=` | as IDL | `findobj_inter` → `aperture_tool.make_findobj_inter` (image + order edges, ds9 region mode) + `ApertureDialog` |
| `fire_echextobj` `CHK`: `xatv, (sci-sky)*(omask>0), min=-50, max=200`; `xatv, (sci-sky-obj)*sqrt(modelivar)*(omask>0), min=-6, max=6` | as IDL | new `PipelineCallbacks.extract_chk` (`pipeline.extract_check_images`) → `Display.extract_chk` (frames 1 and 2, crosshair locked) |
| `fire_skymodel`, `fire_localskysub`, `f_extapprof`, `f_extechopt`, `f_fntobj` debug `xatv`s | | not hooked (debug-only code paths, no FIREHOSE preference reaches them) |

### Interactive tools

**Object apertures** (`gui/aperture_tool.py`, `chkobj` 2 "Interactive/User Fit" and 3
"Interpolation Table"; IDL `xatv_xy` keys in brackets): the frame and the order edges are in
ds9 (region mode). Marks [SPACE] come from point (or any) regions placed in ds9 ("Get marks
from ds9"), the ds9 crosshair ("Add crosshair"), clicks on the dialog's spatial-profile plot,
or typed rows (order, slit fraction) — the interpolation table. The centre vs order [O] is
the mark itself, the mean, a line or a quadratic (IDL: 1/2/3/>3 marks); the aperture [A] is in
pixels (radius, 1..30) or arcsec FWHM (per-order slit-width fit), default 10 pixels as IDL.
"Profile fit" [B/T + `x1dfit` BSPLIN] smashes the order's profile over a row range and fits a
cubic B-spline (knot spacing in slit fraction); "Extract with fitted profile" returns
`prof_fit`. "Show in ds9" draws traces and apertures. "Use apertures" returns
`{'xx','yy','box_rad'}` (or `{'prof_fit'}`) to `fire_findobj`; "Automatic finding" returns
None (automated finder); "Skip exposure" skips the frame.

**Slit edges** (`gui/edge_editor.py`, Trace tab "Interactive"): a plot of the saw-tooth cut
`fsum` with left (green) and right (red) seeds: left click adds a left seed, right/shift click
a right seed, drag moves, ctrl/cmd click or `d` deletes; seeds snap to the nearest extremum
("Snap to peak"); both lists are editable text. "Show in ds9" draws the trace image and the
seeds as short line regions at the reference row; seeds moved, deleted or created in ds9 come
back with "Read from ds9" (new regions are classified left/right by the sign of `fsum`). OK
checks IDL's conditions (21 of each, > 40 pixels apart) and asks "Try again (exit if no)?";
No/Cancel returns the automatic seeds.

## Deviations from the IDL GUI

Layout:

* Native platform style (owner decision; the plan's "Fusion" note is superseded). On macOS
  the menu bar is the global one, Ctrl shortcuts are Cmd, and big buttons draw as bevel buttons.
* The Setup rows use a grid so the text fields line up (IDL padded labels with spaces).
* The Structure-tab lists show file names; the full path is the item data and tooltip (IDL
  showed full paths, which were cut off at 30 characters).
* The preference rows use a grid per frame so the combo boxes line up.
* New: status bar with the running job and a Cancel button.
* Structure editor: a Cancel button and a "Show all fields" switch were added, and cells can
  be edited in place. The IDL list's fixed-format rows became table columns.

Behaviour (IDL quirks fixed rather than copied):

* Long jobs run on a worker thread (the IDL window froze during runs).
* Terminal interactions became dialogs: Set Title (`READ`), Play with firestrct (`stop`), and
  the no-catalog warning (`stop`, now a Yes/No question).
* A bad Redux Directory entry is reset to the cwd. IDL reset it to the raw default `../Raw/`.
* Double-clicking a telluric leaf uses the Reset/Quick checkboxes and the raw path. IDL passed
  undefined `clobber`, `quick`, `name` and `rawpath` variables there.
* The Verbosity combo boxes of the preferences set logger levels. In IDL they had no event
  case, so they did nothing.
* Relative structure file names resolve against the Redux Directory (IDL: the process cwd).
* Quicklook plots a 1D product in the spectrum viewer. For anything else it also shows the
  frame in ds9 when a display is available and, like IDL, reports "not yet implemented".
* New spectrum-viewer entry points: Combine results open automatically, double-click on a
  Combine target, right-click "View spectrum" on a telluric-tree leaf.

Display and interactive tools:

* Trace check: zscale instead of histeq (ds9's `histequ` over min..max was nearly blank on
  real frames); overlays are region curves rather than pixels set to -10000 (the science code
  still burns them into the `fire_findobj` check image, as IDL).
* Repeated displays (slit tilts per order, flats per frame, extraction per exposure) offer
  "Stop showing these" for the rest of the run.
* Extraction display: IDL had no widget for `chkext`; a "User interaction" row was added to
  the Spectral Extraction frame of the preferences.
* Aperture tool: sub-pixel traces `left + frac*(right-left)` (IDL: the integer column nearest
  `frac`); each order uses its own fitted slit fraction (IDL fitted, then used the first
  order's value `xprof[0]` everywhere); the profile range is given in rows (IDL: wavelengths at
  two marks, the same range within one order); `x1dfit`'s interactive B-spline is a
  least-squares cubic B-spline with a user-set knot spacing; "Automatic finding" (returns
  None) and "Skip exposure" are new (IDL crashed without marks).
* Edge editor: both edge sets in one plot (IDL: two `f_splot` sessions), with snapping and ds9
  editing; the `x_fndpeaks` fallback of IDL is not ported (the editor opens with whatever was
  found, possibly nothing).
* Not ported: the dead `select_flats` case (it referenced an undefined `targetfiles`) and the
  `if (0)` widget blocks (old Telluric/Combine standard-star forms, Extract checkboxes).
