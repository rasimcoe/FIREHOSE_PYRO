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
| `gui/display.py` | `Display` interface, `NullDisplay` (headless), `XPADisplay` (ds9 via `xpaset`/`xpaget`) |
| `gui/help_text.py` | `fire_help` and preference help texts, verbatim |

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
| Trace Orders (`go_trace`) | `QPushButton` | `on_go_trace` → `echelle.trace.findslits` (worker); several flats are combined with `echelle.flat.combine_flats` first; writes `Flat/Orders_N.fits`, `Flat/OStr_fire_N.fits`; with ds9 the traces are shown (`Display.show_orders`) and a Continue prompt replaces "press q" | wired |
| Interactive (`trace_inter_tog`) | `QCheckBox` | passes `FirehoseWindow.trace_edit_hook` as `edit_edges` | stub (Phase 6 hook; warns and traces automatically) |

## Flats tab

| IDL | Qt | Handler | Status |
|---|---|---|---|
| Flat Field Files (40×4) + Browse (`flat_pick`) | `QPlainTextEdit` + `QFileDialog` | `on_flat_pick` | wired |
| Illum Flat Files (40×4) + Browse (`illum_flat_pick`) | same | `on_illum_flat_pick` | wired |
| Slit Tilt File (40×1) + Browse (`pix_arc_pick`) | `QLineEdit` + `QFileDialog` | `on_pix_arc_pick` | wired |
| Order Mask (40×1) + Browse (`omsk_pick`, filter `Orders*.fits` in `redux/Flat`) | same | `on_omsk_pick` | wired |
| Make Flat Field (`go_flat`) | `QPushButton` | `on_go_flat` → `echelle.calibrate.calibrate_night(steps=('tilts','flats'), orderfile=<Order Mask>)` (worker): slit tilts (`fire_makescipix`), illumination flat with the Orders rewrite, pixel flat | wired |
| Interactive (`flat_inter_tog`) | `QCheckBox` | shows the illumination and pixel flats in ds9 afterwards | wired (per-order plots: Phase 6) |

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
| Run Pipeline (`go_pipe`, 350×150) | `QPushButton` 350×150 | `on_go_pipe` → `echelle.pipeline.FirePipe(...).run(targets)` (worker), prefs from `GuiPrefs.to_pipeline_prefs(base_prefs)`; nothing selected → "Reducing ALL objects.  Proceed?" | wired |
| Reduce ONLY these objects `WIDGET_LIST(/multiple, 50×8)` | `QListWidget` | `refresh_targets` (`target_list`: objects by `obj_id >= 0`, sorted by id) | wired |
| Preferences (`fire_pipe_preferences`) | `QPushButton` | `on_fire_pipe_preferences` → `PrefsDialog` | wired |
| (IDL `if (0)` block: Interactive/Clobber/Boxcar/Verbose/Make Plots buttons) | not built (dead code in IDL) | | — |

Pipeline callbacks (`FirehoseWindow.pipeline_callbacks`):

| `PipelineCallbacks` field | GUI implementation | Status |
|---|---|---|
| `status` | cancel check (`CancelToken.check`); the message itself arrives through logging | wired |
| `siren` | not needed (pipeline sirens are ERROR log records → boxed in the pane) | — |
| `match_skies` | `SkyMatchDialog` on the GUI thread (`GuiBridge`) | wired |
| `findobj_chk` (Inspect results) | image to ds9 + Continue prompt | wired |
| `findobj_inter` (Interactive/User Fit, Interpolation Table) | `findobj_inter_hook` (None → automated finder, warning) | stub (Phase 6) |
| `tilts_chk` (slit-tilt Inspect/Debug) | none (plots) | stub (Phase 6, warning) |
| `box_rad_fix` | `QInputDialog.getDouble` on the GUI thread | wired |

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
| (`extverb`, no widget) | 0 | `chkext` |
| "?" buttons (`x_helpwidg`) | non-modal `QMessageBox`, IDL text | |
| Exit Prefs (`quit_prefs`) | closes | |

Port options not in the IDL dialog (`oh_from_struct`, `archive_shift`, `tweak_level`, ...) come
from `firehose --idl2019` / `--prefs prefs.toml` (`FirehoseWindow.base_prefs`); the dialog sets
the IDL fields on top.

## Telluric tab

| IDL | Qt | Handler | Status |
|---|---|---|---|
| Correct Tellurics (`go_sensfunc`, 350×100) | `QPushButton` 350×100 | `on_go_sensfunc` → lazy `firehose_pyro.telluric.fire_telluric` (or `run_telluric`) | wired |
| Choose targets to calibrate tellurics `WIDGET_TREE(ysize=140)` | `QTreeWidget` (height 140): object folders, `Obj_NNNN.fits` leaves | `populate_telluric_tree` / `extracted_tree` | wired |
| double-click on a leaf (`telluric_leaf`, `ev.clicks EQ 2`) | `itemDoubleClicked` | `on_telluric_leaf` → `on_go_sensfunc` | wired (IDL passed undefined `clobber`/`quick`/`rawpath` here; the checkbox values are used) |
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
| spectrum display | `spectrum_viewer_hook` passed as `viewer=` | stub (Phase 6) |

Expected Phase-4 call: `fire_guicombine(fs, targs=, orders=, reduxdir=, viewer=)`.

## Quicklook tab

| IDL | Qt | Handler | Status |
|---|---|---|---|
| Quicklook Target (40) + Browse (`ql_file_pick`) | `QLineEdit` + `QFileDialog` | `on_ql_file_pick` | wired |
| Quicklook (`go_ql`) | `QPushButton` | `on_go_ql`: siren "Quick look not yet implemented!" (as IDL); with ds9 the raw frame is also shown | wired (IDL-equivalent) |

## Structure editor (`fire_editstrct`)

| IDL | Qt | Python | Status |
|---|---|---|---|
| window title `fire_editstrct` | `StructEditor` (`QDialog`) | | wired |
| toolbar: Change ObjID / Change Type / Change Name / Change Telluric / Change Arc / Done | same buttons, same order (+ Cancel) | `change_objid`, `change_type` (`x_guilist` LD/FLAT/SCIENCE/ARC/TELL/Unknown/SKY), `change_name` (adopts an existing `obj_id`), `change_telluric` (`TFILES` + `TARCS`), `change_arc` (`ARCFILE`/`ARCS`, TELL → users' `TARCS`) | wired |
| `WIDGET_LIST(/MULTIPLE, xsize=120, ysize<=30)` with columns Index Filename Object Type Exp. Slit Obj.ID Telluric.Frames Arc | `QTableView` on `FireStructModel`, same columns; "Show all fields" shows every FireStruct field; cells editable in place | `FireStructModel.setData` → `FireRecord.set` | wired |
| on exit: `update_firestrct_flat_arc_info`, `update_firestrct_tell_info`, `mwrfits` to `fitsname` | Done | `finish_edits` | wired |

## Image display (ds9 via XPA)

| IDL | Python (`gui/display.py`) |
|---|---|
| `xatv, img` | `Display.show_image` → temp FITS + `xpaset -p ds9 fits <file>` |
| `xatv, min=, max=` / histeq | `scale_args`: `scale limits lo hi`, `scale mode zscale`, `scale histequ` |
| trace/aperture overlays (`xatvplot`) | `order_regions` / `point_regions` → `xpaset ds9 regions` (stdin) |
| wave/sigma readout frames | `frame new`, `lock crosshair image` |
| `/block` ("press q to continue") | `FirehoseWindow.prompt_continue` (Qt dialog, GUI thread) |
| batch / no display | `NullDisplay` |

`XPA_METHOD=local` is set in the subprocess environment. `firehose --display auto` (default)
uses ds9 when `xpaset`/`xpaget`/`xpaaccess` are on the PATH; `XPADisplay.launch()` starts ds9
if none is listening. The command strings are unit-tested without ds9 (`tests/test_gui.py`);
they have not yet been run against a real ds9 (not installed on the development machine).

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
* Quicklook also shows the frame in ds9 when a display is available. Like IDL, it still
  reports "not yet implemented".
* Not ported: the dead `select_flats` case (it referenced an undefined `targetfiles`) and the
  `if (0)` widget blocks (old Telluric/Combine standard-star forms, Extract checkboxes).
