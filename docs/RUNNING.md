# Reducing a night from the command line

`firehose-run` is the headless equivalent of the IDL GUI's "Run pipeline" button
(`fire_pipe`): for each selected science frame it makes (or reuses) the wavelength
solution, maps the slit tilts, fits the sky, finds the object and extracts it, then
extracts the frame's telluric standards. Products have the IDL names and layout, so an
IDL `redux/` directory and a `firehose-run` one can be used interchangeably.

If the console script isn't installed, use `python -m firehose_pyro.cli` instead.

## What you need

- the raw frames (`fire_NNNN.fits`);
- a FireStruct (`firestrct.fits`) written by the IDL GUI or by `firehose_pyro.io.mkstrct`.
  It lists each science frame's arcs, flats, illumination flats, tellurics and telluric
  arcs, and says whether to calibrate on OH lines (`OH_CAL`).
- the flat-field products in `<redux>/Flat/` (`Orders_*.fits`, `Pixflat_*.fits`,
  `Illumflat_*.fits`), or `--calibrate` to build them.

Paths in the FireStruct that point to another machine (e.g. `/data/fire/jan19/redux//Flat/...`)
are re-rooted onto `--redux`; `--raw` overrides `RAWPATH`.

## Typical runs

Reduce everything, building missing calibrations first:

```sh
firehose-run firestrct.fits --raw /data/FIRE/jan19/Raw --redux /data/FIRE/jan19/redux \
    --calibrate --tilt-arc 3002
```

The slit-tilt frame (`--tilt-arc`, a ThAr exposure) is chosen by hand in the IDL GUI and
isn't recorded in the FireStruct, so it must be given whenever the flats are built. The
trace flat defaults to the number in the `Orders_NNNN.fits` name (`--trace-flat` overrides).

Only some targets, or some frames (ranges allowed):

```sh
firehose-run firestrct.fits --raw RAW --redux REDUX --targets J1104+2134 HD109055
firehose-run firestrct.fits --raw RAW --redux REDUX --frames 3023-3055
```

Existing wavelength solutions (`Arcs/ArcImg*.fits.gz`) and extractions (`Object/Obj_*.fits`)
are reused; `--clobber` redoes them (IDL `/CLOBBER`). Each telluric is extracted once per
run even if several science frames list it.

## Preferences

The IDL "Extraction Preferences" window becomes `PipelinePrefs`
(`firehose_pyro.echelle.pipeline`). Set them in a TOML file with `--prefs`:

```toml
[pipeline]
clobber = false
bright = false             # boxcar extraction of science frames (IDL "Boxcar (Bright objs)")
sep_sky_exp = false        # sky model from a matched SKY exposure
auto_match_skies = true    # ...matched to the nearest SKY frame in time (no GUI)
chkobj = 0                 # 0 automated, 1 inspect, 2 interactive, 3 table, 4 reference star
oh_from_struct = true      # use OH_CAL from the FireStruct
fix_idl_bugs = true        # fix the known IDL bugs (PUNCHLIST 9, 10, 19, 24, 28); false = reproduce them
archive_shift = "auto"     # fire_ordermask archive shift (44 + measured drift); 34 = IDL source
tweak_level = 0.8          # flat-edge tweak threshold (IDL source: 0.9)
apply_illumflat = true
helio_mode = "correct"     # or "idl"
save_global_sky = false    # also write Final/gsky####.fits.gz
nod_orders = [11]          # orders sky-subtracted with the nod partner (A-B); "none" = sky model everywhere
nod_resid_npoly = 1        # slit-position order of the A-B residual sky model (1 = constant)
profile_from_order = "11:12"   # order 11's object profile from order 12's fit; "none" = each order its own
```

Precedence: defaults < `--idl2019` < `--prefs` < explicit options. The interactive modes
(`chkobj` 1–3, tilt/arc displays) need callbacks from the GUI; headless they fall back to
the automated behaviour. `chkobj = 4` traces the object on the frame named in the record's
`OBJTRACEFILE`.

### Order 11: nod-partner subtraction (`--nod-orders`)

In order 11 (K band) the thermal sky is 5–20× a faint quasar and the object fills most of the
short slit, so a sky model made from one frame cannot pin down the sky under the object (PUNCHLIST
59). By default (owner decision 2026-11-27) the pipeline therefore subtracts the **nod partner**
(A−B) in order 11 and keeps the sky model in all other orders (A−B costs √2 in noise in the
read-noise-limited orders). `--nod-orders none` (or `nod_orders = "none"`, the GUI's Preferences ▸
Advanced ▸ "Order 11 sky" ▸ "Sky model (IDL)", or `--idl2019`) gives the IDL behaviour;
`--nod-orders 11 12` adds orders.

The partner is the nearest frame (in frame number; ties → the later one) of the same OBJECT with
the same EXPTIME (±1%) that is verified to be at the other nod position: in order 15 the
difference image must show a significant negative trace more than 0.15 of the slit away from the
object (the SLITPOS header keyword is not used; it is unreliable). Without a valid partner the frame
keeps the sky model, with a warning. The pairing is logged (`[1029] order 11: nod partner fire_1030
(B at 0.71; ...)`) and recorded in the `Final` and `Obj` headers: `NODPART` (partner file, or
`NONE`), `NODORDS`, `NODXNEG`/`NODXOBJ` (partner/object slit position in order 15) and a HISTORY
line. What is left of the sky in A−B (the sky change between the exposures) is modelled
PypeIt-style: a B-spline along the order (tilted pixel coordinate), constant across the slit by
default (`nod_resid_npoly`), fitted with both traces and the slit edges masked; the extraction
subtracts it and refines it by a constant. The variance includes the sky and read noise of both
frames. As in every other order, the `Final` sky image (ext 2) and the object file's `SKY` hold the
frame's own sky model, and ext 0 − ext 2 is the sky-subtracted frame (here A − B − residual sky).
Tellurics are not nod-subtracted. Details: `firehose_pyro.echelle.nod`.

### Order 11: profile from order 12 (`--profile-from`)

`fire_gprofile`'s fitted order-11 profile comes out much broader than the data on faint objects
(peak/area 0.18 vs 0.26 on J0439), which inflates the optimal flux. By default order 11 therefore
uses order 12's fitted profile: its median shape in slit fraction relative to the trace, recentred
on order 11's trace and stretched to order 11's slit width in pixels (order 11 is extracted right
after order 12). `--profile-from none` (or `profile_from_order = "none"`, Preferences ▸ Advanced ▸
"Order 11 profile" ▸ "Own fit (IDL)", or `--idl2019`) fits every order's own profile;
`--profile-from 11:12 13:12` adds orders. Optimal extraction only.

### `--idl2019`

Reproduces the IDL reduction of January 2019 (see `docs/PUNCHLIST.md`): `OH_CAL` read from
the struct (the IDL source forces ThAr), archive shift `auto` (44), flat-edge tweak
level 0.8, the order-11 trace offset 0.05, IDL's heliocentric velocities, gain 1.2, and the
illumination flat applied to telluric frames but **not** to science frames (that is the only way the
2019 `Final` images are reproduced bit-exactly), the known IDL bugs kept (`fix_idl_bugs = false`), and
the sky model in every order (no nod subtraction, `nod_orders = ()`) and every order's own profile
(`profile_from_order = {}`).

By default (owner decision 2026-11-27) the known IDL bugs are fixed: slit tilts (full 4×3 surface,
PUNCHLIST 9, 10), the order-11 template shift in the arc fit (19), the sky breakpoint-spacing creep (24)
and four extraction bugs (28). In the GUI the same switch (`--idl2019` or `fix_idl_bugs` in `--prefs`)
also controls the telluric step (exposure combine 47: robust by default, IDL with the switch; Auto-fit windows 48, SKY not re-multiplied and
`SHIFTnn` labelled by order 49b/c, each order's own line-scale curve 52) and the combine step (overlap
sigma, 40). `Tel_*_tellspec.fits` files record the `SHIFTnn` convention in `SHIFTLAB`; files without it
(IDL) are read with the IDL (index) convention.

## Parallel reduction (Ray)

Science frames can be reduced in parallel, one [Ray](https://www.ray.io/) task per science frame
(the frame, then its tellurics). Ray is an optional extra:

```sh
pip install 'firehose-pyro[ray]'          # ray[default] >= 2.44
firehose-run firestrct.fits --raw RAW --redux REDUX --frames 2046-2048 --parallel --workers 3
```

- `--parallel` starts a local Ray on this computer with `--workers N` CPUs (default
  `min(6, number of CPUs)`) and keeps `N` frames in flight. `--ray-address auto` joins a Ray cluster
  that is already running instead (Slurm: `docs/SLURM.md`). In TOML: `parallel = true`,
  `nworkers = 3`, `ray_address = "auto"`. In the GUI: Preferences ▸ Parallel processing.
- Without Ray installed, or with interactive checks switched on (slit-tilt or extraction
  inspection, interactive object finding), the run says so and runs serially. `--idl2019` does not
  switch parallel on. The serial loop is unchanged and remains the default.
- **Calibrations first.** The flats must exist (or use `--calibrate`, which runs before the
  fan-out). Wavelength solutions that several reductions would write — a ThAr `ArcImg` shared by
  several science frames, a telluric arc shared by several telluric frames — are built once, on the
  coordinator, before any task starts; each science frame's own OH solution is made in its task.
- **Tellurics** shared by several science frames are extracted once: the first task that needs a
  telluric claims it, the others skip it ("already visited"), as in a serial run. If the science
  frame is skipped or fails, its tellurics are not reduced by its task (IDL rule); another frame
  that lists them reduces them.
- **FireStruct.** Tasks work on copies of their records and return the fields they set (product
  names); only the coordinator updates the FireStruct (`--save-struct` writes it at the end).
- **Messages.** Each task's status lines appear in the log as `[NNNN] ...`; the detailed per-step
  INFO log of the workers is not collected (warnings and tracebacks go to the terminal).
- **Cancel** (GUI: Cancel button): tasks stop at the next step or extracted order (nothing
  half-written), tasks not started are cancelled, and a task that has not stopped after 2 minutes
  is killed. Only frames whose science reduction finished are recorded in the FireStruct; the log
  lists the frames that finished.
- Live extraction plots are not shown in parallel runs.

The products are the same as a serial run's. Checked on J0910-0414 (2046, 2047, with their
tellurics 2050/2051; default preferences + clobber): serial and Ray (2 workers) `Object/`,
`Final/` and `Arcs/` products identical, data and headers, and the same FireStruct. One
documented difference: with `--clobber`, a ThAr solution shared by several science frames is built
once, tweaked (`fire_thar_tweak`) with the first frame's OH lines; the serial loop rebuilds it for
every frame (the file keeps the last frame's tweak). Without `--clobber` both behave the same.

The same holds for 2046–2048 with 3 workers. Timing on the owner's laptop (18 cores), J0910-0414
2046–2048 with their two tellurics (5 extractions), default preferences + clobber (2026-11-27):

| run | wall time |
|---|---|
| serial | 588 s |
| Ray, 3 workers | 231 s (2.5×; includes ~6 s Ray start-up and the shared telluric arc built first) |

The run cannot be faster than its longest task (here a science frame plus one telluric, ~3.7 min);
with more frames than workers the speed-up approaches the number of workers.

## Output

```
redux/
  Flat/    Orders_NNNN.fits  OStr_fire_NNNN.fits  Pixflat_*.fits  Illumflat_*.fits  piximg_flats_*.fits
  Arcs/    ArcNNNN.fits  Arc_sol_NNNN.fits  ArcImgNNNN.fits.gz   (log10 wavelength image per exposure)
  Final/   fNNNN.fits.gz   (sciimg, sciivar, sky, piximg, modelivar, objimage, outmask, profile)
  Object/  Obj_NNNN.fits   (one row per order: WAVE, FX, VAR, SKY, TRACE, ...)
```

At the end a table lists every exposure as `done`, `exists` (reused), `skipped` (an
IDL-style "Skipping this exposure" condition, e.g. missing arc or order mask) or `failed`
(unexpected error, logged with a traceback); the exit status is 1 if anything was skipped
or failed. `--log FILE` keeps the log, `--save-struct FILE` writes the FireStruct with the
product names filled in, and `--debug` re-raises the first error instead of skipping.

Telluric correction and combining (`xtellcor`, `fire_combspec`) are later steps and not part
of `firehose-run` yet.
