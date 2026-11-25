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
apply_illumflat = true
helio_mode = "correct"     # or "idl"
save_global_sky = false    # also write Final/gsky####.fits.gz
```

Precedence: defaults < `--idl2019` < `--prefs` < explicit options. The interactive modes
(`chkobj` 1–3, tilt/arc displays) need callbacks from the GUI; headless they fall back to
the automated behaviour. `chkobj = 4` traces the object on the frame named in the record's
`OBJTRACEFILE`.

### `--idl2019`

Reproduces the IDL reduction of January 2019 (see `docs/PUNCHLIST.md`): `OH_CAL` read from
the struct (the IDL source forces ThAr), archive shift `auto` (44), flat-edge tweak
level 0.8, the order-11 trace offset 0.05, IDL's heliocentric velocities, gain 1.2, and the
illumination flat applied to telluric frames but **not** to science frames (that is the only way the
2019 `Final` images are reproduced bit-exactly).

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
