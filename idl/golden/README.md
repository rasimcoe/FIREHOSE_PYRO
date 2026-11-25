# Producing golden reference data (IDL)

The Python port is validated stage by stage against the legacy IDL pipeline.
That only works while a machine with IDL + xidl + idlutils + FIREHOSE still
runs, so this step comes first.

You run the normal FIREHOSE GUI once per night, with an instrumented copy of
`fire_pipe.pro` that also saves the in-memory intermediates. Calibration and
final products (orders, flats, arcs, extracted and telluric-corrected spectra)
are already written to the reduction directory by IDL. The dumps add the
per-exposure intermediates that IDL never saves:

| Dump (`<frame>/<tag>.fits`) | Contents |
|---|---|
| `tset_slits` | order-boundary trace set used for the frame |
| `waveimg` | wavelength image (log10 Å) used for the frame |
| `proc_sci`, `proc_sky`, `proc_tel`, `proc_ref` | processed frame + inverse variance (+ raw header) |
| `proc_arc` | processed arc (OH sky or ThAr) used for the tilts |
| `piximg`, `sky_piximg` | slit-tilt pixel image |
| `skymodel`, `refsky` | 2D sky model |
| `findobj` | object structure + the image it was found on |
| `echextobj` | object structure after extraction + output file names |

Repeated stages for the same frame are numbered `<tag>_1.fits`, `<tag>_2.fits`, and so on.

## What to reduce

Choose 2–3 nights that between them cover:
- an A0V telluric standard with both OH and ThAr wavelength calibration,
- a faint target (sky-dominated, optimal extraction),
- a bright target (boxcar / `/STD` path),
- separate sky exposures, if you use them (the `SEP_SKY_EXP` path).

Smaller is better, as long as those paths are covered: a few science frames
per night is plenty.

## Steps

1. **Install the hooks** (once). Copy or clone this repo's `idl/golden/pro`
   directory to the IDL machine and put it **ahead of** FIREHOSE on the IDL path:

   ```sh
   export IDL_PATH="+/path/to/FIREHOSE_PYRO/idl/golden/pro:$IDL_PATH"
   ```

   Check in IDL that the instrumented version is the one being found:
   `IDL> print, file_which('fire_pipe.pro')` should print the `idl/golden/pro` path.

2. **Turn dumping on** for this night (use an empty directory):

   ```sh
   export FIRE_GOLDEN_DIR=/path/to/golden_dumps/<night>
   ```

   With `FIRE_GOLDEN_DIR` unset, the instrumented pipeline behaves exactly like
   the original.

3. **Reduce from scratch** in a clean reduction directory with the normal
   GUI: Trace → Flats → Structure → Extract (all targets *and* tellurics) →
   Telluric → Combine. Prefer non-interactive defaults where you'd normally
   accept them. Write down every interactive choice you make (telluric
   velocity shift, scaling, excluded frames, ...) in a notes file. The Python
   tests need these to reproduce the run.

4. **Package it:**

   ```sh
   bash /path/to/FIREHOSE_PYRO/idl/golden/pack_golden.sh <night_label> <redux_dir> <raw_dir> notes.txt
   ```

   This writes `<night_label>.tar.gz` containing the reduction directory, the
   dumps, the raw frames and a `PROVENANCE.txt` (FIREHOSE/xidl/idlutils
   versions). Set `SKIP_RAW=1` to leave the raw frames out if they're
   available elsewhere.

5. Put the tarball where the tests can reach it (lab server, Box, Zenodo
   draft) and tell us where.

## Regenerating the instrumented `fire_pipe.pro`

`pro/fire_pipe.pro` is generated from legacy `Utils/fire_pipe.pro` (commit
`650b720`). If the legacy file changes, regenerate it:

```sh
python idl/golden/make_golden_fire_pipe.py /path/to/legacy/FIREHOSE
```

The generator checks that every expected stage was found exactly the expected
number of times, and refuses to write if not.
