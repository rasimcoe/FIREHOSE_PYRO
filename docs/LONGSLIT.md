# Prism (low-dispersion) mode — beta

FIREHOSE_PYRO 1.1 adds FIRE's prism (low-dispersion, longslit) mode: a port of the IDL
`firehose_ld` window and its routines (`LowDispersion/` in IDL FIREHOSE), plus telluric correction and
combining inside the same window.

> **Beta.** The prism mode has been checked against one IDL reduction (one night, 2026, science
> target + an A0 V standard). Shapes agree within a few per cent from 0.85 to 1.75 µm; known
> differences beyond 2 µm are listed [below](#known-differences-and-limitations). Please report
> problems with your data.

## Running it

```sh
cd /path/to/redux && firehose-ld          # Raw Directory defaults to ../Raw/ as in IDL
firehose-ld --raw RAWDIR --redux REDUXDIR [--display auto|ds9|none]
```

The window has the IDL layout. Fill in the fields (Browse picks from the Raw directory; flat
fields take several files separated by commas or spaces), then press the buttons in order:

| Button | Does | Writes (in the Redux directory) |
|---|---|---|
| Trace Slit | finds the slit edges on the first red flat | `Flat/Slit_####.fits` |
| Solve Arc | wavelength solution (archived NeAr solution, re-identified) and line tilts | `Arcs/ArcImg_####.fits` |
| Make Flat | blends the blue and red dome flats, builds the pixel flat | `Flat/PixFlat_####.fits` |
| Find Object | sky model, cosmic rays, object trace | `Final/F_####.fits` |
| Extract | local sky and optimal extraction | `Final/F_####.fits`, `Object/ObjStr_####.fits`, `Object/Spec_####.fits` (SpeX format: µm, flux, σ) |
| Combine *(new)* | combines several exposures (choose `Final/F_*.fits`) | `Object/coadd_<object>.fits` |
| Telluric *(new)* | `fire_xtellcor_ld` with an A0 V standard | `Final/<name>.fits` (corrected), `<name>_tellcor.fits`, `<name>_vega.fits` |

Solve Arc and Make Flat must be run once per arc and per flat set; Find Object and Extract once
per exposure (change the Object field and press both again). Fill **Sky (optional)** with the nod
partner to subtract A−B instead of a sky model (see below).

**Preferences** (Options ▸ Preferences) has the IDL rows — arc interaction, flat inspection and
red/blue transition row, object finding, extraction style, clobber — and an *Advanced* box with the
port's options: fix IDL bugs, the pixel-flat wavelength cut, the wavelength fit order and
extrapolation, the telluric kernel FWHM and the standard's v sin i.

* *Arc: User Reidentify* opens the line identification window (a port of `x_identify`, same keys:
  m/M mark, d/D delete, F fit, L auto-identify more, q done).
* *Flat: User Inspect* shows the pixel flat in ds9; *Object: Inspect Results* shows the sky-subtracted
  frame with the trace. Extract opens the spectrum viewer.

From Python, `firehose_pyro.longslit.pipeline` has one function per button (`trace_slit`,
`solve_arc`, `make_flat`, `find_object`, `extract`, `combine`, `telluric`), taking an `LDSetup`
(the window's fields) and `LDPrefs` (Preferences).

## Changes from IDL FIREHOSE (prism)

IDL bugs fixed by default (Preferences ▸ Advanced ▸ "Fix known IDL bugs" turns them off):

* **The pixel flat was applied rotated by 90°** in IDL, so IDL prism reductions were in effect not
  flat-fielded. The port applies it in the right orientation.
* **Only the first flat of each lamp was used** (the combine tested an undefined variable). All
  flats are now sigma-clip combined.
* **No exposure-time division.** IDL telluric-corrected spectra came out too bright by
  `EXPTIME_science / EXPTIME_standard` (126.8 on the test night). Port spectra are per second.
* The A−B variance now includes the sky frame; several objects on the slit no longer stop the
  reduction (the brightest is kept); `long_flatfield_specillum` no longer mixes sorted and unsorted
  arrays.

Changed defaults (owner decisions):

* **Pixel flat = 1.0 above 2.0 µm**, where the dome lamps are faint and the flat added noise
  instead of removing it (Preferences ▸ Advanced ▸ "Pixel flat up to").
* **Wavelengths:** IDL always went through the interactive line identification (it hard-coded
  `/ARC_INTER`); the port fits the re-identified lines automatically unless *User Reidentify* is
  set. The fit is a polynomial of order 8 (IDL's archived fit: Chebyshev order 6 refit by hand),
  continued **quadratically beyond the last arc line** (rows above ≈ 1955, λ > 2.44 µm), where a
  high-order polynomial runs away.
* The blue flat is whichever flat set is brighter at the blue end (swapped with a warning).
* Read noise from the header (`ENOISE`, 15 e⁻) in the extraction.

## Known differences and limitations

Measured on the test night (six science frames, three standard frames), against the IDL final
spectrum of the same data:

* **Shape:** ours/IDL = 1.00 at 0.85–1.75 µm, 0.89 at 2.05–2.3 µm and 0.68 at 2.3–2.45 µm (normalised
  at 1.0–1.3 µm), the same with sky-model or A−B sky subtraction. Not yet explained; candidates are the
  flat (IDL's was applied rotated), the telluric kernel and the extrapolated wavelengths beyond 2.44 µm.
* **Absolute level:** IDL/ours = 161 after the exposure-time fix, against the expected 126.8.
* **Noise.** The error bars match the measured noise of independent exposures to 10–20% (the
  scatter between two exposures at the same nod position is 1.1–1.2× the propagated σ). In J
  (0.85–1.33 µm) the measured S/N is 1.75× IDL's (55 vs 31 per pixel in the corrected coadd), as the
  error bars say. In H and K, however, there is an extra **fixed pattern with a period of two
  detector rows** that is the same in every exposure at the same nod position. It is present in the
  sky-subtracted 2-D frames (not created by the extraction), it is not removed by A−B subtraction, and
  it is not included in σ. It reaches ~15% of the object flux per pixel in H and ~30% in K, so the
  measured K-band S/N (5.5 per pixel in the corrected coadd) is well below the σ-based value (18) and
  below IDL's (8.4). Until this is fixed, do not rely on the per-pixel σ beyond 1.5 µm; estimate
  the noise from the spectrum or from exposures at opposite nod positions.

Not yet ported:

* *User Specify* / *User Initial Guess* object finding (placing apertures with ds9 clicks): they
  fall back to *Inspect Results*.
* The two boxcar extraction styles (only *Optimal Weighting*).
* Batch reduction of a whole night.
