# Changelog

## 1.1.2 (2026-12-01)

Fixes from the first external echelle reports.

* Fix: telluric spectra combined from several exposures had one-pixel dips that printed into the
  telluric-corrected science spectra as spikes. The combine (`fire_stdcombine`) now scales each
  exposure by a constant to the brightest one, measures the noise locally, rejects values more than
  3σ from the per-pixel median (with two exposures: a one-pixel feature only one of them shows), and
  averages the rest, with the variance propagated. IDL's combine kept the higher value wherever two
  exposures disagreed (19% of pixels, biased high); the 1.0–1.1 port kept the lower one. `--idl2019`
  still reproduces IDL. Re-run the telluric step (Telluric tab, "Reset Telluric Correction") to
  rebuild existing `Obj_####_####.fits` and `Tel_*` files; extractions are not affected.
* Fix: an exposure whose wavelength solution had non-finite values (e.g. a weak OH solution on a short
  frame) stopped with `IndexError: index 3001 is out of bounds` in optimal extraction. Such pixels are
  now masked (logged per order) and the exposure is extracted; normal extractions are unchanged.
* Change: science frames shorter than 500 s (was 300 s, as in IDL) are now wavelength-calibrated on
  their ThAr arc instead of their own OH sky lines, which are too faint for the slit-tilt fit
  (`long_wpix2image: coefficient numbers make no sense for slit N`). This also applies to existing
  `firestrct.fits` files. `min_time_for_oh` in `--prefs` changes the limit (0 = the struct decides);
  `--idl2019` keeps IDL's choice. Extraction Preferences ▸ Advanced ▸ Arc calibration ▸ "ThAr
  everywhere" still forces ThAr for all frames.

## 1.1.1 (2026-11-28)

* Fix: "Make Flat Field" failed with `ValueError: invalid literal for int()` when the Order Mask had been
  traced on several flats (`Orders_0002to0011.fits`). Copying the file to a single-number name was a
  safe workaround and gives identical results.

## 1.1.0 (2026-11-28)

**Prism (low-dispersion) mode, beta.** A port of the IDL `firehose_ld` window and its routines
(slit tracing, arc solution and tilts, blue/red flat, object finding and sky, local sky and optimal
extraction), plus combining and `fire_xtellcor_ld` telluric correction in the same window. Start it
with `firehose-ld`; see [docs/LONGSLIT.md](docs/LONGSLIT.md). Checked against one IDL reduction:
shapes agree within a few per cent at 0.85–1.75 µm. Known issues (details in the guide): K-band
shape 11–32% below IDL beyond 2.05 µm, and in H and K a fixed two-row detector pattern that is not
included in the error bars (J-band errors are correct).

* IDL prism bugs fixed by default: the pixel flat was applied rotated by 90°; only the first flat of
  each lamp was used; telluric-corrected spectra were not divided by the exposure times (too bright by
  `EXPTIME_sci/EXPTIME_std`); A−B variance without the sky frame; several objects stopped the run.
* New defaults: pixel flat 1.0 above 2.0 µm; automatic wavelength fit (order 8, quadratic beyond the
  last arc line), with the interactive line identification (`x_identify` port) as an option.

**Echelle.** No change in the products. Faster: the B-spline least squares used by sky subtraction
and extraction now use LAPACK band solves (same sums), and the sigma-clipped mean (`djs_avsigclip`) is
vectorised.

## 1.0.0 (2026-11-28)

First release of the echelle pipeline: a Python/PyQt6 port of IDL FIREHOSE on PypeIt,
with no IDL, no IDL-era libraries and no compiled extensions.

**Pipeline.** Calibrations (order tracing, flats, slit tilts, OH/ThAr wavelength solutions), sky
modelling and matching, object finding, optimal and boxcar extraction, telluric correction (a port of
Spextool's xtellcor with the xconkern, xscalelines and xfindshift panels) and combining. Each stage
was regression-tested against an IDL reduction of three nights (January 2019).

**GUI.** The `firehose` GUI has the layout, labels, menus and hot keys of the IDL version, in the
native platform style. Frames display in ds9 over XPA; the 1D and telluric tools are native Qt.

**Changes from IDL FIREHOSE** (details and how to turn each one off:
[docs/DIFFERENCES_FROM_IDL.md](docs/DIFFERENCES_FROM_IDL.md)):

* Optimal extraction now gives flux per output bin, like the telluric boxcar extraction. This
  removes the steps at the order junctions and the tilt within each order of telluric-corrected
  spectra. Telluric-corrected fluxes are about 18% lower than IDL's on average (IDL's were too
  bright by about 1.2).
* Detector gain 1.34 e⁻/DN (IDL used the header's 1.2): electron counts 12% higher, photon-limited
  S/N about 6% higher; telluric-corrected fluxes unchanged.
* Order 11: nod-partner (A−B) sky subtraction, and the spatial profile taken from order 12.
* Known IDL bugs fixed by default (tilts, wavelength template shift, sky breakpoints, extraction,
  telluric combine/shift/write-back, combine overlap σ); `--idl2019` reproduces the IDL output.

**New.** Parallel reduction with Ray (laptop or Slurm), live extraction plots, live telluric tree,
sleep guard during long reductions (macOS), headless command line (`firehose-run`).

**Not yet ported.** Longslit (prism) mode.
