# Changelog

## 1.0.0rc1 (unreleased)

First release candidate of the echelle pipeline: a Python/PyQt6 port of IDL FIREHOSE on PypeIt,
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
