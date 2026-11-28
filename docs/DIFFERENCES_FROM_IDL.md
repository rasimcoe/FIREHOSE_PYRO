# Differences from IDL FIREHOSE

FIREHOSE_PYRO is a port of the IDL FIREHOSE echelle pipeline. Each stage was regression-tested
against a full IDL reduction of three nights from January 2019 (the "golden" data). Where the IDL
code was clearly wrong, the port fixes it **by default**. Everything listed here can be switched back:

* **GUI:** Preferences ▸ *Advanced (not in IDL FIREHOSE)*; "Known IDL bugs ▸ Reproduce (IDL 2019)"
  restores all the bug-for-bug behaviour at once.
* **Command line / scripts:** `--idl2019`, or `PipelinePrefs.idl2019()`, reproduces the January 2019
  IDL products, bugs included. Individual options are fields of `PipelinePrefs`
  (`firehose_pyro.echelle.pipeline`).

Item numbers (e.g. *PL 60*) refer to `docs/PUNCHLIST.md`, which holds the evidence and the numbers
behind each change.

## What you will notice in the spectra

These three changes are visible when you compare a new reduction with an old IDL one.

1. **Flux level and shape within each order (PL 60).** IDL's optimal extraction (science frames)
   produced flux per *detector row*, while its boxcar extraction (telluric standards) produced flux
   per *output wavelength bin*. Telluric correction divides one by the other, so every corrected IDL
   spectrum carried the ratio of the two, rows per bin. That ratio varies smoothly by about ±19% along each
   order. It caused the steps (sawtooth) where orders overlap, and a tilt within every order. The port
   puts science spectra in the same per-bin units as the tellurics:
   * the steps at the order junctions are gone (median junction ratios ≈ 1.0 instead of 1.2–1.5);
   * extracted science counts (`FX` in `Obj_*.fits`) are **about 18% lower** than IDL's on average
     from this change alone, because the 12.5 km/s output bins are slightly narrower than a detector
     row (the gain change, item 3, offsets part of it);
   * telluric-corrected spectra are **lower by the same factor**: IDL's were too bright by about 1.2 on
     average, more at the blue end of each order and less at the red end.
2. **Order 11 (the reddest order, PL 59).** In IDL, order 11 often sat well above order 12 (×1.5–4),
   for two reasons: the thermal sky there is 50–150× brighter than a faint object, so a sky-model
   error of 0.25% of the sky becomes a large error in the object; and the fitted spatial profile was
   too broad. The port by default
   * subtracts the nod partner (A−B) in order 11 instead of modelling the sky (the partner is the
     nearest exposure of the same target at the other slit position, verified on the data; the pairing
     is written to the `NODPART`, `NODORDS`, … header keywords). The noise in order 11 rises by up to √2;
   * uses order 12's fitted spatial profile for order 11.
   For very faint objects (sky/object > 100 in order 11) order 11 is still unreliable with either sky
   method.
3. **Gain (PL 1).** FIRE headers give 1.2 e⁻/DN; the true gain is 1.34. IDL meant to correct it
   but its check never fired. The port uses 1.34 for science and telluric frames, so counts in
   electrons (`FX`, `SKY`) are 12% higher, and S/N in the photon-limited regime rises by about 6%.
   Telluric-corrected fluxes are not affected (science and standard scale together). Together with
   item 1, extracted `FX` comes out about 8% below IDL's on average (0.82 × 1.12).
4. **Telluric standards and combine.** Small changes from the bug fixes listed below (outlier
   masking in the standard combine, wavelength windows in the automatic shift, idempotent `SKY`).

## IDL bugs fixed by default

All of these come back with "Known IDL bugs ▸ Reproduce" / `fix_idl_bugs=False` / `--idl2019`.

| Stage | IDL behaviour | Port (default) | PL |
|---|---|---|---|
| Slit tilts | `long_wpix2image` swaps the coefficient counts, dropping the cubic tilt terms | full tilt surface | 9 |
| Slit tilts | global fit uses the `ncoeff` left over from the last order | each order's own | 10 |
| Wavelengths | order-11 template shift compared with an unfilled array (−999) | compared with the other orders' median | 19 |
| Sky model | B-spline breakpoint spacing creeps 1.0 → 1.01 px across orders | fixed spacing | 24 |
| Extraction | order 11 reset to a 16.45 px FWHM before every order (stale index) | measured FWHM | 28a |
| Extraction | boxcar end-pixel weights computed but not used | weights applied | 28b |
| Extraction | `Final` ext 7 holds only the last order's profile | every order's profile | 28c |
| Extraction | local-sky object mask applied to the wrong pixels in the first fit | correct pixels | 28d |
| Extraction | optimal flux per detector row, boxcar flux per bin (see above) | both per bin | 60 |
| Telluric | standard-star combine passes a 1 = good mask where 1 = bad is expected | correct mask | 47 |
| Telluric | "Auto-fit All Orders" shift ignores its wavelength windows | windows applied | 48 |
| Telluric | `SKY` multiplied by the correction again on every re-run | `SKY = SKY_CTS × correction` | 49b |
| Telluric | `SHIFTnn` keywords labelled by order but filled by index | labelled by order (`SHIFTLAB = 'ORDER'`) | 49c |
| Telluric | line-scale curve taken from the mirror order | each order's own | 52 |
| Combine | overlap σ computed as sqrt(Σw²var/Σw²) | sqrt(Σw²var)/Σw | 40 |

## Changed defaults (not bugs)

Each can be set in Preferences ▸ Advanced; the "2019" value is what `--idl2019` uses.

| Option | Default | IDL / 2019 | PL |
|---|---|---|---|
| Order 11 sky | nod subtraction (A−B) | sky model | 59 |
| Order 11 profile | from order 12 | own fit | 59 |
| Order 11 object position | traced | order 12 + 0.05 of the slit | 22 |
| Illumination flat | all frames | tellurics only (2019 run) | 33 |
| Frames with `USE = 0` | skipped | reduced | 37 |
| Order 29–31 row cuts | derived from the traces | fixed rows 49/317/660 (1–2 rows different) | 13b |
| Heliocentric correction | correct (astropy, barycentric) | IDL's (coordinates of date as J2000; ≤0.12 km/s off) | 27 |
| Detector gain | 1.34 e⁻/DN (the true value) | 1.2 (header value; IDL meant to correct it but never did) | 1 |
| Flat edge-tweak threshold | 0.8 (as in the 2019 run) | 0.8 (the reference source has 0.9) | 14 |
| Archive shift (order mask) | measured (44 + drift since 2019) | 44 | 5 |

## Robustness changes (no option)

* **Make Flat re-runs** no longer tweak the order edges again (the pre-tweak edges are kept in the
  `Orders` file, `PRETWEAK` extension) (PL 15).
* **An edge tweak that would collapse an order** (illumination below the threshold at slit centre) is
  rejected with a warning; IDL crashed (PL 57).
* **Flat-region fallback** picks the nearest region by absolute time difference (IDL: signed) (PL 2).
* **Separate-sky flexure shift > 2 px** warns and uses 0; IDL stopped (PL 26).
* **Interactive aperture tool** uses each order's own slit fraction (IDL used the first order's for all) (PL 55).
* **Dead IDL code** (the 2-D arc fit chain, `twodarc = 0`) is not ported (PL 21).

## New features (not in IDL)

* **Parallel reduction** of science frames with Ray, on a laptop or a Slurm cluster (Preferences ▸
  Parallel processing; `docs/RUNNING.md`, `docs/SLURM.md`). Products are identical to a serial run.
* **Live extraction plots** (each order's profile and FWHM, FWHM vs order, profile fit).
* **Live telluric tree**: Obj files appear in the Telluric tab as frames finish.
* **Sleep guard** (macOS): the computer stays awake during an extraction while on AC power with the
  lid open (`FIREHOSE_SLEEP_GUARD=0` turns it off).
* **ds9 via XPA** replaces the IDL `xatv` display; FIREHOSE starts its own ds9 (XPA name `firehose`).
* **Global sky product** (`Final/gsky####.fits.gz`), off by default (Preferences ▸ Spectral Extraction).
* **Recorded choices**: telluric kernel and line-scale choices (`KC*`, `XS*` header keywords) and the
  nod pairing (`NOD*`) are written to the headers.
* **Headless command line** (`firehose-run`) for scripted and cluster runs.

## Not yet ported

* **Longslit (prism) mode** is ported as a beta in 1.1; its differences from IDL are in [LONGSLIT.md](LONGSLIT.md).
