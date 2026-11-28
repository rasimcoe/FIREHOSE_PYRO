# FIREHOSE_PYRO

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24631607.svg)](https://doi.org/10.5281/zenodo.24631607)

A Python reduction pipeline for the Magellan/FIRE infrared spectrograph. It is
a port of the IDL [FIREHOSE](https://github.com/rasimcoe/FIREHOSE) pipeline,
built on [PypeIt](https://github.com/pypeit/PypeIt):
- no IDL,
- no idlutils/xidl/astrolib,
- no compiled extensions.

> **Status: v1.1 (echelle; prism in beta).** The full echelle reduction runs from the GUI or the
> command line: calibrations (orders, slit tilts, flats, wavelength solutions), sky subtraction,
> object finding, extraction, telluric correction (a port of Spextool's xtellcor and its
> interactive panels) and combining. Each stage was regression-tested against the IDL products.
> Known IDL bugs are fixed by default; `--idl2019` reproduces the IDL output, bugs included.
> **If you are comparing with IDL reductions, read
> [docs/DIFFERENCES_FROM_IDL.md](docs/DIFFERENCES_FROM_IDL.md)**: corrected fluxes are lower by
> about 18%, flat within each order, and order 11 is handled differently.
>
> **v1.1 adds prism (low-dispersion) mode as a beta**: the `firehose-ld` window, with telluric
> correction and combining built in. See [docs/LONGSLIT.md](docs/LONGSLIT.md).

## Install

Requires Python 3.11–3.14. A fresh virtual environment (or conda environment) is recommended:

```sh
python -m venv firehose-env
source firehose-env/bin/activate
pip install "firehose-pyro[ray] @ git+https://github.com/rasimcoe/FIREHOSE_PYRO.git"
firehose --help
```

`[ray]` adds parallel reduction (optional; drop it for a serial-only install). PypeIt 3.0.x is
installed as a dependency and pinned (see `src/firehose_pyro/pypeit_adapter.py`).

**ds9 (image display).** The GUI shows frames in [SAOImage ds9](https://sites.google.com/cfa.harvard.edu/saoimageds9)
through the XPA command-line tools (`xpaset`, `xpaget`, `xpaaccess`), which are not pip-installable.
Install ds9 separately; depending on how it was installed, the XPA tools may need their own
install (from the ds9 site, conda-forge `xpa`, or your package manager). Check that `xpaaccess` is
on your `PATH`. Without them the GUI runs with the display off.

### Development install

```sh
git clone https://github.com/rasimcoe/FIREHOSE_PYRO.git && cd FIREHOSE_PYRO
python -m venv .venv
.venv/bin/pip install -e ".[dev,ray]"
.venv/bin/pytest
```

## Documentation

| Document | What |
|---|---|
| [docs/RUNNING.md](docs/RUNNING.md) | reducing a night from the command line, preferences, parallel runs, outputs |
| [docs/SLURM.md](docs/SLURM.md) | running on a Slurm cluster |
| [docs/LONGSLIT.md](docs/LONGSLIT.md) | prism (low-dispersion) mode: the `firehose-ld` window, changes from IDL, known limitations |
| [docs/DIFFERENCES_FROM_IDL.md](docs/DIFFERENCES_FROM_IDL.md) | what changed relative to IDL FIREHOSE, and how to get the IDL behaviour back |
| [docs/GUI_MAP.md](docs/GUI_MAP.md) | each IDL GUI widget and its Qt counterpart |
| [CHANGELOG.md](CHANGELOG.md) | release notes |
| [docs/PUNCHLIST.md](docs/PUNCHLIST.md) | open questions and the evidence behind each change (developer notes) |
| [docs/MODERNIZATION_PLAN.md](docs/MODERNIZATION_PLAN.md) | the porting plan (developer notes) |

## Usage

### GUI

The `firehose` command opens the PyQt6 port of the IDL `firehose` GUI. It has the same tabs,
buttons, menus and hot keys, and uses the native platform style (on macOS, Ctrl is Cmd):

```sh
cd /path/to/redux && firehose            # Raw Directory defaults to ../Raw/ as in IDL
firehose --raw RAWDIR --redux REDUXDIR --struct firestrct.fits --load [--idl2019] [--prefs prefs.toml] \
    [--display auto|ds9|none]
```

(or `python -m firehose_pyro.gui.app ...`). Long steps run in the background, so the window
stays responsive; a status-bar Cancel button stops a run at the next step. `--idl2019`/`--prefs`
set the port options, which are also in Preferences ▸ Advanced.
[docs/GUI_MAP.md](docs/GUI_MAP.md) maps each IDL widget to its Qt version.

### Prism (low-dispersion) mode

```sh
cd /path/to/redux && firehose-ld          # or: firehose-ld --raw RAWDIR --redux REDUXDIR
# (python -m firehose_pyro.gui.ld_window ... also works)
```

opens the port of the IDL `firehose_ld` window (Trace Slit, Solve Arc, Make Flat, Find Object,
Extract, plus Combine and Telluric). See [docs/LONGSLIT.md](docs/LONGSLIT.md).

### Command line

Reduce a night (details in [docs/RUNNING.md](docs/RUNNING.md)):

```sh
firehose-run firestrct.fits --raw RAWDIR --redux REDUXDIR [--targets OBJ ... | --frames N ...] \
    [--calibrate --tilt-arc NNNN] [--clobber] [--prefs prefs.toml] [--idl2019]
```

(or `python -m firehose_pyro.cli ...`). From Python:

```python
from firehose_pyro.io.firestrct import read_firestrct
from firehose_pyro.echelle.pipeline import fire_pipe, PipelinePrefs

fs = read_firestrct("firestrct.fits")
result = fire_pipe(fs, "redux", rawdir="Raw", frames=["3050"], prefs=PipelinePrefs.idl2019())
print(result.summary())
```

## Layout

| Path | What |
|---|---|
| `src/firehose_pyro/` | the package |
| `src/firehose_pyro/pypeit_adapter.py` | the only module that imports PypeIt |
| `src/firehose_pyro/data/` | calibration assets converted from the IDL repo (`MANIFEST.json` gives provenance) |
| `src/firehose_pyro/echelle/` | echelle reduction stages; `pipeline.py` is the driver (`fire_pipe`) |
| `src/firehose_pyro/longslit/` | prism (low-dispersion) stages; `pipeline.py` has one function per `firehose-ld` button |
| `src/firehose_pyro/cli.py` | `firehose-run` command-line runner |
| `src/firehose_pyro/gui/` | `firehose` PyQt6 GUI (the only package that imports Qt); ds9/XPA display layer |
| `src/firehose_pyro/io/` | firestrct model, catalog reader, header/naming utilities, structure builder, edit scripts |
| `src/firehose_pyro/validation/` | readers for golden IDL reference dumps |
| `scripts/convert_idl_assets.py` | one-time IDL `.sav`/`.idl` → FITS converter |
| `idl/golden/` | IDL-side tooling to produce golden reference data ([instructions](idl/golden/README.md)) |
| `tests/` | unit tests; `legacy`/`golden` tests run when the corresponding data is available |

## Tests that need external data

- `FIREHOSE_LEGACY_DIR=/path/to/FIREHOSE`: checkout of the legacy IDL repo. Enables the asset round-trip and instrumenter tests.
- `FIREHOSE_GOLDEN=/path/to/golden`: unpacked golden reference bundles (the IDL reduction of
  January 2019). Enables the stage regression tests against IDL. The bundles (5.7 GB) are not
  public; without them these tests are skipped and the rest of the suite runs normally.

## License

BSD 3-Clause (see `LICENSE`). FIREHOSE_PYRO translates routines from Spextool, XIDL, SDSS
idlutils, the IDL Astronomy User's Library and Craig Markwardt's MPFIT; their credits, licenses
and the provenance of the bundled data files are in [`NOTICE`](NOTICE).

## Citing

If you use FIREHOSE_PYRO, please cite the software (Simcoe 2026, Zenodo, all versions:
[doi:10.5281/zenodo.24631607](https://doi.org/10.5281/zenodo.24631607); or the DOI of the version you used, e.g. 1.0.0: [doi:10.5281/zenodo.24631608](https://doi.org/10.5281/zenodo.24631608); see `CITATION.cff`), the FIRE instrument paper (Simcoe et al. 2013, PASP, 125,
270) and PypeIt (Prochaska et al. 2020, JOSS, 5, 2308). The telluric correction is a translation
of Spextool; its authors ask that you cite Vacca, Cushing & Rayner 2003 (PASP, 115, 389) and Cushing,
Vacca & Rayner 2004 (PASP, 116, 362).
