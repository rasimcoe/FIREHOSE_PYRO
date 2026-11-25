# FIREHOSE_PYRO

A Python reduction pipeline for the Magellan/FIRE infrared spectrograph. It is
a port of the IDL [FIREHOSE](https://github.com/rasimcoe/FIREHOSE) pipeline,
built on [PypeIt](https://github.com/pypeit/PypeIt):
- no IDL,
- no idlutils/xidl/astrolib,
- no compiled extensions.

> **Status: Phase 1 (data model & I/O).** The observation table (`firestrct`)
> can be built from a raw directory, edited by script, and saved/loaded in the
> IDL-compatible format. No reduction steps yet. See
> [docs/MODERNIZATION_PLAN.md](docs/MODERNIZATION_PLAN.md) for the plan and roadmap.

## Install (development)

```sh
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

Requires Python 3.11–3.14. PypeIt 3.0.x is pinned; see
`src/firehose_pyro/pypeit_adapter.py`.

Image display will use [SAOImage ds9](https://sites.google.com/cfa.harvard.edu/saoimageds9)
driven through XPA. Install ds9 and the XPA command-line tools separately. They
are not needed yet.

## Layout

| Path | What |
|---|---|
| `src/firehose_pyro/` | the package |
| `src/firehose_pyro/pypeit_adapter.py` | the only module that imports PypeIt |
| `src/firehose_pyro/data/` | calibration assets converted from the IDL repo (`MANIFEST.json` gives provenance) |
| `src/firehose_pyro/io/` | firestrct model, catalog reader, header/naming utilities, structure builder, edit scripts |
| `src/firehose_pyro/validation/` | readers for golden IDL reference dumps |
| `scripts/convert_idl_assets.py` | one-time IDL `.sav`/`.idl` → FITS converter |
| `idl/golden/` | IDL-side tooling to produce golden reference data ([instructions](idl/golden/README.md)) |
| `tests/` | unit tests; `legacy`/`golden` tests run when the corresponding data is available |

## Tests that need external data

- `FIREHOSE_LEGACY_DIR=/path/to/FIREHOSE`: checkout of the legacy IDL repo. Enables the asset round-trip and instrumenter tests.
- `FIREHOSE_GOLDEN=/path/to/golden`: unpacked golden reference bundles. Enables stage regression tests (from Phase 1 onward).

## License

TBD.
