# FIREHOSE_PYRO: instructions for coding agents

This repo ports the IDL FIREHOSE pipeline (legacy repo: github.com/rasimcoe/FIREHOSE,
reference commit `650b720`) to Python on PypeIt. Read `docs/MODERNIZATION_PLAN.md`
first. The project owner works on this part-time, so **work so that the owner's
review time is spent on science judgment, not on catching mechanical errors.**

## Settled decisions (don't relitigate)
- Port FIREHOSE's algorithms and flow; use PypeIt as the numerical library. Don't wrap `run_pypeit`.
- **Telluric correction is a faithful port of the Spextool xtellcor code** (`fire_xtellcor*`, `xconkern`, `xscalelines`, `xfindshift`), not PypeIt's telluric.
- Echelle first; longslit (prism, `LowDispersion/`) only after the echelle release.
- GUI: PyQt6, same layout/labels/menus/hot keys as `firehose.pro`, **native platform style**.
- Image display: **ds9 via XPA** (`xpaset`/`xpaget` through `subprocess`, `XPA_METHOD=local`). No SAMP, no `pyds9`. 1D/telluric interactive tools are native Qt.
- No compiled extensions, and no IDL-era libraries (idlutils, xidl, astrolib, Coyote, mpfit ports).

## Rules
1. **Only `src/firehose_pyro/pypeit_adapter.py` imports `pypeit`.** Need something new from PypeIt? Add it there and to `tests/test_pypeit_api.py`.
2. **Science modules never import Qt or call display code.** Interactive checks go through an optional callback argument, so every stage runs headless.
3. **Match IDL first, improve later.** A port is done when it reproduces the golden IDL output within tolerance (plan §6). Improvements go behind a flag, in a separate change. If IDL is clearly buggy, don't copy the bug: document the deviation in the stage's module docstring and in the PR, and flag it for the owner.
4. **Axis order:** IDL `img[x, y]` (x = spatial/column, fastest) is numpy `img[y, x]`. In FIRE frames, spectral runs along IDL y (numpy axis 0). Convert at the boundary, and say so in docstrings.
5. **Precision:** IDL defaults to float32. Compute in float64, but expect float32-level differences against golden data.
6. **Cite the legacy source.** Each ported function's docstring names the IDL routine(s) and file it came from, e.g. `Port of Extract/fire_skymodel.pro (fire_skymodel)`.
7. Packaged data is accessed through `firehose_pyro.paths.data_path()`, never by relative paths or `FIRE_DIR`.

8. **Owner questions go in `docs/PUNCHLIST.md`.** Anything that needs the owner's judgment or outside
   information (instrument facts, IDL-bug fixes, scientific choices): add a row, pick the IDL-matching
   behavior as the current choice, and keep going.

## How to port a stage
1. Read the IDL routine and its callees in the legacy repo (`FIREHOSE_LEGACY_DIR`). For idlutils/xidl calls, use the mapping in the plan (§1) and `pypeit_adapter.py`.
2. Write the Python port with unit tests on synthetic data.
3. Write a `@pytest.mark.golden` regression test: load the stage's IDL inputs from the golden dumps (`firehose_pyro.validation.golden`), run the port, compare with the IDL output at the plan's tolerance.
4. Iterate until it passes. If you can't get within tolerance after a real investigation, stop and write up the discrepancy for the owner, with plots/numbers: which pixels or orders, how large, and your best hypothesis.

## Commands
```sh
.venv/bin/pip install -e ".[dev]"
FIREHOSE_LEGACY_DIR=../FIREHOSE .venv/bin/pytest -q
.venv/bin/ruff check .
```
