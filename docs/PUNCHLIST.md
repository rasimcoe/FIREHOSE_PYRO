# Punch list: items to research after the pipeline phases

Open questions for the owner, to go through once Phases 2–8 are done. Until then the
port uses the "current choice" column, which matches the IDL behavior unless noted.
Agents: add an item here whenever you hit a question that needs the owner's judgment
or outside information, and continue with the current choice.

| # | Item | Current choice | Where | Added |
|---|------|----------------|-------|-------|
| 1 | **Detector gain: 1.2 or 1.34 e-/DN?** `fire_oscan` meant to replace the header value 1.2 with 1.34 ("written incorrectly in some headers"), but the check compares a double to a float32 literal and never fires, so every IDL reduction used 1.2. Affects the noise model and S/N (~12%). | 1.2 (header value, = IDL behavior); `fix_gain=True` gives 1.34 | `echelle/proc.py` | 2026-11-25 |
| 2 | **Flat-region fallback.** IDL `fire_set_flat_tag` picks the "nearest" flat region using a signed difference, so a frame after the last region can get the wrong one. The port uses the absolute difference. Confirm. | absolute difference (deviation from IDL) | `io/mkstrct.py` `_set_flat_tag` | 2026-11-24 |
| 3 | **License** for FIREHOSE_PYRO (GitHub added MIT; README/pyproject say TBD). | undecided | repo root | 2026-11-24 |
| 4 | **`divideflat` port unverified.** idlutils `divideflat` source isn't available locally; ported from memory (divide where flat > 0.5, zero and zero ivar elsewhere). To be confirmed against a flat-fielded IDL product. | as described | `echelle/proc.py` | 2026-11-25 |
| 5 | **Archived wavelength-map shift in `fire_ordermask /FSR`** (thermal-cycle drift). The reference source shifts `fire_wvmap_archive` by 34 columns; the Jan 2019 reduction only reproduces with 44 (the commented-out value). Being replaced by an automatic shift measured from each night's traced orders; confirm the result. | being automated; golden tests use 44 | `echelle/ordermask.py` `archive_shift` | 2026-11-25 |
| 6 | **Pre-stored order-edge windows** in `fire_traceorders.pro` (lines 137–142): three historical `xleft/xright` sets that drift with thermal cycling. Disabled in IDL (`use_pre_stored_edges = 0`); edges come from adaptive sawtooth thresholding, which works on 2019 data. Port keeps the adaptive method only; robustness to shifts being tested. Confirm no other hardcoded positions matter (e.g. the `y1:y2` rows of the central cut). | adaptive only | `echelle/trace.py` | 2026-11-25 |
| 7 | **`Orders_*.fits` is rewritten by the flats stage** (`fire_superfast_superflat /TWEAK`): coeff 0 gets padding (−4/+2 px) plus an illumination tweak. The traced, unpadded edges live only in `OStr_*.fits`. Keep this two-file behavior or separate the products? | IDL behavior | trace/flat stages | 2026-11-25 |
