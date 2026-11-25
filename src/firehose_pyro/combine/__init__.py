"""Combine / merge stage (Phase 4b): ports of ``Flux/fire_guicombine.pro`` and its callees.

Live IDL path: ``fire_guicombine`` -> ``fire_combspec`` -> ``fire_esi_echcombspec`` ->
``fire_long_combspec`` (per order), then ``fire_1dspec`` (order merge) and optionally
``fire_multispec``. See the module docstrings for what was ported and what is dead code.
"""
from firehose_pyro.combine.echcombspec import FSpec, fire_combspec, fire_esi_echcombspec
from firehose_pyro.combine.guicombine import combine_target, fire_guicombine
from firehose_pyro.combine.longcombspec import fire_long_combspec
from firehose_pyro.combine.onedspec import fire_1dspec, fire_grid, fire_multispec

__all__ = ["FSpec", "fire_combspec", "fire_esi_echcombspec", "combine_target", "fire_guicombine",
           "fire_long_combspec", "fire_1dspec", "fire_grid", "fire_multispec"]
