"""Locations of packaged calibration data (replaces IDL ``getenv('FIRE_DIR')``)."""
from __future__ import annotations

import json
from functools import cache
from importlib.resources import files
from pathlib import Path


def data_path(relpath: str = "") -> Path:
    """Absolute path to a packaged data file, e.g. ``data_path('arcs/OH_guess_v5.fits')``.

    Raises FileNotFoundError if the file is not part of the package.
    """
    p = Path(str(files("firehose_pyro") / "data" / relpath))
    if relpath and not p.exists():
        raise FileNotFoundError(f"packaged data file not found: {relpath}")
    return p


@cache
def manifest() -> dict:
    """Provenance of packaged data (legacy path + sha256 for every asset)."""
    return json.loads((data_path() / "MANIFEST.json").read_text())
