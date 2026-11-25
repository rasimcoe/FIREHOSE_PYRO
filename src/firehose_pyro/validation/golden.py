"""Read golden reference dumps written by the IDL ``fire_golden_dump``.

Layout of a golden bundle (see ``idl/golden/README.md``)::

    <bundle>/
        redux/            IDL reduction directory (Flat/, Arcs/, Object/, Final/, firestrct.fits)
        dumps/<frame>/<tag>[_N].fits
        raw/              raw frames (optional)
        NOTES.txt         interactive choices made during the IDL run
        PROVENANCE.txt    software versions

Each dump file has a ``GOLDINFO`` table, an optional ``RAWHDR`` table holding
the exposure's FITS header cards, and one extension per saved variable named
by ``EXTNAME``. Images come back in numpy axis order (IDL ``[x, y]`` → ``[y, x]``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.io import fits

GOLDEN_ENV = "FIREHOSE_GOLDEN"  # directory holding unpacked golden bundles


@dataclass
class GoldenDump:
    path: Path
    tag: str
    frame: str
    info: dict
    header: fits.Header | None
    data: dict[str, np.ndarray] = field(default_factory=dict)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.data[name.upper()]


def read_dump(path: str | os.PathLike) -> GoldenDump:
    path = Path(path)
    with fits.open(path, memmap=False) as hdul:
        info_row = hdul["GOLDINFO"].data[0]
        info = {n.lower(): (v.strip() if isinstance(v, str) else v)
                for n, v in zip(info_row.array.dtype.names, info_row, strict=True)}
        header = None
        if "RAWHDR" in hdul:
            cards = [str(c) for c in hdul["RAWHDR"].data["VALUE"]]
            header = fits.Header.fromstring("".join(c.ljust(80)[:80] for c in cards))
        data = {}
        for hdu in hdul[1:]:
            if hdu.name in ("GOLDINFO", "RAWHDR"):
                continue
            data[hdu.name] = np.array(hdu.data) if hdu.data is not None else None
    return GoldenDump(path=path, tag=info.get("tag", path.stem), frame=info.get("frame", path.parent.name),
                      info=info, header=header, data=data)


def golden_root() -> Path | None:
    """Root directory of unpacked golden bundles, or None if not configured."""
    root = os.environ.get(GOLDEN_ENV)
    return Path(root) if root and Path(root).is_dir() else None


def find_dumps(bundle: str | os.PathLike, tag: str) -> list[Path]:
    """All dump files for a stage, across frames, in a deterministic order."""
    dumps = Path(bundle) / "dumps"
    return sorted(dumps.glob(f"*/{tag}.fits")) + sorted(dumps.glob(f"*/{tag}_[0-9]*.fits"))
