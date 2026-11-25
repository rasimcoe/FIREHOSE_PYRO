"""Private slit-edge (``tset_slits``) reader and evaluator for the tilt stage.

Kept separate on purpose: order tracing is being ported elsewhere, and the
coordinator will merge this with that stage's reader. Nothing here should be
imported outside :mod:`firehose_pyro.echelle.tilts` and its tests.

IDL ``tset_slits`` (written by ``Flat/fire_findslits.pro`` / ``fire_traceorders``
to ``Flat/Orders_XXXX.fits`` extension 1) is a 2-row structure array: row 0 =
left edges, row 1 = right edges, ``FUNC='legendre'``, ``XMIN=0``, ``XMAX=2047``,
``COEFF[5, 21]`` (numpy ``(21, 5)``), ``DIMS=[2048, 2048]``. The polynomial
variable is the spectral pixel (IDL y = numpy row); the value is the IDL x
(numpy column) of the edge.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.io import fits

F32 = np.float32


@dataclass
class SlitEdges:
    """Left/right slit edges: ``coeff`` has shape ``(2, nslit, ncoeff)``."""

    coeff: np.ndarray
    xmin: float = 0.0
    xmax: float = 2047.0
    dims: tuple[int, int] = (2048, 2048)   # IDL [nx, ny]
    func: str = "legendre"

    @property
    def nslit(self) -> int:
        return self.coeff.shape[1]

    @classmethod
    def read(cls, path) -> SlitEdges:
        """Read ``tset_slits`` from extension 1 of an IDL ``Orders_XXXX.fits`` file."""
        with fits.open(path, memmap=False) as h:
            d = h[1].data
            coeff = np.array(d["COEFF"], dtype=np.float64)
            func = str(d["FUNC"][0]).strip().lower()
            if func != "legendre":
                raise ValueError(f"unsupported tset_slits FUNC {func!r}")
            dims = tuple(int(v) for v in d["DIMS"][0]) if "DIMS" in d.names else (2048, 2048)
            return cls(coeff=coeff, xmin=float(d["XMIN"][0]), xmax=float(d["XMAX"][0]), dims=dims, func=func)

    def edges(self) -> tuple[np.ndarray, np.ndarray]:
        """``traceset2xy`` of both rows: ``(left, right)``, each ``(ny, nslit)`` (IDL ``[ny, nslit]``)."""
        ny = int(self.xmax - self.xmin + 1)
        xpos = np.arange(ny, dtype=F32) + F32(self.xmin)
        xmid = F32(0.5) * (F32(self.xmin) + F32(self.xmax))
        xrange = F32(self.xmax) - F32(self.xmin)
        xvec = (F32(2.0) * (xpos - xmid) / xrange).astype(np.float64)
        leg = np.polynomial.legendre.legvander(xvec, self.coeff.shape[2] - 1)   # (ny, ncoeff)
        return leg @ self.coeff[0].T, leg @ self.coeff[1].T

    @classmethod
    def from_ostr(cls, path, left_pad: float = 4.0, right_pad: float = 2.0) -> SlitEdges:
        """Rebuild the *pre-illumination-tweak* ``tset_slits`` from ``Flat/OStr_fire_XXXX.fits``.

        ``fire_traceorders`` stores the unpadded edge coefficients in the order
        structure (``LHC``/``RHC``, float32) and writes ``tset_slits`` padded by
        ``left_pad``/``right_pad`` (defaults 4 and 2 px, constant term only).
        ``fire_makeflat`` builds the piximg from that file, and only afterwards
        ``fire_superfast_superflat(/TWEAK)`` overwrites ``Orders_XXXX.fits`` with
        illumination-tweaked edges. So the golden ``piximg_flats_*`` were made
        with these edges, not with the ``Orders`` file now on disk (verified
        from the piximg footprint for all three Jan 2019 nights).
        """
        with fits.open(path, memmap=False) as h:
            d = h[1].data
            c = np.stack([np.asarray(d["LHC"])[:, :5], np.asarray(d["RHC"])[:, :5]]).astype(np.float64)
        c[0, :, 0] -= left_pad
        c[1, :, 0] += right_pad
        return cls(coeff=c)

    def shifted(self, dleft: float = 0.0, dright: float = 0.0) -> SlitEdges:
        """Copy with the constant terms shifted (as ``fire_ordermask``/``fire_traceorders`` padding does)."""
        c = self.coeff.copy()
        c[0, :, 0] += dleft
        c[1, :, 0] += dright
        return SlitEdges(c, self.xmin, self.xmax, self.dims, self.func)
