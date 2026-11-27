"""Merge the combined orders into one 1-D spectrum: ports of ``Flux/fire_1dspec.pro`` and ``fire_multispec.pro``.

``fire_1dspec`` puts the orders on the fixed FIRE grid ``10**(log10(8000) + i*cdelt)``,
``cdelt = 12.5 km/s / c / ln 10``, i < ``alog10(26000./8000.)/cdelt``. The extracted
spectra are already on that grid (their pixels coincide with grid points to ~0.004 px),
so this is not a resampling: for each grid point the order pixels within 1.25 km/s
(``0.1*velpix``) are found (a 12-pixel sliding window over the wavelength-sorted good
pixels), and

* one pixel: its ``fx`` and ``sqrt(var)`` are copied (no edge weight);
* several (order overlap): weights ``w = edge_weight / var``, flux ``sum(w fx)/sum(w)``,
  sigma ``sqrt(sum(w^2 var)/sum(w^2))``. ``edge_weight`` ramps linearly to 0 over one
  free spectral range beyond the blaze limits ``cnst/(m +- 0.5)``,
  ``cnst = 2/(54.49/1000) * sin(46 deg) * 1e4 * 0.9875``.

  Deviation (IDL bug fixed by default, owner decision 2026-11-27, PUNCHLIST 40): IDL's sigma
  formula is ``sqrt(sum(w^2 var)/sum(w^2))``, not the sigma of the weighted mean
  ``sqrt(sum(w^2 var))/sum(w)``; for two equal-variance pixels it gives sigma, not
  sigma/sqrt(2). ``fix_overlap_sigma=True`` (default) uses ``sqrt(sum(w^2 var))/sum(w)``;
  ``False`` (``--idl2019`` GUI, golden tests) reproduces IDL.

Good pixels: ``wave > 100``, ``var > 0``, ``fx != 0``. The output spans the first to the
last grid point that has a good pixel within 0.02 A. With ``/ZERO`` (as
``fire_guicombine`` calls it) flux and sigma are set to ``1e-30`` in 13600-14100 A,
17900-19300 A and below 8310 A.

Header (``fire_guicombine`` + ``fire_1dspec``): the first exposure's object-file table
header, ``EXPTIME`` replaced by the total, table keywords deleted (only ``TTYPE1..53`` /
``TFORM1..53``: IDL leaves ``TTYPE54/55``, ``TFORM54/55``), then ``CDELT1``, ``CRPIX1``,
``CTYPE1 = 'LINEAR'``, ``DC-FLAG = 1``, ``SIGFILE``, ``CRVAL1 = log10(first wavelength)``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits

from firehose_pyro.combine import _fitsio as F
from firehose_pyro.combine.echcombspec import FSpec

C_KMS = 299792.458
VELPIX = 12.5
CDELT = VELPIX / C_KMS / np.log(10.0)


def fire_grid() -> np.ndarray:
    """The ``tot_wave`` grid of ``fire_1dspec`` (float64)."""
    npix = int(np.float64(np.log10(np.float32(26000.0 / 8000.0))) / CDELT)   # alog10(float) / double
    return 10.0 ** (np.log10(8000.0) + np.arange(npix, dtype=np.float64) * CDELT)


def _blaze_cnst() -> np.float32:
    lpm = np.float32(54.49) / np.float32(1000.0)
    ba = np.float32(46.0) * np.float32(3.14159) / np.float32(180.0)
    return np.float32(np.float32(2.0) / lpm * np.sin(ba)) * np.float32(10000.0) * np.float32(0.9875)


@dataclass
class Spec1D:
    """Result of :func:`fire_1dspec`: the written flux/sigma, their wavelengths and grid indices."""

    wave: np.ndarray
    flux: np.ndarray
    sig: np.ndarray
    crval1: float
    nmatch: np.ndarray       # number of order pixels merged into each output pixel
    header: list[str]   # card images


def edge_weights(spec: FSpec, use: np.ndarray) -> np.ndarray:
    """``edge_weight`` of ``fire_1dspec`` (numpy ``[nuse, 5000]``, float32)."""
    ew = (spec.var[use] > 0).astype(np.float32)
    cnst = _blaze_cnst()
    for i, u in enumerate(use):
        ordr = np.float32(spec.phys_ordr[u])
        hup = cnst / (ordr - np.float32(0.5))
        hlo = cnst / (ordr + np.float32(0.5))
        fsr = np.float64(hup - hlo)
        w = spec.wave[u]
        g = (w <= hlo) & (w != 0)
        ew[i, g] = np.maximum(1.0 - (np.float64(hlo) - w[g]) / fsr, 0.0)
        g = w >= hup
        ew[i, g] = np.maximum(1.0 - (w[g] - np.float64(hup)) / fsr, 0.0)
    return ew


def onedspec_header(cards: list[str] | None, sigfile: str, nflux: int) -> list[str]:
    """The keyword edits of ``fire_1dspec`` before ``CRVAL1``, in IDL's order (card images, see ``_fitsio``)."""
    if cards is None:
        head = [F.format_card("SIMPLE", True), F.format_card("BITPIX", 8), F.format_card("NAXIS", 0)]  # fxhmake
    else:
        head = F.sxdelpar(cards, ["CDELT1", "CRPIX1", "CTYPE1", "NAXIS1", "NAXIS2", "CRVAL1"])
        head = F.sxdelpar(head, [f"TFORM{i}" for i in range(1, 54)] + [f"TTYPE{i}" for i in range(1, 54)])
        head = F.sxdelpar(head, "COMMENT")
    head = F.sxaddpar(head, "CDELT1", CDELT)
    head = F.sxaddpar(head, "CRPIX1", 1)
    head = F.sxaddpar(head, "CTYPE1", "LINEAR")
    head = F.sxaddpar(head, "DC-FLAG", 1)
    head = F.sxaddpar(head, "BITPIX", -32)
    head = F.sxaddpar(head, "NAXIS", 1)
    head = F.sxaddpar(head, "NAXIS1", nflux)
    head = F.sxaddpar(head, "SIGFILE", Path(sigfile).name)
    head = F.sxdelpar(head, ["NAXIS2", "XTENSION", "PCOUNT", "GCOUNT", "TFIELDS", "EXTEND", "BITPIX", "SIMPLE"])
    return F.sxaddpar(head, "SIMPLE", "T", before="NAXIS")


def fire_1dspec(spec: FSpec, outfile=None, sigfile=None, hdr: fits.Header | list[str] | None = None, zero: bool = True,
                add: bool = False, fix_overlap_sigma: bool = True) -> Spec1D:
    """Port of ``Flux/fire_1dspec.pro`` (``/REBIN`` and ``/CHK`` not ported: unused by the combine path).

    Writes ``outfile`` (flux) and ``sigfile`` (sigma) as float32 primary images when given.
    """
    use = np.flatnonzero(spec.phys_ordr != 0)
    if not (spec.wave != 0).any():
        raise ValueError("fire_1dspec: no good points found")
    tot_wave = fire_grid()
    npix = tot_wave.size
    tot_flux = np.zeros(npix, dtype=np.float32)
    sig = np.zeros(npix, dtype=np.float32)
    nmatch = np.zeros(npix, dtype=np.int64)

    ew = edge_weights(spec, use).ravel()
    sw = spec.wave[use].ravel()
    sv = spec.var[use].ravel()
    sf = spec.fx[use].ravel()
    gd = np.flatnonzero((sw > 100.0) & (sv > 0) & (sf != 0))
    ngd = gd.size
    sg = gd[np.argsort(sw[gd], kind="stable")]
    sws = sw[sg]
    min_ii = int(np.flatnonzero(np.abs(tot_wave - sws[0]) < 0.02)[0])
    max_ii = int(np.flatnonzero(np.abs(tot_wave - sws[-1]) < 0.02)[0])

    ll = 0
    for ii in range(min_ii, max_ii + 1):
        uu = min(ll + 11, ngd - 1)
        tw = tot_wave[ii]
        a = np.flatnonzero(np.abs((tw - sws[ll:uu + 1]) / tw * C_KMS) < 0.1 * VELPIX)
        na = a.size
        if na == 0:
            continue
        nmatch[ii] = na
        if na == 1:
            h = sg[a[0] + ll]
            tot_flux[ii] = sf[h]
            sig[ii] = np.sqrt(sv[h])
        else:
            h = sg[a + ll]
            wtmp = ew[h] / sv[h]
            wtot = wtmp.sum()
            if wtot > 0:
                if not add:
                    tot_flux[ii] = (wtmp * sf[h]).sum() / wtot
                    if fix_overlap_sigma:
                        sig[ii] = np.sqrt((wtmp ** 2 * sv[h]).sum()) / wtot
                    else:
                        sig[ii] = np.sqrt((wtmp ** 2 * sv[h]).sum() / (wtmp ** 2).sum())
                else:
                    tot_flux[ii] = sf[h].sum()
                    sig[ii] = np.sqrt((wtmp ** 2).sum())
        ll = int(a.min()) + ll

    minwv = tot_wave[min_ii]
    a = np.arange(min_ii, max_ii + 1)
    if zero:
        notrans = ((tot_wave > 13600) & (tot_wave < 14100)) | ((tot_wave > 17900) & (tot_wave < 19300)) \
            | (tot_wave < 8310)
        tot_flux[notrans] = np.float32(1e-30)
        sig[notrans] = np.float32(1e-30)
    if isinstance(hdr, fits.Header):
        hdr = F.header_cards(hdr)
    # IDL: sxaddpar NAXIS1, n_elements(tot_flux) = the full grid; mwrfits then sets the written size
    head = onedspec_header(hdr, sigfile or "sig.fits", npix)
    head = F.sxaddpar(head, "CRVAL1", np.log10(minwv))
    out = Spec1D(tot_wave[a], tot_flux[a], sig[a], float(np.log10(minwv)), nmatch[a], head)
    if outfile is not None:
        write_1d(outfile, out.flux, head)
    if sigfile is not None and outfile is not None:
        write_1d(sigfile, out.sig, head)
    return out


def write_1d(path, data: np.ndarray, head: list[str]) -> None:
    """``mwrfits, data, path, head, /create`` for a 1-D image (primary HDU, data type kept)."""
    F.write_image(path, data, head)


def fire_multispec(spec: FSpec, outfile, sigfile, hdr: fits.Header | list[str] | None = None) -> list[Path]:
    """Port of ``Flux/fire_multispec.pro``: one ``<obj>_order<N>_F.fits`` / ``_E.fits`` pair per order.

    Writes each order's good (``fx != 0``) pixels of ``fx`` and ``sqrt(var)`` with
    ``CRVAL1 = log10(min wave)`` and ``ORDER``. (IDL sets ``NAXIS1 = n_elements(tot_flux)``
    of an undefined variable, i.e. 0; ``mwrfits`` overwrites it, so it is not reproduced.)
    Returns the written paths.
    """
    written = []
    if isinstance(hdr, fits.Header):
        hdr = F.header_cards(hdr)
    outfile, sigfile = str(outfile), str(sigfile)
    for u in np.flatnonzero(spec.phys_ordr != 0):
        o = int(spec.phys_ordr[u])
        gd = np.flatnonzero(spec.fx[u] != 0)
        if gd.size == 0:
            continue
        of = Path(outfile[:outfile.index("_F.fits")] + f"_order{o}_F.fits")
        ef = Path(sigfile[:sigfile.index("_E.fits")] + f"_order{o}_E.fits")
        head = onedspec_header(hdr, str(ef), 0)
        head = F.sxaddpar(head, "CRVAL1", np.log10(spec.wave[u, gd].min()), before="CTYPE1")
        head = F.sxaddpar(head, "ORDER", o)
        write_1d(of, spec.fx[u, gd], head)
        write_1d(ef, np.sqrt(spec.var[u, gd]), head)
        written += [of, ef]
    return written
