"""Slit tracing for the FIRE prism: port of ``LowDispersion/fire_slitmask.pro`` (``fire_slitmask``).

``fire_slitmask`` is FIREHOSE's copy of XIDL LowRedux ``long_slitmask`` (D. Schlegel; J. Simon).
The IDL GUI (``firehose_ld.pro`` "Trace Slit") calls it on the first red flat with
``minslit=50, nmed=5, y1=500, y2=2000, nfind=1``.

Ported path (the only one FIRE reaches): median filter along the dispersion, sharpness filter
across the slit, slit start/end from the smashed rows ``y1..y2`` (``long_find_nminima``),
``trace_crude`` of both edges, re-trace from the brightest row of the flat, Legendre fit
(``xy2traceset``, 3 coefficients, weight 1 where the flat is above 10% of its peak), ``minslit``.
Not ported (never reached for FIRE): the instrument special cases (Kast, MMT, TWIN, GMOS), the
LRIS chip split, ``TRIM_SEDGE``/``COMBINE_SLITS``/``SPLIT_SLITS``/``ADD_SLITS``/``EDIT_SEDGE_FIL``,
the automatic ``y1``/``y2`` and the multi-slit bookkeeping for unpaired edges.

Images are LD orientation (raw layout; see :mod:`firehose_pyro.longslit`): numpy ``[y, x]``,
y = dispersion (IDL second index), x = across the slit.
"""
from __future__ import annotations

import os

import numpy as np

from firehose_pyro.echelle._extract_numerics import extract_boxcar
from firehose_pyro.echelle._idl_numerics import djs_iterstat, djs_median, trace_crude
from firehose_pyro.echelle.findobj import long_find_nminima
from firehose_pyro.echelle.ordermask import slits2mask
from firehose_pyro.echelle.proc import proc
from firehose_pyro.echelle.traceset import SlitSet, TraceSet, read_orders, write_orders, xy2traceset

F32 = np.float32

#: ``firehose_ld.pro`` ``do_trace`` arguments.
GUI_ARGS = dict(minslit=50, nmed=5, y1=500, y2=2000, nfind=1)


def ld_orient(img: np.ndarray) -> np.ndarray:
    """IDL ``reverse(transpose(img))`` of a ``fire_proc`` image, in numpy terms.

    ``fire_proc`` returns ``np.rot90(raw)``; IDL ``reverse(transpose(.))`` (reverse along the first
    dimension of the transposed array) is numpy ``flipud(.).T``, which undoes the rotation exactly.
    """
    return np.ascontiguousarray(np.flipud(np.asarray(img)).T)


def _convol_x(a: np.ndarray, kern: np.ndarray) -> np.ndarray:
    """IDL ``convol(a, kern, /center, /edge_truncate)`` with a 1-D kernel: along IDL's first dimension
    (numpy axis 1). ``R[t] = sum_i a[t + i - m//2] * k[i]`` with indices clamped to the edges."""
    a = np.asarray(a, dtype=np.float64)
    m = kern.size
    nx = a.shape[1]
    out = np.zeros_like(a)
    for i in range(m):
        idx = np.clip(np.arange(nx) + i - m // 2, 0, nx - 1)
        out += a[:, idx] * kern[i]
    return out


def sharpness_image(image: np.ndarray, ivar: np.ndarray, ksize: int = 3) -> np.ndarray:
    """``cimg`` of ``long_slitmask``: derivative-like filter across the slit, zeroed next to masked pixels."""
    kern = np.concatenate([-(np.arange(ksize) + 1.0), (np.arange(ksize) + 1.0)[::-1]]) / (2.0 * ksize)
    mask = (np.asarray(ivar) > 0).astype(np.float64)
    cimg1 = _convol_x(image * mask, kern)
    cmask = _convol_x(mask, kern)
    # IDL tests cmask EQ 0; the kernel sums to zero only up to rounding (~1e-17 here), so test |cmask| small
    return cimg1 * (np.abs(cmask) < 1e-6)


def _pair_edges(xstart: np.ndarray, xend: np.ndarray, nx: int) -> tuple[np.ndarray, np.ndarray]:
    """Start/end bookkeeping of ``long_slitmask`` for the paired case: sort, make the list begin with
    a start and finish with an end, keep the first of consecutive starts and the last of consecutive
    ends, drop slits narrower than 5 px."""
    xstart = np.sort(np.atleast_1d(xstart).astype(np.float64))
    xend = np.sort(np.atleast_1d(xend).astype(np.float64))
    if xstart[0] > xend[0]:
        xstart = np.concatenate([[0.0], xstart])
    if xend[-1] < xstart[-1]:
        xend = np.concatenate([xend, [nx - 1.0]])
    allx = np.concatenate([xstart, xend])
    allq = np.concatenate([np.ones(xstart.size, int), -np.ones(xend.size, int)])
    s = np.argsort(allx, kind="stable")
    allx, allq = allx[s], allq[s]
    n = allq.size
    ind = np.arange(n)
    keep = (((allq == 1) & (allq != np.roll(allq, 1))) | (ind == 0)
            | ((allq == -1) & (allq != np.roll(allq, -1))) | (ind == n - 1))
    if not keep.all():
        raise NotImplementedError("long_slitmask: unpaired slit edges (multi-slit bookkeeping not ported)")
    xs, xe = allx[0::2], allx[1::2]
    wide = xe - xs > 5
    return xs[wide], xe[wide]


def fire_slitmask(image: np.ndarray, ivar: np.ndarray, minslit: float | None = 50, nmed: int = 5,
                  y1: int = 500, y2: int = 2000, nfind: int = 1, ksize: int = 3, peakthresh: float = 0.02,
                  nave: int = 3, maxshifte: float = 0.1, maxshift0: float = 1.0, ncoeff: int = 3,
                  minsep: float = 10.0) -> tuple[SlitSet, np.ndarray]:
    """Trace the slit edges on a flat (LD orientation). Returns ``(tset_slits, slitmask)``.

    ``slitmask`` is int16 ``(ny, nx)``: slit number (1-based) inside the slit, 0 outside
    (``long_slits2mask``).
    """
    image = np.asarray(image, dtype=np.float64).copy()
    ny, nx = image.shape
    if not (0 <= y1 <= y2 <= ny - 1):
        raise ValueError("Invalid values for Y1,Y2")
    if nmed > 1:                                            # median along the dispersion (cosmics)
        for i in range(nx):
            image[:, i] = djs_median(image[:, i], width=nmed, boundary="reflect")
    cimg = sharpness_image(image, ivar, ksize)

    fsum = cimg[y1:y2 + 1].sum(axis=0)
    xmax = long_find_nminima(-fsum, nfind=1, minsep=minsep, width=3)
    peakcut = peakthresh * np.interp(xmax, np.arange(nx), -fsum)
    xstart = long_find_nminima(np.minimum(-fsum, peakcut), nfind=nfind, minsep=minsep, width=3)
    xmax = long_find_nminima(fsum, nfind=1, minsep=minsep, width=3)
    peakcut = peakthresh * np.interp(xmax, np.arange(nx), fsum)
    xend = long_find_nminima(np.minimum(fsum, peakcut), nfind=nfind, minsep=minsep, width=3)
    fs = lambda x: np.interp(x, np.arange(nx), fsum)        # noqa: E731  (IDL fsum[x], x float -> truncated)
    peakval = max(1.0, fs(np.trunc(xstart)).max(), (-fs(np.trunc(xend))).max())
    good = fs(np.trunc(xstart)) > peakthresh * peakval
    xstart = xstart[good] if good.any() else np.array([0.0])
    good = fs(np.trunc(xend)) < -peakthresh * peakval
    xend = xend[good] if good.any() else np.array([nx - 1.0])
    xstart, xend = _pair_edges(xstart, xend, nx)
    nslit = xstart.size

    radius = 2
    minval = -djs_iterstat(cimg)[2]
    pos = np.maximum(cimg, minval).astype(F32)
    neg = np.maximum(-cimg, minval).astype(F32)
    ycen = int(0.5 * (y1 + y2))
    tr = dict(radius=radius, nave=nave, maxshift=maxshifte, maxshift0=maxshift0)
    xpos1 = trace_crude(pos, np.maximum(xstart, 0.5), ycen, **tr)[0]
    xpos2 = trace_crude(neg, np.minimum(xend, nx - 0.5), ycen, **tr)[0]
    yrows = np.arange(ny, dtype=np.float64)
    _, yfit1, _ = xy2traceset(yrows, xpos1.T, ncoeff=ncoeff, dims=(nx, ny))
    _, yfit2, _ = xy2traceset(yrows, xpos2.T, ncoeff=ncoeff, dims=(nx, ny))
    slitcen = 0.5 * (yfit1 + yfit2)                         # (nslit, ny)

    ycens = np.zeros(nslit)
    xposivar = np.zeros((nslit, ny))
    for k in range(nslit):
        flat_spec = extract_boxcar(image.astype(F32), slitcen[k].astype(F32), np.arange(ny), 2.5)
        flat_now = djs_median(np.asarray(flat_spec, dtype=np.float64), width=100, boundary="reflect")
        kmax = int(np.argmax(flat_now))
        ycens[k] = float(kmax)
        xposivar[k, flat_now > 0.10 * flat_now[kmax]] = 1.0
    # re-trace from the brightest row (IDL passes the per-slit YCEN array; trace_crude uses one start row)
    ystart = int(ycens[0])
    xpos1 = trace_crude(pos, np.maximum(xstart, 0.5), ystart, **tr)[0]
    xpos2 = trace_crude(neg, np.minimum(xend, nx - 0.5), ystart, **tr)[0]
    left, _, _ = xy2traceset(yrows, xpos1.T, ncoeff=ncoeff, invvar=xposivar, dims=(nx, ny))
    right, _, _ = xy2traceset(yrows, xpos2.T, ncoeff=ncoeff, invvar=xposivar, dims=(nx, ny))
    if minslit:
        width = right.coeff[:, 0] - left.coeff[:, 0]
        keep = width >= minslit
        if not keep.any():                                   # IDL: one slit covering the chip
            left = TraceSet(np.array([[5.0, 0, 0]]), left.xmin, left.xmax, "legendre", (nx, ny))
            right = TraceSet(np.array([[nx - 1 - 5.0, 0, 0]]), right.xmin, right.xmax, "legendre", (nx, ny))
        else:
            left = TraceSet(left.coeff[keep], left.xmin, left.xmax, "legendre", (nx, ny))
            right = TraceSet(right.coeff[keep], right.xmin, right.xmax, "legendre", (nx, ny))
    tset = SlitSet.from_pair(left, right)
    return tset, slits2mask(tset)


def trace_slit(flatfile: str | os.PathLike, outfile: str | os.PathLike | None = None,
               **kw) -> tuple[SlitSet, np.ndarray]:
    """GUI "Trace Slit": ``fire_proc(/maskbadpix)`` the flat, reorient, :func:`fire_slitmask`, write
    ``Flat/Slit_####.fits`` (ext 0 slit mask, ext 1 the two-row trace-set table, as ``mwrfits``)."""
    fr = proc(str(flatfile), maskbadpix=True)
    args = {**GUI_ARGS, **kw}
    tset, slitmask = fire_slitmask(ld_orient(fr.flux), ld_orient(fr.ivar), **args)
    if outfile is not None:
        write_orders(outfile, slitmask, tset, header=fr.hdr)
    return tset, slitmask


def read_slits(path: str | os.PathLike) -> tuple[np.ndarray, SlitSet]:
    """Read ``Flat/Slit_####.fits``: ``(slitmask, tset_slits)``."""
    return read_orders(path)
