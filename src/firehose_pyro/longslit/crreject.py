"""Cosmic-ray rejection: port of idlutils ``psf_reject_cr`` / ``psf_reject_cr_single`` (D. Finkbeiner;
``PSFVALS`` form, as ``fire_findobj_ld`` calls it).

A pixel is a cosmic ray if (cond2) it stands more than ``nsigma`` above the lowest of its four
neighbour-pair means, (cond3) it is sharper than the PSF allows along at least one of the four
neighbour directions (``psfvals[0]`` for the adjacent pairs, ``psfvals[1]`` for the diagonals, with a
``c3fac``-sigma allowance and the ``c2fudge`` factor on the first pass), and (cond4) no neighbour is
saturated. Rejected pixels are replaced by the minimum background and their neighbours are tested in
the next iteration.

Images are numpy ``[y, x]``; flat indices are the same as IDL's (x fastest).
"""
from __future__ import annotations

import numpy as np

from firehose_pyro.echelle._idl_numerics import djs_iterstat


def _single(im, gd, ivar, satmask, min_sigma, c3fac, psfvals, ind0):
    ny, nx = im.shape
    imf, gdf, ivf, satf = im.ravel(), gd.ravel(), ivar.ravel(), satmask.ravel()
    x0, y0 = ind0 % nx, ind0 // nx
    xl, xr = np.maximum(x0 - 1, 0), np.minimum(x0 + 1, nx - 1)
    yd, yu = np.maximum(y0 - 1, 0), np.minimum(y0 + 1, ny - 1)
    flat = lambda x, y: y * nx + x                               # noqa: E731
    pairs = [((xl, y0), (xr, y0)), ((x0, yd), (x0, yu)), ((xl, yu), (xr, yd)), ((xr, yu), (xl, yd))]
    backs, gdbs, sigab, sumiv = [], [], [], []
    for (ax_, ay), (bx, by) in pairs:
        ia, ib = flat(ax_, ay), flat(bx, by)
        ga, gb = gdf[ia].astype(float), gdf[ib].astype(float)
        backs.append((ga * imf[ia] + gb * imf[ib]) / np.maximum(ga + gb, 1.0))
        gdbs.append(gdf[ia] & gdf[ib] & (ivf[ia] * ivf[ib] != 0))
        sigab.append(np.sqrt(ivf[ia] * ivf[ib]))
        sumiv.append(np.sqrt(ivf[ia] + ivf[ib]))
    minback = np.minimum.reduce([b * g for b, g in zip(backs, gdbs, strict=True)])
    minbackgood = np.sum(gdbs, axis=0) > 0
    isig = np.sqrt(ivf[ind0])
    p = imf[ind0]
    cond2 = ((p - minback) * isig > min_sigma) & minbackgood
    ps = [psfvals[0], psfvals[0], psfvals[1], psfvals[1]]
    cond3 = np.zeros(ind0.size, dtype=bool)
    for b, g, sab, siv, pv in zip(backs, gdbs, sigab, sumiv, ps, strict=True):
        c = (p * isig - c3fac) * sab >= isig * (b * sab + c3fac * siv / 2.0) / pv
        cond3 |= c & g
    nbx = [xr, xr, x0, xl, xl, xl, x0, xr]
    nby = [y0, yu, yu, yu, y0, yd, yd, yd]
    cond4 = ~np.any([satf[flat(a, b)] for a, b in zip(nbx, nby, strict=True)], axis=0)
    mpeak = cond2 & cond3 & cond4 & gdf[ind0].astype(bool)
    w = np.flatnonzero(mpeak)
    if w.size == 0:
        return mpeak, None
    imf[ind0[w]] = minback[w]
    nb = np.concatenate([flat(a[w], b[w]) for a, b in zip(nbx, nby, strict=True)])
    return mpeak, np.unique(nb)


def psf_reject_cr(image, ivar, psfvals, satmask, nsigma: float = 6.0, cfac: float = 3.0, niter: int = 6,
                  c2fudge: float = 0.8) -> np.ndarray:
    """Port of idlutils ``psf_reject_cr``. Returns the cosmic-ray mask (bool ``[y, x]``)."""
    im = np.array(image, dtype=np.float64)
    ivar = np.asarray(ivar, dtype=np.float64)
    satmask = np.asarray(satmask, dtype=bool)
    ny, nx = im.shape
    gd = np.ones((ny, nx), dtype=bool)
    cr = np.zeros((ny, nx), dtype=bool)
    nrow = 100
    drow = ny // nrow
    sky, sig = 1e38, 1e38
    for i in range(nrow):
        m, _, s = djs_iterstat(im[i * drow], sigrej=3.0)
        sky, sig = min(sky, m), min(sig, s)
    im = im - sky
    suspects = np.flatnonzero((im > nsigma * sig).ravel())
    if suspects.size == 0:
        return cr
    psfvals = np.asarray(psfvals, dtype=np.float64)
    for it in range(niter):
        c3fac = cfac if it == 0 else 0.0
        thisc2 = c2fudge if it == 0 else 1.0
        mpeak, neighbor = _single(im, gd, ivar, satmask, nsigma, c3fac, psfvals * thisc2, suspects)
        wrej = np.flatnonzero(mpeak)
        if wrej.size == 0:
            return cr
        cr.ravel()[suspects[wrej]] = True
        gd.ravel()[suspects[wrej]] = False
        suspects = neighbor
    return cr
