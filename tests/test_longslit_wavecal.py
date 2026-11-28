"""Longslit wavelength solution: reidentification against the archived arc, tilt tracing, archive I/O."""
import numpy as np

from firehose_pyro.echelle.traceset import SlitSet, TraceSet
from firehose_pyro.longslit.wavecal import c2_correlate, fire_reidentify, load_archive, long_wavepix, solve_1d


def test_archive_loads():
    a = load_archive()
    assert a.arc.size == 2048 and a.wave.size == a.pix.size == 40
    assert a.calib.func.upper() == "POLY" and a.calib.nord == 10 and a.calib.ffit.size == 11
    assert np.all(np.diff(a.wave) > 0) and np.all(np.diff(a.pix) > 0)      # blue at low rows


def test_c2_correlate_peaks_at_the_lag():
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    y = np.roll(x, 7)
    lags = np.arange(-20, 20)
    c = c2_correlate(x, y, lags)
    assert lags[np.argmax(c)] == 7 and c.max() > 0.95


def test_reidentify_recovers_a_shift():
    a = load_archive()
    xx = np.arange(2048.0)
    shift = 23.0
    arc = np.full(2048, 50.0)
    for p in a.pix:                          # synthetic arc: archived lines moved by +shift
        arc += 3000.0 * np.exp(-0.5 * ((xx - (p + shift)) / 2.5) ** 2)
    r = fire_reidentify(arc, a)
    assert abs(r.shift - shift) < 1.0 and abs(r.scale - 1.0) < 0.0015
    assert np.median(np.abs(r.pix[r.good] - (a.pix[r.good] + shift))) < 0.2
    fit = solve_1d(r, a)
    assert fit.fitstr.rms < 6.0


def test_long_wavepix_traces_tilted_lines():
    ny, nx = 2048, 300
    left = TraceSet(np.array([[50.0, 0.0, 0.0]]), 0.0, ny - 1.0, "legendre", (nx, ny))
    right = TraceSet(np.array([[250.0, 0.0, 0.0]]), 0.0, ny - 1.0, "legendre", (nx, ny))
    slits = SlitSet.from_pair(left, right)
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    tilt = 0.04                               # rows per column
    img = np.full((ny, nx), 20.0)
    for c in np.arange(120, 1950, 70.0):
        img += 2000.0 * np.exp(-0.5 * ((yy - (c + tilt * (xx - 150))) / 1.3) ** 2)
    t = long_wavepix(img, slits)
    from firehose_pyro.echelle.tilts import wpix2image
    pix = wpix2image(t, slits)
    # piximg = row of the iso-wavelength line at the slit centre
    row = 1000
    d = pix[row, 240] - pix[row, 60]
    assert t.nlines[0] > 10
    assert abs(d - (-tilt * 180)) < 0.5
