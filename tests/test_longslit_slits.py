"""Longslit slit tracing (port of fire_slitmask / long_slitmask) on a synthetic prism flat."""
import numpy as np

from firehose_pyro.longslit.slits import _convol_x, fire_slitmask, ld_orient


def _flat(ny=2048, nx=400, left0=120.0, right0=330.0, tilt=3e-4):
    y = np.arange(ny)[:, None]
    x = np.arange(nx)[None, :]
    left = left0 + tilt * (y - ny / 2)
    right = right0 + 0.5 * tilt * (y - ny / 2)
    spec = 1000.0 + 4000.0 * np.exp(-0.5 * ((y - 1400) / 500.0) ** 2)
    edge = 1.0 / (1 + np.exp(-(x - left) / 0.7)) / (1 + np.exp((x - right) / 0.7))
    rng = np.random.default_rng(1)
    img = spec * edge + rng.normal(0, 5, (ny, nx))
    return img.astype(np.float32), left[:, 0], right[:, 0]


def test_traces_synthetic_slit_edges():
    img, left, right = _flat()
    tset, mask = fire_slitmask(img, np.ones_like(img))
    lft, rgt = tset
    assert lft.ntrace == 1
    xl, xr = lft.eval()[0], rgt.eval()[0]
    rows = slice(100, 1950)
    assert np.max(np.abs(xl[rows] - left[rows])) < 0.6
    assert np.max(np.abs(xr[rows] - right[rows])) < 0.6
    assert mask[1024, 200] == 1 and mask[1024, 50] == 0 and mask[1024, 380] == 0


def test_convol_matches_idl_center_edge_truncate():
    a = np.arange(10, dtype=float)[None, :]
    k = np.array([-1.0, 0.0, 1.0])
    out = _convol_x(a, k)
    assert out[0, 5] == 2.0                    # a[6] - a[4]
    assert out[0, 0] == 1.0 and out[0, 9] == 1.0   # edges clamped


def test_ld_orient_undoes_fire_proc_rotation():
    raw = np.arange(12.0).reshape(3, 4)
    assert np.array_equal(ld_orient(np.rot90(raw)), raw)
