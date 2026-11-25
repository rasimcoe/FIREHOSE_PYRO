import numpy as np
from astropy.io import fits

from firehose_pyro.echelle.proc import badpixfix, divideflat, gain_and_rnoise, orient


def test_orient_is_idl_transpose_reverse():
    a = np.arange(12).reshape(3, 4)          # numpy [y, x]; IDL a[x, y] with nx=4, ny=3
    b = orient(a)
    # IDL: b[x', y'] = a[nx-1-y', x']  ->  numpy b[y', x'] = a_np[x', nx-1-y']
    for yp in range(b.shape[0]):
        for xp in range(b.shape[1]):
            assert b[yp, xp] == a[xp, 4 - 1 - yp]


def test_gain_and_rnoise():
    h = fits.Header({"GAIN": "1.2 e-/DN", "READMODE": "Fowler 4"})
    assert gain_and_rnoise(h) == (1.2, 9.0)                  # IDL never applied its 1.34 fix
    assert gain_and_rnoise(h, fix_gain=True)[0] == 1.34


def test_divideflat_zeroes_low_flat():
    f = np.array([2.0, 2.0], dtype=np.float32)
    iv = np.ones(2, dtype=np.float32)
    divideflat(f, np.array([2.0, 0.4], dtype=np.float32), iv, minval=0.5)
    assert list(f) == [1.0, 0.0] and list(iv) == [4.0, 0.0]


def test_badpixfix_uses_zeroed_neighbours():
    img = np.full((5, 5), 4.0, dtype=np.float32)
    mask = np.ones((5, 5), dtype=np.float32)
    mask[2, 2] = mask[2, 3] = 0
    out = badpixfix(img, mask)
    assert out[2, 2] == 3.0 and out[2, 1] == 4.0             # one of four neighbours was zeroed
