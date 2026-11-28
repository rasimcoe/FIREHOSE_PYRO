"""Vectorised djs_avsigclip (unmasked C arravsigclip) agrees with the per-pixel reference loop."""
import numpy as np

from firehose_pyro.echelle import _idl_numerics as idl


def test_vectorised_matches_loop():
    rng = np.random.default_rng(3)
    a = rng.normal(100.0, 5.0, (7, 40, 30)).astype(np.float32)
    a[2, 5, 5] = 1e4                       # outliers
    a[:, 7, 7] = 3.0                       # zero dispersion
    a[0, 9, :] = -500.0
    for axis, sig in ((0, 3.0), (1, 2.0), (2, 4.0)):
        v = idl.djs_avsigclip(a, axis, sigrej=sig)
        ref = idl._avsigclip_loop(a, axis, sigrej=sig)
        np.testing.assert_allclose(v, ref, rtol=2e-6, atol=1e-5)
    assert idl.djs_avsigclip(a, 0, sigrej=2.0)[5, 5] < 110.0     # 7 values: one outlier is at most 2.27 sigma
