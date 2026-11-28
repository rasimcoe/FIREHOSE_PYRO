"""The vectorised B-spline normal equations / LAPACK band solve match the reference (IDL-order) loops."""
import numpy as np

from firehose_pyro.echelle import _extract_numerics as xn


def _reference_normal(itop, a1, a2, yw, bw, nfull):
    alpha = np.zeros((bw, nfull + bw))
    beta = np.zeros(nfull + bw)
    for k in range(bw):
        beta += np.bincount(itop + k, weights=yw * a2[:, k], minlength=nfull + bw)[:nfull + bw]
        for m in range(bw - k):
            alpha[m] += np.bincount(itop + k, weights=a2[:, k] * a1[:, k + m], minlength=nfull + bw)[:nfull + bw]
    return alpha, beta


def _reference_solve(alpha, beta):
    a = alpha.copy()
    b = beta.copy()
    assert xn._cholesky_band(a, 0.0) is None
    return xn._cholesky_solve(a, b)


def test_normal_band_matches_reference_loops():
    rng = np.random.default_rng(0)
    nord, npoly, nn = 4, 3, 60
    bw, nfull = nord * npoly, nn * npoly
    npix = 5000
    itop = np.sort(rng.integers(0, nn - 0, npix)) * npoly
    itop = np.minimum(itop, (nn - 1) * npoly)
    a1 = rng.normal(size=(npix, bw))
    a2 = a1 * rng.uniform(0.5, 2.0, size=(npix, 1))
    yw = rng.normal(size=npix)
    al, be = xn._normal_band(itop, a1, a2, yw, bw, nfull)
    ar, br = _reference_normal(itop, a1, a2, yw, bw, nfull)
    np.testing.assert_allclose(al, ar, rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(be, br, rtol=1e-12, atol=1e-9)


def test_band_solve_matches_reference_cholesky():
    rng = np.random.default_rng(1)
    bw, n = 8, 200
    # a symmetric positive-definite band matrix in lower storage
    alpha = np.zeros((bw, n + bw))
    alpha[0, :n] = 10.0 + rng.uniform(size=n)
    for m in range(1, bw):
        alpha[m, :n - m] = rng.uniform(-0.5, 0.5, size=n - m)
    beta = np.concatenate([rng.normal(size=n), np.zeros(bw)])
    fast = xn._band_solve(alpha, beta, 0.0)
    ref = _reference_solve(alpha, beta)
    np.testing.assert_allclose(fast[:n], ref[:n], rtol=1e-10, atol=1e-12)


def test_band_solve_reports_failure_positions():
    alpha = np.zeros((2, 7))
    alpha[0, :5] = [1.0, 1.0, -1.0, 1.0, 1.0]
    res = xn._band_solve(alpha, np.ones(7), 0.0)
    assert isinstance(res, tuple) and 2 in res[1]
