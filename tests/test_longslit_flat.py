"""Longslit pixel flat (port of fire_superflat_ld / long_flatfield_specillum)."""
import numpy as np

from firehose_pyro.longslit.flat import blend_weight, flatfield_specillum


def test_blend_weight_blue_below_splitrow():
    w = blend_weight(1150)
    assert w[:850].min() > 0.98                      # blue flat on the blue (low) rows
    assert abs(w[1150] - 0.5) < 0.02
    assert w[1450:].max() == 0.0
    assert np.all(np.diff(w[800:1500]) <= 1e-12)
    assert blend_weight(300)[600] == blend_weight(600)[600]   # IDL resets splitrow < 600 to 600


def test_specillum_model_recovers_pixel_response():
    rng = np.random.default_rng(3)
    ny, nx = 400, 60
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    spec = 5000.0 * (1 + 0.5 * np.sin(yy / 60.0))
    slitpos = (xx + 0.5) / nx
    illum = 1 + 0.02 * (slitpos - 0.5)
    pixresp = 1 + 0.02 * rng.normal(size=(ny, nx))
    img = spec * illum * pixresp
    ivar = 1.0 / (img + 25.0)
    pix = yy + 0.15 * xx                             # tilted iso-wavelength lines: continuous pixel coordinate
    model = flatfield_specillum(pix.ravel(), slitpos.ravel(), img.ravel(), ivar.ravel(), slitwidth=nx, npoly=3)
    flat = img.ravel() / model
    resid = flat / pixresp.ravel()
    core = (slitpos.ravel() > 0.05) & (slitpos.ravel() < 0.95)
    assert np.std(resid[core]) < 0.004              # the 2% pixel response is recovered to <0.4%
    assert abs(np.median(flat) - 1.0) < 0.005
