"""Restoration: PSF models, Richardson-Lucy, denoising with J-invariant calibration."""
import numpy as np
import pytest

from volkit import registry
from volkit.core_deconv import convolve, richardson_lucy
from volkit.core_denoise import anscombe, inverse_anscombe
from volkit.core_psf import gaussian_psf, psf_widths, scalar_psf, textbook_fwhm


def metric(res, label):
    return next(m["value"] for m in res.metrics if m["label"] == label)


@pytest.mark.parametrize("na,n", [(1.0, 1.33), (0.8, 1.33), (1.4, 1.515)])
def test_scalar_psf_matches_textbook(na, n):
    vox = (0.05, 0.03, 0.03)
    p = scalar_psf((81, 64, 64), vox, na, 0.52, n, n)
    fz, _, fx = psf_widths(p, vox)
    tz, tx = textbook_fwhm(na, 0.52, n)
    assert abs(fx / tx - 1) < 0.1 and abs(fz / tz - 1) < 0.1


def test_psf_errors_and_normalisation():
    with pytest.raises(ValueError):
        scalar_psf((9, 9, 9), (0.1, 0.1, 0.1), 1.6, 0.5, 1.33)
    g = gaussian_psf((9, 11, 11), (0.2, 0.1, 0.1), (0.4, 0.15, 0.15))
    assert abs(g.sum() - 1) < 1e-5 and np.unravel_index(g.argmax(), g.shape) == (4, 5, 5)


def test_rl_sharpens_beads():
    res = registry.get("deconvolve_rl").execute()
    assert metric(res, "NRMSE after RL") < 0.8 * metric(res, "NRMSE raw")
    widths = next(b for b in res.blocks if b["type"] == "table")["rows"]
    assert widths[1][1] < 0.6 * widths[0][1]  # axial FWHM at least 40% smaller


def test_rl_recovers_point():
    obj = np.zeros((15, 21, 21), np.float32)
    obj[7, 10, 10] = 1000
    psf = gaussian_psf((9, 9, 9), (1, 1, 1), (1.5, 1.0, 1.0))
    est, _ = richardson_lucy(convolve(obj, psf) + 0.01, psf, 50)
    assert np.unravel_index(est.argmax(), est.shape) == (7, 10, 10)
    assert est.max() > 5 * convolve(obj, psf).max()


def test_anscombe_inverse_unbiased():
    rng = np.random.default_rng(0)
    for lam in (2.0, 5.0, 20.0):
        y = rng.poisson(lam, 200000)
        # unbiased inverse of the mean of the transformed data recovers lambda
        assert abs(inverse_anscombe(np.array([anscombe(y).mean()]))[0] / lam - 1) < 0.03


def test_denoise_calibration_matches_oracle():
    for method in ("nlm", "gaussian"):
        res = registry.get("denoise3d").execute(None, {"method": method})
        assert metric(res, "Calibrated strength") == metric(res, "Oracle best strength")
        assert metric(res, "PSNR denoised") > metric(res, "PSNR noisy") + 8
