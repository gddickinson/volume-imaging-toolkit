"""3-D denoising (non-local means, Gaussian) with self-supervised parameter calibration by J-invariance.

J-invariance (Batson & Royer 2019): if a denoiser's output at a voxel does not use that voxel's own noisy value,
then  E||f(y) - y||^2 = E||f(y) - x||^2 + noise variance  for noise independent between voxels, so the parameter
minimising the self-supervised loss ||f_J(y) - y||^2 also minimises the true error, without clean data.
f_J is built by masking a grid of voxels, filling them from their 6 neighbours, denoising, and reading the
denoised values only at the masked voxels.

Poisson counts are made roughly Gaussian with unit variance by the Anscombe transform 2 sqrt(y + 3/8) and
brought back with the closed-form unbiased inverse of Makitalo & Foi (2011).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def anscombe(y):
    return 2.0 * np.sqrt(np.clip(y, 0, None) + 3.0 / 8.0)


def inverse_anscombe(d):
    d = np.maximum(np.asarray(d, np.float64), 1e-3)
    s = np.sqrt(1.5)
    return (0.25 * d ** 2 + 0.25 * s / d - 11.0 / 8.0 / d ** 2 + 5.0 / 8.0 * s / d ** 3 - 0.125).astype(np.float32)


def denoise(v, method, strength, aspect=1.0, patch_distance=2):
    """Denoise a (variance-stabilised) volume. nlm: strength = h in noise SDs (noise SD estimated from neighbour
    differences); gaussian: strength = lateral sigma in voxels (axial sigma = strength / aspect)."""
    v = np.asarray(v, np.float32)
    if method == "gaussian":
        return ndi.gaussian_filter(v, (strength / max(aspect, 1e-6), strength, strength))
    if method == "nlm":
        from skimage.restoration import denoise_nl_means
        sig = noise_sigma(v)
        return denoise_nl_means(v, patch_size=3, patch_distance=patch_distance, h=strength * sig, sigma=sig,
                                fast_mode=True).astype(np.float32)
    raise ValueError(f"unknown method {method!r}")


def noise_sigma(v):
    """Noise SD from neighbour differences along x: 1.4826 MAD(diff) / sqrt(2) (robust to edges and objects)."""
    d = np.diff(np.asarray(v, np.float32), axis=-1)
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)) or 1.0


_KERNEL = np.zeros((3, 3, 3), np.float32)
for _d in ((0, 1, 1), (2, 1, 1), (1, 0, 1), (1, 2, 1), (1, 1, 0), (1, 1, 2)):
    _KERNEL[_d] = 1 / 6


def j_invariant_loss(v, fn, offsets=((0, 0, 0), (1, 1, 1)), stride=2):
    """Self-supervised loss of denoiser `fn` on `v`: masked voxels (grid `stride`, at each of `offsets`) are replaced
    by the mean of their 6 neighbours, the volume is denoised, and the squared error to the noisy value is averaged
    over the masked voxels only."""
    v = np.asarray(v, np.float32)
    fill = ndi.convolve(v, _KERNEL, mode="mirror")
    se, n = 0.0, 0
    for o in offsets:
        m = np.zeros(v.shape, bool)
        m[o[0]::stride, o[1]::stride, o[2]::stride] = True
        out = fn(np.where(m, fill, v))
        se += float(np.sum((out[m] - v[m]) ** 2))
        n += int(m.sum())
    return se / max(n, 1)


def central_crop(v, size=(12, 56, 56)):
    """Central sub-volume of at most `size` (fast calibration)."""
    sl = []
    for n, s in zip(v.shape, size):
        s = min(n, s)
        a = (n - s) // 2
        sl.append(slice(a, a + s))
    return v[tuple(sl)], tuple(sl)


def calibrate(v, method, grid, aspect=1.0, truth=None):
    """J-invariant loss (and, if `truth` given, the true MSE of the ordinary output) for each strength in `grid`.

    Returns (best strength, losses, true_mses or None)."""
    losses, true = [], []
    for s in grid:
        fn = lambda x, s=s: denoise(x, method, s, aspect)  # noqa: E731
        losses.append(j_invariant_loss(v, fn))
        if truth is not None:
            true.append(float(np.mean((fn(v) - truth) ** 2)))
    best = grid[int(np.argmin(losses))]
    return best, losses, (true if truth is not None else None)
