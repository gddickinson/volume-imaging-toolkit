"""Stripe removal with a combined wavelet-FFT filter (after Muench et al. 2009), using a Haar wavelet.

Stripes along x (the illumination direction in a light-sheet image) are constant along x and narrow in y, so after
a 2-D wavelet transform they sit in the detail band that differences along y ("horizontal details"). In that band
they are (nearly) constant along x, i.e. their Fourier transform along x is concentrated at k_x = 0. Damping
k_x ~ 0 there with a Gaussian notch 1 - exp(-k_x^2 / (2 sigma^2)) removes the stripes and keeps everything else.

Simplification vs the paper: the Haar wavelet (implemented here in numpy) instead of a Daubechies wavelet; Haar
reconstructs exactly but its blocky basis can leave faint step artefacts at strong damping.
"""
from __future__ import annotations

import numpy as np


def haar2(a):
    """One level of the orthonormal 2-D Haar transform of an even-sized 2-D array -> (cA, cH, cV, cD).

    cH holds differences along y (rows): horizontal edges / stripes along x."""
    a00, a01, a10, a11 = a[0::2, 0::2], a[0::2, 1::2], a[1::2, 0::2], a[1::2, 1::2]
    return ((a00 + a01 + a10 + a11) / 2, (a00 + a01 - a10 - a11) / 2,
            (a00 - a01 + a10 - a11) / 2, (a00 - a01 - a10 + a11) / 2)


def ihaar2(cA, cH, cV, cD):
    out = np.empty((cA.shape[0] * 2, cA.shape[1] * 2), cA.dtype)
    out[0::2, 0::2] = (cA + cH + cV + cD) / 2
    out[0::2, 1::2] = (cA + cH - cV - cD) / 2
    out[1::2, 0::2] = (cA - cH + cV - cD) / 2
    out[1::2, 1::2] = (cA - cH - cV + cD) / 2
    return out


def destripe_plane(img, levels=4, sigma=2.0):
    """Remove stripes that run along x (axis 1) from one 2-D image. `sigma` = notch width in Fourier samples."""
    img = np.asarray(img, np.float64)
    ny, nx = img.shape
    m = 2 ** levels
    py, px = (-ny) % m, (-nx) % m
    a = np.pad(img, ((0, py), (0, px)), mode="reflect")
    details = []
    for _ in range(levels):
        a, cH, cV, cD = haar2(a)
        f = np.fft.fft(cH, axis=1)
        kx = np.fft.fftfreq(cH.shape[1]) * cH.shape[1]
        f *= 1 - np.exp(-kx ** 2 / (2 * sigma ** 2))
        details.append((np.real(np.fft.ifft(f, axis=1)), cV, cD))
    for cH, cV, cD in reversed(details):
        a = ihaar2(a, cH, cV, cD)
    return a[:ny, :nx]


def destripe(vol, levels=4, sigma=2.0, log=True, axis="x"):
    """Destripe every z plane of a (z, y, x) volume. Stripes run along `axis` ('x' or 'y').

    `log=True` filters log(I) (stripes from absorption are multiplicative shadows, which become additive in log)."""
    v = np.asarray(vol, np.float64)
    if v.ndim == 2:
        v = v[None]
    if axis == "y":
        v = np.swapaxes(v, 1, 2)
    levels = int(max(1, min(levels, np.log2(min(v.shape[1:])) - 1)))
    off = 0.0
    if log:
        off = min(float(v.min()), 0.0) - 1.0
        v = np.log(v - off)
    out = np.stack([destripe_plane(p, levels, sigma) for p in v])
    if log:
        out = np.exp(out) + off
    if axis == "y":
        out = np.swapaxes(out, 1, 2)
    return out.astype(np.float32)


def stripe_index(img):
    """Stripiness of a volume or image: std of the row means (along x) after removing the smooth trend, / mean."""
    v = np.asarray(img, float)
    rows = v.mean(axis=-1).reshape(-1, v.shape[-2])
    from scipy.ndimage import uniform_filter1d
    detr = rows - uniform_filter1d(rows, 9, axis=1)
    return float(detr.std() / max(abs(v.mean()), 1e-12))


def stripe_error(img, ref, window=15):
    """Residual stripes relative to a stripe-free reference: RMS over planes and rows of the log ratio of row means
    (averaged along x), after removing its smooth trend along y (so a global brightness change does not count)."""
    from scipy.ndimage import uniform_filter1d
    a = np.asarray(img, float).reshape(-1, *np.shape(img)[-2:])
    b = np.asarray(ref, float).reshape(a.shape)
    r = np.log(np.maximum(a.mean(2), 1e-9) / np.maximum(b.mean(2), 1e-9))
    r = r - uniform_filter1d(r, window, axis=1)
    return float(np.sqrt(np.mean(r ** 2)))
