"""FFT convolution, Richardson-Lucy deconvolution and multiview (joint) Richardson-Lucy fusion.

Richardson-Lucy (maximum-likelihood under Poisson noise), with H the blur:
    x_{k+1} = x_k * H^T( y / (H x_k) ) / H^T 1
Multiview: one forward model per view, H_v x = a_v * (K_v conv x) with attenuation map a_v and PSF K_v:
    x_{k+1} = x_k * sum_v H_v^T( y_v / (H_v x_k) ) / sum_v H_v^T 1
"""
from __future__ import annotations

import numpy as np


def _pad_psf(psf, shape):
    """Embed a centred PSF in `shape` and roll its centre to the origin (for FFT convolution)."""
    out = np.zeros(shape, np.float32)
    sl = []
    for n, m in zip(shape, psf.shape):
        if m > n:
            raise ValueError("PSF larger than the image")
        sl.append(slice(0, m))
    out[tuple(sl)] = psf
    return np.roll(out, [-(m // 2) for m in psf.shape], axis=tuple(range(len(shape))))


class Blur:
    """Convolution with a fixed PSF on a fixed (padded) grid, via real FFTs."""

    def __init__(self, psf, shape):
        self.shape = tuple(shape)
        self.axes = tuple(range(len(self.shape)))
        self.otf = np.fft.rfftn(_pad_psf(np.asarray(psf, np.float32), self.shape))

    def __call__(self, x):
        return np.fft.irfftn(np.fft.rfftn(x) * self.otf, s=self.shape, axes=self.axes).astype(np.float32)

    def adjoint(self, x):
        return np.fft.irfftn(np.fft.rfftn(x) * np.conj(self.otf), s=self.shape, axes=self.axes).astype(np.float32)


def convolve(vol, psf):
    """Blur `vol` with `psf` (reflect-padded by half the PSF so edges do not wrap)."""
    pad = [(m // 2, m // 2) for m in psf.shape]
    v = np.pad(np.asarray(vol, np.float32), pad, mode="reflect")
    out = Blur(psf, v.shape)(v)
    return out[tuple(slice(p[0], p[0] + n) for p, n in zip(pad, vol.shape))]


def richardson_lucy(img, psf, n_iter=20, background=0.0, truth=None, eps=1e-6):
    """Richardson-Lucy deconvolution of a (z, y, x) image. The image is reflect-padded by half the PSF.

    Returns (estimate, list of NRMSE vs `truth` per iteration if truth is given, else [])."""
    y = np.clip(np.asarray(img, np.float32) - background, 0, None)
    pad = [(m // 2, m // 2) for m in psf.shape]
    yp = np.pad(y, pad, mode="reflect")
    crop = tuple(slice(p[0], p[0] + n) for p, n in zip(pad, y.shape))
    H = Blur(psf, yp.shape)
    x = np.full(yp.shape, max(float(yp.mean()), eps), np.float32)
    errs = []
    t = None if truth is None else np.asarray(truth, np.float32)
    for _ in range(int(n_iter)):
        x *= H.adjoint(yp / np.maximum(H(x), eps))
        np.clip(x, 0, None, out=x)
        if t is not None:
            errs.append(scaled_error(x[crop], t))
    return x[crop], errs


def multiview_rl(views, psfs, atten=None, n_iter=20, truth=None, eps=1e-6):
    """Joint Richardson-Lucy over several registered views (reflect-padded by half the largest PSF).
    `atten`: per-view multiplicative maps (or None = 1).

    Returns (estimate, NRMSE per iteration vs `truth` if given)."""
    shape0 = np.asarray(views[0]).shape
    pad = [(m // 2, m // 2) for m in np.max([p.shape for p in psfs], 0)]
    crop = tuple(slice(p[0], p[0] + n) for p, n in zip(pad, shape0))
    views = [np.pad(np.clip(np.asarray(v, np.float32), 0, None), pad, mode="reflect") for v in views]
    shape = views[0].shape
    atten = [np.ones(shape, np.float32) if a is None else np.pad(np.asarray(a, np.float32), pad, mode="reflect")
             for a in (atten or [None] * len(views))]
    Hs = [Blur(p, shape) for p in psfs]
    norm = sum(H.adjoint(a) for H, a in zip(Hs, atten))
    norm = np.maximum(norm, eps)
    x = np.full(shape, max(float(np.mean([v.mean() / max(a.mean(), eps) for v, a in zip(views, atten)])), eps),
                np.float32)
    errs = []
    for _ in range(int(n_iter)):
        upd = np.zeros(shape, np.float32)
        for y, H, a in zip(views, Hs, atten):
            upd += H.adjoint(a * (y / np.maximum(a * H(x), eps)))
        x *= upd / norm
        if truth is not None:
            errs.append(scaled_error(x[crop], truth))
    return x[crop], errs


def scaled_error(est, truth):
    """NRMSE after the best scale factor (deconvolution output has arbitrary units)."""
    e, t = np.asarray(est, float).ravel(), np.asarray(truth, float).ravel()
    s = float(e @ t / max(e @ e, 1e-12))
    return float(np.sqrt(np.mean((s * e - t) ** 2)) / max(float(t.max() - t.min()), 1e-12))
