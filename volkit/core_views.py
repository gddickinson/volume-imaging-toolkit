"""Shared helpers for showing and scoring volumes: projections, orthogonal-view panels, depth colour coding,
error metrics.

Volumes are (z, y, x) arrays. Panels are 2-D arrays (or RGB) ready for `Result.image`; the axial views are stretched
by the voxel aspect ratio dz/dx so a sphere looks round.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from . import render


def as_volume(data, key="volume"):
    """The (z, y, x) float array from a demo dict or an uploaded array (a 2-D image becomes one plane)."""
    v = data[key] if isinstance(data, dict) else data
    v = np.asarray(v, np.float32)
    if v.ndim == 2:
        v = v[None]
    if v.ndim != 3:
        raise ValueError(f"expected a 3-D volume (z, y, x), got shape {v.shape}")
    if v.size == 0:
        raise ValueError("empty volume")
    return v


def project(vol, axis=0, mode="mip"):
    """Maximum ("mip"), mean ("mean") or middle-slice ("slice") projection along `axis`."""
    if mode == "mean":
        return vol.mean(axis)
    if mode == "slice":
        return np.take(vol, vol.shape[axis] // 2, axis=axis)
    return vol.max(axis)


def _stretch(img, factor, axis, labels=False):
    """Resize one axis of a 2-D image by `factor` (nearest for labels, linear otherwise)."""
    if abs(factor - 1) < 1e-3:
        return img
    z = [1.0, 1.0]
    z[axis] = factor
    return ndi.zoom(img, z, order=0 if labels else 1)


def ortho_panel(vol, aspect=1.0, mode="mip", gap=3, labels=False, max_side=512):
    """xy view (top left), xz view (below, z downwards) and yz view (right, z to the right) in one 2-D array.

    `aspect` = dz / dx stretches the axial views so the panel is in true proportions. Gaps are NaN (black) or 0 for
    labels. The panel is shrunk if its longest side would exceed `max_side`.
    """
    vol = np.asarray(vol)
    xy = project(vol, 0, mode)
    xz = _stretch(project(vol, 1, mode), aspect, 0, labels)
    yz = _stretch(project(vol, 2, mode).T, aspect, 1, labels)
    ny, nx = xy.shape
    nz = xz.shape[0]
    fill = 0 if labels else np.nan
    out = np.full((ny + gap + nz, nx + gap + nz), fill, np.float32)
    out[:ny, :nx] = xy
    out[ny + gap:, :nx] = xz
    out[:ny, nx + gap:] = yz
    s = max(out.shape) / max_side
    if s > 1:
        out = ndi.zoom(np.nan_to_num(out, nan=np.nanmin(out)) if not labels else out, 1 / s, order=0 if labels else 1)
    return out


def depth_code(vol, z_um=None, cmap="viridis", gamma=0.8):
    """RGB image: hue = depth of the brightest voxel along z, brightness = its intensity (depth colour coding).

    Returns (rgb uint8, depth_map in z-units of `z_um` or planes)."""
    vol = np.asarray(vol, float)
    zi = np.argmax(vol, axis=0)
    mx = vol.max(0)
    lo, hi = np.percentile(mx, [1, 99.7])
    b = np.clip((mx - lo) / max(hi - lo, 1e-9), 0, 1) ** gamma
    t = zi / max(vol.shape[0] - 1, 1)
    rgb = render.lut(cmap)[(t * 255).astype(int)].astype(float) * b[..., None]
    depth = zi * (z_um if z_um else 1.0)
    return np.clip(rgb, 0, 255).astype(np.uint8), depth


def colour_bar(cmap="viridis", width=256, height=14):
    """Horizontal colour bar image (left = first plane / top of the stack)."""
    return np.repeat(render.lut(cmap)[None, np.linspace(0, 255, width).astype(int)], height, 0)


def nrmse(est, truth):
    """Root-mean-square error divided by the range of the truth."""
    est, truth = np.asarray(est, float), np.asarray(truth, float)
    rng = float(truth.max() - truth.min()) or 1.0
    return float(np.sqrt(np.mean((est - truth) ** 2)) / rng)


def scaled_nrmse(est, truth):
    """NRMSE after the best least-squares gain and offset (ignores overall brightness differences)."""
    e, t = np.asarray(est, float).ravel(), np.asarray(truth, float).ravel()
    A = np.column_stack([e, np.ones_like(e)])
    coef, *_ = np.linalg.lstsq(A, t, rcond=None)
    return nrmse((A @ coef).reshape(np.shape(truth)), truth)


def pearson(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def psnr(est, truth):
    """Peak signal-to-noise ratio in dB (peak = range of the truth)."""
    e = nrmse(est, truth)
    return float("inf") if e == 0 else float(-20 * np.log10(e))


def norm01(v, lo_pct=0.5, hi_pct=99.8):
    """Rescale to 0..1 by robust percentiles (for display and comparison)."""
    lo, hi = np.percentile(v, [lo_pct, hi_pct])
    return np.clip((np.asarray(v, float) - lo) / max(hi - lo, 1e-12), 0, 1)
