"""Synthetic 3-D data with known ground truth: soft spheres / ellipsoids, anisotropic blur and camera noise.

All positions are physical (micrometres) in (z, y, x) order; `voxel` is (dz, dy, dx) in micrometres. Everything is
seeded so demos and tests are reproducible. Field-specific generators live in synth_lightsheet.py (nuclei stacks,
stripes, beads, oblique scans), synth_multi.py (tiles, opposing views, time series) and synth_expansion.py.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def place_centres(n, extent, min_dist, margin=0.0, rng=None, tries=4000):
    """Up to `n` random centres (z, y, x) in a box `extent` (um), `min_dist` apart and `margin` from the edges."""
    rng = rng or np.random.default_rng(0)
    lo = np.full(3, float(margin)) if np.ndim(margin) == 0 else np.asarray(margin, float)
    hi = np.asarray(extent, float) - lo
    pts: list[np.ndarray] = []
    for _ in range(tries):
        if len(pts) >= n:
            break
        p = rng.uniform(lo, hi)
        if not pts or np.min(np.linalg.norm(np.array(pts) - p, axis=1)) >= min_dist:
            pts.append(p)
    return np.array(pts).reshape(-1, 3)


def soft_ellipsoids(shape, voxel, centres, radii, amps=None, edge=0.25):
    """Render ellipsoids with a soft (logistic) edge of width `edge` um. Returns (intensity, labels).

    `radii` is (k,) for spheres or (k, 3) for axis-aligned ellipsoids (rz, ry, rx). Labels are 1..k inside r <= 1
    (later objects overwrite earlier ones where they overlap). Each object is drawn only inside its bounding box.
    """
    shape = tuple(int(s) for s in shape)
    voxel = np.asarray(voxel, float)
    centres = np.asarray(centres, float).reshape(-1, 3)
    radii = np.asarray(radii, float)
    radii = np.repeat(radii[:, None], 3, 1) if radii.ndim == 1 else radii.reshape(-1, 3)
    amps = np.ones(len(centres)) if amps is None else np.broadcast_to(np.asarray(amps, float), (len(centres),))
    vol = np.zeros(shape, np.float32)
    lab = np.zeros(shape, np.int32)
    for i, (c, r, a) in enumerate(zip(centres, radii, amps), start=1):
        lo = np.maximum(np.floor((c - r - 3 * edge) / voxel).astype(int), 0)
        hi = np.minimum(np.ceil((c + r + 3 * edge) / voxel).astype(int) + 1, shape)
        if np.any(hi <= lo):
            continue
        grids = np.meshgrid(*[np.arange(lo[k], hi[k]) * voxel[k] - c[k] for k in range(3)], indexing="ij")
        rn = np.sqrt(sum((g / r[k]) ** 2 for k, g in enumerate(grids)))
        val = a / (1 + np.exp(np.clip((rn - 1) * r.mean() / edge, -50, 50)))
        sl = tuple(slice(lo[k], hi[k]) for k in range(3))
        vol[sl] = np.maximum(vol[sl], val)
        lab[sl][rn <= 1] = i
    return vol, lab


def blur(vol, sigma_um, voxel):
    """Gaussian blur with physical sigmas (z, y, x) in um (a simple anisotropic PSF)."""
    s = np.asarray(sigma_um, float) / np.asarray(voxel, float)
    return ndi.gaussian_filter(np.asarray(vol, np.float32), s)


def camera(vol, photons=200.0, bg=10.0, read=2.0, rng=None):
    """Scale to `photons` at intensity 1, add background, Poisson shot noise and Gaussian read noise."""
    rng = rng or np.random.default_rng(0)
    lam = np.clip(np.asarray(vol, float) * photons + bg, 0, None)
    return (rng.poisson(lam) + rng.normal(0, read, lam.shape)).astype(np.float32)


def nuclei(shape=(40, 128, 128), voxel=(1.0, 0.4, 0.4), n=30, r=(3.0, 4.5), min_dist=7.0, seed=0, elong=0.15):
    """Randomly placed, slightly elongated nuclei. Returns (clean intensity, labels, centres_um, radii_um (k, 3))."""
    rng = np.random.default_rng(seed)
    extent = np.array(shape) * np.array(voxel)
    c = place_centres(n, extent, min_dist, margin=[2.0, 3.0, 3.0], rng=rng)
    base = rng.uniform(*r, size=len(c))
    radii = base[:, None] * rng.uniform(1 - elong, 1 + elong, size=(len(c), 3))
    amps = rng.uniform(0.7, 1.0, size=len(c))
    vol, lab = soft_ellipsoids(shape, voxel, c, radii, amps)
    return vol, lab, c, radii
