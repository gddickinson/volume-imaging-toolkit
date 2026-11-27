"""Synthetic multi-volume data: registration pairs, tiled acquisitions, opposing views, time series with divisions.

Objects are rendered analytically (soft ellipsoids) at their shifted positions, so sub-voxel shifts are exact and
nothing wraps around the edges.
"""
from __future__ import annotations

import numpy as np

from . import synth


def _field(shape, voxel, n, seed, r=(2.5, 4.0), min_dist=6.0, extra=0.0):
    rng = np.random.default_rng(seed)
    ext = np.array(shape) * np.array(voxel)
    c = synth.place_centres(n, ext + 2 * extra, min_dist, margin=0.0, rng=rng) - extra
    radii = rng.uniform(*r, len(c))
    amps = rng.uniform(0.6, 1.0, len(c))
    return c, radii, amps


def shifted_pair(shape=(32, 96, 96), voxel=(1.0, 0.4, 0.4), shift=(1.3, -4.6, 7.25), n=40, photons=120.0, seed=0):
    """Two noisy views of one field, the second moved by `shift` voxels (z, y, x). Returns dict."""
    rng = np.random.default_rng(seed + 1)
    c, r, a = _field(shape, voxel, n, seed, extra=6.0)
    sh = np.asarray(shift, float) * np.asarray(voxel)
    psf = (1.0, 0.3, 0.3)
    v1 = synth.blur(synth.soft_ellipsoids(shape, voxel, c, r, a)[0], psf, voxel)
    v2 = synth.blur(synth.soft_ellipsoids(shape, voxel, c + sh, r, a)[0], psf, voxel)
    return {"volume": np.stack([synth.camera(v1, photons, 10, rng=rng), synth.camera(v2, photons, 10, rng=rng)]),
            "clean": (v1, v2), "shift": np.asarray(shift, float), "field": (c, r, a), "voxel": voxel}


def tiles(rows=2, cols=2, tile=(24, 96, 96), overlap=0.25, voxel=(1.0, 0.4, 0.4), jitter=(1, 3, 3), shading=0.35,
          photons=150.0, seed=0):
    """A rows x cols tiled acquisition of one large field. True tile positions = nominal grid + random integer jitter
    (stage error); each tile has vignetting (centre brighter than the edges by `shading`) and its own overall gain
    (0.7-1.0, e.g. bleaching or laser drift between tiles).
    Returns {"volume" (n, z, y, x), "positions" (true, voxels, tile 0 first), "truth" (whole field, noise-free),
    "rows", "cols", "overlap"}."""
    rng = np.random.default_rng(seed)
    step = np.array(tile[1:]) * (1 - overlap)
    nom = np.array([[0, r * step[0], c * step[1]] for r in range(rows) for c in range(cols)])
    jit = np.array([rng.integers(-j, j + 1, len(nom)) for j in jitter]).T
    jit[0] = 0
    pos = np.round(nom + jit).astype(int) + np.array(jitter)  # keep all positions >= 0
    shape = pos.max(0) + np.array(tile) + 1
    n = int(np.prod(shape[1:]) * 0.4 * voxel[1] * voxel[2] / 6.0)
    c, r, a = _field(shape, voxel, n, seed + 1, r=(2.0, 3.5), min_dist=5.0)
    clean = synth.blur(synth.soft_ellipsoids(shape, voxel, c, r, a)[0], (1.0, 0.3, 0.3), voxel)
    yy, xx = np.meshgrid(np.linspace(-1, 1, tile[1]), np.linspace(-1, 1, tile[2]), indexing="ij")
    shade = (1 - shading * (yy ** 2 + xx ** 2) / 2).astype(np.float32)
    out = []
    gains = rng.uniform(0.7, 1.0, len(pos))
    for p, g in zip(pos, gains):
        sub = clean[p[0]:p[0] + tile[0], p[1]:p[1] + tile[1], p[2]:p[2] + tile[2]] * shade * g
        out.append(synth.camera(sub, photons, 10, rng=rng))
    return {"volume": np.stack(out), "positions": pos - pos[0], "abs_positions": pos, "truth": clean * photons + 10,
            "rows": rows, "cols": cols, "overlap": overlap, "voxel": voxel}


def opposing_views(shape=(32, 96, 128), voxel=(1.0, 0.4, 0.4), atten_um=25.0, psf=(1.4, 0.35, 0.35), photons=60.0,
                   seed=0):
    """Two views of one sample from opposite sides along x (e.g. two illumination or detection arms, or 0 and 180 deg
    multiview): view A dims as exp(-x/L) from the left, view B as exp(-(W-x)/L) from the right. Same anisotropic
    Gaussian PSF in both. Returns {"volume" (2, z, y, x), "object", "psf_sigma_um", "atten_um", "voxel"}."""
    rng = np.random.default_rng(seed + 3)
    c, r, a = _field(shape, voxel, 60, seed, r=(1.2, 2.6), min_dist=4.0)
    obj, lab = synth.soft_ellipsoids(shape, voxel, c, r, a, edge=0.15)
    x = np.arange(shape[2]) * voxel[2]
    W = x[-1]
    blurred = synth.blur(obj, psf, voxel)
    va = synth.camera(blurred * np.exp(-x / atten_um), photons, 5, rng=rng)
    vb = synth.camera(blurred * np.exp(-(W - x) / atten_um), photons, 5, rng=rng)
    return {"volume": np.stack([va, vb]), "object": obj, "labels": lab, "psf_sigma_um": psf, "atten_um": atten_um,
            "voxel": voxel, "photons": photons, "bg": 5.0}


def time_series(n_t=8, shape=(32, 96, 96), voxel=(1.5, 0.5, 0.5), n0=12, r=3.2, drift=(0.0, 0.6, -0.8), step=0.7,
                div_frames=(2, 4, 5), photons=120.0, seed=0):
    """Nuclei moving (common drift + random walk, um per frame) with divisions at the listed frames.

    A dividing nucleus is replaced at frame t by two daughters 1.6 r apart along a random direction, each of volume
    half the mother's. Returns {"volume" (t, z, y, x), "frames": [ {id: centre_um} ], "parents": {daughter: mother},
    "divisions": [(t, mother, d1, d2)], "voxel"}."""
    rng = np.random.default_rng(seed)
    ext = np.array(shape) * np.array(voxel)
    c0 = synth.place_centres(n0, ext, 2.8 * r, margin=[r + 1.0, r + 4, r + 4], rng=rng)
    cells = {i + 1: (p, r) for i, p in enumerate(c0)}
    nxt = len(cells) + 1
    frames, parents, divisions, vols = [], {}, [], []
    lo, hi = np.array([r, r, r]), ext - r
    for t in range(n_t):
        if t > 0:
            new = {}
            for cid, (p, rr) in cells.items():
                p = np.clip(p + np.asarray(drift) + rng.normal(0, step, 3) * [0.5, 1, 1], lo, hi)
                new[cid] = (p, rr)
            cells = new
        if t in div_frames and cells:
            ids = [k for k, (p, rr) in cells.items() if rr > r * 0.9]
            if ids:
                m = ids[rng.integers(len(ids))]
                p, rr = cells.pop(m)
                d = rng.normal(size=3) * [0.3, 1, 1]
                d /= np.linalg.norm(d)
                rd = rr / 2 ** (1 / 3)
                for sgn in (1, -1):
                    cells[nxt] = (np.clip(p + sgn * 0.8 * rr * d, lo, hi), rd)
                    parents[nxt] = m
                    nxt += 1
                divisions.append((t, m, nxt - 2, nxt - 1))
        ids = sorted(cells)
        cen = np.array([cells[k][0] for k in ids])
        rad = np.array([cells[k][1] for k in ids])
        v, _ = synth.soft_ellipsoids(shape, voxel, cen, rad, 0.9)
        vols.append(synth.camera(synth.blur(v, (1.2, 0.35, 0.35), voxel), photons, 10, rng=rng))
        frames.append({k: cells[k][0].copy() for k in ids})
    return {"volume": np.stack(vols), "frames": frames, "parents": parents, "divisions": divisions, "voxel": voxel,
            "drift": np.asarray(drift)}
