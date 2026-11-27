"""Synthetic tissue: an embryo with a known cell-density gradient, and before/after expansion-microscopy image pairs."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from . import synth


def embryo(shape=(40, 128, 128), voxel=(1.0, 0.5, 0.5), radii=(16.0, 28.0, 29.0), lam_lo=1.0, lam_hi=3.0, n=230,
           r_nuc=1.8, min_dist=3.8, photons=120.0, seed=0):
    """Nuclei inside an ellipsoidal embryo with density rising linearly along x from lam_lo to lam_hi (relative).

    Nuclei are drawn by rejection sampling (acceptance proportional to the density) with a hard-core distance.
    Returns {"volume", "centres", "density_fn" (x um -> nuclei per 1000 um^3), "mask", "voxel"}."""
    rng = np.random.default_rng(seed)
    ext = np.array(shape) * np.array(voxel)
    c0 = ext / 2
    rad = np.asarray(radii)
    pts = []
    tries = 0
    while len(pts) < n and tries < 200000:
        tries += 1
        p = c0 + rng.uniform(-1, 1, 3) * rad
        if np.sum(((p - c0) / rad) ** 2) > 1:
            continue
        f = (p[2] - (c0[2] - rad[2])) / (2 * rad[2])
        if rng.random() > (lam_lo + (lam_hi - lam_lo) * f) / lam_hi:
            continue
        if pts and np.min(np.linalg.norm(np.array(pts) - p, axis=1)) < min_dist:
            continue
        pts.append(p)
    pts = np.array(pts)
    vol_um3 = 4 / 3 * np.pi * np.prod(rad)
    mean_rel = (lam_lo + lam_hi) / 2
    scale = len(pts) / vol_um3 / mean_rel * 1000  # nuclei per 1000 um^3 at relative density 1

    def density(x_um):
        f = np.clip((np.asarray(x_um) - (c0[2] - rad[2])) / (2 * rad[2]), 0, 1)
        return scale * (lam_lo + (lam_hi - lam_lo) * f)
    obj, _ = synth.soft_ellipsoids(shape, voxel, pts, np.full(len(pts), r_nuc), rng.uniform(0.7, 1.0, len(pts)))
    img = synth.camera(synth.blur(obj, (1.0, 0.3, 0.3), voxel), photons, 8, rng=rng)
    g = np.meshgrid(*[np.arange(s) * v for s, v in zip(shape, voxel)], indexing="ij")
    mask = sum(((gk - c) / r) ** 2 for gk, c, r in zip(g, c0, rad)) <= 1
    return {"volume": img, "centres": pts, "density_fn": density, "mask": mask, "voxel": voxel}


def _filaments(size, n, rng, px):
    """Random smooth curves (microtubule-like) rasterised on a size x size grid with pixel `px` um."""
    from skimage.draw import line_aa
    img = np.zeros((size, size), np.float32)
    for _ in range(n):
        p = rng.uniform(0, size, 2)
        ang = rng.uniform(0, 2 * np.pi)
        for _ in range(int(rng.uniform(40, 120))):
            ang += rng.normal(0, 0.12)
            q = p + 3.0 * np.array([np.cos(ang), np.sin(ang)])
            if not (0 <= q[0] < size - 1 and 0 <= q[1] < size - 1):
                break
            rr, cc, val = line_aa(int(p[0]), int(p[1]), int(q[0]), int(q[1]))
            img[rr, cc] = np.maximum(img[rr, cc], val)
            p = q
    pts = rng.uniform(0, size, (int(size * size * 4e-4), 2)).astype(int)
    img[pts[:, 0], pts[:, 1]] = 1.0
    return img


def expansion_pair(size=256, px=0.1, factor=4.1, angle_deg=12.0, shift_px=(9.0, -14.0), distortion=0.02, seed=1):
    """Pre- and post-expansion images of one fixed cell, both size x size at the same pixel size `px` (same
    objective). The post image shows the central field expanded `factor` times, rotated by `angle_deg` and shifted,
    with a smooth non-rigid distortion of RMS `distortion` (fraction of the distance across the field).
    Fine structure is rendered on a 4x finer grid, so the post image resolves detail the pre image blurs.
    Returns {"volume" (2, size, size), "factor", "angle", "distortion_rms_um" (pre-expansion units), "px",
    "distortion" (2, size, size): the true displacement in pre pixels at every post pixel}."""
    rng = np.random.default_rng(seed)
    up = 4
    hr = _filaments(size * up, int(size * 0.35), rng, px / up)
    hr = ndi.gaussian_filter(hr, 0.6)
    psf_hr = 0.11 / (px / up)  # diffraction-limited sigma (um) in fine pixels
    pre = ndi.gaussian_filter(hr, psf_hr)[::up, ::up] if up > 1 else hr
    th = np.deg2rad(angle_deg)
    c = (size - 1) / 2
    yy, xx = np.meshgrid(np.arange(size) - c, np.arange(size) - c, indexing="ij")
    # smooth distortion field (post pixels), scaled so its RMS in pre units = distortion x field width
    dfield = [ndi.gaussian_filter(rng.normal(size=(size, size)), size / 4, mode="wrap") for _ in range(2)]
    norm = np.sqrt(np.mean(dfield[0] ** 2 + dfield[1] ** 2))
    amp_pre_px = distortion * size / factor
    dy, dx = (d / norm * amp_pre_px for d in dfield)
    ys = (np.cos(th) * yy + np.sin(th) * xx) / factor + c + shift_px[0] + dy
    xs = (-np.sin(th) * yy + np.cos(th) * xx) / factor + c + shift_px[1] + dx
    post_hr = ndi.map_coordinates(hr, [ys * up, xs * up], order=1)  # pre pixel i = fine pixel i * up
    post = ndi.gaussian_filter(post_hr, 0.11 / px)  # same optics: the PSF in post pixels
    pre_img = synth.camera(pre / pre.max(), 300, 10, rng=rng)
    post_img = synth.camera(post / post.max(), 150, 10, rng=rng)
    rms_um = float(np.sqrt(np.mean(dy ** 2 + dx ** 2))) * px
    return {"volume": np.stack([pre_img, post_img]), "factor": factor, "angle": angle_deg, "shift": shift_px,
            "distortion_rms_um": rms_um, "px": px, "distortion": np.stack([dy, dx]).astype(np.float32)}
