"""Light-sheet specific synthetic data: nuclei stacks with stripes and depth attenuation, bead volumes with a light
sheet that thickens away from its waist, and stage-scan (oblique / lattice light-sheet) raw data.

Every generator returns a dict with the data AND the ground truth used to score the tools.
"""
from __future__ import annotations

import numpy as np

from . import synth


def stripe_field(shape, strength=0.35, n_shadows=14, seed=0):
    """Multiplicative transmission (0..1] with shadows that run along x (the illumination direction).

    Each shadow is a narrow band in y (1-3 px wide, constant along x, partly starting part-way across the field like a
    shadow cast by an absorbing object) that persists through a range of planes in z."""
    rng = np.random.default_rng(seed)
    nz, ny, nx = shape
    att = np.zeros(shape, np.float32)
    yy = np.arange(ny)
    for _ in range(n_shadows):
        y0 = rng.uniform(0, ny)
        w = rng.uniform(0.6, 1.6)
        prof = np.exp(-0.5 * ((yy - y0) / w) ** 2) * rng.uniform(0.4, 1.0) * strength
        x0 = 0 if rng.random() < 0.6 else int(rng.uniform(0, nx * 0.5))
        z0, z1 = sorted(rng.integers(0, nz, 2))
        z1 = max(z1, z0 + nz // 3)
        att[z0:z1, :, x0:] += prof[None, :, None]
    return np.exp(-att)


def nuclei_stack(shape=(40, 128, 128), voxel=(1.0, 0.4, 0.4), n=30, seed=0, psf=(1.2, 0.3, 0.3), photons=150.0,
                 bg=10.0, stripes=0.0, atten_um=0.0, background=0.0, tissue=0.0, min_dist=7.0):
    """Nuclei volume through the chain: object -> (stripes) -> (depth attenuation) -> blur -> + background -> noise.

    `atten_um`: exp(-z / L) depth attenuation length (0 = none). `background`: amplitude (in object units) of a smooth
    out-of-focus haze. `tissue`: level of a dense, textured fluorescent tissue filling the space between nuclei
    (0 = dark background, as in sparse samples). Returns {"volume", "clean" (blurred, no noise/artefacts), "object",
    "labels", "centres",
    "radii", "voxel", "transmission", "background", "atten_um"}."""
    rng = np.random.default_rng(seed + 100)
    obj, lab, c, r = synth.nuclei(shape, voxel, n=n, seed=seed, min_dist=min_dist)
    if tissue > 0:
        tex = synth.blur(rng.random(shape), (1.0, 1.0, 1.0), voxel)
        tex = (tex - tex.min()) / max(float(np.ptp(tex)), 1e-9)
        obj = np.maximum(obj, tissue * (0.6 + 0.8 * tex)).astype(np.float32)
    clean = synth.blur(obj, psf, voxel)
    img = clean.copy()
    trans = stripe_field(shape, stripes, seed=seed) if stripes > 0 else np.ones(shape, np.float32)
    img *= trans
    if atten_um > 0:
        img *= np.exp(-np.arange(shape[0]) * voxel[0] / atten_um)[:, None, None].astype(np.float32)
    haze = np.zeros(shape, np.float32)
    if background > 0:
        haze = smooth_haze(shape, voxel, background, rng)
        img = img + haze
    vol = synth.camera(img, photons, bg, rng=rng)
    return {"volume": vol, "clean": clean, "object": obj, "labels": lab, "centres": c, "radii": r,
            "voxel": tuple(voxel), "transmission": trans, "background": haze * photons + bg, "atten_um": atten_um,
            "photons": photons, "bg": bg}


def smooth_haze(shape, voxel, amp, rng):
    """Smooth, uneven out-of-focus background: a few very broad Gaussian blobs plus a gentle gradient along x."""
    zz, yy, xx = np.meshgrid(*[np.arange(s) * v for s, v in zip(shape, voxel)], indexing="ij")
    ext = np.array(shape) * np.array(voxel)
    h = 0.3 * xx / ext[2]
    for _ in range(4):
        c = rng.uniform(0, ext)
        s = rng.uniform(0.25, 0.45) * ext[1:].mean()
        h += np.exp(-(((zz - c[0]) / (2 * s)) ** 2 + ((yy - c[1]) / s) ** 2 + ((xx - c[2]) / s) ** 2) / 2)
    return (amp * h / h.max()).astype(np.float32)


def sheet_sigma_z(x_um, w0, x0, xr):
    """Gaussian-beam light sheet: thickness sigma at position x along the propagation axis."""
    return w0 * np.sqrt(1 + ((np.asarray(x_um) - x0) / xr) ** 2)


def beads(shape=(48, 96, 160), voxel=(0.25, 0.1, 0.1), n=36, sig_xy=0.11, w0=0.45, x0=None, xr=6.0, photons=600.0,
          bg=20.0, seed=0):
    """Sub-resolution beads imaged with a light sheet whose axial width grows away from its waist at x0 (Gaussian beam,
    Rayleigh length xr). Each bead is an anisotropic 3-D Gaussian with sigma_xy = `sig_xy` and sigma_z(x) from
    `sheet_sigma_z`. Returns {"volume", "centres", "sigmas" (k, 3), "voxel", "w0", "x0", "xr"}."""
    rng = np.random.default_rng(seed)
    voxel = np.asarray(voxel, float)
    ext = np.array(shape) * voxel
    x0 = ext[2] / 2 if x0 is None else x0
    c = synth.place_centres(n, ext, min_dist=1.6, margin=[1.5, 0.8, 0.8], rng=rng)
    sig = np.column_stack([sheet_sigma_z(c[:, 2], w0, x0, xr), np.full(len(c), sig_xy), np.full(len(c), sig_xy)])
    vol = np.zeros(shape, np.float32)
    for p, s in zip(c, sig):
        lo = np.maximum(np.floor((p - 4 * s) / voxel).astype(int), 0)
        hi = np.minimum(np.ceil((p + 4 * s) / voxel).astype(int) + 1, shape)
        g = np.meshgrid(*[np.arange(lo[k], hi[k]) * voxel[k] - p[k] for k in range(3)], indexing="ij")
        vol[tuple(slice(lo[k], hi[k]) for k in range(3))] += np.exp(-sum(gk ** 2 / (2 * s[k] ** 2)
                                                                         for k, gk in enumerate(g)))
    out = synth.camera(vol, photons, bg, rng=rng)
    return {"volume": out, "centres": c, "sigmas": sig, "voxel": tuple(voxel), "w0": w0, "x0": x0, "xr": xr}


def oblique_scan(n_planes=110, ny=72, nu=64, dx=0.2, ds=0.4, angle=31.8, n_obj=12, seed=0, photons=200.0, bg=10.0):
    """Stage-scan light-sheet raw data (lattice light-sheet / OPM geometry) of spheres sitting on a coverslip.

    Raw plane k is taken after the stage has moved k*ds along x; within a plane, pixel u lies along the tilted sheet,
    so a sample point (X, Z) is seen at  X = k*ds + u*dx*cos(angle),  Z = u*dx*sin(angle).  Spheres are rendered
    analytically at those positions (exact sampling), then blurred slightly and made noisy.
    Returns {"volume" (k, y, u), "centres" (z, y, x um, coverslip frame), "radii", "dx", "ds", "angle"}."""
    rng = np.random.default_rng(seed)
    th = np.deg2rad(angle)
    zmax = nu * dx * np.sin(th)
    xmax = n_planes * ds
    ext = np.array([zmax, ny * dx, xmax])
    radii = rng.uniform(1.1, 1.6, n_obj)
    c = synth.place_centres(n_obj, ext, min_dist=4.2, margin=[1.7, 1.7, 1.7 + nu * dx * np.cos(th)], rng=rng)
    radii = radii[:len(c)]
    k, y, u = np.meshgrid(np.arange(n_planes), np.arange(ny) * dx, np.arange(nu) * dx, indexing="ij")
    X = k * ds + u * np.cos(th)
    Z = u * np.sin(th)
    raw = np.zeros(X.shape, np.float32)
    for p, r in zip(c, radii):
        rn = np.sqrt((Z - p[0]) ** 2 + (y - p[1]) ** 2 + (X - p[2]) ** 2) / r
        raw = np.maximum(raw, 1 / (1 + np.exp(np.clip((rn - 1) * r / 0.2, -50, 50))))
    raw = synth.blur(raw, (0.15, 0.15, 0.15), (ds, dx, dx))
    vol = synth.camera(raw, photons, bg, rng=rng)
    return {"volume": vol, "centres": c, "radii": radii, "dx": dx, "ds": ds, "angle": angle}
