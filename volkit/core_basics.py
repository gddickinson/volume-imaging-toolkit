"""Routine volume operations: resampling to a new voxel size, 3-D background, depth attenuation correction."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def resample(vol, voxel_in, voxel_out, order=1):
    """Resample a (z, y, x) volume from voxel size `voxel_in` to `voxel_out` (um, per axis).

    Output voxel i sits at physical position i * voxel_out, read from input coordinate i * voxel_out / voxel_in
    (first voxels aligned), with spline interpolation of the given order (0 nearest, 1 linear, 3 cubic)."""
    vin, vout = np.asarray(voxel_in, float), np.asarray(voxel_out, float)
    if np.any(vin <= 0) or np.any(vout <= 0):
        raise ValueError("voxel sizes must be positive")
    shape_out = np.maximum(np.floor((np.array(vol.shape) - 1) * vin / vout).astype(int) + 1, 1)
    if np.prod(shape_out) > 64e6:
        raise ValueError(f"output would be {tuple(shape_out)} voxels; choose a coarser target voxel")
    return ndi.affine_transform(np.asarray(vol, np.float32), vout / vin, output_shape=tuple(shape_out), order=order,
                                mode="nearest")


def _ball(radius_vox):
    r = np.maximum(np.asarray(radius_vox, float), 0.5)
    g = np.meshgrid(*[np.arange(-int(np.ceil(k)), int(np.ceil(k)) + 1) for k in r], indexing="ij")
    return sum((gk / rk) ** 2 for gk, rk in zip(g, r)) <= 1


def estimate_background(vol, voxel, radius_um=8.0, method="opening", bin_um=1.6):
    """Smooth background under objects smaller than `radius_um`.

    The volume is first binned to about `bin_um` voxels (speed and noise), then
      opening:    grey opening with an ellipsoidal ball of radius `radius_um` (a rolling-ball-like filter),
      percentile: 10th-percentile filter over a box of side 2 x radius,
    smoothed with a Gaussian of sigma radius/2 and interpolated back to the full grid."""
    voxel = np.asarray(voxel, float)
    f = np.maximum(np.round(bin_um / voxel).astype(int), 1)
    sh = (np.array(vol.shape) // f) * f
    if np.any(sh == 0):
        f = np.ones(3, int)
        sh = np.array(vol.shape)
    v = np.asarray(vol, np.float32)[: sh[0], : sh[1], : sh[2]]
    small = v.reshape(sh[0] // f[0], f[0], sh[1] // f[1], f[1], sh[2] // f[2], f[2]).mean((1, 3, 5))
    rad = radius_um / (voxel * f)
    small = ndi.gaussian_filter(small, 0.5)
    if method == "opening":
        bgs = ndi.grey_opening(small, footprint=_ball(rad))
    elif method == "percentile":
        size = tuple(int(2 * max(r, 1)) + 1 for r in rad)
        bgs = ndi.percentile_filter(small, 10, size=size)
    else:
        raise ValueError(f"unknown method {method!r}")
    bgs = ndi.gaussian_filter(bgs, rad / 2, mode="nearest")
    coords = [(np.arange(n) + 0.5) / fk - 0.5 for n, fk in zip(vol.shape, f)]
    grid = np.meshgrid(*coords, indexing="ij", sparse=True)
    return ndi.map_coordinates(bgs, np.broadcast_arrays(*grid), order=1, mode="nearest").astype(np.float32)


def plane_signal(vol, pct=99.5, offset=None):
    """Per-plane bright-signal level (percentile above the camera offset) and the fraction of 'object' voxels.

    The offset defaults to the 2nd percentile of the whole volume. Returns (signal[z], fg_fraction[z], offset)."""
    v = np.asarray(vol, np.float32)
    off = float(np.percentile(v, 2)) if offset is None or offset < 0 else float(offset)
    flat = v.reshape(v.shape[0], -1) - off
    sig = np.percentile(flat, pct, axis=1)
    thr = 0.5 * np.percentile(flat, 99.5)
    return sig, (flat > thr).mean(1), off


def fit_attenuation(sig, frac, dz, min_frac=0.01):
    """Fit log(signal) = a - z / L by least squares over planes that contain objects (frac >= min_frac).

    Returns (L_um, I0, mask of planes used). L is inf when the signal does not fall with depth."""
    z = np.arange(len(sig)) * dz
    use = (frac >= min_frac) & (sig > 0)
    if use.sum() < 3:
        raise ValueError("fewer than 3 planes contain objects: cannot fit an attenuation length")
    slope, a = np.polyfit(z[use], np.log(sig[use]), 1, w=np.sqrt(frac[use]))
    L = float("inf") if slope >= 0 else -1.0 / slope
    return L, float(np.exp(a)), use


def correct_attenuation(vol, dz, L_um, offset=0.0, max_gain=10.0):
    """(I - offset) * exp(z / L), gain capped at `max_gain` (deep planes are noisy; do not amplify without limit)."""
    g = np.minimum(np.exp(np.arange(vol.shape[0]) * dz / L_um), max_gain) if np.isfinite(L_um) else np.ones(len(vol))
    return ((np.asarray(vol, np.float32) - offset) * g[:, None, None]).astype(np.float32), g


def per_plane_gain(sig, frac, min_frac=0.01, max_gain=10.0):
    """Per-plane normalisation: gain making each plane's signal equal the brightest object-containing plane's."""
    ref = np.max(np.where(frac >= min_frac, sig, 0))
    g = np.where((frac >= min_frac) & (sig > 0), ref / np.maximum(sig, 1e-9), 1.0)
    return np.minimum(g, max_gain)


def object_means(vol, labels):
    """Mean intensity inside each label (1..n)."""
    n = int(labels.max())
    if n == 0:
        return np.zeros(0)
    return np.asarray(ndi.mean(vol, labels, np.arange(1, n + 1)))


def estimate_offset(vol):
    """Background level as the mode of the intensity histogram below the median (the most common dark value)."""
    v = np.asarray(vol, np.float32).ravel()
    lo, hi = np.percentile(v, [0.1, 50])
    if hi <= lo:
        return float(lo)
    h, e = np.histogram(v[(v >= lo) & (v <= hi)], bins=128, range=(lo, hi))
    h = ndi.gaussian_filter1d(h.astype(float), 2)
    i = int(np.argmax(h))
    return float((e[i] + e[i + 1]) / 2)
