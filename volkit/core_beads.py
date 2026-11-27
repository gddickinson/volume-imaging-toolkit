"""Bead analysis: find sub-resolution beads, fit a 3-D Gaussian to each, and fit the light-sheet thickness profile.

FWHM = 2 sqrt(2 ln 2) sigma ~ 2.355 sigma.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import curve_fit

FWHM = 2 * np.sqrt(2 * np.log(2))


def find_beads(vol, voxel, min_sep_um=1.0, threshold=6.0):
    """Local maxima of the smoothed volume above `threshold` robust SDs of the background. Returns (k, 3) indices."""
    v = ndi.gaussian_filter(np.asarray(vol, np.float32), 1.0)
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826 or float(v.std()) or 1.0
    size = np.maximum(np.round(min_sep_um / np.asarray(voxel)).astype(int) * 2 + 1, 3)
    peaks = (v == ndi.maximum_filter(v, size=tuple(size))) & (v > med + threshold * mad)
    return np.argwhere(peaks)


def _g3(coords, a, z0, y0, x0, sz, sy, sx, b):
    z, y, x = coords
    e = (z - z0) ** 2 / (2 * sz ** 2) + (y - y0) ** 2 / (2 * sy ** 2) + (x - x0) ** 2 / (2 * sx ** 2)
    return a * np.exp(-e) + b


def fit_bead(vol, idx, voxel, half_um=(1.6, 0.6, 0.6)):
    """Least-squares 3-D Gaussian fit around voxel `idx`. Returns dict (centre um, sigma um, amplitude, r2) or None."""
    voxel = np.asarray(voxel, float)
    h = np.maximum(np.round(np.asarray(half_um) / voxel).astype(int), 2)
    lo = np.asarray(idx) - h
    hi = np.asarray(idx) + h + 1
    if np.any(lo < 0) or np.any(hi > vol.shape):
        return None
    crop = np.asarray(vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], float)
    g = np.meshgrid(*[(np.arange(lo[k], hi[k])) * voxel[k] for k in range(3)], indexing="ij")
    coords = np.vstack([gk.ravel() for gk in g])
    b0 = float(np.percentile(crop, 10))
    p0 = [crop.max() - b0, *(np.asarray(idx) * voxel), *(voxel * 1.5), b0]
    try:
        p, _ = curve_fit(_g3, coords, crop.ravel(), p0=p0, maxfev=2000)
    except (RuntimeError, ValueError):
        return None
    p[4:7] = np.abs(p[4:7])
    model = _g3(coords, *p)
    ss = np.sum((crop.ravel() - model) ** 2)
    r2 = 1 - ss / max(np.sum((crop - crop.mean()) ** 2), 1e-12)
    if p[0] <= 0 or np.any(p[4:7] > np.asarray(half_um) * 1.5):
        return None
    return {"centre": p[1:4], "sigma": p[4:7], "amp": p[0], "bg": p[7], "r2": float(r2)}


def sheet_profile(x_um, w_um, x0_guess=None):
    """Fit w(x) = w0 sqrt(1 + ((x - x0) / xr)^2) (Gaussian-beam waist). Returns (w0, x0, xr) or None."""
    x_um, w_um = np.asarray(x_um, float), np.asarray(w_um, float)
    if len(x_um) < 4:
        return None
    f = lambda x, w0, x0, xr: w0 * np.sqrt(1 + ((x - x0) / xr) ** 2)  # noqa: E731
    x0g = x_um[np.argmin(w_um)] if x0_guess is None else x0_guess
    try:
        p, _ = curve_fit(f, x_um, w_um, p0=[w_um.min(), x0g, np.ptp(x_um) / 3 + 1e-3],
                         bounds=([1e-3, x_um.min() - np.ptp(x_um), 1e-2], [10 * w_um.max(), x_um.max() + np.ptp(x_um),
                                                                         1e3]))
    except (RuntimeError, ValueError):
        return None
    return tuple(float(v) for v in p)
