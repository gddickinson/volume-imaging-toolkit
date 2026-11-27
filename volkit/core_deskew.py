"""Deskewing stage-scan light-sheet data (lattice light-sheet, oblique-plane, open-top and other tilted-sheet systems).

Geometry. Raw plane k is recorded after the stage has moved k*ds along X (coverslip axis); inside a plane, pixel u
(spacing dx) runs along the sheet, which is tilted by `angle` to the coverslip. Raw voxel (k, y, u) therefore sits at

    X = k*ds + u*dx*cos(angle),   Z = u*dx*sin(angle)            (coverslip frame)

In the frame of the detection objective (axes along the sheet and normal to it) the same voxel is at

    along-sheet a = u*dx + k*ds*cos(angle),   normal n = -k*ds*sin(angle)

so "deskewing" shifts plane k by k*ds*cos(angle)/dx pixels (a shear); the planes are then ds*sin(angle) apart.
Rotating that by `angle` gives coverslip coordinates; here both steps are done in one interpolation.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def deskew_shear(raw, dx, ds, angle, order=1, fill=None):
    """Objective-frame deskew: out[k, y, u + k*shift] = raw[k, y, u], shift = ds*cos(angle)/dx (linear interpolation
    along u). Returns (volume, voxel (ds*sin, dx, dx))."""
    raw = np.asarray(raw, np.float32)
    nk, ny, nu = raw.shape
    th = np.deg2rad(angle)
    shift = ds * np.cos(th) / dx
    nx = int(np.ceil(nu + (nk - 1) * shift))
    fill = float(np.median(raw)) if fill is None else fill
    k, y, j = np.meshgrid(np.arange(nk), np.arange(ny), np.arange(nx), indexing="ij", sparse=True)
    u = j - k * shift
    coords = np.broadcast_arrays(k, y, u)
    out = ndi.map_coordinates(raw, coords, order=order, cval=fill)
    return out.astype(np.float32), (ds * np.sin(th), dx, dx)


def deskew_coverslip(raw, dx, ds, angle, out_dx=None, order=1, fill=None):
    """Deskew + rotate in one step: resample the raw stack onto a (Z, Y, X) grid in the coverslip frame with cubic
    voxels of side `out_dx` (default dx). Points outside the scanned parallelogram get `fill`. Returns (vol, voxel)."""
    raw = np.asarray(raw, np.float32)
    nk, ny, nu = raw.shape
    th = np.deg2rad(angle)
    if not 0 < angle < 90:
        raise ValueError("angle must be between 0 and 90 degrees")
    o = dx if not out_dx else out_dx
    zmax = (nu - 1) * dx * np.sin(th)
    xmax = (nk - 1) * ds + (nu - 1) * dx * np.cos(th)
    nz, nx = int(zmax / o) + 1, int(xmax / o) + 1
    if nz * ny * nx > 64e6:
        raise ValueError("output too large; increase the output voxel size")
    Z, Y, X = np.meshgrid(np.arange(nz) * o, np.arange(ny), np.arange(nx) * o, indexing="ij", sparse=True)
    u = Z / (dx * np.sin(th))
    k = (X - Z / np.tan(th)) / ds
    fill = float(np.median(raw)) if fill is None else fill
    out = ndi.map_coordinates(raw, np.broadcast_arrays(k, Y * 1.0, u), order=order, cval=fill)
    if abs(o - dx) > 1e-9:  # y keeps the camera pixel; resample it to o as well
        out = ndi.zoom(out, (1, dx / o, 1), order=1)
    return out.astype(np.float32), (o, o, o)


def shear_to_coverslip(points, dx, ds, angle):
    """Convert (k, y, j) positions in the objective-frame deskewed volume to (Z, Y, X) um in the coverslip frame."""
    p = np.asarray(points, float).reshape(-1, 3)
    th = np.deg2rad(angle)
    a, n = p[:, 2] * dx, -p[:, 0] * ds * np.sin(th)
    return np.column_stack([a * np.sin(th) + n * np.cos(th), p[:, 1] * dx, a * np.cos(th) - n * np.sin(th)])


def object_centroids(vol, min_voxels=20, smooth=1.0):
    """Centroids (voxel indices) of bright objects: Gaussian smoothing, Otsu threshold, connected components."""
    from skimage.filters import threshold_otsu
    v = ndi.gaussian_filter(np.asarray(vol, np.float32), smooth)
    lab, n = ndi.label(v > threshold_otsu(v))
    if n == 0:
        return np.zeros((0, 3))
    sizes = np.bincount(lab.ravel())[1:]
    keep = np.nonzero(sizes >= min_voxels)[0] + 1
    w = np.clip(v - np.median(v), 0, None)
    return np.array(ndi.center_of_mass(w, lab, keep)).reshape(-1, 3)
