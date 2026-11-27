"""3-D nuclei detection and segmentation (LoG seeds + marker watershed), label matching and object measurements."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def log_seeds(vol, voxel, radius_um, min_sep_um=None, rel_threshold=0.1, mask=None):
    """Nucleus centres as maxima of the scale-normalised negative Laplacian of Gaussian, sigma = r / sqrt(3) per axis
    (in voxels, so anisotropic sampling is handled). Peaks must be `min_sep_um` apart (default r) and exceed
    `rel_threshold` x the strongest response. Returns (k, 3) voxel indices and their responses."""
    voxel = np.asarray(voxel, float)
    sig = np.maximum(radius_um / np.sqrt(3) / voxel, 0.5)
    resp = -ndi.gaussian_laplace(np.asarray(vol, np.float32), sig) * float(np.mean(sig)) ** 2
    sep = radius_um if min_sep_um is None else min_sep_um
    size = tuple(np.maximum(np.round(sep / voxel).astype(int) * 2 - 1, 1))
    peaks = (resp == ndi.maximum_filter(resp, size=size)) & (resp > rel_threshold * resp.max())
    if mask is not None:
        peaks &= mask
    idx = np.argwhere(peaks)
    return idx, resp[tuple(idx.T)] if len(idx) else np.zeros(0)


def foreground(vol, voxel, smooth_um=0.5, scale=1.0):
    """Smoothed volume and its Otsu foreground mask (threshold x `scale`)."""
    from skimage.filters import threshold_otsu
    s = ndi.gaussian_filter(np.asarray(vol, np.float32), np.maximum(smooth_um / np.asarray(voxel, float), 0.3))
    t = threshold_otsu(s) * scale if np.ptp(s) > 0 else np.inf
    return s, s > t


def segment_nuclei(vol, voxel, radius_um=4.0, threshold_scale=1.0, landscape="distance", min_volume_um3=20.0,
                   rel_threshold=0.1):
    """Label nuclei: Otsu foreground, LoG seeds inside it, marker-controlled watershed on the inverted anisotropic
    distance transform (or on the inverted smoothed intensity), small objects removed. Returns (labels, seeds)."""
    from skimage.segmentation import watershed
    voxel = np.asarray(voxel, float)
    s, mask = foreground(vol, voxel, scale=threshold_scale)
    if not mask.any():
        return np.zeros(np.shape(vol), np.int32), np.zeros((0, 3), int)
    seeds, _ = log_seeds(s, voxel, radius_um, rel_threshold=rel_threshold, mask=mask)
    markers = np.zeros(mask.shape, np.int32)
    markers[tuple(seeds.T)] = np.arange(1, len(seeds) + 1)
    if landscape == "distance":
        land = -ndi.distance_transform_edt(mask, sampling=voxel) - 1e-3 * s / max(float(s.max()), 1e-9)
    else:
        land = -s
    lab = watershed(land, markers, mask=mask).astype(np.int32)
    lab = remove_small(lab, min_volume_um3 / float(np.prod(voxel)))
    return lab, seeds


def remove_small(lab, min_voxels):
    """Drop labels smaller than `min_voxels` and renumber 1..n."""
    sizes = np.bincount(lab.ravel())
    keep = np.nonzero(sizes >= min_voxels)[0]
    keep = keep[keep > 0]
    lut = np.zeros(len(sizes), np.int32)
    lut[keep] = np.arange(1, len(keep) + 1)
    return lut[lab]


def iou_matrix(pred, truth):
    """IoU between every truth label (rows, 1..nt) and predicted label (cols, 1..np)."""
    nt, npred = int(truth.max()), int(pred.max())
    if nt == 0 or npred == 0:
        return np.zeros((nt, npred))
    inter = np.bincount(truth.ravel().astype(np.int64) * (npred + 1) + pred.ravel(),
                        minlength=(nt + 1) * (npred + 1)).reshape(nt + 1, npred + 1)
    at, ap = inter.sum(1), inter.sum(0)
    union = at[:, None] + ap[None, :] - inter
    return (inter / np.maximum(union, 1))[1:, 1:]


def match_scores(pred, truth, thr=0.5):
    """Object F1 at IoU >= thr (one-to-one by construction for thr >= 0.5), mean IoU of matches, voxel Dice."""
    iou = iou_matrix(pred, truth)
    nt, npred = iou.shape
    if nt and npred:
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(-iou)
        good = iou[r, c] >= thr
        tp, miou = int(good.sum()), float(iou[r, c][good].mean()) if good.any() else 0.0
    else:
        tp, miou = 0, 0.0
    fp, fn = npred - tp, nt - tp
    a, b = pred > 0, truth > 0
    dice = 2 * float((a & b).sum()) / max(float(a.sum() + b.sum()), 1.0)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "f1": 2 * tp / max(2 * tp + fp + fn, 1), "mean_iou": miou, "dice": dice}


def measure(lab, voxel, intensity=None):
    """Per-object measurements: volume (um^3), surface area (marching cubes, um^2), sphericity, centroid (um),
    principal semi-axes (um, from the inertia tensor: a = sqrt(5 lambda) for a solid ellipsoid), mean intensity."""
    from skimage.measure import marching_cubes, mesh_surface_area
    voxel = np.asarray(voxel, float)
    rows = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        sl = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in sl)
        m = lab[sl] == i
        n = int(m.sum())
        if n == 0:
            continue
        vol_um = n * float(np.prod(voxel))
        pts = np.argwhere(m) * voxel + np.array([s.start for s in sl]) * voxel
        cen = pts.mean(0)
        if n >= 4:
            ev = np.sort(np.linalg.eigvalsh(np.cov((pts - cen).T) + np.diag(voxel ** 2 / 12)))[::-1]
            axes = np.sqrt(5 * np.maximum(ev, 0))
        else:
            axes = np.zeros(3)
        try:
            # a slightly smoothed mask gives a mesh without voxel staircase (raw masks overestimate area ~10%)
            sm = ndi.gaussian_filter(np.pad(m, 2).astype(np.float32), 1.0)
            verts, faces, _, _ = marching_cubes(sm, 0.5, spacing=tuple(voxel))
            area = float(mesh_surface_area(verts, faces))
        except (ValueError, RuntimeError):
            area = float("nan")
        sph = float(np.pi ** (1 / 3) * (6 * vol_um) ** (2 / 3) / area) if area and area > 0 else float("nan")
        mi = float(intensity[sl][m].mean()) if intensity is not None else float("nan")
        rows.append({"label": i, "volume": vol_um, "area": area, "sphericity": sph, "z": cen[0], "y": cen[1],
                     "x": cen[2], "a1": axes[0], "a2": axes[1], "a3": axes[2], "mean_intensity": mi})
    return rows
