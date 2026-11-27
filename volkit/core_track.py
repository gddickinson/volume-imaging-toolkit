"""3-D nuclei tracking with division detection.

Per frame: nuclei are detected (LoG seeds + watershed, core_seg) and reduced to centroids (um) and volumes.
Between frames: global drift is estimated as the median displacement of mutual nearest neighbours (iterated), then
detections are linked one-to-one by the Hungarian algorithm on drift-corrected distance with a gate. A division is
called when a detection in t+1 is left unlinked and lies near a nucleus of frame t that was linked to another
detection, such that the two candidates sit on opposite sides of the mother's predicted position (their midpoint is
close to it) and their summed volume is comparable to the mother's.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .core_seg import segment_nuclei


def detect(vol, voxel, radius_um, threshold_scale=1.0):
    """Centroids (um, z y x) and volumes (um^3) of nuclei in one frame."""
    from scipy import ndimage as ndi
    lab, _ = segment_nuclei(vol, voxel, radius_um, threshold_scale, min_volume_um3=0.3 * radius_um ** 3)
    n = int(lab.max())
    if n == 0:
        return np.zeros((0, 3)), np.zeros(0)
    cen = np.array(ndi.center_of_mass(np.ones_like(lab), lab, np.arange(1, n + 1))) * np.asarray(voxel)
    vols = np.bincount(lab.ravel())[1:] * float(np.prod(voxel))
    return cen, vols


def estimate_drift(a, b, iters=3, gate=None):
    """Median displacement between mutual nearest neighbours of point sets a (t) and b (t+1)."""
    d = np.zeros(3)
    if len(a) == 0 or len(b) == 0:
        return d
    for _ in range(iters):
        tb = cKDTree(b)
        da, ia = tb.query(a + d)
        ib = cKDTree(a + d).query(b)[1]
        mutual = ib[ia] == np.arange(len(a))
        if gate is not None:
            mutual &= da < gate
        if mutual.sum() < 2:
            break
        d = np.median(b[ia[mutual]] - a[mutual], axis=0)
    return d


def link(a, b, max_dist, drift=None):
    """One-to-one links (i, j) between point sets minimising the summed drift-corrected distance, gated."""
    if len(a) == 0 or len(b) == 0:
        return []
    d = np.linalg.norm((a + (0 if drift is None else drift))[:, None] - b[None], axis=2)
    big = 1e6
    cost = np.where(d <= max_dist, d, big)
    r, c = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(r, c) if cost[i, j] < big]


def find_divisions(a, va, b, vb, links, drift, div_dist, mid_tol, vol_ratio=(0.5, 1.8)):
    """Divisions as (mother i, daughter j1, daughter j2). Unlinked j's are tested against every linked mother."""
    linked_j = {j for _, j in links}
    to_j = {i: j for i, j in links}
    out, used = [], set()
    pred = a + drift
    free = [j for j in range(len(b)) if j not in linked_j]
    cands = []
    for j in free:
        for i, j1 in to_j.items():
            if j1 in used:
                continue
            if np.linalg.norm(b[j] - pred[i]) > div_dist:
                continue
            mid = (b[j] + b[j1]) / 2
            ratio = (vb[j] + vb[j1]) / max(va[i], 1e-9)
            if np.linalg.norm(mid - pred[i]) <= mid_tol and vol_ratio[0] <= ratio <= vol_ratio[1]:
                cands.append((np.linalg.norm(mid - pred[i]), i, j1, j))
    for _, i, j1, j in sorted(cands):
        if i in {o[0] for o in out} or j in used or j1 in used:
            continue
        out.append((i, j1, j))
        used.update((j, j1))
    return out


def track(frames_xyz, frames_vol, max_dist=4.0, div_dist=8.0, mid_tol=3.0):
    """Link detections over time. Returns (tracks, links, divisions, drifts):
    tracks: {track_id: {"parent": id or 0, "points": [(t, det index)]}}; links: [(t, i, j)];
    divisions: [(t, mother det at t, d1 det at t+1, d2 det at t+1)]."""
    tracks, owner = {}, {}
    nxt = 1
    for k in range(len(frames_xyz[0])):
        tracks[nxt] = {"parent": 0, "points": [(0, k)]}
        owner[(0, k)] = nxt
        nxt += 1
    all_links, all_divs, drifts = [], [], []
    for t in range(len(frames_xyz) - 1):
        a, b = frames_xyz[t], frames_xyz[t + 1]
        d = estimate_drift(a, b, gate=max_dist * 2)
        drifts.append(d)
        lk = link(a, b, max_dist, d)
        divs = find_divisions(a, frames_vol[t], b, frames_vol[t + 1], lk, d, div_dist, mid_tol)
        mothers = {i for i, _, _ in divs}
        for i, j in lk:
            all_links.append((t, i, j))
            if i in mothers:
                continue
            tid = owner[(t, i)]
            tracks[tid]["points"].append((t + 1, j))
            owner[(t + 1, j)] = tid
        for i, j1, j2 in divs:
            all_links.append((t, i, j2))
            all_divs.append((t, i, j1, j2))
            for j in (j1, j2):
                tracks[nxt] = {"parent": owner[(t, i)], "points": [(t + 1, j)]}
                owner[(t + 1, j)] = nxt
                nxt += 1
        for j in range(len(b)):
            if (t + 1, j) not in owner:
                tracks[nxt] = {"parent": 0, "points": [(t + 1, j)]}
                owner[(t + 1, j)] = nxt
                nxt += 1
    return tracks, all_links, all_divs, drifts


def assign_truth(found, truth_ids, truth_xyz, max_dist=2.5):
    """Map each detection of one frame to a truth id (Hungarian within `max_dist` um); -1 if unmatched."""
    out = -np.ones(len(found), int)
    if len(found) == 0 or len(truth_xyz) == 0:
        return out
    d = np.linalg.norm(found[:, None] - truth_xyz[None], axis=2)
    r, c = linear_sum_assignment(np.where(d <= max_dist, d, 1e6))
    for i, j in zip(r, c):
        if d[i, j] <= max_dist:
            out[i] = truth_ids[j]
    return out


def score(frames_xyz, links, divs, truth_frames, parents):
    """Link precision/recall and division precision/recall against the synthetic truth."""
    maps = []
    for t, f in enumerate(frames_xyz):
        ids = np.array(sorted(truth_frames[t]))
        maps.append(assign_truth(f, ids, np.array([truth_frames[t][k] for k in ids])))
    true_links = set()
    for t in range(len(truth_frames) - 1):
        for k in truth_frames[t + 1]:
            if k in truth_frames[t]:
                true_links.add((t, k, k))
            elif parents.get(k) in truth_frames[t]:
                true_links.add((t, parents[k], k))
    pred = {(t, int(maps[t][i]), int(maps[t + 1][j])) for t, i, j in links}
    tp = len(pred & true_links)
    true_divs = {(t, parents[k]) for t in range(len(truth_frames) - 1) for k in truth_frames[t + 1]
                 if k not in truth_frames[t] and k in parents}
    pred_divs = {(t, int(maps[t][i])) for t, i, _, _ in divs}
    dtp = len(pred_divs & true_divs)
    return {"link_precision": tp / max(len(pred), 1), "link_recall": tp / max(len(true_links), 1),
            "n_true_links": len(true_links), "div_tp": dtp, "div_found": len(pred_divs), "div_true": len(true_divs),
            "detect_recall": float(np.mean([np.mean(m >= 0) if len(m) else 0 for m in maps]))}
