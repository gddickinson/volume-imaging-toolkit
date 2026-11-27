"""Expansion microscopy: expansion factor, rotation and non-rigid distortion from pre- and post-expansion images.

Both images are taken with the same objective (same pixel size). The post-expansion field shows a small region of
the pre-expansion field magnified by the expansion factor f, rotated by theta and shifted:

    pre position p = c + t + R(theta) (q - c) / f + distortion(q)      for post pixel q.

1) Similarity search: for each (f, theta) on a grid, the post image is low-pass filtered and resampled into the
   pre frame (a template ~ size / f pixels wide) and located in the pre image by normalised cross-correlation
   (skimage match_template); the best (f, theta, t) is refined by Nelder-Mead on the correlation.
2) Distortion: the pre image is warped into the post frame with that similarity, and blocks of the post image
   (smoothed to the pre resolution) are registered to it by normalised cross-correlation; the residual block shifts
   (divided by f) are the distortion vectors in pre-expansion units, after removing their own best-fit similarity.
3) Measurement error vs length (Chozinski et al. 2016; Chen et al. 2015): for every pair of block centres, the
   difference between the distance measured after expansion (divided by f) and before.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize


def _rot(theta_deg):
    t = np.deg2rad(theta_deg)
    return np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])


def post_to_pre(q, f, theta, t, c):
    """Map post pixel coordinates q (n, 2: y, x) to pre coordinates with the similarity (no distortion)."""
    return c + np.asarray(t) + (np.asarray(q, float) - c) @ _rot(theta).T / f


def template(post, f, theta, c, smooth=True):
    """Post image resampled into pre-frame pixels: T(u) = post(c + f R(theta)^-1 u), u centred, width ~size/f."""
    p = ndi.gaussian_filter(post, 0.45 * f) if smooth else post
    m = int(post.shape[0] / f / np.sqrt(2)) - 2  # stay inside the rotated post field
    m = max(m, 8)
    u = np.stack(np.meshgrid(np.arange(m) - (m - 1) / 2, np.arange(m) - (m - 1) / 2, indexing="ij"), -1)
    q = c + f * (u.reshape(-1, 2) @ _rot(theta))  # inverse rotation is the transpose
    return ndi.map_coordinates(p, q.T, order=1).reshape(m, m)


def _ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-12))


def find_similarity(pre, post, f_range=(3.0, 5.0), f_step=0.1, max_angle=30.0, angle_step=3.0):
    """Coarse grid over (f, theta) with template matching, then Nelder-Mead refinement.
    Returns dict f, theta, t (y, x pre px), score, and the coarse score map (f values, angles, scores)."""
    from skimage.feature import match_template
    pre = (pre - pre.mean()) / (pre.std() or 1)
    post = (post - post.mean()) / (post.std() or 1)
    c = (np.array(post.shape) - 1) / 2
    fs = np.arange(f_range[0], f_range[1] + 1e-9, f_step)
    angs = np.arange(-max_angle, max_angle + 1e-9, angle_step)
    best, scores = None, np.zeros((len(fs), len(angs)))
    for i, f in enumerate(fs):
        p_s = ndi.gaussian_filter(post, 0.45 * f)
        for j, a in enumerate(angs):
            T = template(p_s, f, a, c, smooth=False)
            r = match_template(pre, T)
            k = np.unravel_index(np.argmax(r), r.shape)
            scores[i, j] = r[k]
            if best is None or r[k] > best[0]:
                tc = np.array(k) + (np.array(T.shape) - 1) / 2  # template centre in pre pixels
                best = (r[k], f, a, tc - c)
    _, f0, a0, t0 = best
    m = template(post, f0, a0, c).shape[0]

    def cost(x):
        f, a, ty, tx = x
        T = template(post, f, a, c)
        y0 = c + np.array([ty, tx]) - (np.array(T.shape) - 1) / 2
        crop = ndi.map_coordinates(pre, np.mgrid[0:T.shape[0], 0:T.shape[1]].reshape(2, -1) + y0[:, None],
                                   order=1).reshape(T.shape)
        return -_ncc(crop, T)
    res = minimize(cost, [f0, a0, *t0], method="Nelder-Mead",
                   options={"xatol": 1e-3, "fatol": 1e-5, "maxiter": 400, "initial_simplex": np.array(
                       [[f0, a0, *t0], [f0 + f_step, a0, *t0], [f0, a0 + angle_step, *t0],
                        [f0, a0, t0[0] + 1, t0[1]], [f0, a0, t0[0], t0[1] + 1]])})
    f, a, ty, tx = res.x
    return {"f": float(f), "theta": float(a), "t": np.array([ty, tx]), "score": float(-res.fun), "fs": fs,
            "angles": angs, "scores": scores, "template_px": m}


def warp_pre_to_post(pre, f, theta, t, shape):
    """Pre image sampled on the post pixel grid through the similarity."""
    c = (np.array(shape) - 1) / 2
    q = np.stack(np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij"), -1).reshape(-1, 2)
    p = post_to_pre(q, f, theta, t, c)
    return ndi.map_coordinates(pre, p.T, order=3).reshape(shape)


def remove_similarity(pts, vecs):
    """Subtract the least-squares similarity (translation, rotation, uniform scale) from displacement vectors."""
    pts, vecs = np.asarray(pts, float), np.asarray(vecs, float)
    if len(pts) < 3:
        return vecs - vecs.mean(0)
    p = pts - pts.mean(0)
    # model: v = t + s * p + r * perp(p), perp(y, x) = (x, -y)
    A = np.zeros((2 * len(p), 4))
    A[0::2] = np.column_stack([np.ones(len(p)), np.zeros(len(p)), p[:, 0], p[:, 1]])
    A[1::2] = np.column_stack([np.zeros(len(p)), np.ones(len(p)), p[:, 1], -p[:, 0]])
    coef, *_ = np.linalg.lstsq(A, vecs.reshape(-1), rcond=None)
    return vecs - (A @ coef).reshape(-1, 2)


def distortion_field(pre, post, sim, block=64, step=32, min_peak=0.3):
    """Residual shifts of post blocks against the similarity-warped pre image (plain normalised cross-correlation,
    sub-pixel by upsampled DFT). Blocks with a weak peak or an outlying vector (> 3 MAD from the median length)
    are dropped. Returns (block centres in post px, distortion vectors in pre px after removing a similarity)."""
    from .core_register import phase_correlation
    w = warp_pre_to_post(pre, sim["f"], sim["theta"], sim["t"], post.shape)
    ps = ndi.gaussian_filter(post, 0.8 * sim["f"])  # match the coarser pre resolution seen in post pixels
    cs, vs = [], []
    for y in range(0, post.shape[0] - block + 1, step):
        for x in range(0, post.shape[1] - block + 1, step):
            a, b = w[y:y + block, x:x + block], ps[y:y + block, x:x + block]
            if a.std() < 1e-6 or b.std() < 1e-6:
                continue
            s, h = phase_correlation(a, b, "upsampled", 10, True, 2, whiten=False)
            if h < min_peak or np.max(np.abs(s)) > block / 3:
                continue
            cs.append([y + block / 2, x + block / 2])
            vs.append(s)
    cs, vs = np.array(cs).reshape(-1, 2), np.array(vs).reshape(-1, 2)
    # post(q) = warped(q - s) with s = -f R^T d, so the distortion in pre pixels is d = -R s / f
    vp = -(vs @ _rot(sim["theta"]).T) / sim["f"]
    v = remove_similarity(cs, vp)
    if len(v) >= 6:
        mag = np.linalg.norm(v, axis=1)
        mad = np.median(np.abs(mag - np.median(mag))) * 1.4826 or 1e-9
        keep = mag <= np.median(mag) + 3 * mad
        cs, v = cs[keep], remove_similarity(cs[keep], vp[keep])
    return cs, v


def length_error(cs, vec_pre, f, theta, t, c):
    """Measurement error |L_post / f - L_pre| for all pairs of block centres. Returns (lengths, errors) in pre px."""
    q = post_to_pre(cs, f, theta, t, c)
    q2 = q + vec_pre
    i, j = np.triu_indices(len(q), 1)
    L = np.linalg.norm(q[i] - q[j], axis=1)
    L2 = np.linalg.norm(q2[i] - q2[j], axis=1)
    return L2, np.abs(L - L2)
