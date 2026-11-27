"""3-D registration by phase correlation (with sub-voxel refinement) and tile stitching with linear blending.

Convention: `phase_correlation(ref, mov)` returns s (z, y, x voxels) such that mov(p) ~ ref(p - s), i.e. `mov` is
`ref` moved by +s. Undo it with scipy.ndimage.shift(mov, -s).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def _window(shape):
    """Separable Tukey window (cosine tapers over 1/8 of each side) so wrap-around edges do not correlate."""
    w = np.ones(shape, np.float32)
    for ax, n in enumerate(shape):
        if n < 4:
            continue
        t = np.ones(n)
        m = max(1, n // 8)
        ramp = 0.5 * (1 - np.cos(np.pi * np.arange(m) / m))
        t[:m], t[-m:] = ramp, ramp[::-1]
        sh = [1] * len(shape)
        sh[ax] = n
        w = w * t.reshape(sh)
    return w


def _upsampled_peak(R, peak, up=20, half=1.5):
    """Guizar-Sicairos et al. (2008): evaluate the inverse DFT of the cross-power spectrum R on a fine grid
    (spacing 1/up voxels, +-half voxels around `peak`) by matrix-multiply DFTs; return the refined peak."""
    n = int(np.ceil(half * up)) * 2 + 1
    offs = (np.arange(n) - n // 2) / up
    out = R
    for ax, N in enumerate(R.shape):
        k = np.fft.fftfreq(N) * N
        x = peak[ax] + offs
        E = np.exp(2j * np.pi * np.outer(x, k) / N)  # (n, N)
        out = np.tensordot(E, out, axes=([1], [ax]))  # new axis goes first
        out = np.moveaxis(out, 0, ax)
    i = np.unravel_index(np.argmax(np.abs(out)), out.shape)
    return np.array([peak[a] + offs[i[a]] for a in range(R.ndim)])


def phase_correlation(ref, mov, refine="upsampled", up=20, window=True, iterations=2, whiten=True):
    """Shift s (float, per axis) with mov ~ ref moved by s, and the normalised correlation peak height (0..1).

    The edge window is fixed in space, so it pulls estimates slightly towards zero. With `iterations` > 0 the moving
    volume is shifted back by the current estimate (cubic interpolation) and the small residual is measured again
    and added, which removes that bias. `whiten=False` uses plain cross-correlation for the integer peak too
    (better for smooth, low-detail images where whitening amplifies noise)."""
    s, h = _pc_once(ref, mov, refine, up, window, whiten)
    if refine != "none":
        for _ in range(iterations):
            back = ndi.shift(np.asarray(mov, np.float32), -s, order=3, mode="nearest")
            ds, _ = _pc_once(ref, back, refine, up, window, whiten)
            if np.max(np.abs(ds)) > 1.0:  # residual should be tiny; a big jump means the estimate is unreliable
                break
            s = s + ds
            if np.max(np.abs(ds)) < 0.5 / up:
                break
    return s, h


def _pc_once(ref, mov, refine, up, window, whiten=True):
    a, b = np.asarray(ref, np.float32), np.asarray(mov, np.float32)
    if a.shape != b.shape:
        raise ValueError(f"volumes must have the same shape, got {a.shape} and {b.shape}")
    a, b = a - a.mean(), b - b.mean()
    if window:
        w = _window(a.shape)
        a, b = a * w, b * w
    Fa, Fb = np.fft.fftn(a), np.fft.fftn(b)
    C = Fb * np.conj(Fa)
    R = C / np.maximum(np.abs(C), 1e-12) if whiten else C
    r = np.real(np.fft.ifftn(R))
    if not whiten:
        r = r / max(float(np.sqrt(np.sum(a * a) * np.sum(b * b))), 1e-12)
    p = np.array(np.unravel_index(np.argmax(r), r.shape), float)
    height = float(r.max())
    shape = np.array(r.shape)
    if refine == "parabolic":
        ip = p.astype(int)
        for ax in range(r.ndim):
            if shape[ax] < 3:
                continue
            idx = [list(ip) for _ in range(3)]
            for j, d in enumerate((-1, 0, 1)):
                idx[j][ax] = (ip[ax] + d) % shape[ax]
            ym, y0, yp = (r[tuple(t)] for t in idx)
            den = ym - 2 * y0 + yp
            if den < 0:
                p[ax] += 0.5 * (ym - yp) / den
    elif refine == "upsampled":
        p = _upsampled_peak(C, p, up)  # plain cross-correlation: signal-weighted, robust to noise
    p = np.where(p > shape / 2, p - shape, p)
    return p, height


def pairwise_offset(a, b, nominal, refine="upsampled"):
    """Offset of tile `b` relative to tile `a` (voxels, z y x), starting from the `nominal` offset.

    Only the nominal overlap region of the two tiles is compared. Returns (offset, peak height)."""
    nominal = np.round(np.asarray(nominal)).astype(int)
    sa, sb = [], []
    for ax, d in enumerate(nominal):
        n = a.shape[ax]
        lo, hi = max(d, 0), min(n, d + b.shape[ax])
        if hi - lo < 4:
            raise ValueError("tiles do not overlap enough at the nominal positions")
        sa.append(slice(lo, hi))
        sb.append(slice(lo - d, hi - d))
    oa, ob = a[tuple(sa)], b[tuple(sb)]
    # b's content sits at a-position p = q + offset; within the crops, b-crop(p) ~ a-crop(p + residual)
    s, h = phase_correlation(ob, oa, refine)
    return nominal + s, h


def solve_positions(n, pairs):
    """Global tile positions from pairwise offsets by weighted least squares (tile 0 fixed at the origin).

    pairs: [(i, j, offset_j_minus_i (3,), weight)]."""
    if n == 1:
        return np.zeros((1, 3))
    A = np.zeros((len(pairs) + 1, n))
    B = np.zeros((len(pairs) + 1, 3))
    for r, (i, j, off, w) in enumerate(pairs):
        A[r, j], A[r, i] = w, -w
        B[r] = w * np.asarray(off)
    A[-1, 0] = 1.0
    pos, *_ = np.linalg.lstsq(A, B, rcond=None)
    return pos


def blend_weights(shape, mode="linear", ramp=None):
    """Per-voxel weights of one tile: linear = distance to the nearest lateral (y or x) edge, capped at `ramp`."""
    if mode != "linear":
        return np.ones(shape, np.float32)
    w = np.ones(shape[1:], np.float32)
    for ax, n in enumerate(shape[1:]):
        d = np.minimum(np.arange(n) + 1, n - np.arange(n)).astype(np.float32)
        if ramp:
            d = np.minimum(d, ramp)
        w = w * (d[:, None] if ax == 0 else d[None, :])
    return np.broadcast_to(w, shape)


def fuse_tiles(tiles, positions, mode="linear", ramp=None):
    """Place tiles at (rounded) positions on one canvas and blend overlaps: linear (feathered), average or max.

    Returns (fused volume, origin of the canvas in tile-0 coordinates)."""
    pos = np.round(np.asarray(positions)).astype(int)
    origin = pos.min(0)
    pos = pos - origin
    shape = (pos + np.array(tiles[0].shape)).max(0)
    acc = np.zeros(shape, np.float32)
    wsum = np.zeros(shape, np.float32)
    for t, p in zip(tiles, pos):
        sl = tuple(slice(p[k], p[k] + t.shape[k]) for k in range(3))
        if mode == "max":
            acc[sl] = np.maximum(acc[sl], t)
            wsum[sl] = 1
            continue
        w = blend_weights(t.shape, mode, ramp)
        acc[sl] += w * t
        wsum[sl] += w
    out = np.where(wsum > 0, acc / np.maximum(wsum, 1e-12), 0)
    return out.astype(np.float32), origin


def grid_nominal(rows, cols, tile_shape, overlap):
    """Nominal (z, y, x) voxel positions of a row-major rows x cols grid with fractional `overlap`."""
    step = np.array(tile_shape[1:]) * (1 - overlap)
    return np.array([[0, r * step[0], c * step[1]] for r in range(rows) for c in range(cols)], float)


def stitch(tiles, rows, cols, overlap, refine="upsampled", min_peak=0.02):
    """Register neighbouring tiles (right and down neighbours) and solve global positions.

    Pairs whose correlation peak is below `min_peak` fall back to the nominal offset with a small weight.
    Returns (positions, table rows [i, j, dz, dy, dx, peak])."""
    nom = grid_nominal(rows, cols, tiles[0].shape, overlap)
    pairs, table = [], []
    for r in range(rows):
        for c in range(cols):
            i = r * cols + c
            for j in ([i + 1] if c + 1 < cols else []) + ([i + cols] if r + 1 < rows else []):
                off, h = pairwise_offset(tiles[i], tiles[j], nom[j] - nom[i], refine)
                if h < min_peak:
                    off, w = nom[j] - nom[i], 0.05
                else:
                    w = h
                pairs.append((i, j, off, w))
                table.append([i, j, *np.round(off, 2), round(h, 3)])
    return solve_positions(len(tiles), pairs), table


def apply_shift(vol, s, order=1):
    """Undo a shift found by phase_correlation (linear interpolation, edges filled with the nearest value)."""
    return ndi.shift(np.asarray(vol, np.float32), -np.asarray(s), order=order, mode="nearest")

