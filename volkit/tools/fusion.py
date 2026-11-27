"""Multiview fusion of two opposing views: weighted averaging and joint (multiview) Richardson-Lucy deconvolution."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .. import synth_multi as sm
from ..core_basics import estimate_offset
from ..core_deconv import multiview_rl, richardson_lucy, scaled_error
from ..core_psf import gaussian_psf
from ..core_views import ortho_panel, pearson
from ..registry import Param, Tool, register
from ..results import Result
from .common import truth


def estimate_opposing_attenuation(va, vb, dx):
    """Attenuation length L (um) of two views lit/seen from opposite x sides, from the slope of
    log(profile_A / profile_B) = (W - 2x) / L. Profiles are sums over object voxels (Otsu mask of the smoothed sum
    of both views) in each x column, so the same objects are compared in both views and the background drops out.
    Returns (L, x, log ratio)."""
    from skimage.filters import threshold_otsu
    s = ndi.gaussian_filter(va + vb, 1.0)
    m = s > threshold_otsu(s)
    pa, pb = (va * m).sum((0, 1)), (vb * m).sum((0, 1))
    ok = (pa > 0) & (pb > 0) & (m.sum((0, 1)) >= 10)
    x = np.arange(len(pa)) * dx
    if ok.sum() < 4:
        raise ValueError("views have no signal to compare")
    lr = np.log(pa[ok] / pb[ok])
    slope = np.polyfit(x[ok], lr, 1)[0]
    L = float("inf") if slope >= 0 else -2.0 / slope
    return L, x[ok], lr


def content_weights(v, sigma_vox=(1, 2, 2), smooth_vox=(2, 6, 6)):
    """Local image information (Preibisch et al. 2008 style): local variance of a band-passed image, smoothed."""
    lap = ndi.gaussian_laplace(np.asarray(v, np.float32), sigma_vox)
    return ndi.gaussian_filter(lap ** 2, smooth_vox) + 1e-6


def _demo():
    return sm.opposing_views(seed=1, photons=200.0)


def _run(data, dz, dxy, sigma_z, sigma_xy, atten_um, weights, iterations):
    v = np.asarray(data["volume"] if isinstance(data, dict) else data, np.float32)
    if v.ndim != 4 or v.shape[0] != 2:
        raise ValueError(f"expected two registered views as (2, z, y, x), got shape {v.shape}")
    off = estimate_offset(v)
    va, vb = np.clip(v[0] - off, 0, None), np.clip(v[1] - off, 0, None)
    W = (v.shape[3] - 1) * dxy
    x = np.arange(v.shape[3]) * dxy
    if atten_um <= 0:
        L, xs, lr = estimate_opposing_attenuation(va, vb, dxy)
    else:
        L, xs, lr = atten_um, None, None
    aa = np.broadcast_to(np.exp(-x / L), v.shape[1:]).astype(np.float32)
    ab = np.broadcast_to(np.exp(-(W - x) / L), v.shape[1:]).astype(np.float32)
    ca, cb = va / aa, vb / ab
    if weights == "signal":
        wa, wb = aa, ab  # inverse variance of the corrected views under Poisson noise
    else:
        wa, wb = content_weights(va), content_weights(vb)
    avg = (wa * ca + wb * cb) / (wa + wb)
    sig = (sigma_z, sigma_xy, sigma_xy)
    hz, hy = int(np.ceil(3 * sigma_z / dz)), int(np.ceil(3 * sigma_xy / dxy))
    psf = gaussian_psf((2 * hz + 1, 2 * hy + 1, 2 * hy + 1), (dz, dxy, dxy), sig)
    obj = truth(data, "object")
    joint, errs = multiview_rl([va, vb], [psf, psf], [aa, ab], iterations, truth=obj)
    res = Result(title="Multiview fusion (two opposing views)")
    res.metric("Attenuation length", L, "um", help="1/e length of the signal loss across the sample, from the "
               "slope of log(view A / view B) along x (or as given).")
    aspect = dz / dxy
    res.image("View A (from the left)", ortho_panel(va, aspect), "Bright and sharp on the left, dim on the right.",
              cmap="magma")
    res.image("View B (from the right)", ortho_panel(vb, aspect), "The mirror image.", cmap="magma")
    res.image(f"Weighted average ({weights} weights)", ortho_panel(avg, aspect), "Each view corrected for "
              "attenuation and weighted by its local quality.", cmap="magma")
    res.image("Joint Richardson-Lucy", ortho_panel(joint, aspect), "Both views deconvolved together into one "
              "estimate: brightness evened out and the blur reduced.", cmap="magma")
    if xs is not None:
        res.plot("Attenuation estimate", [
            {"name": "log(A / B) per column", "x": xs, "y": lr, "kind": "scatter"},
            {"name": f"model (W - 2x)/L + c, L = {L:.1f} um", "x": x,
             "y": (W - 2 * x) / L + np.mean(lr - (W - 2 * xs) / L), "kind": "line"}], "x (um)", "log ratio")
    if obj is not None:
        tl = data["atten_um"]
        res.metric("True attenuation length", tl, "um", help="Used to make the demo.")
        single, _ = richardson_lucy(ca * aa.mean(), psf, iterations)
        rows = [["view A, corrected", scaled_error(ca, obj), pearson(ca, obj)],
                ["view B, corrected", scaled_error(cb, obj), pearson(cb, obj)],
                ["weighted average", scaled_error(avg, obj), pearson(avg, obj)],
                ["RL of view A alone", scaled_error(single, obj), pearson(single, obj)],
                ["joint RL (both views)", scaled_error(joint, obj), pearson(joint, obj)]]
        res.table("Accuracy against the true object", ["estimate", "NRMSE", "correlation"],
                  [[r[0], round(r[1], 4), round(r[2], 4)] for r in rows],
                  caption="Lower NRMSE / higher correlation is better. Scale is fitted (units are arbitrary).")
        res.metric("NRMSE weighted average", rows[2][1], help="Error of the weighted average vs the true object.")
        res.metric("NRMSE joint RL", rows[4][1], help="Error of the joint deconvolution vs the true object.")
        res.plot("Joint RL error vs iteration", [{"name": "joint RL", "x": list(range(1, len(errs) + 1)), "y": errs,
                                                 "kind": "line"},
                                                {"name": "weighted average", "x": [1, len(errs)],
                                                 "y": [rows[2][1]] * 2, "kind": "line"}],
                 "iteration", "NRMSE vs true object")
    res.note("Views must be registered first (register3d) and have the same voxel grid. Joint deconvolution uses "
             "every photon from both views with the right noise weighting; averaging cannot remove blur.")
    return res


register(Tool(
    id="multiview_fusion", title="Multiview fusion (opposing views)", area="Registration & stitching",
    level="advanced",
    summary="Fuse two registered views from opposite sides: quality-weighted average or joint deconvolution.",
    help="""**What it does.** Combines two views of the same sample taken from opposite sides (dual-sided
illumination or detection, or 0/180 degree multiview light-sheet) into one volume that is evenly bright and, with
joint deconvolution, sharper than either view.

**When to use it.** Large or scattering samples (embryos, organoids) where each view is good only on its own side.

**How it works.** The attenuation length L comes from log(A / B) = (W - 2x) / L + c along the propagation axis x.
*Weighted average:* each view is divided by its attenuation a_v and averaged with weights a_v (inverse variance
under Poisson noise) or with local image content (variance of a Laplacian-of-Gaussian, Preibisch et al. 2008).
*Joint RL:* the forward model of view v is y_v = a_v (K * x) and the multiview Richardson-Lucy update is
x <- x * sum_v K^T(a_v y_v / (a_v K x)) / sum_v K^T a_v, the maximum-likelihood estimate from both views at once
(as in Preibisch et al. 2014, here with known attenuation and one Gaussian PSF per view).

**Pitfalls.** Views must be registered to sub-voxel accuracy, or fusion blurs. Real attenuation is not a clean
exponential and real PSFs also degrade with depth; this model uses one PSF everywhere. Content-based weights
favour noise in empty regions. Orthogonal views (diSPIM) gain more resolution from joint deconvolution than
opposing ones, whose PSFs have the same orientation.

**On the demo data.** 60 small objects; view A dims as exp(-x / 25 um) from the left and view B from the right,
both blurred with a Gaussian PSF (sigma 1.4 um axial, 0.35 um lateral), 200 photons at the bright side.""",
    input_kind="hyperstack", run=_run, demo=_demo,
    input_help="Two registered views as one 4-D TIFF (2, z, y, x): view A (from the low-x side), then view B (from "
               "the high-x side), same voxel grid.",
    params=[
        Param("dz", "Axial step (dz)", "float", 1.0, "z step in micrometres.", 0.01, 20, 0.01, unit="um"),
        Param("dxy", "Pixel size", "float", 0.4, "Lateral pixel size in micrometres.", 0.01, 10, 0.01, unit="um"),
        Param("sigma_z", "PSF sigma z", "float", 1.4, "Axial Gaussian PSF width (sigma = FWHM / 2.355) in "
              "micrometres, e.g. from sheet_psf.", 0.05, 20, 0.05, unit="um"),
        Param("sigma_xy", "PSF sigma xy", "float", 0.35, "Lateral Gaussian PSF width (sigma) in micrometres.",
              0.02, 5, 0.01, unit="um"),
        Param("atten_um", "Attenuation length", "float", 0.0, "1/e attenuation length across the sample in "
              "micrometres. 0 = estimate it from the two views.", 0, 10000, 1, unit="um"),
        Param("weights", "Average weights", "choice", "signal", "signal = inverse-variance weights from the "
              "attenuation; content = local image information (no model needed).", choices=["signal", "content"]),
        Param("iterations", "RL iterations", "int", 15, "Joint Richardson-Lucy iterations. Two views converge "
              "faster than one; too many amplify noise.", 1, 200, 1)],
    references=["Preibisch S, Saalfeld S, Rohlfing T, Tomancak P (2008) Bead-based mosaicing of single plane "
                "illumination microscopy images using geometric local descriptor matching. Proc SPIE 6914:69140E.",
                "Preibisch S et al. (2014) Efficient Bayesian-based multiview deconvolution. Nat Methods "
                "11:645-648.",
                "Wu Y et al. (2013) Spatially isotropic four-dimensional imaging with dual-view plane illumination "
                "microscopy. Nat Biotechnol 31:1032-1038."],
    tags=["multiview", "fusion", "dual view", "deconvolution", "SPIM"],
))
