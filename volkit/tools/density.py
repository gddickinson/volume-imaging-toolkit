"""Cell density map of an embryo or organoid: nuclei detection + edge-corrected local density."""
from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay, cKDTree

from .. import synth_tissue as stt
from ..core_seg import foreground, log_seeds
from ..core_views import as_volume, ortho_panel
from ..registry import Param, Tool, register
from ..results import Result
from .common import VOLUME_HELP, truth, voxel_params


def ball_offsets(n=400, seed=0):
    """Quasi-uniform points inside the unit ball (for Monte-Carlo volume fractions)."""
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    return p * rng.random(n)[:, None] ** (1 / 3)


def local_density(pts, radius, edge_correct=True):
    """Nuclei per 1000 um^3 around each point: neighbours (including itself) within `radius` divided by the volume
    of the ball that lies inside the sample (convex hull of all points; Monte-Carlo fraction).
    Returns (density, inside fraction)."""
    pts = np.asarray(pts, float)
    if len(pts) == 0:
        return np.zeros(0), np.zeros(0)
    counts = np.array([len(i) for i in cKDTree(pts).query_ball_point(pts, radius)])
    frac = np.ones(len(pts))
    if edge_correct and len(pts) >= 5:
        try:
            hull = Delaunay(pts)
            off = ball_offsets() * radius
            frac = np.array([np.mean(hull.find_simplex(p + off) >= 0) for p in pts])
        except Exception:  # degenerate (flat) point sets: no correction
            frac = np.ones(len(pts))
    vol = 4 / 3 * np.pi * radius ** 3 * np.maximum(frac, 0.15)
    return counts / vol * 1000.0, frac


def _demo():
    return stt.embryo(seed=2)


def _run(data, dz, dxy, radius_um, nucleus_um, edge_correct):
    vol = as_volume(data)
    voxel = np.array([dz, dxy, dxy])
    s, mask = foreground(vol, voxel, scale=0.8)
    seeds, _ = log_seeds(s, voxel, nucleus_um, rel_threshold=0.05, mask=mask)
    pts = seeds * voxel
    res = Result(title="Cell density map")
    res.metric("Nuclei detected", len(pts), help="LoG maxima inside the Otsu foreground.")
    if len(pts) < 4:
        res.note("Too few nuclei were detected to map density; check the nucleus radius and voxel size.")
        return res
    dens, frac = local_density(pts, radius_um, edge_correct)
    res.metric("Median density", float(np.median(dens)), "per 1000 um^3", help=f"Median over nuclei of the number "
               f"of nuclei within {radius_um:g} um, per 1000 cubic micrometres.")
    res.metric("Density range (5-95%)", f"{np.percentile(dens, 5):.2f}-{np.percentile(dens, 95):.2f}",
               "per 1000 um^3", help="Spread of the local density across the sample.")
    # paint each detection with its density, project
    paint = np.zeros(vol.shape, np.float32)
    rr = np.maximum(np.round(nucleus_um / voxel).astype(int), 1)
    for c, d in zip(seeds, dens):
        lo, hi = np.maximum(c - rr, 0), np.minimum(c + rr + 1, vol.shape)
        g = np.meshgrid(*[np.arange(lo[k], hi[k]) - c[k] for k in range(3)], indexing="ij")
        inside = sum((gk / rk) ** 2 for gk, rk in zip(g, rr)) <= 1
        paint[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]][inside] = d
    res.image("Input", ortho_panel(vol, dz / dxy), "xy MIP, xz below, yz right.", cmap="magma")
    res.image("Nuclei coloured by local density", ortho_panel(paint, dz / dxy), "Each detected nucleus painted with "
              "its neighbourhood density (dark purple = sparse, yellow = dense).", cmap="viridis",
              vmin=float(np.percentile(dens, 2)), vmax=float(np.percentile(dens, 98)))
    bins = np.linspace(pts[:, 2].min(), pts[:, 2].max(), 9)
    idx = np.clip(np.digitize(pts[:, 2], bins) - 1, 0, len(bins) - 2)
    mx = [(bins[i] + bins[i + 1]) / 2 for i in range(len(bins) - 1) if np.any(idx == i)]
    my = [float(np.mean(dens[idx == i])) for i in range(len(bins) - 1) if np.any(idx == i)]
    series = [{"name": "nuclei", "x": pts[:, 2], "y": dens, "kind": "scatter"},
              {"name": "binned mean", "x": mx, "y": my, "kind": "line"}]
    fn = truth(data, "density_fn")
    if fn is not None:
        tc = data["centres"]
        d, j = cKDTree(tc).query(pts)
        ok = d < 2.0
        tp = len(set(j[ok]))
        res.metric("Detection recall", tp / len(tc), help="Fraction of true nuclei with a detection within 2 um.")
        res.metric("Detection precision", tp / len(pts), help="Fraction of detections that are true nuclei.")
        td = fn(pts[:, 2])
        res.metric("Correlation with true density", float(np.corrcoef(dens, td)[0, 1]), help="Pearson r between "
                   "each nucleus's estimated density and the true density at its position.")
        res.metric("Median relative error", float(np.median(np.abs(dens / td - 1))), help="Median |estimated / true "
                   "- 1| per nucleus (counting noise alone is about 1/sqrt(neighbours)).")
        xs = np.linspace(pts[:, 2].min(), pts[:, 2].max(), 50)
        series.append({"name": "true density", "x": xs, "y": fn(xs), "kind": "line"})
        if edge_correct:
            d0, _ = local_density(pts, radius_um, False)
            res.metric("Error without edge correction", float(np.median(np.abs(d0 / td - 1))), help="The same "
                       "error if the ball volume outside the sample is not discounted: nuclei near the surface then "
                       "look sparse.")
    res.plot("Density along x", series, "x (um)", "nuclei per 1000 um^3", caption="Each dot is a nucleus; the "
             "line is the mean in x bins.")
    res.table("Per-nucleus density", ["z um", "y um", "x um", "density /1000 um^3", "ball inside sample"],
              [[*np.round(p, 2), round(float(dd), 3), round(float(f), 3)] for p, dd, f in zip(pts, dens, frac)])
    res.note("The neighbourhood radius trades resolution for noise: a ball holding N nuclei has a counting error of "
             "about 1/sqrt(N). Use 2-3 typical nucleus spacings.")
    return res


register(Tool(
    id="density_map", title="Cell density map (embryo / organoid)", area="Segmentation & tracking",
    level="routine",
    summary="Detect nuclei and map local cell density with edge correction at the sample surface.",
    help="""**What it does.** Finds every nucleus and computes, for each, how many nuclei lie within a chosen radius,
per unit volume, then shows the sample coloured by density and the density profile along an axis.

**When to use it.** Comparing tissue compaction, proliferation zones, organoid crowding or embryonic patterning
(e.g. density gradients along an axis) between samples.

**How it works.** Nuclei are local maxima of a scale-normalised LoG (sigma = r / sqrt(3) per axis) inside an Otsu
foreground. Density_i = (number of nuclei within R of nucleus i, itself included) / (4/3 pi R^3 x f_i), where f_i
is the fraction of that ball inside the sample, estimated by Monte Carlo against the convex hull of all nuclei.
Without f_i, nuclei near the surface look sparse because half their ball is outside the tissue.

**Pitfalls.** Merged detections (touching nuclei) lower the density in crowded regions. The convex hull overestimates
the sample for concave shapes (curled embryos, lumens of organoids), so density near those surfaces is biased low.
Axial blur and coarse z steps miss nuclei directly above each other.

**On the demo data.** An ellipsoidal embryo (32 x 56 x 58 um) with 230 nuclei (radius 1.8 um) whose density rises
3-fold from left to right along x (hard-core sampling, so the realised gradient is slightly flatter than the design).
Estimated per-nucleus density is compared with the true density at its x. With a 14 um ball each estimate rests on
~50 neighbours, so ~15% scatter from counting alone is expected.""",
    input_kind="volume", run=_run, demo=_demo, input_help=VOLUME_HELP,
    params=voxel_params(1.0, 0.5) + [
        Param("radius_um", "Neighbourhood radius", "float", 14.0, "Radius of the ball in which neighbours are "
              "counted, in micrometres. Larger = smoother map, less spatial detail.", 1, 200, 0.5, unit="um"),
        Param("nucleus_um", "Nucleus radius", "float", 1.8, "Typical nucleus radius in micrometres (detection "
              "scale).", 0.3, 30, 0.1, unit="um"),
        Param("edge_correct", "Edge correction", "bool", True, "Divide by the part of the ball inside the sample "
              "(convex hull of the nuclei) so surface cells are not underestimated.")],
    references=["Baddeley A, Rubak E, Turner R (2015) Spatial Point Patterns: Methodology and Applications with R. "
                "Chapman and Hall/CRC.",
                "Keller PJ, Schmidt AD, Wittbrodt J, Stelzer EHK (2008) Reconstruction of zebrafish early embryonic "
                "development by scanned light sheet microscopy. Science 322:1065-1069."],
    tags=["density", "embryo", "organoid", "nuclei", "spatial"],
))
