"""3-D nuclei segmentation (LoG seeds + watershed) and 3-D object measurements."""
from __future__ import annotations

import numpy as np

from .. import synth, synth_lightsheet as sl
from ..core_seg import match_scores, measure, segment_nuclei
from ..core_views import as_volume, ortho_panel
from ..registry import Param, Tool, register
from ..results import Result
from .common import VOLUME_HELP, truth, voxel_params


def _demo_seg():
    return sl.nuclei_stack(shape=(40, 128, 128), voxel=(1.0, 0.4, 0.4), n=50, seed=41, min_dist=6.0)


def _run_seg(data, dz, dxy, radius_um, threshold_scale, landscape, min_volume):
    vol = as_volume(data)
    voxel = (dz, dxy, dxy)
    lab, seeds = segment_nuclei(vol, voxel, radius_um, threshold_scale, landscape, min_volume)
    res = Result(title="3-D nuclei segmentation")
    res.metric("Nuclei found", int(lab.max()), help=f"Objects after watershed and size filtering ({len(seeds)} LoG "
               "seeds).")
    aspect = dz / dxy
    res.image("Input", ortho_panel(vol, aspect), "xy MIP, xz below, yz right.", cmap="magma")
    res.image("Segmentation (labels)", ortho_panel(lab, aspect, labels=True), "Each nucleus in its own colour "
              "(maximum label along each ray).", cmap="labels")
    z = vol.shape[0] // 2
    res.image(f"Plane {z}: seeds and labels", lab[z], "Single plane of the label volume; seeds within 1 plane "
              "are marked.", cmap="labels",
              overlay=[{"x": seeds[np.abs(seeds[:, 0] - z) <= 1, 2], "y": seeds[np.abs(seeds[:, 0] - z) <= 1, 1],
                        "color": "#ffffff", "r": 3}])
    tl = truth(data, "labels")
    if tl is not None:
        s = match_scores(lab, tl)
        res.metric("Object F1 (IoU >= 0.5)", s["f1"], help=f"Harmonic mean of precision {s['precision']:.3f} and "
                   f"recall {s['recall']:.3f}; a nucleus counts as found if a predicted object overlaps it with "
                   f"IoU >= 0.5. TP {s['tp']}, FP {s['fp']}, FN {s['fn']}.")
        res.metric("Mean IoU of matches", s["mean_iou"], help="Average intersection-over-union of matched pairs: "
                   "how well the boundaries agree.")
        res.metric("Voxel Dice", s["dice"], help="2|A and B| / (|A| + |B|) over all nucleus voxels (ignores "
                   "which nucleus is which).")
        res.metric("True nuclei", int(tl.max()), help="Number of nuclei in the synthetic truth.")
        res.image("Ground truth (labels)", ortho_panel(tl, aspect, labels=True), "The true nuclei, same views.",
                  cmap="labels")
        rows = []
        for sc in (0.6, 0.8, 1.0, 1.2, 1.5):
            m = match_scores(segment_nuclei(vol, voxel, radius_um, sc, landscape, min_volume)[0], tl)
            rows.append([sc, round(m["f1"], 3), round(m["mean_iou"], 3), round(m["dice"], 3)])
        res.table("Sensitivity to the threshold", ["threshold x Otsu", "F1", "mean IoU", "Dice"], rows,
                  caption="Lower thresholds make nuclei fatter and merge neighbours; higher ones shrink them.")
    res.note("Axial blur makes nuclei look taller than they are; the threshold sets the boundary, so measured "
             "volumes depend on it. Use the same settings for every sample you compare.")
    return res


register(Tool(
    id="segment_nuclei", title="3-D nuclei segmentation", area="Segmentation & tracking", level="routine",
    summary="Find and outline every nucleus in a stack: LoG seeds + marker-controlled 3-D watershed.",
    help="""**What it does.** Labels each nucleus in a 3-D stack as a separate object, splitting touching nuclei.

**When to use it.** Counting cells, measuring nuclear size and shape, as the first step of tracking or density
maps. Works best on nuclear stains or nuclear-localised fluorescent proteins.

**How it works.** 1) Gaussian smoothing (0.5 um) and an Otsu threshold give the foreground. 2) Seeds are maxima of
the scale-normalised negative Laplacian of Gaussian with sigma = r / sqrt(3) on each axis in voxels (so
anisotropic voxels are handled), at least r apart. 3) A marker-controlled watershed on the inverted distance
transform (computed in micrometres) grows one region per seed inside the foreground, splitting touching nuclei
along their neck. 4) Objects below the minimum volume are removed.

**Pitfalls.** Set the radius to the typical nucleus radius: too small over-splits, too large merges. Strongly
elongated or lobed nuclei get several seeds. Dim nuclei next to bright ones can fall below one global threshold
(run background_3d or attenuation_correct first). Deep learning methods (StarDist, Cellpose) do better on crowded
tissue; this is a transparent, parameter-light baseline.

**On the demo data.** 50 crowded nuclei (radius 3-4.5 um, slightly elongated, centres >= 6 um apart so many
touch), anisotropic blur, Poisson noise; scored
against the true labels with object F1 at IoU >= 0.5, mean IoU and voxel Dice.""",
    input_kind="volume", run=_run_seg, demo=_demo_seg, input_help=VOLUME_HELP,
    params=voxel_params(1.0, 0.4) + [
        Param("radius_um", "Nucleus radius", "float", 3.75, "Typical nucleus radius in micrometres. Sets the LoG "
              "scale and the minimum seed spacing.", 0.5, 50, 0.25, unit="um"),
        Param("threshold_scale", "Threshold factor", "float", 1.0, "Multiplies the automatic Otsu threshold. Below 1 "
              "includes dimmer edges; above 1 keeps only bright cores.", 0.2, 3, 0.05),
        Param("landscape", "Watershed on", "choice", "distance", "distance = split at narrow necks (shape-based, "
              "best for round nuclei); intensity = split at dark gaps between nuclei.",
              choices=["distance", "intensity"]),
        Param("min_volume", "Minimum volume", "float", 20.0, "Objects smaller than this (um^3) are discarded as "
              "debris or noise.", 0, 1e5, 1, unit="um^3")],
    references=["Lindeberg T (1998) Feature detection with automatic scale selection. IJCV 30:79-116.",
                "Beucher S, Meyer F (1993) The morphological approach to segmentation: the watershed transformation. "
                "In: Mathematical Morphology in Image Processing, Marcel Dekker, 433-481.",
                "Lin G et al. (2003) A hybrid 3D watershed algorithm incorporating gradient cues and object models "
                "for automatic segmentation of nuclei in confocal image stacks. Cytometry A 56:23-36."],
    tags=["segmentation", "nuclei", "watershed", "LoG", "3-D"],
))

# ---------------------------------------------------------------- measure_objects


def ellipsoid_area(a, b, c, p=1.6075):
    """Knud Thomsen's approximation of an ellipsoid's surface area (relative error < 1.1%)."""
    return 4 * np.pi * (((a * b) ** p + (a * c) ** p + (b * c) ** p) / 3) ** (1 / p)


def _demo_measure():
    shape, vox = (48, 128, 128), (0.5, 0.25, 0.25)
    rng = np.random.default_rng(8)
    c = synth.place_centres(14, np.array(shape) * vox, 9.0, margin=6.0, rng=rng)
    r = rng.uniform(2.5, 4.5, len(c))[:, None] * rng.uniform(0.7, 1.3, (len(c), 3))
    r = np.minimum(r, 5.5)
    _, lab = synth.soft_ellipsoids(shape, vox, c, r)
    return {"volume": lab, "centres": c, "radii": r, "voxel": vox}


def _run_measure(data, dz, dxy):
    lab = np.asarray(data["volume"] if isinstance(data, dict) else data)
    if lab.ndim != 3:
        raise ValueError("expected a 3-D label volume")
    lab = lab.astype(np.int32)
    voxel = (dz, dxy, dxy)
    rows = measure(lab, voxel)
    res = Result(title="3-D object measurements")
    res.metric("Objects", len(rows), help="Number of labelled objects measured.")
    if not rows:
        res.note("The label volume is empty (all zeros).")
        return res
    vols = np.array([r["volume"] for r in rows])
    sph = np.array([r["sphericity"] for r in rows])
    res.metric("Median volume", float(np.median(vols)), "um^3", help="Median object volume (voxel count x voxel "
               "volume).")
    res.metric("Median sphericity", float(np.nanmedian(sph)), help="pi^(1/3) (6V)^(2/3) / A: 1 for a sphere, lower "
               "for elongated or irregular shapes.")
    res.image("Labels", ortho_panel(lab, dz / dxy, labels=True), "Objects measured (xy, xz, yz).", cmap="labels")
    res.table("Per-object measurements", ["label", "volume um^3", "surface um^2", "sphericity", "z um", "y um",
              "x um", "semi-axis 1", "semi-axis 2", "semi-axis 3"],
              [[r["label"], *[round(r[k], 3) for k in ("volume", "area", "sphericity", "z", "y", "x", "a1", "a2",
                                                        "a3")]] for r in rows])
    rad = truth(data, "radii")
    if rad is not None:
        tv = 4 / 3 * np.pi * rad.prod(1)
        tc = data["centres"]
        cen = np.array([[r["z"], r["y"], r["x"]] for r in rows])
        j = [int(np.argmin(np.linalg.norm(tc - p, axis=1))) for p in cen]
        tv, ts = tv[j], np.array([np.pi ** (1 / 3) * (6 * v) ** (2 / 3) / ellipsoid_area(*rr)
                                  for v, rr in zip(tv, rad[j])])
        res.metric("Volume error (median)", float(np.median(np.abs(vols / tv - 1))), help="Median |measured / true "
                   "- 1| against the analytic ellipsoid volume 4/3 pi a b c.")
        res.metric("Sphericity error (median)", float(np.nanmedian(np.abs(sph - ts))), help="Median |measured - "
                   "true| sphericity (truth from Thomsen's surface-area formula, itself within ~1%).")
        res.metric("Centroid error (max)", float(np.max(np.linalg.norm(cen - tc[j], axis=1))), "um",
                   help="Largest distance between a measured and a true centre.")
        res.plot("Measured vs true volume", [
            {"name": "objects", "x": tv, "y": vols, "kind": "scatter"},
            {"name": "identity", "x": [tv.min(), tv.max()], "y": [tv.min(), tv.max()], "kind": "line"}],
            "true volume (um^3)", "measured volume (um^3)")
        ta = np.sort(rad[j], 1)[:, ::-1]
        ma = np.array([[r["a1"], r["a2"], r["a3"]] for r in rows])
        res.plot("Measured vs true semi-axes", [
            {"name": f"axis {k + 1}", "x": ta[:, k], "y": ma[:, k], "kind": "scatter"} for k in range(3)]
            + [{"name": "identity", "x": [ta.min(), ta.max()], "y": [ta.min(), ta.max()], "kind": "line"}],
            "true semi-axis (um)", "measured (um)")
    res.note("Objects touching the volume edge are cut and their size underestimated: exclude them before "
             "statistics. Measurements are only as good as the segmentation and the voxel size you enter.")
    return res


register(Tool(
    id="measure_objects", title="3-D object measurements", area="Segmentation & tracking", level="routine",
    summary="Volume, surface area, sphericity, centroid and principal axes of every labelled 3-D object.",
    help="""**What it does.** Measures each object in a 3-D label image in physical units.

**When to use it.** After segmentation, to compare nuclear or cell size and shape between conditions, find
dividing (rounding) cells, or export centroids for spatial analysis.

**How it works.** Volume = voxel count x dz dx dy. Surface area = area of a marching-cubes mesh at the 0.5 level of
the object's mask smoothed by a 1-voxel Gaussian (with the anisotropic voxel spacing; the raw staircase mask would
overestimate the area by about 10%). Sphericity = pi^(1/3) (6V)^(2/3) / A (Wadell 1935): 1 for a
sphere. Principal semi-axes from the eigenvalues lambda of the coordinate covariance: a = sqrt(5 lambda) for a solid
ellipsoid (a small voxel-size correction is added).

**Pitfalls.** Coarse z sampling makes surfaces stair-stepped (area too large, sphericity too low). Objects cut by
the volume edge are incomplete. Volume depends on where the segmentation put the boundary, which depends on the
threshold and the PSF.

**On the demo data.** 11 ellipsoids (semi-axes 1.8-5.5 um), all inside the volume, drawn on a 0.5 x 0.25 x 0.25 um
grid with known
volumes and analytic sphericity (Thomsen's surface-area formula).""",
    input_kind="labels", run=_run_measure, demo=_demo_measure,
    input_help="A 3-D label image as a TIFF (z, y, x): 0 = background, 1..n = objects (e.g. from segment_nuclei, "
               "Cellpose or StarDist).",
    params=voxel_params(0.5, 0.25),
    references=["Wadell H (1935) Volume, shape, and roundness of quartz particles. J Geol 43:250-280.",
                "Lorensen WE, Cline HE (1987) Marching cubes: a high resolution 3D surface construction algorithm. "
                "Comput Graph 21:163-169."],
    tags=["measurement", "volume", "sphericity", "shape", "morphology"],
))
