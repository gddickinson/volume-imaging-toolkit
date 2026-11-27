"""4-D nuclei tracking with division detection and a lineage table."""
from __future__ import annotations

import numpy as np

from .. import synth_multi as sm
from ..core_track import detect, score, track
from ..core_views import depth_code
from ..registry import Param, Tool, register
from ..results import Result
from .common import truth

PALETTE = ["#3ee8ff", "#ff9f2e", "#a67bff", "#3dff8f", "#ff3fa4", "#ffe14d", "#7aa7ff", "#ff6b6b"]


def _demo():
    return sm.time_series(seed=4)


def _lanes(tracks):
    """Vertical position of each track in the lineage plot: depth-first order so daughters sit under mothers."""
    kids = {}
    for tid, tr in tracks.items():
        kids.setdefault(tr["parent"], []).append(tid)
    order = []

    def walk(t):
        order.append(t)
        for k in sorted(kids.get(t, [])):
            walk(k)
    for r in sorted(kids.get(0, [])):
        walk(r)
    return {t: i for i, t in enumerate(order)}


def _run(data, dz, dxy, radius_um, max_dist, div_dist):
    v = np.asarray(data["volume"] if isinstance(data, dict) else data, np.float32)
    if v.ndim != 4 or v.shape[0] < 2:
        raise ValueError(f"expected a time series (t, z, y, x) with at least 2 time points, got shape {v.shape}")
    voxel = (dz, dxy, dxy)
    dets = [detect(f, voxel, radius_um) for f in v]
    xyz, vols = [d[0] for d in dets], [d[1] for d in dets]
    tracks, links, divs, drifts = track(xyz, vols, max_dist, div_dist, mid_tol=0.5 * div_dist)
    res = Result(title="3-D nuclei tracking and lineage")
    res.metric("Time points", v.shape[0], help="Frames in the series.")
    res.metric("Detections per frame", f"{min(map(len, xyz))}-{max(map(len, xyz))}", help="Range of nuclei found "
               "per frame.")
    res.metric("Tracks", len(tracks), help="Track segments: a division ends the mother's track and starts two.")
    res.metric("Divisions found", len(divs), help="Mother -> two daughters events detected.")
    dr = np.array(drifts)
    res.metric("Mean drift", f"{', '.join(f'{x:.2f}' for x in dr.mean(0))}", "um/frame (z, y, x)",
               help="Common motion estimated between frames (median displacement of mutual nearest neighbours).")
    rgb, _ = depth_code(v.max(1), 1.0, "viridis")
    lanes = _lanes(tracks)
    overlay = []
    for k, (tid, tr) in enumerate(sorted(tracks.items())):
        pts = np.array([xyz[t][i] for t, i in tr["points"]])
        overlay.append({"x": pts[:, 2] / dxy, "y": pts[:, 1] / dxy, "color": PALETTE[k % len(PALETTE)], "r": 2})
    res.image("Time-coded projection with track points", rgb, "Colour = time of the brightest signal (purple = "
              "first frame, yellow = last); dots = tracked centroids, one colour per track.", overlay=overlay)
    series = []
    for tid, tr in tracks.items():
        ts = [p[0] for p in tr["points"]]
        series.append({"name": f"track {tid}", "x": [min(ts), max(ts) + 0.9], "y": [lanes[tid]] * 2, "kind": "line",
                       "color": "#3ee8ff" if tr["parent"] == 0 else "#ff9f2e"})
        if tr["parent"]:
            series.append({"name": f"division -> {tid}", "x": [min(ts), min(ts)],
                           "y": [lanes[tr["parent"]], lanes[tid]], "kind": "line", "color": "#a67bff"})
    res.plot("Lineage (one row per track; purple = division)", series, "time point", "track (lineage order)",
             caption="Blue: tracks from the first frame or new arrivals; orange: daughters.")
    rows = []
    for tid, tr in sorted(tracks.items()):
        p0 = xyz[tr["points"][0][0]][tr["points"][0][1]]
        rows.append([tid, tr["parent"], tr["points"][0][0], tr["points"][-1][0], len(tr["points"]),
                     *np.round(p0, 2)])
    res.table("Lineage table", ["track", "parent", "start t", "end t", "points", "z0 um", "y0 um", "x0 um"], rows,
              caption="parent = 0: no mother in the movie. Export as CSV for lineage tools.")
    tf = truth(data, "frames")
    if tf is not None:
        s = score(xyz, links, divs, tf, data["parents"])
        res.metric("Detection recall", s["detect_recall"], help="Fraction of true nuclei matched by a detection "
                   "within 2.5 um, averaged over frames.")
        res.metric("Link precision", s["link_precision"], help="Fraction of predicted frame-to-frame links that are "
                   "true (same nucleus, or mother -> daughter).")
        res.metric("Link recall", s["link_recall"], help=f"Fraction of the {s['n_true_links']} true links found.")
        res.metric("Divisions correct", f"{s['div_tp']} / {s['div_true']}", help=f"True divisions detected with the "
                   f"right mother and frame ({s['div_found']} division calls in total).")
        res.metric("True drift", ", ".join(f"{x:.2f}" for x in data["drift"]), "um/frame", help="Common motion used "
                   "to make the demo.")
    res.note("Tracking quality is set by detection quality and by how far nuclei move between frames compared "
             "with their spacing: image fast enough that the motion per frame is well below the nucleus spacing.")
    return res


register(Tool(
    id="track_nuclei", title="4-D nuclei tracking and lineage", area="Segmentation & tracking", level="advanced",
    summary="Track nuclei through a 3-D time series, detect divisions and build a lineage table.",
    help="""**What it does.** Follows every nucleus through a time-lapse of 3-D stacks, recognises cell divisions
(one nucleus becoming two) and returns tracks with their mother-daughter relations.

**When to use it.** Developmental time-lapses (embryos, organoids, regenerating tissue) to measure cell cycle
lengths, migration, clonal expansion or lineage trees.

**How it works.** 1) Each frame is segmented (LoG seeds + watershed) and reduced to centroids and volumes.
2) The common drift between frames is the median displacement of mutual nearest neighbours. 3) Detections are
linked one-to-one with the Hungarian algorithm on drift-corrected distance, with a maximum distance gate.
4) A new detection that no link explains is a daughter if it lies within the division distance of a linked
nucleus of the previous frame, the two candidates' midpoint is near the mother's predicted position, and their
volumes add up to 0.5-1.8 x the mother's. The mother's track ends; two daughter tracks start.

**Pitfalls.** Frame-to-frame linking cannot recover from long gaps (missed detections) or swaps between close
neighbours moving fast. Daughters right after division often touch and can be merged by the segmentation. Cell
death, cells leaving the field and false detections create short tracks. Check divisions by eye.

**On the demo data.** 12 nuclei over 8 time points with a drift of (0, 0.6, -0.8) um/frame plus random motion,
and divisions at frames 2, 4 and 5 (daughters 1.6 r apart, half the volume each).""",
    input_kind="hyperstack", run=_run, demo=_demo,
    input_help="A time series as one 4-D TIFF (t, z, y, x), e.g. an ImageJ hyperstack with frames, one channel "
               "(nuclear marker).",
    params=[
        Param("dz", "Axial step (dz)", "float", 1.5, "z step in micrometres.", 0.01, 20, 0.01, unit="um"),
        Param("dxy", "Pixel size", "float", 0.5, "Lateral pixel size in micrometres.", 0.01, 10, 0.01, unit="um"),
        Param("radius_um", "Nucleus radius", "float", 3.0, "Typical nucleus radius in micrometres (detection scale).",
              0.5, 50, 0.25, unit="um"),
        Param("max_dist", "Maximum step", "float", 4.0, "Largest distance a nucleus may move between frames after "
              "drift correction, in micrometres.", 0.1, 100, 0.1, unit="um"),
        Param("div_dist", "Division distance", "float", 7.0, "Largest distance from the mother to a daughter in the "
              "next frame, in micrometres (about one nucleus diameter).", 0.5, 100, 0.5, unit="um")],
    references=["Jaqaman K et al. (2008) Robust single-particle tracking in live-cell time-lapse sequences. Nat "
                "Methods 5:695-702.",
                "Amat F et al. (2014) Fast, accurate reconstruction of cell lineages from large-scale fluorescence "
                "microscopy data. Nat Methods 11:951-958.",
                "Kuhn HW (1955) The Hungarian method for the assignment problem. Nav Res Logist Q 2:83-97."],
    tags=["tracking", "lineage", "division", "4-D", "time-lapse", "embryo"],
))
