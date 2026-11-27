"""Expansion microscopy: expansion factor and distortion from pre- and post-expansion images of the same cell."""
from __future__ import annotations

import numpy as np

from .. import synth_tissue as stt
from ..core_expansion import distortion_field, find_similarity, length_error, remove_similarity, warp_pre_to_post
from ..registry import Param, Tool, register
from ..render import composite
from ..results import Result
from .common import truth


def _demo():
    return stt.expansion_pair()


def _run(data, pixel_um, f_min, f_max, max_angle):
    v = np.asarray(data["volume"] if isinstance(data, dict) else data, np.float32)
    if v.ndim != 3 or v.shape[0] != 2 or v.shape[1] != v.shape[2]:
        raise ValueError(f"expected two square images (2, n, n): pre then post expansion, got shape {v.shape}")
    if f_max <= f_min:
        raise ValueError("maximum expansion must exceed the minimum")
    pre, post = v
    sim = find_similarity(pre, post, (f_min, f_max), 0.1, max_angle, 3.0)
    res = Result(title="Expansion factor and distortion")
    res.metric("Expansion factor", sim["f"], help="Post-expansion size / pre-expansion size, from the best "
               "similarity transform (scale, rotation, shift) between the two images.")
    res.metric("Rotation", sim["theta"], "deg", help="Rotation of the post-expansion image relative to the pre.")
    res.metric("Match quality (NCC)", sim["score"], help="Normalised cross-correlation of the aligned images "
               "(1 = identical). Below ~0.3 the match is doubtful.")
    c = (np.array(post.shape) - 1) / 2
    cs, vec = distortion_field(pre, post, sim)
    if len(cs):
        rms = float(np.sqrt(np.mean(np.sum(vec ** 2, 1)))) * pixel_um
        res.metric("RMS distortion", rms, "um", help="Root-mean-square of the non-rigid displacement left after the "
                   "similarity fit, in pre-expansion micrometres, from block matching.")
    w = warp_pre_to_post(pre, sim["f"], sim["theta"], sim["t"], post.shape)
    res.image("Pre-expansion (whole field)", pre, "Circle: the region seen after expansion.", cmap="gray",
              overlay=[{"x": [c[1] + sim["t"][1]], "y": [c[0] + sim["t"][0]], "color": "#3ee8ff",
                        "r": post.shape[0] / sim["f"] / 2}])
    res.image("Post-expansion", post, "Same structures about f times larger; finer detail is resolved.",
              cmap="gray")
    res.image("Overlay in the post frame: pre (green) / post (magenta)", composite([w, post], ["green", "magenta"]),
              "The pre image mapped by the fitted similarity; white = agreement.",
              overlay=[{"x": cs[:, 1], "y": cs[:, 0], "color": "#ffe14d", "r": 3}] if len(cs) else None)
    res.image("Similarity search", sim["scores"], f"Correlation over expansion factor (rows, {sim['fs'][0]:.1f}-"
              f"{sim['fs'][-1]:.1f}) and rotation (columns, +-{max_angle:g} deg).", cmap="viridis")
    if len(cs) >= 3:
        L, err = length_error(cs, vec, sim["f"], sim["theta"], sim["t"], c)
        bins = np.linspace(0, L.max() + 1e-9, 8)
        idx = np.digitize(L, bins) - 1
        bx = [(bins[i] + bins[i + 1]) / 2 * pixel_um for i in range(len(bins) - 1) if np.any(idx == i)]
        by = [float(np.sqrt(np.mean(err[idx == i] ** 2))) * pixel_um for i in range(len(bins) - 1)
              if np.any(idx == i)]
        series = [{"name": "estimated", "x": bx, "y": by, "kind": "line"}]
        tdist = truth(data, "distortion")
        if tdist is not None:
            tv = remove_similarity(cs, tdist[:, cs[:, 0].astype(int), cs[:, 1].astype(int)].T)
            Lt, et = length_error(cs, tv, sim["f"], sim["theta"], sim["t"], c)
            idt = np.digitize(Lt, bins) - 1
            series.append({"name": "true distortion", "kind": "line",
                           "x": [(bins[i] + bins[i + 1]) / 2 * pixel_um for i in range(len(bins) - 1)
                                 if np.any(idt == i)],
                           "y": [float(np.sqrt(np.mean(et[idt == i] ** 2))) * pixel_um for i in range(len(bins) - 1)
                                 if np.any(idt == i)]})
            res.metric("True RMS distortion", float(np.sqrt(np.mean(np.sum(tv ** 2, 1)))) * pixel_um, "um",
                       help="RMS of the true non-rigid displacement at the same blocks (similarity removed).")
            res.metric("Distortion vectors vs truth (r)", float(np.corrcoef(vec.ravel(), tv.ravel())[0, 1]),
                       help="Correlation between estimated and true displacement vector components.")
        res.plot("Measurement error vs measurement length", series, "length before expansion (um)",
                 "RMS length error (um)", caption="For every pair of blocks: |distance after expansion / f - "
                 "distance before|. Grows with length for a smooth distortion.")
    tf = truth(data, "factor")
    if tf is not None:
        res.metric("True expansion factor", tf, help="Used to make the demo.")
        res.metric("Factor error", (sim["f"] - tf) / tf, help="(estimated - true) / true.")
        res.metric("True rotation", data["angle"], "deg", help="Used to make the demo (the distortion field also "
                   "contains some rotation, so a ~1 deg difference is expected).")
    res.note("Image the same cell before and after expansion with the same objective. The expansion factor varies "
             "between gels and across a gel: measure it for each sample rather than assuming the nominal value.")
    return res


register(Tool(
    id="expansion_factor", title="Expansion factor and distortion (ExM)", area="Registration & stitching",
    level="advanced",
    summary="Measure the true expansion factor, rotation and non-rigid distortion from pre/post-expansion images.",
    help="""**What it does.** Expansion microscopy (ExM) physically enlarges a fixed sample in a swellable gel
(about 4x, or 10-20x with newer gels). This tool compares an image of a cell before expansion with one of the same
cell after expansion and measures how much it really expanded, how it rotated, and how unevenly it expanded
(distortion).

**When to use it.** Validating an ExM protocol, converting post-expansion distances back to biological units,
and reporting the distortion that every ExM paper should state.

**How it works.** 1) Similarity search: for each expansion factor f and rotation on a grid, the post image is
low-pass filtered, shrunk by f, rotated and located in the pre image by normalised cross-correlation (template
matching); the best (f, angle, shift) is refined by Nelder-Mead. 2) The pre image is mapped into the post frame
and post-image blocks are registered to it (sub-pixel cross-correlation); the residual shifts / f, after removing
their own best-fit similarity, are the distortion vectors. 3) For each pair of blocks, the error of a length
measured after expansion (divided by f) vs before gives the measurement-error-vs-length curve
(as reported by Chen et al. 2015 and Chozinski et al. 2016).

**Pitfalls.** The pre image must contain the whole post field. Search ranges must include the true factor and
angle. Distortions smaller than ~1/4 of the pre-expansion pixel are near the noise floor; block matching needs
structure in every block (sparse samples give noisy vectors). Expansion can also be anisotropic (not modelled).

**On the demo data.** A synthetic filament network: the post image is the central 6 um of the pre field expanded
4.1x, rotated 12 deg and shifted, with a smooth non-rigid distortion (2% of the field width), both at 0.1 um
pixels. The pre image is diffraction-limited; the post image resolves the finer detail.""",
    input_kind="stack", run=_run, demo=_demo,
    input_help="One 2-page TIFF, both pages the same square size and pixel size (same objective): page 1 = before "
               "expansion, page 2 = after expansion.",
    params=[
        Param("pixel_um", "Pixel size", "float", 0.1, "Pixel size in the sample before expansion (both images), in "
              "micrometres. Used to report distortions in um.", 0.005, 5, 0.005, unit="um"),
        Param("f_min", "Minimum factor", "float", 3.0, "Smallest expansion factor searched.", 1.1, 30, 0.1),
        Param("f_max", "Maximum factor", "float", 5.0, "Largest expansion factor searched. The post field must still "
              "cover at least ~16 pre-expansion pixels.", 1.2, 30, 0.1),
        Param("max_angle", "Maximum rotation", "float", 30.0, "Rotation range searched, +- degrees.", 0, 180, 1,
              unit="deg")],
    references=["Chen F, Tillberg PW, Boyden ES (2015) Expansion microscopy. Science 347:543-548.",
                "Chozinski TJ et al. (2016) Expansion microscopy with conventional antibodies and fluorescent "
                "proteins. Nat Methods 13:485-488.",
                "Lewis JP (1995) Fast normalized cross-correlation. Vision Interface 95:120-123."],
    tags=["expansion microscopy", "ExM", "distortion", "scale", "registration"],
))
