"""Viewing tools: orthogonal views / projections, and depth colour-coded projection."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .. import synth_lightsheet as sl
from ..core_views import as_volume, colour_bar, depth_code, ortho_panel
from ..registry import Param, Tool, register
from ..results import Result
from .common import VOLUME_HELP, truth, voxel_params


def _demo():
    return sl.nuclei_stack(shape=(40, 128, 128), voxel=(1.0, 0.4, 0.4), n=32, seed=3)


def _run_ortho(data, dz, dxy, mode):
    vol = as_volume(data)
    aspect = dz / dxy
    res = Result(title="Orthogonal views")
    nz, ny, nx = vol.shape
    res.metric("Volume size", f"{nz} x {ny} x {nx}", "z,y,x", help="Planes x rows x columns of the stack.")
    res.metric("Extent", f"{nz * dz:.1f} x {ny * dxy:.1f} x {nx * dxy:.1f}", "um",
               help="Physical size of the imaged volume in micrometres (z, y, x).")
    res.metric("Voxel aspect (dz/dx)", aspect, help="How many times coarser the z sampling is than xy. "
               "Values > 1 mean the axial views must be stretched to look right (done here).")
    label = {"mip": "maximum-intensity projections", "mean": "mean projections", "slice": "middle slices"}[mode]
    res.image(f"xy / xz / yz ({label})", ortho_panel(vol, aspect, mode), "Top left: xy (looking down z). Below: xz "
              "(z increases downwards). Right: yz (z increases to the right). Axial views stretched by dz/dx.",
              cmap="magma")
    prof = vol.reshape(nz, -1)
    res.plot("Intensity through the stack", [
        {"name": "mean per plane", "x": np.arange(nz) * dz, "y": prof.mean(1), "kind": "line"},
        {"name": "99th percentile per plane", "x": np.arange(nz) * dz, "y": np.percentile(prof, 99, axis=1),
         "kind": "line"}], "z (um)", "intensity",
        caption="A falling 99th percentile with depth usually means scattering or absorption "
                "(see attenuation_correct).")
    lab = truth(data, "labels")
    if lab is not None:
        res.image("Ground-truth nuclei (labels)", ortho_panel(lab, aspect, "mip", labels=True), "Synthetic truth: "
                  "each nucleus in its own colour, same layout.", cmap="labels")
        res.metric("Nuclei in the demo", int(lab.max()), help="Number of synthetic nuclei (known).")
    res.note("Maximum-intensity projections hide depth: two nuclei on top of each other merge in xy. Always look at "
             "the xz and yz views too, and remember the axial blur is several times the lateral blur.")
    return res


register(Tool(
    id="orthoviews", title="Orthogonal views and projections", area="Volume basics", level="routine",
    summary="Maximum-intensity projections and xy / xz / yz views of a 3-D stack in true proportions.",
    help="""**What it does.** Collapses a stack along each axis (maximum, mean or the middle slice) and lays the three
views out like a microscope's orthogonal viewer, stretching the axial views by the voxel aspect ratio dz/dx.

**When to use it.** First look at every volume: is the sample in the field, is the z range right, how strong is the
axial blur, is there depth-dependent dimming or striping?

**How it works.** MIP(x, y) = max over z of I(z, y, x); likewise for xz (max over y) and yz (max over x). The axial
views are resampled by linear interpolation with factor dz/dx so one micrometre is the same length in every view.

**Pitfalls.** A MIP shows the brightest thing along each ray, not a section: overlapping objects merge and dim
objects behind bright ones vanish. Mean projections keep relative amounts but look washed out. Getting dz wrong
makes round cells look squashed or elongated.

**On the demo data.** 32 synthetic nuclei, 40 planes at 1 um and 0.4 um pixels (aspect 2.5), blurred with an
anisotropic PSF (sigma 1.2 um axial, 0.3 um lateral) and Poisson noise. Nuclei look elongated in xz/yz because of
the axial blur, not because of their shape.""",
    input_kind="volume", run=_run_ortho, demo=_demo, input_help=VOLUME_HELP,
    params=voxel_params(1.0, 0.4) + [
        Param("mode", "Projection", "choice", "mip", "mip = brightest voxel along each ray; mean = average (keeps "
              "relative amounts); slice = the middle plane only (a true section).", choices=["mip", "mean", "slice"])],
    references=["Wallace W, Schaefer LH, Swedlow JR (2001) A workingperson's guide to deconvolution in light "
                "microscopy. BioTechniques 31:1076-1097.",
                "Schindelin J et al. (2012) Fiji: an open-source platform for biological-image analysis. Nat Methods "
                "9:676-682."],
    tags=["MIP", "projection", "orthogonal", "viewer"],
))


def _run_depth(data, dz, dxy, cmap, smooth):
    vol = as_volume(data)
    v = ndi.gaussian_filter(vol, (0, smooth, smooth)) if smooth > 0 else vol
    rgb, depth = depth_code(v, dz, cmap)
    res = Result(title="Depth colour coding")
    res.image("Depth-coded projection", rgb, "Colour = depth of the brightest voxel along z; brightness = its "
              "intensity.")
    res.image("Colour key", colour_bar(cmap, 256, 16), f"Left = plane 0 (z = 0 um); right = plane {vol.shape[0] - 1}"
              f" (z = {(vol.shape[0] - 1) * dz:.1f} um).")
    c = truth(data, "centres")
    if c is not None:
        iy = np.clip(np.round(c[:, 1] / dxy).astype(int), 0, vol.shape[1] - 1)
        ix = np.clip(np.round(c[:, 2] / dxy).astype(int), 0, vol.shape[2] - 1)
        read = depth[iy, ix]
        err = read - c[:, 0]
        res.metric("Median depth error", float(np.median(np.abs(err))), "um", help="|depth read from the colour "
                   "code at each true nucleus centre - true centre depth|, median over nuclei.")
        res.metric("Within one plane", float(np.mean(np.abs(err) <= dz)), help="Fraction of nuclei whose depth "
                   "is read within one z step of the truth.")
        res.plot("Depth read from the projection vs truth", [
            {"name": "nuclei", "x": c[:, 0], "y": read, "kind": "scatter"},
            {"name": "identity", "x": [0, vol.shape[0] * dz], "y": [0, vol.shape[0] * dz], "kind": "line"}],
            "true centre depth (um)", "depth of brightest voxel (um)")
    res.note("Depth coding shows which structures lie above which in a single 2-D picture; it reports only the "
             "brightest voxel, so a dim object behind a bright one is invisible.")
    return res


register(Tool(
    id="depth_code", title="Depth colour-coded projection", area="Volume basics", level="routine",
    summary="One 2-D picture of a 3-D stack where colour shows depth (the brightest voxel's z).",
    help="""**What it does.** For each (x, y) it finds the plane with the brightest voxel and colours the pixel by
that depth, with brightness from the intensity.

**When to use it.** Figures and quick looks at thick samples (embryos, organoids, vasculature, neurons) where the
depth arrangement matters but a 3-D render is overkill.

**How it works.** z*(x, y) = argmax over z of I; colour = colourmap(z* / (nz - 1)) x (I_max normalised)^gamma.
An optional lateral Gaussian smoothing reduces noise speckle in the depth map.

**Pitfalls.** Noise in dark regions gives random colours (they are dimmed by brightness but not removed). Axial
blur makes the brightest voxel sit near the object centre, which is usually what you want.

**On the demo data.** The same 32 nuclei as `orthoviews`; the depth read at each true centre is compared with the
true centre depth.""",
    input_kind="volume", run=_run_depth, demo=_demo, input_help=VOLUME_HELP,
    params=voxel_params(1.0, 0.4) + [
        Param("cmap", "Colour map", "choice", "viridis", "Colour scale for depth (viridis and magma are perceptually "
              "uniform and readable by colour-blind viewers).", choices=["viridis", "magma", "fire"]),
        Param("smooth", "Lateral smoothing", "float", 1.0, "Gaussian sigma in pixels applied in xy before finding the "
              "brightest plane; reduces speckle. 0 = none.", 0, 5, 0.5, unit="px")],
    references=["Schindelin J et al. (2012) Fiji: an open-source platform for biological-image analysis. Nat Methods "
                "9:676-682 (Temporal-Color Code / depth coding)."],
    tags=["depth", "colour", "projection", "figure"],
))
