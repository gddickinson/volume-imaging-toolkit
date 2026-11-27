"""Registration and stitching: 3-D phase correlation with sub-voxel refinement; tile stitching with blending."""
from __future__ import annotations

import numpy as np

from .. import synth, synth_multi as sm
from ..core_register import apply_shift, fuse_tiles, grid_nominal, phase_correlation, stitch
from ..core_views import ortho_panel, pearson, project, scaled_nrmse
from ..registry import Param, Tool, register
from ..render import composite
from ..results import Result
from .common import truth

PAIR_HELP = ("Two volumes of the same size as one 4-D TIFF (2, z, y, x): the reference first, then the volume to "
             "align (e.g. two time points or two channels).")


def _vols(data, n_min=1):
    v = data["volume"] if isinstance(data, dict) else data
    v = np.asarray(v, np.float32)
    if v.ndim != 4 or v.shape[0] < n_min:
        raise ValueError(f"expected a 4-D stack (n, z, y, x) with at least {n_min} volumes, got shape {v.shape}")
    return v


def _demo_pair():
    return sm.shifted_pair(seed=2)


def _run_register(data, dz, dxy, refine, upsample, window, iterations):
    v = _vols(data, 2)
    ref, mov = v[0], v[1]
    s, h = phase_correlation(ref, mov, refine, upsample, window, iterations)
    res = Result(title="3-D phase-correlation registration")
    for k, ax in enumerate("zyx"):
        res.metric(f"Shift {ax}", float(s[k]), "voxels", help=f"How far the second volume is moved along {ax} "
                   f"relative to the first ({s[k] * (dz if k == 0 else dxy):.3f} um).")
    res.metric("Peak height", h, help="Height of the normalised phase-correlation peak (1 = identical content). "
               "Below ~0.02 the result is unreliable.")
    out = apply_shift(mov, s)
    res.metric("Correlation before", pearson(ref, mov), help="Pearson r between the two volumes as given.")
    res.metric("Correlation after", pearson(ref, out), help="After moving the second volume back by the shift.")
    res.image("Before: reference (green) and moving (magenta), xy MIP",
              composite([project(ref), project(mov)], ["green", "magenta"]),
              "White where the two agree; green/magenta fringes show the misalignment.")
    res.image("After registration", composite([project(ref), project(out)], ["green", "magenta"]),
              "Same overlay after the shift is undone.")
    ts = truth(data, "shift")
    if ts is not None:
        err = s - ts
        res.metric("Error vs truth", float(np.linalg.norm(err)), "voxels", help=f"|estimated - true| over the three "
                   f"axes. True shift = {tuple(np.round(ts, 3))} voxels.")
        rows, errs = [], {}
        rng = np.random.default_rng(9)
        v1, v2 = data["clean"]
        for ph in (5, 15, 40, 120, 400):
            e = {}
            n1, n2 = synth.camera(v1, ph, 10, rng=rng), synth.camera(v2, ph, 10, rng=rng)
            for m in ("none", "parabolic", "upsampled"):
                e[m] = float(np.linalg.norm(phase_correlation(n1, n2, m, upsample, window, iterations)[0] - ts))
            errs[ph] = e
            rows.append([ph, round(e["none"], 3), round(e["parabolic"], 3), round(e["upsampled"], 3)])
        res.table("Error (voxels) vs signal level and refinement", ["photons at peak", "integer only", "parabolic",
                  "upsampled DFT"], rows, caption="Each row: a new noisy pair at that brightness, same true shift.")
        xs = list(errs)
        res.plot("Registration error vs brightness", [
            {"name": m, "x": xs, "y": [errs[p][m] for p in xs], "kind": "line"} for m in ("none", "parabolic",
                                                                                          "upsampled")],
            "photons at nucleus peak", "error (voxels)", logx=True)
    res.note("Phase correlation finds one rigid translation. For rotation or sample deformation use a feature- or "
             "intensity-based method afterwards; for drift in long movies register each frame to the previous one.")
    return res


register(Tool(
    id="register3d", title="3-D registration (phase correlation)", area="Registration & stitching",
    level="routine",
    summary="Find the 3-D translation between two volumes to a fraction of a voxel.",
    help="""**What it does.** Measures the rigid shift (z, y, x) between two volumes of the same scene and moves the
second one back onto the first.

**When to use it.** Drift correction between time points, aligning channels or repeated stacks, and as the core of
tile stitching. Fast and robust to brightness differences.

**How it works.** With F and G the 3-D Fourier transforms of the (windowed, mean-subtracted) reference and moving
volumes, the normalised cross-power spectrum R = G F* / |G F*| has an inverse transform that is a sharp peak at the
shift. The integer peak is refined by a parabola through its neighbours, or by evaluating the inverse transform on
a grid 1/upsample voxels fine around the peak with matrix-multiply DFTs of the plain cross-power spectrum
(Guizar-Sicairos et al. 2008). The edge window is fixed in space and biases the estimate towards zero, so the
moving volume is shifted back by the estimate and the residual is measured again (`iterations` times).

**Pitfalls.** Only translation. Periodic structure gives several peaks. A large shift relative to the volume
(> ~1/3) leaves little overlap. Without the edge window, the volume borders correlate with themselves and pull
the result towards zero. Very anisotropic voxels limit z precision.

**On the demo data.** Two noisy views of 40 nuclei, the second rendered analytically moved by (1.3, -4.6, 7.25)
voxels. The table re-runs the estimate at five brightness levels for three refinement methods.""",
    input_kind="hyperstack", run=_run_register, demo=_demo_pair, input_help=PAIR_HELP,
    params=[
        Param("dz", "Axial step (dz)", "float", 1.0, "z step in micrometres (only used to report the shift in um).",
              0.01, 20, 0.01, unit="um"),
        Param("dxy", "Pixel size", "float", 0.4, "Lateral pixel size in micrometres (only used to report um).",
              0.01, 10, 0.01, unit="um"),
        Param("refine", "Sub-voxel refinement", "choice", "upsampled", "none = whole voxels; parabolic = 3-point "
              "fit per axis (fast); upsampled = local upsampled DFT (most accurate).",
              choices=["none", "parabolic", "upsampled"]),
        Param("upsample", "Upsampling factor", "int", 20, "For the upsampled method: precision is 1/upsample of a "
              "voxel.", 2, 100, 1),
        Param("window", "Edge window", "bool", True, "Taper the volume borders before the FFT so edges do not bias "
              "the shift towards zero."),
        Param("iterations", "Refinement iterations", "int", 2, "Times to shift back by the current estimate and "
              "measure the residual. Removes the small pull towards zero caused by the window. 0 = single pass.",
              0, 5, 1)],
    references=["Kuglin CD, Hines DC (1975) The phase correlation image alignment method. Proc IEEE Int Conf "
                "Cybernetics and Society, 163-165.",
                "Guizar-Sicairos M, Thurman ST, Fienup JR (2008) Efficient subpixel image registration algorithms. "
                "Opt Lett 33:156-158."],
    tags=["registration", "drift", "phase correlation", "alignment"],
))

# ---------------------------------------------------------------- stitch


def _demo_tiles():
    return sm.tiles(seed=3)


def _run_stitch(data, rows, cols, overlap, blend, dz, dxy):
    v = _vols(data, 1)
    if rows * cols != v.shape[0]:
        raise ValueError(f"rows x cols = {rows * cols} but the file holds {v.shape[0]} tiles")
    tiles = list(v)
    pos, table = stitch(tiles, rows, cols, overlap)
    fused, origin = fuse_tiles(tiles, pos, blend)
    nominal = grid_nominal(rows, cols, v.shape[1:], overlap)
    fused_nom, _ = fuse_tiles(tiles, nominal, blend)
    res = Result(title="Tile stitching")
    res.metric("Tiles", v.shape[0], help="Number of tiles in the grid.")
    res.metric("Stitched size", " x ".join(map(str, fused.shape)), "z,y,x", help="Size of the fused volume.")
    aspect = dz / dxy
    res.image("Stitched (registered positions)", ortho_panel(fused, aspect), f"{blend} blending; xy MIP with xz "
              "below and yz on the right.", cmap="magma")
    res.image("Stitched at nominal grid positions", project(fused_nom), "Without registration: duplicated and cut "
              "nuclei along the seams show the stage error.", cmap="magma")
    res.table("Pairwise offsets (voxels)", ["tile i", "tile j", "dz", "dy", "dx", "peak"], table,
              caption="Offset of tile j relative to tile i from phase correlation of the overlap.")
    res.table("Global tile positions (voxels)", ["tile", "z", "y", "x"],
              [[i, *np.round(p, 2)] for i, p in enumerate(pos)])
    tp = truth(data, "positions")
    if tp is not None:
        err = np.abs(np.round(pos) - tp)
        res.metric("Max position error", float(err.max()), "voxels", help="Largest |estimated - true| tile position "
                   "after rounding to whole voxels, over all tiles and axes (tile 0 is the reference).")
        nerr = np.abs(nominal - tp)
        res.metric("Max error at nominal grid", float(nerr.max()), "voxels", help="The same for the nominal grid "
                   "(what the stage was asked to do).")
        tr = data["truth"]
        a0 = data["abs_positions"][0]
        z0, y0, x0 = a0 + np.round(origin).astype(int)
        sl = (slice(z0, z0 + fused.shape[0]), slice(y0, y0 + fused.shape[1]), slice(x0, x0 + fused.shape[2]))
        ref = tr[sl]
        n = np.minimum(ref.shape, fused.shape)
        cut = tuple(slice(0, k) for k in n)
        res.metric("NRMSE vs truth", scaled_nrmse(fused[cut], ref[cut]), help="Error of the stitched volume against "
                   "the noise-free field (best gain/offset; includes noise and tile shading).")
        rows_cmp, prof = [], []
        for b in ("linear", "average", "max"):
            fb, _ = fuse_tiles(tiles, pos, b)
            rows_cmp.append([b, round(scaled_nrmse(fb[cut], ref[cut]), 4)])
            prof.append({"name": b, "x": np.arange(n[2]) * dxy,
                         "y": fb[cut].mean((0, 1)) / ref[cut].mean((0, 1)), "kind": "line"})
        res.table("Blending compared (registered positions)", ["blending", "NRMSE vs truth"], rows_cmp,
                  caption="On this demo the modes differ little overall: blending only changes the overlap strips, "
                  "and it cannot undo vignetting or gain differences (flat-field correction does that).")
        res.plot("Stitched / true intensity along x", prof, "x (um)", "ratio of mean profiles",
                 caption="Dips at tile edges come from vignetting; linear blending makes the transition between "
                 "tiles of different gain a ramp instead of a step.")
    res.note("Stitching needs real content in the overlaps; empty overlaps fall back to the nominal positions. "
             "Fusion here rounds positions to whole voxels.")
    return res


register(Tool(
    id="stitch", title="Tile stitching with blending", area="Registration & stitching", level="routine",
    summary="Register overlapping tiles of a grid, solve global positions and fuse them with linear blending.",
    help="""**What it does.** Assembles a large volume from a grid of overlapping 3-D tiles: finds each tile's true
position (the stage is never exact), then fuses the overlaps smoothly.

**When to use it.** Tiled acquisitions of embryos, organoids, cleared tissue or slides larger than one field.

**How it works.** For each pair of neighbours (right and below), the overlap expected from the nominal grid is cut
from both tiles and registered by 3-D phase correlation (sub-voxel). The pairwise offsets, weighted by their
correlation peak, give global positions by least squares with tile 0 fixed (pairs with no clear peak fall back to
the nominal offset). Tiles are placed at the rounded positions and blended: linear = each tile weighted by its
distance to its own lateral edge (feathering), average = equal weights, max = brightest voxel.

**Pitfalls.** The stage error must be smaller than about half the overlap. Overlaps of 10-20% are typical; less
makes registration fragile. Uneven illumination (vignetting) leaves seams with average blending; correct flat-field
first for quantitative work. Sub-voxel positions are rounded at fusion.

**On the demo data.** A 2 x 2 grid of 24 x 96 x 96 tiles with 25% nominal overlap, true positions off by up to 3
pixels laterally and 1 plane axially, each tile with 35% vignetting.""",
    input_kind="hyperstack", run=_run_stitch, demo=_demo_tiles,
    input_help="All tiles in one 4-D TIFF (tile, z, y, x), row by row (left to right, then top to bottom), same "
               "size each.",
    params=[
        Param("rows", "Grid rows", "int", 2, "Number of tile rows (along y).", 1, 20, 1),
        Param("cols", "Grid columns", "int", 2, "Number of tile columns (along x).", 1, 20, 1),
        Param("overlap", "Nominal overlap", "float", 0.25, "Fraction of the tile width shared with each neighbour, as "
              "set on the microscope (0.1 = 10%).", 0.02, 0.6, 0.01),
        Param("blend", "Blending", "choice", "linear", "linear = feathered weights (no seams); average = equal "
              "weights; max = brightest voxel wins.", choices=["linear", "average", "max"]),
        Param("dz", "Axial step (dz)", "float", 1.0, "z step in micrometres (for the display aspect ratio).",
              0.01, 20, 0.01, unit="um"),
        Param("dxy", "Pixel size", "float", 0.4, "Lateral pixel size in micrometres (for the display aspect ratio).",
              0.01, 10, 0.01, unit="um")],
    references=["Preibisch S, Saalfeld S, Tomancak P (2009) Globally optimal stitching of tiled 3D microscopic image "
                "acquisitions. Bioinformatics 25:1463-1465.",
                "Kuglin CD, Hines DC (1975) The phase correlation image alignment method. Proc IEEE Int Conf "
                "Cybernetics and Society, 163-165."],
    tags=["stitching", "tiles", "mosaic", "blending", "fusion"],
))
