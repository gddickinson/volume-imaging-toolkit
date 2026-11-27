"""Deskewing stage-scan / oblique-plane (lattice light-sheet) data into objective or coverslip coordinates."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .. import synth_lightsheet as sl
from ..core_deskew import deskew_coverslip, deskew_shear, object_centroids, shear_to_coverslip
from ..core_views import as_volume, ortho_panel
from ..registry import Param, Tool, register
from ..results import Result
from .common import truth


def _demo():
    return sl.oblique_scan(seed=4)


def _run(data, dx, ds, angle, frame, out_dx):
    raw = as_volume(data)
    res = Result(title="Deskew (stage-scan light-sheet)")
    th = np.deg2rad(angle)
    res.metric("Shift per plane", ds * np.cos(th) / dx, "px", help="ds cos(angle) / dx: how far each raw plane "
               "slides along the sheet relative to the previous one.")
    res.metric("Effective z step", ds * np.sin(th), "um", help="ds sin(angle): spacing of the raw planes normal "
               "to the sheet. This, not the stage step, sets the axial sampling.")
    res.image("Raw stack (k, y, u): orthogonal views", ortho_panel(raw, 1.0), "Raw data as recorded: planes are "
              "slanted slices, so round objects appear sheared along the scan axis.", cmap="magma")
    if frame == "coverslip":
        vol, vox = deskew_coverslip(raw, dx, ds, angle, out_dx)
        cap = "Deskewed and rotated: z is now height above the coverslip; spheres are round again."
    else:
        vol, vox = deskew_shear(raw, dx, ds, angle)
        cap = "Deskewed in the objective frame (shear only): planes are parallel to the sheet, ds sin(angle) apart."
    res.metric("Output voxel (z, y, x)", " x ".join(f"{v:.3g}" for v in vox), "um", help="Voxel size of the "
               "deskewed volume.")
    res.metric("Output size", " x ".join(map(str, vol.shape)), "z,y,x", help="Planes x rows x columns.")
    res.image("Deskewed volume: orthogonal views", ortho_panel(vol, vox[0] / vox[2]), cap, cmap="magma")
    tc = truth(data, "centres")
    if tc is not None:
        cen = object_centroids(vol)
        if frame == "coverslip":
            found = cen * np.asarray(vox)
        else:
            found = shear_to_coverslip(cen, dx, ds, angle)
        d, _ = cKDTree(found).query(tc) if len(found) else (np.full(len(tc), np.inf), None)
        ok = d < 1.0
        res.metric("Objects matched", f"{int(ok.sum())} / {len(tc)}", help="True sphere centres with a detected "
                   "object within 1 um after deskewing.")
        if ok.any():
            res.metric("Centroid error (RMS)", float(np.sqrt(np.mean(d[ok] ** 2))), "um", help="RMS 3-D distance "
                       "between true centres and the centroids found in the deskewed volume, converted to coverslip "
                       "coordinates. Compare with the output voxel size.")
        if frame == "coverslip":
            res.image("Deskewed xy projection with true centres", vol.max(0), "Cyan circles: true sphere centres "
                      "(synthetic ground truth).", cmap="magma",
                      overlay=[{"x": tc[:, 2] / vox[2], "y": tc[:, 1] / vox[1], "color": "#3ee8ff", "r": 7}])
    res.note("Get the angle and the stage step from the acquisition metadata; a 1-degree error in the angle shears "
             "deep structures sideways by tens of nanometres per micrometre of depth.")
    return res


register(Tool(
    id="deskew", title="Deskew stage-scan / oblique-plane data", area="Light-sheet", level="advanced",
    summary="Turn the slanted raw planes of a lattice light-sheet or oblique-plane stage scan into a true 3-D volume.",
    help="""**What it does.** Lattice light-sheet, oblique-plane (OPM, SCAPE), open-top and diSPIM-style systems image
with a sheet tilted to the coverslip and scan the sample (or the sheet) through it. Each raw plane is a slanted
slice, so a raw stack is a sheared volume. This tool undoes the shear (deskew) and, optionally, rotates the result
to coverslip coordinates.

**When to use it.** Always, before any 3-D analysis of stage-scan data; before deconvolution if you deconvolve in
the deskewed frame (some pipelines deconvolve the raw data with a skewed PSF instead).

**How it works.** Raw voxel (k, y, u) lies at X = k ds + u dx cos(angle), Z = u dx sin(angle). Objective frame:
each plane is shifted by k ds cos(angle) / dx pixels along u; plane spacing becomes ds sin(angle). Coverslip
frame: every output voxel (Z, Y, X) on a cubic grid reads the raw stack at u = Z / (dx sin(angle)),
k = (X - Z / tan(angle)) / ds by linear interpolation (deskew and rotation in one resampling, no double blur).

**Pitfalls.** The angle is the sheet-to-coverslip (scan-axis) angle; conventions differ between instruments
(LLSM: about 31.8 deg). The wrong sign or axis makes objects shear the other way: check that beads come out round.
Coverslip-frame output is mostly empty (the scanned region is a parallelogram) and can be large.
Axial sampling is ds sin(angle), so coarse stage steps under-sample in z.

**On the demo data.** 12 spheres (radius 1.1-1.6 um) on a coverslip, scanned at 31.8 deg with ds = 0.4 um and
0.2 um pixels (110 planes of 72 x 64 px), rendered analytically at the raw sample positions; centroids found after
deskewing are compared with the true centres.""",
    input_kind="volume", run=_run, demo=_demo,
    input_help="The raw stage-scan stack as a multi-page TIFF (scan step k, camera y, camera u along the sheet), "
               "one channel, background not subtracted.",
    params=[
        Param("dx", "Camera pixel size", "float", 0.2, "Pixel size in the sample along the sheet (u) and along y, "
              "in micrometres.", 0.01, 5, 0.001, unit="um"),
        Param("ds", "Stage / scan step", "float", 0.4, "Distance the stage (or scan mirror's image) moves between "
              "raw planes, in micrometres.", 0.01, 10, 0.01, unit="um"),
        Param("angle", "Sheet angle", "float", 31.8, "Angle between the light sheet and the scan direction "
              "(coverslip), in degrees. LLSM: 31.8; many OPM systems 30-45.", 1, 89, 0.1, unit="deg"),
        Param("frame", "Output frame", "choice", "coverslip", "coverslip = deskew and rotate (z = height above the "
              "coverslip); objective = deskew only (planes parallel to the sheet, as most LLSM software writes).",
              choices=["coverslip", "objective"]),
        Param("out_dx", "Output voxel (coverslip)", "float", 0.0, "Cubic voxel side for coverslip output, in um. 0 = "
              "same as the camera pixel.", 0, 5, 0.01, unit="um")],
    references=["Chen B-C et al. (2014) Lattice light-sheet microscopy: imaging molecules to embryos at high "
                "spatiotemporal resolution. Science 346:1257998.",
                "Dunsby C (2008) Optically sectioned imaging by oblique plane microscopy. Opt Express 16:20306-20316.",
                "Bouchard MB et al. (2015) Swept confocally-aligned planar excitation (SCAPE) microscopy for "
                "high-speed "
                "volumetric imaging of behaving organisms. Nat Photonics 9:113-119."],
    tags=["deskew", "lattice", "LLSM", "OPM", "oblique", "shear", "stage scan"],
))
