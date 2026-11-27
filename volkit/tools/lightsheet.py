"""Light-sheet specific: stripe artefact removal and light-sheet thickness / resolution from bead images."""
from __future__ import annotations

import numpy as np

from .. import synth_lightsheet as sl
from ..core_beads import FWHM, find_beads, fit_bead, sheet_profile
from ..core_destripe import destripe, stripe_error, stripe_index
from ..core_views import as_volume, nrmse, ortho_panel, pearson, project
from ..registry import Param, Tool, register
from ..results import Result
from .common import VOLUME_HELP, truth, voxel_params

# ---------------------------------------------------------------- destripe


def _demo_stripes():
    return sl.nuclei_stack(shape=(24, 128, 128), voxel=(1.0, 0.4, 0.4), n=26, seed=21, stripes=0.6, photons=300,
                           tissue=0.3)


def _run_destripe(data, levels, sigma, log, direction):
    vol = as_volume(data)
    out = destripe(vol, levels, sigma, log, direction)
    res = Result(title="Stripe removal (wavelet-FFT)")
    res.metric("Stripe index before", stripe_index(vol if direction == "x" else np.swapaxes(vol, 1, 2)),
               help="Standard deviation of the row means (averaged along the stripe direction, smooth trend removed) "
                    "divided by the mean intensity. Lower = fewer stripes.")
    res.metric("Stripe index after", stripe_index(out if direction == "x" else np.swapaxes(out, 1, 2)),
               help="Same measure after filtering.")
    z = vol.shape[0] // 2
    res.image(f"Before (plane {z})", vol[z], "Shadows run along x (left to right), as cast by absorbing structures "
              "in the illumination path.", cmap="gray")
    res.image("After", out[z], "Same plane after the wavelet-FFT filter.", cmap="gray")
    res.image("Removed (before - after)", vol[z] - out[z], "What the filter took out: should be stripes only, with "
              "no nucleus outlines.", cmap="diverging")
    clean = truth(data, "clean")
    if clean is not None:
        ref = clean * data["photons"] + data["bg"]
        sb, sa = stripe_error(vol, ref), stripe_error(out, ref)
        res.metric("Stripe error before", sb, help="RMS of log(row mean / stripe-free row mean) over all planes and "
                   "rows, smooth trend removed: the residual stripe contrast against the known truth (0.07 = 7%).")
        res.metric("Stripe error after", sa, help="Same after filtering. Lower = better.")
        res.metric("Stripes removed", 1 - sa / sb, help="Fractional reduction of the stripe error.")
        res.metric("Stripe index of truth", stripe_index(ref), help="The stripe index of the stripe-free image, "
                   "i.e. the floor set by real structure.")
        res.metric("NRMSE vs stripe-free after", nrmse(out, ref), help=f"Whole-image error (before: "
                   f"{nrmse(vol, ref):.4f}); dominated by noise, which the filter does not remove.")
        res.metric("Correlation with truth after", pearson(out, ref), help=f"Pearson r with the stripe-free image "
                   f"(before: {pearson(vol, ref):.4f}).")
        y = np.arange(vol.shape[1]) * 0.4
        res.plot("Row means of the middle plane (stripe profile)", [
            {"name": "before", "x": y, "y": vol[z].mean(1), "kind": "line"},
            {"name": "after", "x": y, "y": out[z].mean(1), "kind": "line"},
            {"name": "stripe-free truth", "x": y, "y": ref[z].mean(1), "kind": "line"}], "y (um)", "mean along x")
    res.note("Increase `sigma` for stripes that are slightly tilted or vary along x; decrease it if real horizontal "
             "structures (membranes, fibres along x) are being flattened.")
    return res


register(Tool(
    id="destripe", title="Stripe artefact removal", area="Light-sheet", level="advanced",
    summary="Remove illumination shadows (stripes) with a combined wavelet + Fourier filter (Muench et al. 2009).",
    help="""**What it does.** Removes the dark and bright streaks that run along the illumination direction in
light-sheet images, caused by absorbing or refracting structures that shadow the sheet.

**When to use it.** Single-sided light-sheet data with visible streaks, before segmentation or intensity analysis.
Multi-directional illumination (pivoting or multi-view) reduces stripes optically; this cleans up what is left.

**How it works.** Each plane is decomposed with a 2-D wavelet transform (here Haar, `levels` deep). Stripes along x
are narrow in y and long in x, so they live in the detail band that differences along y, and within it they are
nearly constant along x: their 1-D Fourier transform along x sits at k_x = 0. That band is multiplied by
1 - exp(-k_x^2 / (2 sigma^2)) and the image is rebuilt. With `log` on, the filter acts on log(I), turning
multiplicative shadows into additive stripes.

**Pitfalls.** Genuine structures parallel to the stripes (fibres, membranes along x) are attenuated too. Too many
levels or a wide notch can leave faint bands; Haar is blockier than the Daubechies wavelets of the original paper.
Stripes that start part-way across the field are only partly removed (their energy is not all at k_x = 0).

Sparse samples (bright objects on a dark background) are a poor case: the row means of the detail bands then
carry real object structure, and removing them distorts the objects. The method suits dense tissue.

**On the demo data.** 26 nuclei in dense, textured tissue with 14 multiplicative shadows (up to ~45% dimming, about
40% starting part-way across x), Poisson noise; scored against the noise-free stripe-free image. Measured: residual
stripe contrast falls from 7.4% to 3.1%; the part-way shadows account for most of what remains.""",
    input_kind="volume", run=_run_destripe, demo=_demo_stripes, input_help=VOLUME_HELP,
    params=[
        Param("levels", "Wavelet levels", "int", 4, "How many scales to filter. More levels remove wider stripes; "
              "3-5 suits most data.", 1, 8, 1),
        Param("sigma", "Notch width (sigma)", "float", 1.0, "Width of the Fourier damping around k_x = 0 in frequency "
              "samples. Larger removes more (including tilted stripes) but risks flattening real structures.",
              0.2, 20, 0.1),
        Param("log", "Filter in log space", "bool", True, "On: treat stripes as multiplicative shadows (usual in "
              "light-sheet). Off: additive stripes (e.g. camera pattern noise)."),
        Param("direction", "Stripe direction", "choice", "x", "The axis the stripes run along (the illumination "
              "direction): x = left-right in the image, y = up-down.", choices=["x", "y"])],
    references=["Muench B, Trtik P, Marone F, Stampanoni M (2009) Stripe and ring artifact removal with combined "
                "wavelet-Fourier filtering. Opt Express 17:8567-8591.",
                "Huisken J, Stainier DYR (2007) Even fluorescence excitation by multidirectional selective plane "
                "illumination microscopy (mSPIM). Opt Lett 32:2608-2610."],
    tags=["stripes", "shadows", "wavelet", "FFT", "artefact"],
))

# ---------------------------------------------------------------- sheet_psf


def _demo_beads():
    return sl.beads(seed=2)


def _run_beads(data, dz, dxy, threshold, min_r2):
    vol = as_volume(data)
    voxel = (dz, dxy, dxy)
    idx = find_beads(vol, voxel, threshold=threshold)
    fits = [f for f in (fit_bead(vol, i, voxel) for i in idx[:300]) if f and f["r2"] >= min_r2]
    res = Result(title="Light-sheet thickness and resolution from beads")
    res.metric("Beads fitted", len(fits), help=f"Local maxima found: {len(idx)}; kept: fits converged with "
               f"R^2 >= {min_r2} and not touching the edge.")
    if not fits:
        res.note("No bead could be fitted: lower the threshold, check the voxel size, or make sure the beads are "
                 "isolated and smaller than the PSF.")
        return res
    c = np.array([f["centre"] for f in fits])
    s = np.array([f["sigma"] for f in fits])
    fw = s * FWHM
    for k, name in ((2, "x"), (1, "y"), (0, "z")):
        res.metric(f"FWHM {name} (median)", float(np.median(fw[:, k])), "um",
                   help=f"Full width at half maximum along {name}, median over beads. "
                        f"Interquartile range {np.percentile(fw[:, k], 25):.3f}-{np.percentile(fw[:, k], 75):.3f} um.")
    prof = sheet_profile(c[:, 2], s[:, 0])
    xs = np.linspace(c[:, 2].min(), c[:, 2].max(), 100)
    series = [{"name": "beads (axial FWHM)", "x": c[:, 2], "y": fw[:, 0], "kind": "scatter"}]
    if prof:
        w0, x0, xr = prof
        res.metric("Sheet waist FWHM", w0 * FWHM, "um", help="Thinnest axial FWHM, from fitting a Gaussian-beam "
                   "profile w(x) = w0 sqrt(1 + ((x - x0)/xR)^2) to the beads' axial widths vs x.")
        res.metric("Waist position x0", x0, "um", help="Where along the illumination axis the sheet is thinnest.")
        res.metric("Rayleigh length xR", xr, "um", help="Distance from the waist at which the sheet is sqrt(2) "
                   "thicker. The usable field of view is roughly 2 xR.")
        series.append({"name": "Gaussian-beam fit", "x": xs,
                       "y": FWHM * w0 * np.sqrt(1 + ((xs - x0) / xr) ** 2), "kind": "line"})
        tw = truth(data, "w0")
        if tw is not None:
            res.metric("Waist error", (w0 - tw) / tw, help=f"(estimated - true) / true waist sigma; true w0 = {tw} um, "
                       f"x0 = {data['x0']:.1f} um, xR = {data['xr']} um.")
            res.metric("Rayleigh length error", (xr - data["xr"]) / data["xr"], help="(estimated - true) / true.")
    res.plot("Light-sheet thickness across the field", series, "x position along the illumination (um)",
             "axial FWHM (um)", caption="Each point is one bead; the curve is the Gaussian-beam model.")
    ts = truth(data, "sigmas")
    if ts is not None:
        tc = data["centres"]
        d = np.linalg.norm(c[:, None, :] - tc[None], axis=2)
        j = d.argmin(1)
        res.metric("Axial FWHM error (median)", float(np.median(np.abs(fw[:, 0] / (ts[j, 0] * FWHM) - 1))),
                   help="Median |fitted / true - 1| of the per-bead axial FWHM.")
    best = int(np.argmax([f["amp"] for f in fits]))
    i = np.round(fits[best]["centre"] / np.asarray(voxel)).astype(int)
    zz = np.arange(vol.shape[0]) * dz
    xx = np.arange(vol.shape[2]) * dxy
    g = lambda t, m, sg: fits[best]["amp"] * np.exp(-(t - m) ** 2 / (2 * sg ** 2)) + fits[best]["bg"]  # noqa: E731
    res.plot("Brightest bead: profiles and fits", [
        {"name": "z data", "x": zz - c[best, 0], "y": vol[:, i[1], i[2]], "kind": "scatter"},
        {"name": "z fit", "x": zz - c[best, 0], "y": g(zz, c[best, 0], s[best, 0]), "kind": "line"},
        {"name": "x data", "x": xx - c[best, 2], "y": vol[i[0], i[1], :], "kind": "scatter"},
        {"name": "x fit", "x": xx - c[best, 2], "y": g(xx, c[best, 2], s[best, 2]), "kind": "line"}],
        "distance from centre (um)", "intensity")
    res.image("Beads: xz projection (z down)", ortho_panel(vol, dz / dxy)[vol.shape[1] + 3:, : vol.shape[2]],
              "Axial elongation grows away from the waist in the middle of the field.", cmap="magma")
    res.image("Beads: xy projection", project(vol, 0), "Fitted beads marked.", cmap="magma",
              overlay=[{"x": c[:, 2] / dxy, "y": c[:, 1] / dxy, "color": "#3ee8ff", "r": 6}])
    res.table("Per-bead fits", ["x (um)", "y (um)", "z (um)", "FWHM x", "FWHM y", "FWHM z", "R^2"],
              [[*np.round(cc[::-1], 3), *np.round(ff[::-1], 3), round(f["r2"], 3)] for cc, ff, f in zip(c, fw, fits)])
    return res


register(Tool(
    id="sheet_psf", title="Bead PSF and light-sheet thickness", area="Light-sheet", level="routine",
    summary="Fit 3-D Gaussians to bead images for x, y, z resolution and map the sheet thickness across the field.",
    help="""**What it does.** Finds isolated sub-resolution fluorescent beads, fits each with a 3-D Gaussian to get
the full width at half maximum (FWHM) in x, y and z, and fits how the axial width changes along the illumination
axis to recover the light sheet's waist, its position and Rayleigh length.

**When to use it.** Commissioning or checking a light-sheet or confocal system, after realignment, and to define
the usable field of view (where the sheet is thin enough).

**How it works.** Peaks above `threshold` robust SDs are fitted by least squares with
I = A exp(-(z-z0)^2/2sz^2 - (y-y0)^2/2sy^2 - (x-x0)^2/2sx^2) + B; FWHM = 2.355 sigma. Along the propagation
axis a Gaussian beam's width is w(x) = w0 sqrt(1 + ((x - x0)/xR)^2), fitted to the beads' axial sigmas.

**Pitfalls.** Beads must be smaller than the resolution (100-200 nm for most systems) and isolated; clumps give
wide fits. Axial sampling must be fine enough (dz below FWHM_z / 2) or the z fit is unreliable. The measured axial
width of a light-sheet system combines the sheet and the detection PSF; it equals the sheet thickness only when the
sheet is the thinner of the two. Lattice and Bessel sheets have side lobes a Gaussian does not describe.

**On the demo data.** 36 beads, lateral sigma 0.11 um, sheet waist sigma 0.45 um (FWHM 1.06 um) at the field
centre with Rayleigh length 6 um, voxels 0.25 x 0.1 x 0.1 um.""",
    input_kind="volume", run=_run_beads, demo=_demo_beads, input_help=VOLUME_HELP,
    params=voxel_params(0.25, 0.1) + [
        Param("threshold", "Detection threshold", "float", 6.0, "Minimum peak height in robust standard deviations "
              "of the background. Raise it to ignore noise, lower it for dim beads.", 2, 50, 0.5),
        Param("min_r2", "Minimum fit quality (R^2)", "float", 0.8, "Fits whose R^2 is below this are dropped "
              "(clumped beads, noise, edge cases).", 0, 1, 0.01)],
    references=["Huisken J, Swoger J, Del Bene F, Wittbrodt J, Stelzer EHK (2004) Optical sectioning deep inside live "
                "embryos by selective plane illumination microscopy. Science 305:1007-1009.",
                "Cole RW, Jinadasa T, Brown CM (2011) Measuring and interpreting point spread functions to determine "
                "confocal microscope resolution and ensure quality control. Nat Protoc 6:1929-1941."],
    tags=["PSF", "FWHM", "beads", "resolution", "sheet thickness", "QC"],
))
