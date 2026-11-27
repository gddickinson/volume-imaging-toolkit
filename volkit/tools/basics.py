"""Volume basics: isotropic resampling, 3-D background subtraction, depth-dependent attenuation correction."""
from __future__ import annotations

import numpy as np

from .. import synth, synth_lightsheet as sl
from ..core_basics import (correct_attenuation, estimate_background, fit_attenuation, object_means, per_plane_gain,
                           plane_signal, resample)
from ..core_views import as_volume, nrmse, ortho_panel, pearson
from ..registry import Param, Tool, register
from ..results import Result
from .common import VOLUME_HELP, truth, voxel_params

# ---------------------------------------------------------------- resample_iso


def _demo_resample():
    rng = np.random.default_rng(5)
    ext = np.array([32.0, 40.0, 40.0])
    c = synth.place_centres(14, ext, 8.5, margin=4.5, rng=rng)
    r = rng.uniform(2.5, 4.0, len(c))
    psf = (0.9, 0.3, 0.3)
    aniso_v, iso_v = (2.0, 0.4, 0.4), (0.4, 0.4, 0.4)
    a, _ = synth.soft_ellipsoids(np.round(ext / aniso_v).astype(int), aniso_v, c, r)
    t, _ = synth.soft_ellipsoids(np.round(ext / iso_v).astype(int), iso_v, c, r)
    a = synth.camera(synth.blur(a, psf, aniso_v), 300, 10, rng=rng)
    t = synth.blur(t, psf, iso_v) * 300 + 10
    return {"volume": a, "truth_iso": t, "centres": c}


def _run_resample(data, dz, dxy, target_um, order):
    vol = as_volume(data)
    tgt = dxy if target_um <= 0 else target_um
    vin, vout = (dz, dxy, dxy), (tgt, tgt, tgt)
    out = resample(vol, vin, vout, order)
    res = Result(title="Isotropic resampling")
    res.metric("Input voxel", f"{dz:g} x {dxy:g} x {dxy:g}", "um", help="z, y, x voxel size of the input.")
    res.metric("Output voxel", f"{tgt:g} (isotropic)", "um", help="All three axes now have this spacing.")
    res.metric("Output size", " x ".join(map(str, out.shape)), "z,y,x", help="Planes x rows x columns after "
               "resampling.")
    res.image("Before (raw voxel grid, not stretched)", ortho_panel(vol, 1.0), "Axial views drawn one pixel per "
              "plane: objects look squashed because dz > dx.", cmap="magma")
    res.image("After resampling (isotropic)", ortho_panel(out, 1.0), "Same layout; one pixel = one isotropic voxel, "
              "so objects have their true shape (axial blur remains: resampling adds no resolution).", cmap="magma")
    t = truth(data, "truth_iso")
    if t is not None:
        n = np.minimum(out.shape, t.shape)
        sl_ = tuple(slice(0, k) for k in n)
        rows = []
        for o in (0, 1, 3):
            e = resample(vol, vin, vout, o)[sl_]
            rows.append([{0: "nearest", 1: "linear", 3: "cubic"}[o], round(nrmse(e, t[sl_]), 4),
                         round(pearson(e, t[sl_]), 4)])
        res.metric("NRMSE vs truth", nrmse(out[sl_], t[sl_]), help="RMS difference from a volume rendered directly "
                   "on the isotropic grid, divided by its range (noise included).")
        res.table("Interpolation order compared", ["order", "NRMSE vs truth", "correlation"], rows,
                  caption="Linear and cubic beat nearest-neighbour (which copies whole planes).")
        c = data["centres"][0]
        ix, iy = int(round(c[2] / dxy)), int(round(c[1] / dxy))
        zr = np.arange(vol.shape[0]) * dz
        zo = np.arange(out.shape[0]) * tgt
        res.plot("Axial profile through one sphere centre", [
            {"name": "raw planes", "x": zr, "y": vol[:, iy, ix], "kind": "scatter"},
            {"name": "resampled", "x": zo, "y": out[:, iy, ix], "kind": "line"},
            {"name": "truth (isotropic render)", "x": np.arange(t.shape[0]) * tgt, "y": t[:, iy, ix],
             "kind": "line"}], "z (um)", "intensity")
    res.note("Resampling changes the grid, not the resolution: detail finer than the original z step cannot come "
             "back. Use it so that 3-D filters, distances and shape measurements treat every axis the same.")
    return res


register(Tool(
    id="resample_iso", title="Isotropic resampling", area="Volume basics", level="routine",
    summary="Interpolate an anisotropic stack (dz > dx) onto a cubic voxel grid.",
    help="""**What it does.** Re-grids a stack so all three voxel sides are equal (by default to the lateral pixel
size), using nearest, linear or cubic spline interpolation.

**When to use it.** Before 3-D filtering, segmentation with round structuring elements, distance or shape
measurements, and 3-D rendering. Most light-sheet and confocal stacks have z steps 2-5x the pixel size.

**How it works.** Output voxel i (physical position i x v_out) reads the input at continuous index
i x v_out / v_in along each axis (first voxels aligned) with a B-spline of the chosen order
(scipy `affine_transform`).

**Pitfalls.** Upsampling z makes files several times larger. It does not improve axial resolution. Cubic splines
can ring (slight undershoot) at sharp edges. If the stack was taken with a tilted sheet, deskew first.

**On the demo data.** 14 spheres sampled at 2.0 um x 0.4 um (aspect 5) with blur and noise, compared with the same
spheres rendered directly on a 0.4 um isotropic grid.""",
    input_kind="volume", run=_run_resample, demo=_demo_resample, input_help=VOLUME_HELP,
    params=voxel_params(2.0, 0.4) + [
        Param("target_um", "Target voxel", "float", 0.0, "Side of the new cubic voxel in um. 0 = use the lateral "
              "pixel size (upsample z only).", 0, 10, 0.05, unit="um"),
        Param("order", "Interpolation order", "int", 1, "0 = nearest neighbour (keeps values, blocky), 1 = linear "
              "(safe default), 3 = cubic spline (smoother, can overshoot).", 0, 3, 1)],
    references=["Unser M (1999) Splines: a perfect fit for signal and image processing. IEEE Signal Process Mag "
                "16:22-38."],
    tags=["isotropic", "anisotropy", "interpolation", "voxel"],
))

# ---------------------------------------------------------------- background_3d


def _demo_bg():
    return sl.nuclei_stack(shape=(40, 128, 128), voxel=(1.0, 0.4, 0.4), n=28, seed=7, background=0.8)


def _run_bg(data, dz, dxy, radius_um, method):
    vol = as_volume(data)
    bg = estimate_background(vol, (dz, dxy, dxy), radius_um, method)
    out = vol - bg
    aspect = dz / dxy
    res = Result(title="3-D background subtraction")
    res.image("Input", ortho_panel(vol, aspect), "Nuclei on an uneven haze.", cmap="magma")
    res.image("Estimated background", ortho_panel(bg, aspect), "Smooth estimate (same views).", cmap="magma")
    res.image("Background-subtracted", ortho_panel(out, aspect), "Input minus estimate.", cmap="magma")
    tb = truth(data, "background")
    if tb is not None:
        lab = data["labels"]
        err = bg - tb
        res.metric("Background error (RMS)", float(np.sqrt(np.mean(err ** 2)) / tb.mean()), help="RMS(estimated - "
                   "true background) / mean true background. 0 = perfect.")
        res.metric("Bias outside nuclei", float(np.mean(err[lab == 0]) / tb.mean()), help="Mean (estimate - truth) "
                   "away from nuclei, relative to the mean background. Negative = estimate too low.")
        sig = data["clean"] * data["photons"]
        res.metric("Correlation with true signal", pearson(out, sig), help="Pearson r between the corrected volume "
                   "and the noise-free nuclei signal (input before haze). Higher is better.")
        res.metric("Correlation before", pearson(vol, sig), help="Same, for the uncorrected input.")
        y = vol.shape[1] // 2
        x = np.arange(vol.shape[2]) * dxy
        zc = vol.shape[0] // 2
        res.plot("Line profile (middle plane, middle row)", [
            {"name": "input", "x": x, "y": vol[zc, y], "kind": "line"},
            {"name": "estimated background", "x": x, "y": bg[zc, y], "kind": "line"},
            {"name": "true background", "x": x, "y": tb[zc, y], "kind": "line"}], "x (um)", "intensity")
    res.note("The radius must be larger than the objects you keep: anything smaller than the ball is treated as "
             "signal, anything broader as background.")
    return res


register(Tool(
    id="background_3d", title="3-D background subtraction", area="Volume basics", level="routine",
    summary="Estimate and remove smooth out-of-focus haze with a 3-D rolling-ball-like opening or a low percentile.",
    help="""**What it does.** Estimates a smooth background that varies across the volume (scattered light,
out-of-focus haze, autofluorescence) and subtracts it.

**When to use it.** Before thresholding or intensity measurement in thick samples where the haze is uneven, so
one global threshold would fail.

**How it works.** The volume is binned to ~1.6 um voxels, then either a grey-scale opening with an ellipsoidal ball
of the chosen radius in micrometres (erosion then dilation: removes every bright object that the ball cannot fit
inside, like ImageJ's rolling ball) or a 10th-percentile filter. The result is smoothed and interpolated back.
Corrected = input - background.

**Pitfalls.** Radius smaller than the objects eats into them (cells lose their centres). The opening sits on the
noise floor, so the estimate is slightly low (a small negative bias). Subtraction can produce negative values
in dark regions; that is expected and is noise, not signal.

**On the demo data.** 28 nuclei (radius 3-4.5 um) under a haze made of broad Gaussian blobs and a gradient, with
known background and the noise-free signal for scoring.""",
    input_kind="volume", run=_run_bg, demo=_demo_bg, input_help=VOLUME_HELP,
    params=voxel_params(1.0, 0.4) + [
        Param("radius_um", "Ball radius", "float", 8.0, "Radius of the rolling ball in micrometres. Choose about "
              "1.5-2x the radius of the largest object you want to keep.", 1, 100, 0.5, unit="um"),
        Param("method", "Method", "choice", "opening", "opening = rolling-ball-like grey opening; percentile = "
              "10th-percentile filter (more robust to noise, slightly smoother).", choices=["opening", "percentile"])],
    references=["Sternberg SR (1983) Biomedical image processing. Computer 16:22-34.",
                "Soille P (2003) Morphological Image Analysis: Principles and Applications, 2nd ed. Springer."],
    tags=["background", "rolling ball", "haze", "opening"],
))

# ---------------------------------------------------------------- attenuation_correct


def _demo_att():
    return sl.nuclei_stack(shape=(48, 112, 112), voxel=(1.0, 0.4, 0.4), n=34, seed=11, atten_um=30.0)


def _run_att(data, dz, dxy, method, percentile, max_gain):
    vol = as_volume(data)
    sig, frac, off = plane_signal(vol, percentile)
    z = np.arange(len(sig)) * dz
    res = Result(title="Depth attenuation correction")
    if method == "exponential":
        L, I0, use = fit_attenuation(sig, frac, dz)
        out, g = correct_attenuation(vol, dz, L, off, max_gain)
        res.metric("Attenuation length L", L, "um", help="Depth over which the signal falls to 1/e (37%), from a "
                   "straight-line fit to log(signal) vs depth.")
        fit = I0 * np.exp(-z / L) if np.isfinite(L) else np.full_like(z, I0)
    else:
        g = per_plane_gain(sig, frac, max_gain=max_gain)
        out = ((vol - off) * g[:, None, None]).astype(np.float32)
        use, fit, L = frac >= 0.01, None, None
    sig2, _, _ = plane_signal(out, percentile, offset=0.0)
    series = [{"name": "measured (planes used)", "x": z[use], "y": sig[use], "kind": "scatter"},
              {"name": "after correction", "x": z, "y": sig2, "kind": "line"}]
    if fit is not None:
        series.insert(1, {"name": "exponential fit", "x": z, "y": fit, "kind": "line"})
    res.plot("Bright-signal level per plane", series, "depth z (um)", f"{percentile:g}th percentile - offset")
    aspect = dz / dxy
    res.image("Before (xz / yz show the dimming)", ortho_panel(vol, aspect), "Deep planes (bottom of xz) are dimmer.",
              cmap="magma")
    res.image("After correction", ortho_panel(out, aspect), "Gain exp(z/L) applied per plane.", cmap="magma")
    tl = truth(data, "atten_um")
    if tl:
        if L is not None:
            res.metric("True L", tl, "um", help="Attenuation length used to make the demo.")
            res.metric("Error in L", (L - tl) / tl, help="(estimated - true) / true.")
        lab = data["labels"]
        cz = data["centres"][:, 0]
        b, a = object_means(vol - off, lab), object_means(out, lab)
        ok = b > 0
        cv = lambda m: float(np.std(m) / np.mean(m))  # noqa: E731
        res.metric("Nucleus brightness CV before", cv(b[ok]), help="Spread (std/mean) of mean nucleus intensity. "
                   "True nuclei vary by about 10% in brightness, so ~0.1 is the floor.")
        res.metric("Nucleus brightness CV after", cv(a[ok]), help="Same after correction: lower = depth effect "
                   "removed.")
        res.plot("Nucleus brightness vs depth", [
            {"name": "before", "x": cz[ok], "y": b[ok] / b[ok].mean(), "kind": "scatter"},
            {"name": "after", "x": cz[ok], "y": a[ok] / a[ok].mean(), "kind": "scatter"}],
            "nucleus centre depth (um)", "mean intensity / average")
    res.note("Correction multiplies noise too: deep planes become as bright as shallow ones but noisier. The gain is "
             "capped so empty or very deep planes are not blown up.")
    return res


register(Tool(
    id="attenuation_correct", title="Depth attenuation correction", area="Volume basics", level="routine",
    summary="Fit how the signal fades with depth (exp(-z/L)) and rescale each plane to undo it.",
    help="""**What it does.** Measures how the brightness of objects falls with imaging depth and multiplies each
plane by the inverse, so equal objects look equal at every depth.

**When to use it.** Thick, scattering samples (embryos, organoids, tissue) imaged from one side, before comparing
intensities or using one threshold for the whole stack.

**How it works.** Per plane, the bright-signal level is a high percentile (default 99.5th) minus the camera offset
(the 2nd percentile of the volume). Planes containing objects are fitted with log S(z) = log I0 - z / L
(weighted least squares), giving the attenuation length L. Corrected = (I - offset) x min(exp(z / L), max gain).
The per-plane option instead scales every plane's level to the brightest plane (no model; noisier).

**Pitfalls.** If object density changes with depth (e.g. fewer cells deep in), the percentile changes too and is
mistaken for attenuation. Planes with no objects are left out of the fit. Attenuation in real tissue is not purely
exponential and also blurs; this corrects brightness only.

**On the demo data.** 34 nuclei in a 48 um deep stack attenuated with L = 30 um (deepest planes at ~20% of the
surface brightness). The estimate of L and the spread of nucleus brightness before and after are reported.""",
    input_kind="volume", run=_run_att, demo=_demo_att, input_help=VOLUME_HELP,
    params=voxel_params(1.0, 0.4) + [
        Param("method", "Method", "choice", "exponential", "exponential = fit one attenuation length (robust); "
              "per-plane = normalise each plane separately (follows any shape, noisier).",
              choices=["exponential", "per-plane"]),
        Param("percentile", "Signal percentile", "float", 99.5, "Which brightness percentile of each plane stands for "
              "'object brightness'. Lower it if objects fill less than ~1% of a plane.", 90, 99.99, 0.1),
        Param("max_gain", "Maximum gain", "float", 10.0, "Upper limit of the correction factor so deep, empty planes "
              "are not amplified without bound.", 1, 100, 1)],
    references=["Kervrann C, Legland D, Pardini L (2004) Robust incremental compensation of the light attenuation "
                "with depth in 3D fluorescence microscopy. J Microsc 214:297-314."],
    tags=["attenuation", "depth", "scattering", "intensity"],
))
