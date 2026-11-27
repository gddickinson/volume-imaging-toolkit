"""Restoration: 3-D PSF models and Richardson-Lucy deconvolution."""
from __future__ import annotations

import numpy as np

from .. import synth
from ..core_basics import estimate_offset
from ..core_deconv import convolve, richardson_lucy, scaled_error
from ..core_psf import FWHM, fwhm_1d, gaussian_sigmas, make_psf, psf_widths, scalar_psf, textbook_fwhm
from ..core_views import as_volume, ortho_panel
from ..registry import Param, Tool, register
from ..results import Result
from .common import VOLUME_HELP, truth, voxel_params


def optics_params(na=1.0, wl=520, n=1.33, mode="light-sheet", sheet=2.0):
    return [
        Param("na", "Detection NA", "float", na, "Numerical aperture of the detection objective (n sin of the "
              "half-angle). Higher NA = smaller PSF, especially axially.", 0.05, 1.49, 0.01),
        Param("wavelength", "Emission wavelength", "float", wl, "Peak emission wavelength in nanometres (e.g. 520 "
              "for GFP, 610 for mCherry).", 300, 1100, 1, unit="nm"),
        Param("n", "Immersion index", "float", n, "Refractive index the objective is designed for: 1.0 air, 1.33 "
              "water, 1.40-1.45 silicone/glycerol, 1.515 oil.", 1.0, 1.6, 0.001),
        Param("mode", "Microscope type", "choice", mode, "widefield = detection PSF only; confocal = excitation x "
              "detection (small pinhole, same wavelength); light-sheet = detection PSF x Gaussian sheet profile in z.",
              choices=["widefield", "confocal", "light-sheet"]),
        Param("sheet_fwhm", "Light-sheet FWHM", "float", sheet, "Thickness (FWHM) of the light sheet in "
              "micrometres; used only for the light-sheet type.", 0.2, 20, 0.1, unit="um"),
    ]


def _demo_psf():
    return {}


def _run_psf(data, model, na, wavelength, n, mode, sheet_fwhm, ns, depth, dz, dxy):
    wl = wavelength / 1000
    shape = (65, 64, 64)
    vox = (dz, dxy, dxy)
    sh = sheet_fwhm / FWHM
    p = make_psf(model, shape, vox, na, wl, n, mode, sh, ns, depth)
    g = make_psf("gaussian", shape, vox, na, wl, n, mode, sh)
    fz, fy, fx = psf_widths(p, vox)
    res = Result(title=f"3-D PSF ({model}, {mode})")
    res.metric("FWHM lateral", fx, "um", help="Full width at half maximum across x through the PSF peak.")
    res.metric("FWHM axial", fz, "um", help="Full width at half maximum along z through the peak.")
    res.metric("Axial / lateral", fz / fx, help="How elongated the PSF is. Widefield high-NA ~3, low-NA ~10; a thin "
               "light sheet brings it down.")
    tz, tx = textbook_fwhm(na, wl, n)
    if mode == "widefield" and depth == 0:
        res.metric("Textbook lateral FWHM", tx, "um", help="0.51 lambda / NA (widefield).")
        res.metric("Textbook axial FWHM", tz, "um", help="0.88 lambda / (n - sqrt(n^2 - NA^2)) (widefield).")
    sz, sxy = gaussian_sigmas(na, wl, n, mode, sh)
    res.metric("Gaussian model FWHM (z, xy)", f"{sz * FWHM:.3f}, {sxy * FWHM:.3f}", "um", help="Widths of the "
               "Gaussian approximation (Zhang et al. 2007 constants) for comparison.")
    cz = int(np.argmax(p.max((1, 2))))
    shift = (cz - shape[0] // 2) * dz
    if depth and ns != n:
        res.metric("Focal shift", shift, "um", help="Where the PSF peak sits relative to the nominal focus because of "
                   "the refractive-index mismatch (negative = towards the objective in this sign convention).")
    logp = np.log10(p / p.max() + 1e-4)
    res.image("PSF xy / xz / yz (log scale, 4 decades)", ortho_panel(logp, dz / dxy, "slice"), "Middle sections "
              "through the PSF; log scale shows the rings and side lobes.", cmap="magma")
    res.image("PSF xy / xz / yz (linear)", ortho_panel(p, dz / dxy, "mip"), "Maximum projections, linear scale: "
              "what the blur mostly looks like.", cmap="fire")
    z = (np.arange(shape[0]) - shape[0] // 2) * dz
    x = (np.arange(shape[2]) - shape[2] // 2) * dxy
    c = shape[1] // 2
    res.plot("Axial profile through the peak", [
        {"name": model, "x": z, "y": p[:, c, c] / p[:, c, c].max(), "kind": "line"},
        {"name": "Gaussian model", "x": z, "y": g[:, c, c] / g[:, c, c].max(), "kind": "line"}],
        "z (um)", "normalised intensity")
    res.plot("Lateral profile through the peak", [
        {"name": model, "x": x, "y": p[cz, c] / p[cz, c].max(), "kind": "line"},
        {"name": "Gaussian model", "x": x, "y": g[shape[0] // 2, c] / g[shape[0] // 2, c].max(), "kind": "line"}],
        "x (um)", "normalised intensity")
    res.note("Measure your real PSF with beads (sheet_psf) and compare: a measured PSF much wider than the model "
             "points to aberrations (index mismatch, tilted coverslip, misaligned sheet).")
    return res


register(Tool(
    id="psf3d", title="3-D PSF model", area="Restoration", level="advanced",
    summary="Compute a widefield, confocal or light-sheet 3-D PSF (Gaussian or scalar optics with index mismatch).",
    help="""**What it does.** Builds the 3-D point-spread function (the image of a point) for a given objective,
wavelength and microscope type, and reports its lateral and axial widths.

**When to use it.** To know the resolution to expect, to pick sampling (Nyquist: voxel <= FWHM / 2.3), and as the
PSF for deconvolution when no measured bead PSF is available.

**How it works.** *Scalar model:* the pupil is a disc of radius NA / lambda in spatial frequency; the field at
defocus z is the inverse 2-D FFT of pupil x exp(i 2 pi z sqrt((ns / lambda)^2 - k^2)) and the PSF is its squared
magnitude, computed on a finer grid and binned to the voxel. Index mismatch adds the phase
2 pi d / lambda (sqrt(ns^2 - (lambda k)^2) - sqrt(ni^2 - (lambda k)^2)) for focus depth d: the depth-dependent
term of the Gibson-Lanni model (here called Gibson-Lanni-lite). Confocal = PSF squared; light-sheet = detection PSF
x exp(-z^2 / 2 s^2) for the sheet. *Gaussian model:* sigma_xy = 0.21 lambda / NA, sigma_z = 0.66 lambda n / NA^2.

**Pitfalls.** Simplifications: scalar (no polarisation; underestimates widths above NA ~1.2), no apodisation, no
coverslip errors, confocal with an infinitely small pinhole and equal excitation/emission wavelengths, Gaussian
sheet. Real systems are usually 10-30% worse than the model. The Gaussian model misses rings and side lobes.

**On the demo data.** No input: the default (NA 1.0 water, 520 nm, widefield) is compared with the textbook FWHM
formulas, which it should match within ~10%. Set the sample index ns and a depth to see spherical aberration.""",
    input_kind="none", run=_run_psf, demo=_demo_psf,
    params=[Param("model", "Model", "choice", "scalar", "scalar = Fourier-optics model (rings, side lobes, index "
                  "mismatch); gaussian = smooth approximation (fast, common for deconvolution).",
                  choices=["scalar", "gaussian"])]
    + optics_params(1.0, 520, 1.33, "widefield", 2.0) + [
        Param("ns", "Sample index", "float", 1.33, "Refractive index of the sample/medium. Different from the "
              "immersion index = spherical aberration that grows with depth.", 1.0, 1.6, 0.001),
        Param("depth", "Focus depth", "float", 0.0, "Depth of the focus into the sample in micrometres (for the "
              "index-mismatch term).", 0, 200, 1, unit="um"),
        Param("dz", "Axial sampling", "float", 0.1, "z spacing of the computed PSF in micrometres.", 0.01, 2, 0.01,
              unit="um"),
        Param("dxy", "Lateral sampling", "float", 0.05, "x/y spacing of the computed PSF in micrometres.", 0.01, 1,
              0.005, unit="um")],
    references=["Gibson SF, Lanni F (1991) Experimental test of an analytical model of aberration in an oil-immersion "
                "objective lens used in three-dimensional light microscopy. J Opt Soc Am A 8:1601-1613.",
                "Hell S, Reiner G, Cremer C, Stelzer EHK (1993) Aberrations in confocal fluorescence microscopy "
                "induced "
                "by mismatches in refractive index. J Microsc 169:391-405.",
                "Zhang B, Zerubia J, Olivo-Marin J-C (2007) Gaussian approximations of fluorescence microscope "
                "point-spread function models. Appl Opt 46:1819-1829."],
    tags=["PSF", "optics", "resolution", "Gibson-Lanni", "aberration"],
))

# ---------------------------------------------------------------- deconvolve_rl

DEMO_OPTICS = dict(na=0.8, wl=0.52, n=1.33, mode="light-sheet", sheet=2.0)


def _demo_decon():
    rng = np.random.default_rng(12)
    shape, vox = (32, 96, 96), (0.5, 0.2, 0.2)
    ext = np.array(shape) * vox
    cells = synth.place_centres(4, ext, 7.0, margin=[3.5, 3.6, 3.6], rng=rng)
    r = rng.uniform(2.6, 3.2, len(cells))
    outer, _ = synth.soft_ellipsoids(shape, vox, cells, r, edge=0.08)
    inner, _ = synth.soft_ellipsoids(shape, vox, cells, r - 0.35, edge=0.08)
    obj = 0.6 * np.clip(outer - inner, 0, 1)
    beads = synth.place_centres(30, ext, 1.5, margin=1.0, rng=rng)
    for b in beads:
        i = np.round(b / vox).astype(int)
        obj[tuple(i)] += 3.0
    psf = scalar_psf((21, 25, 25), vox, DEMO_OPTICS["na"], DEMO_OPTICS["wl"], 1.33, 1.33, 0, "light-sheet",
                     DEMO_OPTICS["sheet"] / FWHM)
    img = synth.camera(convolve(obj, psf), 250, 10, rng=rng)
    return {"volume": img, "object": obj, "beads": beads, "bg": 10.0}


def _run_decon(data, dz, dxy, model, na, wavelength, n, mode, sheet_fwhm, iterations, background):
    vol = as_volume(data)
    vox = (dz, dxy, dxy)
    hz = int(min(vol.shape[0] // 2 - 1, np.ceil(5.0 / dz)))
    hy = int(min(vol.shape[1] // 2 - 1, np.ceil(2.4 / dxy)))
    psf = make_psf(model, (2 * hz + 1, 2 * hy + 1, 2 * hy + 1), vox, na, wavelength / 1000, n, mode,
                   sheet_fwhm / FWHM)
    bg = estimate_offset(vol) if background < 0 else background
    obj = truth(data, "object")
    est, errs = richardson_lucy(vol, psf, iterations, bg, truth=obj)
    res = Result(title="Richardson-Lucy deconvolution")
    res.metric("Iterations", iterations, help="Number of Richardson-Lucy updates.")
    res.metric("Background subtracted", bg, help="Camera offset / background removed before deconvolution "
               "(RL assumes zero background).")
    aspect = dz / dxy
    res.image("Raw (blurred, noisy)", ortho_panel(vol, aspect), "xy MIP, xz below, yz right.", cmap="magma")
    res.image("Deconvolved", ortho_panel(est, aspect), "Same views after RL: membranes and beads sharpen, "
              "especially along z.", cmap="magma")
    if obj is not None:
        raw_err = scaled_error(np.clip(vol - bg, 0, None), obj)
        best = int(np.argmin(errs)) + 1
        res.metric("NRMSE raw", raw_err, help="Error of the background-subtracted raw image against the true "
                   "object (best scale factor), relative to the object's range.")
        res.metric("NRMSE after RL", errs[-1], help="Same for the deconvolved estimate after the last iteration.")
        res.metric("Best iteration", best, help="Iteration with the lowest error. Beyond it, RL starts to fit noise "
                   "(semi-convergence): stop near here on similar data.")
        res.plot("Error vs iteration", [{"name": "RL estimate", "x": list(range(1, len(errs) + 1)), "y": errs,
                                         "kind": "line"},
                                        {"name": "raw image", "x": [1, len(errs)], "y": [raw_err, raw_err],
                                         "kind": "line"}], "iteration", "NRMSE vs true object")
        b = data["beads"]
        widths = []
        for img, name in ((vol - bg, "raw"), (est, "RL")):
            fz = [fwhm_1d(img[:, i[1], i[2]], dz) for i in np.round(b / vox).astype(int)
                  if 4 <= i[0] < vol.shape[0] - 4]
            fx = [fwhm_1d(img[i[0], i[1], :], dxy) for i in np.round(b / vox).astype(int)
                  if 4 <= i[2] < vol.shape[2] - 4]
            widths.append([name, round(float(np.nanmedian(fz)), 3), round(float(np.nanmedian(fx)), 3)])
        res.table("Bead widths (median FWHM, um)", ["image", "axial", "lateral"], widths,
                  caption="Measured on the 30 point-like beads; the true beads are single voxels.")
    yc = vol.shape[1] // 2
    res.image("Middle xz section: raw | deconvolved", np.concatenate([_stretch(vol[:, yc] - bg, aspect),
                                                                     _stretch(est[:, yc], aspect)], 1),
              "One xz plane (no projection) through the middle row, z downwards; each half scaled separately.",
              cmap="magma")
    res.note("Deconvolution trusts the PSF. A model PSF that is too narrow leaves blur; too wide creates ringing. "
             "If you have bead images, measure the PSF with sheet_psf and match these optics settings to it.")
    return res


def _stretch(img, aspect):
    from scipy import ndimage as ndi
    a = np.asarray(img, float)
    a = (a - np.percentile(a, 1)) / max(np.percentile(a, 99.8) - np.percentile(a, 1), 1e-9)
    return ndi.zoom(np.clip(a, 0, 1), (aspect, 1), order=1)


register(Tool(
    id="deconvolve_rl", title="3-D Richardson-Lucy deconvolution", area="Restoration", level="routine",
    summary="Undo the 3-D blur of the microscope with the PSF (maximum-likelihood under Poisson noise).",
    help="""**What it does.** Reassigns out-of-focus light to where it came from, using a model of the blur (the
PSF), so structures become sharper and contrast increases, most visibly along z.

**When to use it.** Before measuring small structures, separating touching objects, or making figures from
light-sheet and confocal stacks. Also as the core of multiview fusion.

**How it works.** With y the background-subtracted image, H the convolution with the PSF and x the estimate,
x <- x * H^T(y / Hx) (Richardson 1972; Lucy 1974). Each step increases the Poisson likelihood. Convolutions use
FFTs on a reflect-padded volume. The PSF comes from the psf3d models with your optics settings.

**Pitfalls.** RL first sharpens, then amplifies noise into speckles (semi-convergence): use tens, not hundreds,
of iterations on noisy data. Background left in the image becomes a haze of spurious detail. A wrong PSF (wrong NA,
sheet or refractive index) limits what is achievable. Edges and saturated pixels produce ringing.

**On the demo data.** Four membrane-labelled cells (hollow shells 0.35 um thick) and 30 point beads, blurred with
the scalar light-sheet PSF (NA 0.8, 520 nm, 2 um sheet) at 0.5 x 0.2 x 0.2 um voxels, Poisson noise. The error
against the true object is tracked at every iteration.""",
    input_kind="volume", run=_run_decon, demo=_demo_decon, input_help=VOLUME_HELP,
    params=voxel_params(0.5, 0.2) + [
        Param("model", "PSF model", "choice", "scalar", "scalar = Fourier-optics PSF; gaussian = smooth "
              "approximation (more robust when the optics are not well known).", choices=["scalar", "gaussian"])]
    + optics_params(0.8, 520, 1.33, "light-sheet", 2.0) + [
        Param("iterations", "Iterations", "int", 30, "Number of RL updates. 10-50 for typical noise; more on very "
              "clean data.", 1, 300, 1),
        Param("background", "Background", "float", -1.0, "Constant subtracted before deconvolution (camera offset "
              "plus background). -1 = automatic (the most common dark value: the histogram mode below the median).",
              -1, 1e6, 1)],
    references=["Richardson WH (1972) Bayesian-based iterative method of image restoration. J Opt Soc Am 62:55-59.",
                "Lucy LB (1974) An iterative technique for the rectification of observed distributions. Astron J "
                "79:745-754.",
                "Sage D et al. (2017) DeconvolutionLab2: an open-source software for deconvolution microscopy. "
                "Methods 115:28-41."],
    tags=["deconvolution", "Richardson-Lucy", "PSF", "restoration"],
))
