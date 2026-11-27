"""3-D denoising with self-supervised (J-invariant) parameter calibration."""
from __future__ import annotations

import numpy as np

from .. import synth_lightsheet as sl
from ..core_denoise import anscombe, calibrate, central_crop, denoise, inverse_anscombe
from ..core_views import as_volume, ortho_panel, psnr
from ..registry import Param, Tool, register
from ..results import Result
from .common import VOLUME_HELP, truth, voxel_params

GRIDS = {"nlm": [0.3, 0.5, 0.7, 0.9, 1.2, 1.6, 2.2], "gaussian": [0.4, 0.6, 0.8, 1.0, 1.4, 1.8, 2.5]}


def _demo():
    return sl.nuclei_stack(shape=(32, 96, 96), voxel=(1.0, 0.4, 0.4), n=22, seed=31, photons=20.0, bg=2.0)


def _run(data, dz, dxy, method, strength, stabilise, offset, gain):
    vol = as_volume(data)
    y = (vol - offset) / gain
    aspect = dz / dxy
    t = anscombe(y) if stabilise else y
    clean = truth(data, "clean")
    ref = None if clean is None else clean * data["photons"] + data["bg"]
    res = Result(title="3-D denoising")
    if strength <= 0:
        crop, slc = central_crop(t)
        tref = None if ref is None else (anscombe(ref) if stabilise else ref)[slc]
        grid = GRIDS[method]
        best, losses, true = calibrate(crop, method, grid, aspect, tref)
        res.metric("Calibrated strength", best, help="Value that minimised the self-supervised J-invariant loss on "
                   "a central crop (no clean data needed).")
        series = [{"name": "J-invariant loss (self-supervised)", "x": grid, "y": np.array(losses) - min(losses),
                   "kind": "line"}]
        if true is not None:
            series.append({"name": "true error vs clean (demo only)", "x": grid, "y": np.array(true) - min(true),
                           "kind": "line"})
            res.metric("Oracle best strength", grid[int(np.argmin(true))], help="Value that minimises the true error "
                       "against the clean volume (only knowable on synthetic data).")
        res.plot("Calibration: loss vs strength (minimum shifted to 0)", series,
                 "h (noise SDs)" if method == "nlm" else "sigma (voxels)", "mean squared error - minimum",
                 caption="J-invariance: the self-supervised curve has its minimum where the true error does.")
        strength = best
    else:
        res.metric("Strength", strength, help="Denoising strength as given.")
    out = denoise(t, method, strength, aspect)
    out = inverse_anscombe(out) if stabilise else out
    out = out * gain + offset
    res.image("Noisy input", ortho_panel(vol, aspect), "xy MIP, xz below, yz right.", cmap="magma")
    res.image("Denoised", ortho_panel(out, aspect), f"{method}, strength {strength:g}.", cmap="magma")
    zc = vol.shape[0] // 2
    res.image("Single plane: noisy | denoised", np.concatenate([vol[zc], out[zc]], 1), "Middle plane, no "
              "projection (projections hide noise).", cmap="magma")
    if ref is not None:
        res.metric("PSNR noisy", psnr(vol, ref), "dB", help="Peak signal-to-noise ratio of the input against the "
                   "clean expected image (higher = closer).")
        res.metric("PSNR denoised", psnr(out, ref), "dB", help="Same for the denoised output.")
        res.metric("Mean bias", float(np.mean(out - ref) / ref.mean()), help="Mean (output - truth) / mean truth: "
                   "the inverse Anscombe keeps this near 0 (a naive inverse would bias dim regions).")
    res.note("Check that the noise is independent between voxels (J-invariance assumes it): camera pattern noise "
             "or data that was already smoothed or interpolated (e.g. deskewed) break the calibration.")
    return res


register(Tool(
    id="denoise3d", title="3-D denoising (non-local means, J-invariant)", area="Restoration", level="advanced",
    summary="Denoise a low-light stack with 3-D non-local means, tuning the strength without clean data.",
    help="""**What it does.** Removes shot noise from low-light 3-D data and chooses the denoising strength
automatically by a self-supervised criterion, so no clean reference is needed.

**When to use it.** Fast or gentle live imaging (low laser power to avoid phototoxicity) before segmentation or
tracking; any time you would otherwise tune a filter by eye.

**How it works.** Counts are variance-stabilised with the Anscombe transform 2 sqrt(y + 3/8) (Poisson noise
becomes ~unit Gaussian). *Non-local means* replaces each voxel by a weighted average of voxels whose 3x3x3 patches
look alike within a small search window, weight exp(-patch distance / h^2). *Gaussian* smooths with a fixed width.
*Calibration (J-invariance):* a grid of voxels is hidden (filled from neighbours), the volume denoised, and the
error to the hidden noisy values measured. Its minimum over the strength matches the true-error minimum
(Batson & Royer 2019). The output goes back through the unbiased inverse Anscombe.

**Pitfalls.** Data must be in photon units for the Anscombe transform: subtract the camera offset and divide by
the gain (electrons per count). Correlated noise breaks J-invariance. NLM can smear fine texture into patches;
strong settings flatten dim objects. Calibration is done on a central crop for speed.

**On the demo data.** 22 nuclei at only 20 photons at the brightest voxel (2 photons background), the true expected
image known, so the self-supervised choice can be compared with the oracle choice. Measured: both methods'
calibrated strengths equal the oracle; PSNR rises from 16.9 dB to 29.0 dB (NLM) and 30.0 dB (Gaussian). Plain
smoothing wins here because smooth, featureless nuclei suit it; NLM pays off on textured or edge-rich data.""",
    input_kind="volume", run=_run, demo=_demo, input_help=VOLUME_HELP,
    params=voxel_params(1.0, 0.4) + [
        Param("method", "Method", "choice", "nlm", "nlm = 3-D non-local means (keeps edges); gaussian = plain "
              "smoothing (baseline).", choices=["nlm", "gaussian"]),
        Param("strength", "Strength", "float", 0.0, "nlm: h in noise standard deviations; gaussian: lateral sigma in "
              "voxels. 0 = calibrate automatically (J-invariance).", 0, 10, 0.05),
        Param("stabilise", "Anscombe transform", "bool", True, "Turn Poisson noise into unit-variance Gaussian noise "
              "before denoising (recommended for photon-counting data)."),
        Param("offset", "Camera offset", "float", 0.0, "Constant subtracted first so values are counts (camera "
              "baseline, e.g. 100 for many sCMOS cameras).", -1e5, 1e5, 1),
        Param("gain", "Counts per photon", "float", 1.0, "Camera gain: digital counts per detected photon. Values "
              "are divided by it before the Anscombe transform.", 0.01, 1000, 0.01)],
    references=["Buades A, Coll B, Morel J-M (2005) A non-local algorithm for image denoising. Proc IEEE CVPR 2:60-65.",
                "Batson J, Royer L (2019) Noise2Self: blind denoising by self-supervision. Proc ICML, PMLR 97:524-533.",
                "Makitalo M, Foi A (2011) A closed-form approximation of the exact unbiased inverse of the Anscombe "
                "variance-stabilizing transformation. IEEE Trans Image Process 20:2697-2698."],
    tags=["denoising", "non-local means", "Noise2Self", "J-invariance", "Anscombe", "low light"],
))
