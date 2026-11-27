# Session log

## 2026-11-27: start/stop scripts
- `Start.command` / `Stop.command`: double-click in Finder (macOS); tested through `open` (Terminal), first run built `.venv`.
- `./start.sh`, `./stop.sh` and `./app.sh start|stop|status|restart` (background server, `.run/` pid/port/log,
  first start creates `.venv` if no Python has the requirements). Checked: start, already-running, custom port,
  port held by another program (refuses, never stops it), stopping a server started outside the script, fresh `.venv`.

## 2026-11-27: project created
- Scaffolded from the shared analysis-toolkit template (registry -> CLI / web / static demo / tests).

## 2026-11-27: 19 tools, docs, tests
**Built.** 19 tools in 5 areas (12 routine, 7 advanced): orthoviews, depth_code, resample_iso, background_3d,
attenuation_correct (Volume basics); destripe, sheet_psf, deskew (Light-sheet); register3d, stitch,
multiview_fusion, expansion_factor (Registration & stitching); psf3d, deconvolve_rl, denoise3d (Restoration);
segment_nuclei, measure_objects, track_nuclei, density_map (Segmentation & tracking). Algorithms in `core_*.py`,
synthetic data with ground truth in `synth*.py`, new input kinds `hyperstack` and `labels`. 6 workflows, 56 glossary
terms, light-sheet background animation and icon. Example tool removed.

**Decisions.**
- Implemented the Haar wavelet in numpy (PyWavelets is not in the environment); documented as a simplification of
  Muench et al.
- Registration: whitened phase correlation for the integer peak, plain cross-power spectrum for the upsampled-DFT
  refinement, plus shift-back iterations; the fixed edge window had biased shifts ~0.3 voxel toward zero.
- Joint multiview RL needed reflect padding; without it z wrap-around erased its advantage over averaging.
- PSF: scalar angular-spectrum model with the depth term of the Gibson-Lanni OPD ("Gibson-Lanni-lite").
- Surface area from a 1-voxel-smoothed mask (raw masks overestimated area ~10%).
- `estimate_sigma` from skimage needs PyWavelets, so noise SD comes from neighbour differences.
- Destripe demo uses dense tissue: on sparse objects the method harms the image (documented as a failure case).

**Measured validation (demo data, default parameters).** PSF FWHM vs textbook 0.266 / 0.265 um lateral, 1.00 /
1.01 um axial; sheet waist error 0.1%; deskew centroid RMS 0.005 um (12/12); registration error < 0.05 voxel;
stitch positions exact; joint RL NRMSE 0.038 vs weighted average 0.055; expansion factor error 0.34%, distortion
RMS 0.059 vs 0.058 um true; RL bead axial FWHM 1.59 -> 0.66 um; J-invariant strength = oracle, PSNR 16.9 -> 29.0
dB; segmentation F1 0.97, Dice 0.92; volume error 0.1%; tracking link precision/recall 0.96/0.92, divisions 3/3
(1 false call); density correlation 0.54; destripe residual stripes 7.4% -> 3.1%; attenuation L +11%.

**Checks.** 118 tests pass (~40 s), ruff clean, static smoke test ok on every route and at phone width.
Screenshots in docs/img/ (home, tools, deskew, segment_nuclei, track_nuclei).

**Next.** Read voxel size from TIFF metadata; gap closing in tracking; flat-field before stitching; orthogonal
(diSPIM) fusion; chunked processing for large volumes. See ROADMAP.md.
