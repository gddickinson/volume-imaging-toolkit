# INTERFACE: navigation map

Light-Sheet & Volume Imaging Toolkit (`volkit`): 19 tools for 3-D microscopy, one registry that drives the CLI,
the web app (port 8272), the static demo site and the tests.

## Top level
| Path | Purpose |
|---|---|
| `README.md` | Overview, tool table, quick start, web app, CLI, Python API, validation summary, credits |
| `docs/usage_guide.md` | Inputs, the parameters that matter, worked CLI and Python examples |
| `docs/methods.md` | Per tool: algorithm, assumptions, validation as measured, references |
| `docs/img/` | Screenshots used by the README |
| `ROADMAP.md`, `SESSION_LOG.md`, `CLAUDE.md` | Plans, dated log, instructions for Claude |
| `run_web.py` | Start the local web app (http://127.0.0.1:8272) |
| `app.sh`, `start.sh`, `stop.sh`, `Start.command`, `Stop.command` | Start/stop the web app in the background (`./app.sh start\|stop\|status\|restart [--port N] [--open]`; pid, port and log in `.run/`, git-ignored); first start creates `.venv` if needed; the `.command` files are the macOS double-click versions |
| `scripts/build_static.py` | Export the static demo site (real API responses as JSON) |
| `scripts/screenshots.py` | Playwright smoke test and README screenshots |

## Package `volkit/`
| Module | Contents |
|---|---|
| `registry.py` | `Param`, `Tool`, `register()`, `get()`, `all_tools()`, `areas()`, `LEVELS` |
| `results.py` | `Result`: `metric`, `image` (point overlays), `table`, `plot`, `note`, `save(folder)` |
| `render.py` | Colour maps (`lut`, `labels`), `to_rgb`, `composite`, `to_png_data_url` |
| `io.py` | Loaders by input kind: `image`, `stack`, `volume`, `hyperstack` (n, z, y, x), `labels`, `table`, `text` |
| `cli.py` / `__main__.py` | `python -m volkit list / help TOOL / run TOOL [FILE] -p k=v -o DIR` |
| `glossary.py` | `GLOSSARY` (56 terms) |
| `workflows.py` | `WORKFLOWS` (6 end-to-end tasks with job roles) |
| `synth.py` | `place_centres`, `soft_ellipsoids` (intensity + labels), `blur`, `camera` (Poisson + read noise), `nuclei` |
| `synth_lightsheet.py` | `nuclei_stack` (stripes, attenuation, haze, tissue), `stripe_field`, `smooth_haze`, `beads` (Gaussian-beam sheet), `sheet_sigma_z`, `oblique_scan` (stage-scan raw data) |
| `synth_multi.py` | `shifted_pair`, `tiles` (grid, jitter, vignetting, gains), `opposing_views`, `time_series` (drift + divisions) |
| `synth_tissue.py` | `embryo` (density gradient), `expansion_pair` (pre/post ExM with known factor, rotation, distortion) |
| `core_views.py` | `as_volume`, `project`, `ortho_panel`, `depth_code`, `colour_bar`, `nrmse`, `scaled_nrmse`, `pearson`, `psnr`, `norm01` |
| `core_basics.py` | `resample`, `estimate_background`, `plane_signal`, `fit_attenuation`, `correct_attenuation`, `per_plane_gain`, `object_means`, `estimate_offset` |
| `core_destripe.py` | `haar2` / `ihaar2`, `destripe_plane`, `destripe`, `stripe_index`, `stripe_error` |
| `core_beads.py` | `find_beads`, `fit_bead` (3-D Gaussian), `sheet_profile` (waist, x0, Rayleigh length) |
| `core_deskew.py` | `deskew_shear` (objective frame), `deskew_coverslip`, `shear_to_coverslip`, `object_centroids` |
| `core_register.py` | `phase_correlation` (parabolic / upsampled DFT, iterative), `pairwise_offset`, `solve_positions`, `blend_weights`, `fuse_tiles`, `grid_nominal`, `stitch`, `apply_shift` |
| `core_psf.py` | `gaussian_sigmas`, `gaussian_psf`, `scalar_psf` (angular spectrum + index-mismatch term), `fwhm_1d`, `psf_widths`, `textbook_fwhm`, `make_psf` |
| `core_deconv.py` | `Blur` (FFT), `convolve`, `richardson_lucy`, `multiview_rl`, `scaled_error` |
| `core_denoise.py` | `anscombe`, `inverse_anscombe`, `denoise` (nlm / gaussian), `noise_sigma`, `j_invariant_loss`, `central_crop`, `calibrate` |
| `core_seg.py` | `log_seeds`, `foreground`, `segment_nuclei`, `remove_small`, `iou_matrix`, `match_scores`, `measure` |
| `core_track.py` | `detect`, `estimate_drift`, `link` (Hungarian), `find_divisions`, `track`, `assign_truth`, `score` |
| `core_expansion.py` | `post_to_pre`, `template`, `find_similarity`, `warp_pre_to_post`, `remove_similarity`, `distortion_field`, `length_error` |

## Tools `volkit/tools/` (each module registers its tools on import)
| Module | Tool ids (level) | Area |
|---|---|---|
| `common.py` | helpers: `voxel_params`, `truth`, `VOLUME_HELP` | |
| `views.py` | `orthoviews`, `depth_code` (routine) | Volume basics |
| `basics.py` | `resample_iso`, `background_3d`, `attenuation_correct` (routine) | Volume basics |
| `lightsheet.py` | `destripe` (advanced), `sheet_psf` (routine) | Light-sheet |
| `deskew.py` | `deskew` (advanced) | Light-sheet |
| `registration.py` | `register3d`, `stitch` (routine) | Registration & stitching |
| `fusion.py` | `multiview_fusion` (advanced) | Registration & stitching |
| `expansion.py` | `expansion_factor` (advanced) | Registration & stitching |
| `restoration.py` | `psf3d` (advanced), `deconvolve_rl` (routine) | Restoration |
| `denoise.py` | `denoise3d` (advanced) | Restoration |
| `segmentation.py` | `segment_nuclei`, `measure_objects` (routine) | Segmentation & tracking |
| `tracking.py` | `track_nuclei` (advanced) | Segmentation & tracking |
| `density.py` | `density_map` (routine); helpers `local_density`, `ball_offsets` | Segmentation & tracking |

## Web `volkit/web/`
| File | Contents |
|---|---|
| `app.py` | FastAPI: `/api/info`, `/api/tools`, `/api/demo/{id}` (cached), POST `/api/run/{id}`, `/api/glossary`, `/api/workflows`, `/api/docs/{name}`; `STATIC_ENDPOINTS` |
| `static/core.js`, `style.css` | Shared kit (do not edit) |
| `static/style_app.css` | Accent colours and page styles |
| `static/main.js`, `home.js`, `tools.js`, `result.js`, `plot.js`, `workflows.js`, `docs.js`, `md.js`, `static_api.js` | Router and pages (tool pages are generated from the registry) |
| `static/background.js` | A light sheet sweeping across faint nuclei (off with reduced motion) |
| `static/icon.svg` | Volume with a tilted light sheet |

## Tests `tests/`
`test_registry.py`, `test_web.py` (contracts), `test_basics.py`, `test_lightsheet.py`, `test_registration.py`,
`test_restoration.py`, `test_segmentation.py`, `test_io.py` (quantitative checks against synthetic truth).

## Data flow
file -> `io.load(kind)` (or `tool.demo()` with ground truth) -> `tool.run(data, **params)` (calls `core_*.py`)
-> `Result` -> CLI folder (JSON, PNG, CSV) / web JSON / static site JSON.
