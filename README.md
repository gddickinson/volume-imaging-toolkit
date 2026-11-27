# Light-Sheet & Volume Imaging Toolkit

`volkit` is a Python toolkit for 3-D microscopy: light-sheet (including lattice light-sheet and oblique-plane),
confocal and other volume imaging. It covers the steps between a raw stack and a measurement: viewing and
resampling anisotropic volumes, removing light-sheet stripes, deskewing stage-scan data, measuring the PSF and sheet
thickness from beads, registering, stitching and fusing views, deconvolving and denoising, and segmenting,
measuring and tracking nuclei. There are 19 tools (12 routine, 7 advanced). Each one runs on synthetic data with a
known answer and reports how close it gets. You can use the tools from a local web app, the command line or Python.

![Home page](docs/img/home.png)

## Who it is for
- **Lab tasks:** first look at a stack; cleaning up single-sided light-sheet data; processing lattice light-sheet
  acquisitions; stitching tiled embryos; measuring nuclei; tracking cells and building lineages in time-lapses;
  bead-based QC of a microscope; validating an expansion-microscopy protocol.
- **Job roles:** light-sheet imaging scientist, imaging core manager, developmental biology image analyst,
  scientific software engineer (imaging).

## Tools
| id | area | level | what it does |
|---|---|---|---|
| `orthoviews` | Volume basics | routine | MIPs / sections in xy, xz, yz at true proportions |
| `depth_code` | Volume basics | routine | Depth colour-coded projection |
| `resample_iso` | Volume basics | routine | Anisotropic stack to cubic voxels (nearest / linear / cubic) |
| `background_3d` | Volume basics | routine | 3-D rolling-ball-like or percentile background subtraction |
| `attenuation_correct` | Volume basics | routine | Fit exp(-z/L) signal loss with depth and undo it |
| `destripe` | Light-sheet | advanced | Wavelet-FFT stripe removal (after Muench et al. 2009) |
| `sheet_psf` | Light-sheet | routine | Bead FWHM in x, y, z; sheet waist and Rayleigh length |
| `deskew` | Light-sheet | advanced | Stage-scan / oblique-plane data to objective or coverslip coordinates |
| `register3d` | Registration & stitching | routine | 3-D phase correlation with sub-voxel refinement |
| `stitch` | Registration & stitching | routine | Tile registration, global positions, linear blending |
| `multiview_fusion` | Registration & stitching | advanced | Two opposing views: weighted average or joint Richardson-Lucy |
| `expansion_factor` | Registration & stitching | advanced | ExM expansion factor, rotation and distortion from pre/post images |
| `psf3d` | Restoration | advanced | Gaussian or scalar (index-mismatch) PSF for widefield, confocal, light-sheet |
| `deconvolve_rl` | Restoration | routine | 3-D Richardson-Lucy deconvolution |
| `denoise3d` | Restoration | advanced | 3-D non-local means with J-invariant (Noise2Self) calibration |
| `segment_nuclei` | Segmentation & tracking | routine | LoG seeds + marker watershed, scored by F1 / Dice |
| `measure_objects` | Segmentation & tracking | routine | Volume, surface, sphericity, centroid, principal axes |
| `track_nuclei` | Segmentation & tracking | advanced | Drift-corrected Hungarian linking, division detection, lineage |
| `density_map` | Segmentation & tracking | routine | Edge-corrected local cell density in embryos / organoids |

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # numpy, scipy, scikit-image, pandas, tifffile, Pillow, FastAPI
python -m volkit list                    # all tools by area
python -m volkit run segment_nuclei      # runs on the synthetic demo; results in results/segment_nuclei/
```

## Run the web app

```bash
./start.sh                    # starts http://127.0.0.1:8272 in the background and opens it
./stop.sh                     # stops it
./app.sh status               # also: ./app.sh start | stop | restart  [--port N] [--open]
```

On a Mac you can also double-click **Start.command** / **Stop.command** in Finder (they run the same
commands in a Terminal window). The first start uses `$PYTHON`, `./.venv` or `python3` if it has the packages in `requirements-web.txt`;
otherwise it creates `./.venv` and installs them (about a minute). The server runs in the background (log:
`.run/web.log`); `./stop.sh` also stops one the Project Hub started from this folder. In a terminal or on Windows:
`pip install -r requirements-web.txt` then `python run_web.py` (Ctrl-C stops it).
Pick a tool, read its help, hover a **?** for what a parameter does, upload a TIFF (or keep the demo data) and
press **Run**. Images, plots and tables appear on the page; tables download as CSV.

![Deskew tool page](docs/img/tool_deskew.png)

## Command line
```bash
python -m volkit help deskew                                   # help, parameters with ranges, references
python -m volkit run deskew raw_llsm.tif -p dx=0.104 -p ds=0.4 -p angle=31.8 -o out/
python -m volkit run segment_nuclei stack.tif -p dz=2 -p dxy=0.35 -p radius_um=4
```
Each run writes `result.json`, one PNG per image and one CSV per table.

## Python API
```python
from volkit import registry, io
vol = io.load_path("volume", "stack.tif")                      # (z, y, x) float32
res = registry.get("segment_nuclei").execute(vol, {"dz": 2.0, "dxy": 0.35, "radius_um": 4})
res.save("results/")

from volkit.core_seg import segment_nuclei, measure            # or call the work functions directly
labels, seeds = segment_nuclei(vol, (2.0, 0.35, 0.35), radius_um=4)
rows = measure(labels, (2.0, 0.35, 0.35))
```

## Static demo site
`python scripts/build_static.py --out site` exports every page and every tool's demo result as JSON, so the site
works without a server (GitHub Pages). It shows the real outputs on synthetic data; to use your own files or
change parameters, run the web app.

## Input formats
| kind | file | used by |
|---|---|---|
| `volume` | multi-page TIFF (z, y, x), one channel; voxel size given as parameters | most tools |
| `hyperstack` | 4-D TIFF (n, z, y, x): time points, tiles or views (ImageJ hyperstack with frames) | `register3d`, `stitch`, `multiview_fusion`, `track_nuclei` |
| `labels` | TIFF of integer labels (0 = background) | `measure_objects` |
| `stack` | 2-page TIFF (pre, post expansion), same size and pixel size | `expansion_factor` |
| none | parameters only | `psf3d` |

Details and worked examples: [docs/usage_guide.md](docs/usage_guide.md).

## Validation summary
Measured by running each tool on its demo data (default parameters); details in [docs/methods.md](docs/methods.md).

| tool | check against ground truth | measured |
|---|---|---|
| `resample_iso` | NRMSE vs isotropic render (linear / nearest) | 0.021 / 0.043 |
| `background_3d` | RMS background error / mean background | 3.3% |
| `attenuation_correct` | attenuation length (true 30 um); nucleus brightness CV | 33.4 um (+11%); CV 0.39 -> 0.10 |
| `destripe` | residual stripe contrast vs stripe-free truth | 7.4% -> 3.1% |
| `sheet_psf` | sheet waist, Rayleigh length error | 0.1%, 0.4% |
| `deskew` | centroid RMS error (12 / 12 spheres found) | 0.005 um |
| `register3d` | shift error at 120 photons (integer / parabolic / upsampled) | 0.72 / 0.41 / 0.05 voxel |
| `stitch` | max tile position error (nominal grid: 3 voxels) | 0 voxels |
| `multiview_fusion` | NRMSE: weighted average / RL one view / joint RL | 0.055 / 0.053 / 0.038 |
| `expansion_factor` | factor error; distortion RMS (true 0.058 um); vector r | 0.34%; 0.059 um; 0.82 |
| `psf3d` | scalar widefield FWHM vs textbook (NA 1.0, 520 nm) | 0.266 vs 0.265 um; 1.00 vs 1.01 um |
| `deconvolve_rl` | bead axial FWHM raw -> RL; NRMSE | 1.59 -> 0.66 um; 0.0166 -> 0.0113 |
| `denoise3d` | calibrated = oracle strength; PSNR | yes; 16.9 -> 29.0 dB |
| `segment_nuclei` | object F1 at IoU 0.5; voxel Dice (50 crowded nuclei) | 0.97; 0.92 |
| `measure_objects` | volume error; sphericity error | 0.1%; 0.009 |
| `track_nuclei` | link precision / recall; divisions | 0.96 / 0.92; 3 of 3 (1 false call) |
| `density_map` | correlation with true density; median error (no edge correction) | 0.54; 18% (38%) |

These are results on clean synthetic data built to match each method's assumptions; real data will do worse.

![Segmentation result](docs/img/tool_segment_nuclei.png)

## Testing
```bash
pip install -r requirements-dev.txt
python -m pytest -q          # 118 tests, ~40 s: contracts + quantitative checks per area
python -m ruff check .
python scripts/screenshots.py --static "" tools tool/deskew   # browser smoke test (Playwright)
```

## Project layout
```
volkit/            registry, results, render, io, cli, glossary, workflows
volkit/synth*.py   synthetic data with ground truth
volkit/core_*.py   the algorithms (pure functions)
volkit/tools/      tool definitions (help, parameters, demos, results)
volkit/web/        FastAPI app + static front end
scripts/           static-site build, screenshots
tests/             contract and quantitative tests
docs/              usage guide, methods, screenshots
```
See [INTERFACE.md](INTERFACE.md) for a module-by-module map.

## Credits
Built by George Dickinson with Claude Code (Anthropic). The methods are the published work of others: Muench et al.
(stripe filter), Guizar-Sicairos et al. (sub-pixel registration), Preibisch et al. (stitching, multiview
deconvolution), Richardson and Lucy (deconvolution), Gibson and Lanni, Hell et al. and Zhang et al. (PSF models),
Buades et al. (non-local means), Batson and Royer (J-invariance), Makitalo and Foi (inverse Anscombe), Chen,
Tillberg and Boyden (expansion microscopy). Full references are in each tool's help and in docs/methods.md.

## Licence
MIT (see LICENSE).
