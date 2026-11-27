# Usage guide

## Three ways to run a tool

1. **Web app**: `python run_web.py`, open http://127.0.0.1:8272, pick a tool, read its help, hover the **?** next
   to any parameter, upload a file (or keep the demo data) and press **Run**. Tables download as CSV.
2. **Command line**: `python -m volkit list`, `python -m volkit help TOOL`,
   `python -m volkit run TOOL my_file.tif -p name=value -o results/`.
3. **Python**:
   ```python
   from volkit import registry, io
   data = io.load_path("volume", "my_stack.tif")
   res = registry.get("segment_nuclei").execute(data, {"dz": 2.0, "dxy": 0.35})
   res.save("results/")      # result.json + PNGs + CSVs
   ```

Without a file, every tool runs on its synthetic demo data and reports accuracy against the known answer: do this
first to see what a good result looks like.

## Input files

| kind | what to save | notes |
|---|---|---|
| `volume` | one multi-page TIFF, pages = z planes, one channel | Fiji: *Image > Hyperstacks > Reduce dimensionality* to one channel / time point, then *Save As > Tiff* |
| `hyperstack` | 4-D TIFF (n, z, y, x) | Fiji hyperstack with frames (time points, tiles or views as "frames"). A 5-D TZCYX file keeps channel 0 |
| `labels` | integer TIFF (z, y, x), 0 = background | output of `segment_nuclei`, Cellpose, StarDist, Ilastik ... |
| `stack` | 2-page TIFF | `expansion_factor`: page 1 before, page 2 after expansion, same size and pixel size |

The TIFF's own calibration is **not** read: enter the voxel size (`dz`, `dxy`) for every tool. A wrong `dz` is the
most common cause of squashed shapes, wrong volumes and failed seeds. Uploads are limited to 200 MB; the tools load
everything into memory, so crop or bin very large stacks first.

## Parameters that matter most

| tool | parameter | why it matters |
|---|---|---|
| all 3-D tools | `dz`, `dxy` | physical units, aspect ratio, anisotropic filters |
| `segment_nuclei` | `radius_um`, `threshold_scale` | seed scale (over/under-splitting) and boundary position (volumes) |
| `background_3d` | `radius_um` | must exceed the objects you keep (1.5-2 x their radius) |
| `destripe` | `levels`, `sigma` | wider stripes need more levels; larger sigma removes more, including real structure |
| `deskew` | `angle`, `ds`, `dx` | from the acquisition metadata; wrong values shear the volume |
| `deconvolve_rl` | optics, `iterations` | a wrong PSF limits the result; too many iterations amplify noise |
| `denoise3d` | `offset`, `gain` | the Anscombe transform needs photon units |
| `track_nuclei` | `max_dist`, `div_dist` | must exceed the per-frame motion but stay below the nucleus spacing |
| `density_map` | `radius_um` | 2-3 nucleus spacings: smaller is noisier, larger blurs patterns |

## Worked example 1: light-sheet stack to nuclei (command line)
```bash
python -m volkit run destripe embryo.tif -p levels=4 -p sigma=1 -o out/destripe          # check the filter
python -m volkit run segment_nuclei embryo.tif -p dz=2 -p dxy=0.4 -p radius_um=3.5 -o out/seg
python -m volkit run measure_objects labels.tif -p dz=2 -p dxy=0.4 -o out/measure        # labels from any tool
```
The CLI writes result images and tables, not processed volumes; to chain steps on the volume itself, use Python
(example 2).

## Worked example 2: the same chain in Python
```python
import tifffile
from volkit import io
from volkit.core_destripe import destripe
from volkit.core_basics import estimate_background, plane_signal, fit_attenuation, correct_attenuation
from volkit.core_seg import segment_nuclei, measure

vox = (2.0, 0.4, 0.4)                                    # dz, dy, dx in um
v = io.load_path("volume", "embryo.tif")
v = destripe(v, levels=4, sigma=1.0)                     # stripes along x
v = v - estimate_background(v, vox, radius_um=8)
sig, frac, off = plane_signal(v)
L, _, _ = fit_attenuation(sig, frac, vox[0])
v, _ = correct_attenuation(v, vox[0], L, off)
labels, seeds = segment_nuclei(v, vox, radius_um=3.5)
tifffile.imwrite("labels.tif", labels)
rows = measure(labels, vox)                              # list of dicts: volume, area, sphericity, centroid ...
```

## Worked example 3: lattice light-sheet deskew and deconvolution
```python
from volkit.core_deskew import deskew_shear
from volkit.core_psf import make_psf, FWHM
from volkit.core_deconv import richardson_lucy
from volkit.core_basics import estimate_offset

raw = io.load_path("volume", "cell_llsm.tif")             # (scan step, y, u)
vol, vox = deskew_shear(raw, dx=0.104, ds=0.4, angle=31.8) # objective frame, planes ds*sin(angle) apart
psf = make_psf("scalar", (31, 41, 41), vox, na=1.1, wl_um=0.52, n=1.33, mode="light-sheet", sheet_um=0.6 / FWHM)
est, _ = richardson_lucy(vol, psf, n_iter=15, background=estimate_offset(vol))
```
`psf3d` is an approximation (scalar, Gaussian sheet). If you have bead images, measure the PSF with `sheet_psf`
and check that the model's widths agree before trusting deconvolved detail.

## Worked example 4: tracking a time-lapse
```bash
python -m volkit run track_nuclei timelapse_TZYX.tif -p dz=1.5 -p dxy=0.5 -p radius_um=3 -p max_dist=4 -o out/track
```
`out/track/` contains the lineage table as CSV (track, parent, start, end, first position) and the lineage plot
data in `result.json`.

## Reading the results
- **Metrics** (tiles at the top) carry a tooltip that says exactly what was measured.
- On demo data, metrics compare with the ground truth; on your data those rows are absent.
- Notes at the bottom of each result give the main way the method can mislead.
