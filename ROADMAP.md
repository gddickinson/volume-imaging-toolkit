# Light-Sheet & Volume Imaging Toolkit: Roadmap

## Done
- [x] Tool registry, CLI, web app (tool pages with tooltips and help), static demo site, tests
- [x] 19 tools in 5 areas (12 routine, 7 advanced), each with a synthetic demo scored against ground truth
- [x] Input kinds `hyperstack` (n, z, y, x) and `labels`; 6 workflows; 56 glossary terms
- [x] Quantitative tests per area; README, usage guide, methods with measured validation
- [x] Light-sheet background animation and icon

## Next
- [ ] Read voxel size from OME-TIFF / ImageJ metadata instead of asking for it
- [ ] Destripe: optional Daubechies wavelet (when PyWavelets is installed) and a test on partial shadows
- [ ] Stitching: sub-voxel fusion, flat-field correction before blending, larger grids with loop closure
- [ ] Multiview fusion: orthogonal (diSPIM) geometry with rotated PSFs; spatially varying PSF
- [ ] Tracking: gap closing (missed detections over one frame) and merge/split handling
- [ ] Chunked processing for volumes larger than memory (dask/zarr as an optional extra)

## Ideas
- [ ] Interactive page: live light-sheet simulator (sheet thickness vs field of view, Gaussian vs Bessel/lattice)
- [ ] Deep-learning segmentation (Cellpose / StarDist) as optional imports with the same scoring
- [ ] Vector (high-NA) PSF model; measured-PSF import for deconvolution
- [ ] Organoid lumen detection and radial cell-density profiles
