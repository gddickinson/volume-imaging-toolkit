"""Worked workflows: which tools to chain for a common task, and why (shown on the Workflows page).

Each workflow: id, title, goal (one sentence), roles (job titles that do this work), steps [{tool, why}].
Every `tool` must be a registered tool id (checked by tests/test_registry.py).
"""
WORKFLOWS = [
    {"id": "lightsheet-to-nuclei", "title": "Raw light-sheet stack to segmented nuclei",
     "goal": "Clean up a single-sided light-sheet stack of a nuclear stain and measure every nucleus.",
     "roles": ["Light-sheet imaging scientist", "Developmental biology image analyst", "Imaging core manager"],
     "steps": [
         {"tool": "orthoviews", "why": "Look first: check z range, stripes, dimming with depth and the voxel aspect."},
         {"tool": "destripe", "why": "Remove illumination shadows before they become false boundaries."},
         {"tool": "background_3d", "why": "Subtract uneven out-of-focus haze so one threshold fits the whole stack."},
         {"tool": "attenuation_correct", "why": "Even out brightness with depth so deep nuclei are not missed."},
         {"tool": "segment_nuclei", "why": "Label every nucleus (LoG seeds + watershed), checking F1 on the demo."},
         {"tool": "measure_objects", "why": "Volume, sphericity and centroids of each nucleus in micrometres."}]},
    {"id": "llsm-deskew-deconvolve", "title": "Lattice light-sheet: deskew and deconvolve",
     "goal": "Turn a raw stage-scan lattice light-sheet acquisition into a sharp volume in coverslip coordinates.",
     "roles": ["Light-sheet imaging scientist", "Scientific software engineer (imaging)", "Imaging core manager"],
     "steps": [
         {"tool": "denoise3d", "why": "Optional for very low light: J-invariant NLM on the raw planes, where the "
                                     "noise is still independent between voxels."},
         {"tool": "deskew", "why": "Undo the shear of the tilted planes (objective frame for deconvolution, or "
                                   "coverslip frame for viewing)."},
         {"tool": "psf3d", "why": "Model the detection x sheet PSF for the objective, wavelength and sheet."},
         {"tool": "deconvolve_rl", "why": "Richardson-Lucy with that PSF; watch the error curve to pick iterations."},
         {"tool": "orthoviews", "why": "Check the result in xz/yz: beads and membranes should be round and thin."}]},
    {"id": "tiled-to-stitched", "title": "Tiled acquisition to one stitched volume",
     "goal": "Assemble a grid of overlapping 3-D tiles of a large embryo or tissue into one volume.",
     "roles": ["Imaging core manager", "Light-sheet imaging scientist", "Scientific software engineer (imaging)"],
     "steps": [
         {"tool": "register3d", "why": "Understand phase correlation and its sub-voxel accuracy on one tile pair."},
         {"tool": "stitch", "why": "Register all neighbours, solve global positions, fuse with linear blending."},
         {"tool": "multiview_fusion", "why": "If the sample was also imaged from the opposite side, fuse the two "
                                            "views (weighted average or joint deconvolution)."},
         {"tool": "depth_code", "why": "One-picture overview of the stitched volume for a figure or a QC report."}]},
    {"id": "4d-tracking-lineage", "title": "4-D cell tracking and lineage",
     "goal": "Follow nuclei through a developmental time-lapse, find divisions and build a lineage table.",
     "roles": ["Developmental biology image analyst", "Light-sheet imaging scientist"],
     "steps": [
         {"tool": "register3d", "why": "Measure and remove sample drift between time points if it is large."},
         {"tool": "denoise3d", "why": "Gentle live imaging is noisy: denoise with a self-calibrated strength."},
         {"tool": "segment_nuclei", "why": "Tune the nucleus radius and threshold on one frame first."},
         {"tool": "track_nuclei", "why": "Link nuclei over time with drift correction and division detection."},
         {"tool": "density_map", "why": "Map cell density per time point to follow tissue compaction."}]},
    {"id": "bead-resolution", "title": "Measuring system resolution with beads",
     "goal": "Characterise a light-sheet or confocal system: PSF widths, sheet thickness and usable field of view.",
     "roles": ["Imaging core manager", "Light-sheet imaging scientist"],
     "steps": [
         {"tool": "sheet_psf", "why": "Fit every bead: FWHM in x, y, z and the sheet waist and Rayleigh length."},
         {"tool": "psf3d", "why": "Compare with theory for the objective: a much wider measured PSF means "
                                 "aberrations or misalignment."},
         {"tool": "deconvolve_rl", "why": "Use the matched PSF settings to restore sample data."}]},
    {"id": "expansion-validation", "title": "Validating an expansion microscopy protocol",
     "goal": "Measure the real expansion factor and distortion of a gel from pre/post images of the same cell.",
     "roles": ["Light-sheet imaging scientist", "Imaging core manager", "Developmental biology image analyst"],
     "steps": [
         {"tool": "expansion_factor", "why": "Similarity fit (factor, rotation) and block-matched distortion with "
                                            "the measurement-error-vs-length curve."},
         {"tool": "resample_iso", "why": "Post-expansion stacks are often anisotropic; make them isotropic before "
                                        "3-D measurements."},
         {"tool": "measure_objects", "why": "Measure structures, then divide lengths by the measured factor."}]},
]
