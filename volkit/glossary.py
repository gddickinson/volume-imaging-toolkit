"""Glossary shown on the Glossary page and used for tooltips on terms (keep entries one or two sentences)."""
GLOSSARY = {
    "Light sheet": "A thin plane of illumination that excites only the in-focus slice of the sample, imaged by a "
                   "camera at right angles; gives optical sectioning with little photobleaching.",
    "Lattice light-sheet (LLSM)": "A light-sheet microscope whose sheet is a thin optical lattice; it usually scans "
                                  "the sample stage through a sheet tilted at ~31.8 deg to the coverslip.",
    "Oblique-plane microscopy (OPM)": "Light-sheet imaging through a single objective with a tilted sheet; raw "
                                      "planes are oblique and must be deskewed.",
    "Deskew": "Resampling raw stage-scan light-sheet data so the slanted planes are put back into a true 3-D grid.",
    "Stage scan": "Acquisition mode where the sample is moved through a fixed light sheet, one step per plane.",
    "Voxel": "A 3-D pixel; its size (dz, dy, dx) in micrometres is needed for every physical measurement.",
    "Anisotropy": "Different sampling or resolution along different axes; in microscopy z is usually coarser than xy.",
    "Isotropic": "Equal in every direction: cubic voxels or the same resolution along x, y and z.",
    "MIP": "Maximum-intensity projection: for each ray through the stack, the brightest voxel.",
    "Orthogonal views": "Three perpendicular views (xy, xz, yz) of a volume, as projections or single sections.",
    "Depth colour coding": "Showing the depth of structures in a 2-D projection by colour.",
    "PSF": "Point-spread function: the 3-D image of a point source; it describes the microscope's blur.",
    "OTF": "Optical transfer function: the Fourier transform of the PSF; which spatial frequencies are passed.",
    "FWHM": "Full width at half maximum of a peak; 2.355 x sigma for a Gaussian. The usual resolution measure.",
    "NA": "Numerical aperture, n sin(theta): the light-gathering angle of an objective; resolution scales with "
          "lambda / NA laterally and lambda / NA^2 axially.",
    "Refractive-index mismatch": "Imaging into a medium (e.g. water) with an objective designed for another (e.g. "
                                 "oil): causes spherical aberration and a focal shift that grow with depth.",
    "Gibson-Lanni model": "A widely used model of the aberrations caused by refractive-index and coverslip "
                          "mismatches in fluorescence microscopy.",
    "Rayleigh length": "Distance from a focused beam's waist over which its width grows by sqrt(2); sets the "
                       "usable field of a Gaussian light sheet.",
    "Beam waist": "The narrowest point of a focused beam or light sheet.",
    "Stripe artefacts": "Streaks along the illumination direction in light-sheet images, caused by absorbing or "
                        "scattering structures shadowing the sheet.",
    "Wavelet transform": "Decomposition of an image into coarse and detail bands at several scales and "
                         "orientations.",
    "Attenuation length": "Depth over which light (and so signal) drops to 1/e (37%) in a scattering or absorbing "
                          "sample.",
    "Rolling ball": "Background estimate obtained by rolling a ball under the intensity landscape (a grey-scale "
                    "morphological opening).",
    "Phase correlation": "Registration method: the normalised cross-power spectrum of two images transforms back to "
                         "a sharp peak at their relative shift.",
    "Sub-voxel": "Finer than one voxel; e.g. a registration accurate to 0.05 voxel.",
    "Stitching": "Assembling overlapping tiles into one image after finding their exact relative positions.",
    "Linear blending": "Feathering: weighting each tile by its distance to its own edge in the overlaps so no seams "
                       "show.",
    "Vignetting": "Darkening towards the edges of a camera field; makes tile seams visible.",
    "Multiview fusion": "Combining views of the same sample taken from different directions into one volume.",
    "Deconvolution": "Computational reversal of the microscope blur using the PSF.",
    "Richardson-Lucy": "Iterative maximum-likelihood deconvolution for Poisson (photon-counting) noise.",
    "Semi-convergence": "Error first falls then rises with more iterations of an iterative restoration, as noise "
                        "starts to be fitted.",
    "Poisson noise": "Shot noise from counting photons: the variance equals the mean.",
    "Anscombe transform": "2 sqrt(x + 3/8): makes Poisson noise approximately Gaussian with unit variance.",
    "Non-local means": "Denoising that averages voxels whose surrounding patches look alike, wherever they are.",
    "J-invariance": "Property of a denoiser that does not use a voxel's own value to predict it; allows "
                    "self-supervised tuning (Noise2Self).",
    "PSNR": "Peak signal-to-noise ratio in dB: 20 log10(range / RMS error); higher is better.",
    "NRMSE": "Root-mean-square error divided by the range of the reference.",
    "LoG": "Laplacian of Gaussian: a filter that responds strongly to round bright spots of a chosen size.",
    "Watershed": "Segmentation that floods a landscape from markers; regions meet at ridges, splitting touching "
                 "objects.",
    "Distance transform": "Each foreground voxel's distance to the nearest background voxel; peaks at object "
                          "centres.",
    "Otsu threshold": "Automatic threshold that best separates the intensity histogram into two classes.",
    "IoU": "Intersection over union of two regions; 1 = identical, 0 = no overlap.",
    "Dice coefficient": "2|A and B| / (|A| + |B|): overlap of two segmentations, 0 to 1.",
    "F1 score": "Harmonic mean of precision and recall.",
    "Sphericity": "pi^(1/3) (6V)^(2/3) / A: 1 for a sphere, lower for elongated or irregular shapes.",
    "Marching cubes": "Algorithm that builds a triangle mesh of an iso-surface in a 3-D image (used for surface "
                      "area).",
    "Hungarian algorithm": "Optimal one-to-one assignment minimising total cost; used to link detections between "
                           "frames.",
    "Lineage": "The family tree of cells: which cell divided into which daughters, and when.",
    "Drift": "Common motion of the whole sample or stage between time points.",
    "Expansion microscopy (ExM)": "Physically enlarging a fixed sample in a swellable hydrogel so a conventional "
                                  "microscope resolves finer detail.",
    "Expansion factor": "Post-expansion size divided by pre-expansion size of the same structure.",
    "Similarity transform": "Translation, rotation and uniform scaling (no shear or bending).",
    "Ground truth": "The known correct answer for synthetic data, used to measure how well a method works.",
    "MAD": "Median absolute deviation: a noise estimate that ignores outliers (x 1.4826 ~ standard deviation).",
}
