# Methods and validation

For each tool: the algorithm, its assumptions, and how it was checked on synthetic data with known ground truth.
All numbers below were measured by running the tool's demo with default parameters (2026-11-27); the tests in
`tests/` assert looser bounds on the same quantities. Synthetic data are seeded, so the numbers are reproducible.
They are results on data built to match each method's assumptions, so treat them as upper bounds for real data.

## Volume basics

### orthoviews
Maximum, mean or middle-slice projections along each axis, laid out as xy / xz / yz with the axial views stretched
by dz/dx (linear interpolation). No validation beyond display; the demo shows 32 nuclei at aspect 2.5.
Ref: Wallace, Schaefer & Swedlow (2001) BioTechniques 31:1076.

### depth_code
z* = argmax_z I (after optional lateral Gaussian smoothing), colour = colour map(z*), brightness = max intensity.
**Validation:** depth read at each true nucleus centre vs true centre depth: median error 0.72 um (dz = 1 um), 66%
within one plane. Errors come from nuclei hidden under brighter ones and from noise. Ref: Schindelin et al. (2012).

### resample_iso
Output voxel i reads input index i v_out / v_in (first voxels aligned), B-spline of order 0, 1 or 3
(`scipy.ndimage.affine_transform`). **Validation:** 14 blurred noisy spheres sampled at 2.0 x 0.4 x 0.4 um vs the
same spheres rendered on a 0.4 um grid: NRMSE 0.043 (nearest), 0.021 (linear), 0.022 (cubic).
Ref: Unser (1999) IEEE Signal Process Mag 16:22.

### background_3d
Bin to ~1.6 um voxels; grey opening with an ellipsoidal ball of radius R (rolling-ball-like) or a 10th-percentile
filter; Gaussian smoothing (sigma R/2); linear interpolation back. **Assumes** objects smaller than the ball and a
background smoother than R. **Validation:** haze of broad Gaussian blobs + gradient under 28 nuclei: RMS background
error 3.3% of the mean background, bias outside nuclei -0.5%; correlation with the noise-free signal 0.74 -> 0.92.
Refs: Sternberg (1983) Computer 16:22; Soille (2003).

### attenuation_correct
Per plane: S(z) = 99.5th percentile - offset (2nd percentile of the stack). Weighted least squares on planes with
objects: log S = log I0 - z / L. Correction (I - offset) x min(exp(z/L), max_gain); or per-plane normalisation.
**Assumes** object density does not change with depth and exponential loss. **Validation:** L = 30 um demo:
estimated 33.4 um (+11%; partial nuclei in the end planes bias the percentile); spread of nucleus brightness
(CV) 0.39 -> 0.10 (true nuclei vary by ~10%). Ref: Kervrann, Legland & Pardini (2004) J Microsc 214:297.

## Light-sheet

### destripe
Per plane: L-level orthonormal Haar transform (own numpy implementation); in each level's horizontal-detail band
(differences along y), FFT along x and multiply by 1 - exp(-k_x^2 / 2 sigma^2); inverse. Optional log domain for
multiplicative shadows. **Simplification:** Haar instead of the Daubechies wavelets of Muench et al.
**Validation:** dense textured tissue with 26 nuclei and 14 shadows (up to 45% dimming, ~40% starting part-way
across the field). Residual stripe contrast (RMS of the log ratio of row means to the stripe-free truth, trend
removed) 7.4% -> 3.1% (58% removed); stripe index 0.058 -> 0.019 (truth 0.016). Whole-image NRMSE rises 0.029 ->
0.065 because the filter also removes some real row-mean structure. **Known failure:** sparse bright objects on a
dark background: removing the k_x = 0 detail component then distorts objects (measured during development: worse
than doing nothing at every setting). Refs: Muench et al. (2009) Opt Express 17:8567; Huisken & Stainier (2007).

### sheet_psf
Peaks above 6 robust SDs; least-squares 3-D Gaussian with offset in a 3.2 x 1.2 x 1.2 um box; FWHM = 2.355 sigma;
fits with R^2 < 0.8 dropped. Gaussian-beam profile w(x) = w0 sqrt(1 + ((x - x0)/xR)^2) fitted to axial sigmas.
**Validation:** 36 beads (34 fitted), lateral sigma 0.11 um, sheet waist 0.45 um, xR 6 um: lateral FWHM 0.260 um
(true 0.259), waist error 0.1%, Rayleigh length error 0.4%, per-bead axial FWHM median error 0.5%.
Refs: Huisken et al. (2004) Science 305:1007; Cole, Jinadasa & Brown (2011) Nat Protoc 6:1929.

### deskew
Raw voxel (k, y, u) is at X = k ds + u dx cos(a), Z = u dx sin(a). Objective frame: shear by k ds cos(a)/dx pixels,
plane spacing ds sin(a). Coverslip frame: one linear interpolation from the output grid back to raw indices
(u = Z/(dx sin a), k = (X - Z/tan a)/ds). **Validation:** 12 spheres rendered analytically at the raw sample
positions (a = 31.8 deg, ds = 0.4 um, dx = 0.2 um): all 12 recovered, centroid RMS error 0.005 um (coverslip
frame) and 0.005 um (objective frame converted back). The demo has no sheet PSF tilt, so this tests geometry only.
Refs: Chen et al. (2014) Science 346:1257998; Dunsby (2008) Opt Express 16:20306; Bouchard et al. (2015).

## Registration & stitching

### register3d
Mean-subtracted volumes, Tukey edge window (1/8 per side), normalised cross-power spectrum -> integer peak;
refinement by 3-point parabola per axis or by an upsampled matrix-multiply DFT of the plain cross-power spectrum
(Guizar-Sicairos et al. 2008); then up to 2 iterations of shift-back-and-remeasure, which removes the bias toward
zero that a fixed window causes (found during development: ~0.3 voxel without it). **Validation:** 40 nuclei,
second volume rendered analytically shifted by (1.3, -4.6, 7.25) voxels: error < 0.05 voxel at 120 photons.
Error vs brightness (integer / parabolic / upsampled, voxels): 15 photons 1.42 / 0.71 / 0.36; 40 photons
0.72 / 0.30 / 0.07; 400 photons 0.72 / 0.12 / 0.00. At 5 photons all methods fail (error ~15 voxels).
Refs: Kuglin & Hines (1975); Guizar-Sicairos, Thurman & Fienup (2008) Opt Lett 33:156.

### stitch
For each right/down neighbour pair, the nominal overlap is registered (phase correlation, sub-voxel); weighted
least squares for global positions (tile 0 fixed; peak height as weight; nominal fallback if peak < 0.02); fusion at
rounded positions with linear (distance-to-edge) weights, averaging or max. **Validation:** 2 x 2 tiles, 25%
overlap, jitter up to 3 px laterally / 1 plane axially, 35% vignetting and per-tile gains 0.7-1.0: all positions
exact after rounding (nominal grid: off by up to 3 voxels). Whole-volume NRMSE vs truth 0.102 (linear), 0.102
(average), 0.103 (max): blending changes only the overlaps and cannot fix vignetting/gain, so the modes barely
differ on this metric. Refs: Preibisch, Saalfeld & Tomancak (2009) Bioinformatics 25:1463.

### multiview_fusion
Attenuation length from the slope of log(A/B) along x, using sums over an Otsu object mask (so the same objects are
compared). Weighted average of attenuation-corrected views (weights a_v or local LoG variance). Joint RL with
forward model y_v = a_v (K * x): x <- x sum_v K^T(a_v y_v / (a_v K x)) / sum_v K^T a_v, reflect-padded.
**Assumes** registered views, one space-invariant PSF, exponential attenuation. **Validation:** 60 objects, L = 25
um, Gaussian PSF (1.4 / 0.35 um), 200 photons: L estimated 25.5 um; NRMSE vs object: single corrected view 0.070,
weighted average 0.055, RL of one view 0.053, joint RL 0.038 (15 iterations). Padding mattered: without it the
z wrap-around made joint RL no better than averaging. Refs: Preibisch et al. (2008) Proc SPIE 6914; Preibisch et al.
(2014) Nat Methods 11:645; Wu et al. (2013) Nat Biotechnol 31:1032.

### expansion_factor
Grid over factor (0.1 steps) and rotation (3 deg steps): post image low-passed (sigma 0.45 f), resampled into the
pre frame and located by `match_template`; Nelder-Mead refinement of (f, angle, shift) on NCC. Distortion: pre image
warped into the post frame (cubic), 64-px post blocks (smoothed by 0.8 f px) registered by plain normalised
cross-correlation with upsampled refinement; vectors (divided by f) minus their own best-fit similarity; outliers
beyond 3 MAD removed. Length error |L_post / f - L_pre| for all block pairs. **Validation:** filament network, true
f = 4.1, rotation 12 deg, distortion 2% of field (true RMS 0.058 um after removing a similarity): f = 4.114 (0.34%),
rotation 12.35 deg (the distortion field itself contains some rotation), RMS distortion 0.059 um, correlation of
estimated with true vectors 0.82. With zero distortion (3 seeds) the reported RMS distortion is 0.014-0.018 um (the
noise floor) and f is within 0.4%. Refs: Chen, Tillberg & Boyden (2015) Science 347:543; Chozinski et al. (2016) Nat
Methods 13:485; Lewis (1995) Vision Interface.

## Restoration

### psf3d
Scalar angular-spectrum model: pupil disc radius NA/lambda, field at z = IFFT2[P exp(i 2 pi z sqrt((ns/lambda)^2 -
k^2)) exp(i Psi)], Psi = 2 pi d/lambda (sqrt(ns^2 - (lambda k)^2) - sqrt(ni^2 - (lambda k)^2)) (depth term of the
Gibson-Lanni OPD, as in Hell et al. 1993), computed on a lateral grid fine enough for Nyquist and binned.
Confocal = PSF^2; light-sheet = PSF x Gaussian sheet. Gaussian model: sigma_xy = 0.21 lambda/NA,
sigma_z = 0.66 lambda n / NA^2 (Zhang et al. 2007). **Simplifications:** scalar, no apodisation, no coverslip
terms, infinitely small pinhole with equal wavelengths, Gaussian sheet. **Validation:** NA 1.0 water, 520 nm
widefield: lateral FWHM 0.266 um vs textbook 0.51 lambda/NA = 0.265 um; axial 1.00 um vs 0.88 lambda/(n -
sqrt(n^2 - NA^2)) = 1.01 um. Tests also pass for NA 0.8 and NA 1.4 oil (within 10%). Refs: Gibson & Lanni (1991)
JOSA A 8:1601; Hell et al. (1993) J Microsc 169:391; Zhang, Zerubia & Olivo-Marin (2007) Appl Opt 46:1819.

### deconvolve_rl
Richardson-Lucy, x <- x H^T(y / Hx), FFT convolution on a reflect-padded volume, background = histogram mode below
the median. **Validation:** 4 membrane shells + 30 point beads blurred with the scalar light-sheet PSF (NA 0.8,
2 um sheet), 250 photons: NRMSE 0.0166 -> 0.0113 after 30 iterations (best at 29); median bead FWHM axial 1.59 ->
0.66 um, lateral 0.53 -> 0.21 um. The demo uses the same PSF model for blurring and deconvolution (the best case).
Refs: Richardson (1972) JOSA 62:55; Lucy (1974) Astron J 79:745; Sage et al. (2017) Methods 115:28.

### denoise3d
Anscombe transform; 3-D non-local means (skimage, 3x3x3 patches, search distance 2, h in noise SDs estimated from
neighbour differences) or Gaussian; strength chosen by the J-invariant loss (stride-2 mask grid, two cosets,
masked voxels filled by their 6-neighbour mean) on a central 12 x 56 x 56 crop; unbiased inverse Anscombe.
**Validation:** 22 nuclei at 20 photons peak, 2 background: calibrated strength equals the oracle (true-error)
minimum for both methods; PSNR 16.9 -> 29.0 dB (NLM) and 30.0 dB (Gaussian); mean bias -0.7%.
Refs: Buades, Coll & Morel (2005) CVPR; Batson & Royer (2019) ICML; Makitalo & Foi (2011) IEEE TIP 20:2697.

## Segmentation & tracking

### segment_nuclei
Gaussian 0.5 um, Otsu foreground; scale-normalised LoG seeds (sigma = r/sqrt(3) per axis in voxels, separation r);
marker watershed on the inverted anisotropic distance transform (or inverted intensity); small objects removed.
**Validation:** 50 crowded nuclei (radius 3-4.5 um, centres >= 6 um apart), anisotropic blur, Poisson noise:
47 found, object F1 0.97 at IoU >= 0.5, mean matched IoU 0.81, voxel Dice 0.92. Threshold factor sweep: F1 0.90
(x0.6) to 0.97 (x1.0-1.2) to 0.88 (x1.5). Refs: Lindeberg (1998) IJCV 30:79; Beucher & Meyer (1993); Lin et al.
(2003) Cytometry A 56:23.

### measure_objects
Volume = voxel count x voxel volume; area = marching-cubes mesh of the mask smoothed by a 1-voxel Gaussian (the raw
binary mask overestimated area by ~10% in development tests); sphericity pi^(1/3)(6V)^(2/3)/A; semi-axes sqrt(5
lambda) from the coordinate covariance plus voxel^2/12. **Validation:** 11 ellipsoids (semi-axes 1.8-5.5 um) on a
0.5 x 0.25 x 0.25 um grid: median volume error 0.1%, median sphericity error 0.009 (truth from Thomsen's
area formula, itself ~1%), max centroid error 0.02 um. Refs: Wadell (1935) J Geol 43:250; Lorensen & Cline (1987).

### track_nuclei
Per frame: segmentation -> centroids, volumes. Drift = median displacement of mutual nearest neighbours (3
iterations). Hungarian linking with a distance gate. Divisions: an unlinked detection within the division distance
of a linked mother whose two candidates' midpoint lies near the mother's predicted position and whose volumes sum to
0.5-1.8 x the mother's. **Validation:** 12 nuclei, 8 frames, drift (0, 0.6, -0.8) um/frame + random walk, 3
divisions: detection recall 1.0, drift estimated (0.01, 0.62, -0.73), link precision 0.96, recall 0.92, divisions
3/3 found with one false call. No gap closing. Refs: Jaqaman et al. (2008) Nat Methods 5:695; Amat et al. (2014)
Nat Methods 11:951; Kuhn (1955).

### density_map
LoG maxima in an Otsu foreground; density_i = (neighbours within R, self included) / (4/3 pi R^3 f_i), f_i = fraction
of the ball inside the convex hull of all nuclei (Monte Carlo, 400 points). **Validation:** ellipsoidal embryo,
230 nuclei, density rising 3-fold along x (hard-core sampling): detection recall and precision 1.0; with R = 14 um,
correlation with the true density 0.54, median relative error 18% (38% without edge correction); with R = 10 um,
r = 0.37 and 25%. Counting noise (~1/sqrt(neighbours)) dominates the remaining error. Concave samples violate the
convex-hull assumption. Refs: Baddeley, Rubak & Turner (2015); Keller et al. (2008) Science 322:1065.
