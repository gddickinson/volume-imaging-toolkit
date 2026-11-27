"""3-D point-spread-function models and their widths.

- `gaussian_sigmas`: Gaussian approximation of the widefield PSF (paraxial constants from Zhang et al. 2007),
  combined into confocal (excitation x detection, same wavelength) or light-sheet (detection x sheet) PSFs.
- `scalar_psf`: scalar Fourier-optics model. The pupil (radius NA / lambda in spatial frequency) is propagated to
  each defocus z with the angular spectrum exp(i 2 pi z sqrt((ns/lambda)^2 - k^2)). An optional refractive-index
  mismatch term (the depth-dependent part of the Gibson-Lanni optical path difference, as in Hell et al. 1993):
      Psi(k) = 2 pi depth / lambda * (sqrt(ns^2 - (lambda k)^2) - sqrt(ni^2 - (lambda k)^2))
  adds spherical aberration and a focal shift when imaging at `depth` into a sample of index ns with an objective
  designed for index ni. This "Gibson-Lanni-lite" ignores polarisation (vector effects matter above NA ~1.2),
  coverslip thickness/index errors, pupil apodisation and the camera pixel's own blur except by binning.
"""
from __future__ import annotations

import numpy as np

FWHM = 2 * np.sqrt(2 * np.log(2))


def gaussian_sigmas(na, wl_um, n=1.33, mode="widefield", sheet_um=1.0):
    """(sigma_z, sigma_xy) in um. Widefield: sigma_xy = 0.21 lambda / NA, sigma_z = 0.66 lambda n / NA^2.
    Confocal (point pinhole, excitation ~ emission wavelength): both divided by sqrt(2). Light-sheet: detection PSF
    multiplied by a Gaussian sheet of sigma `sheet_um` (1/sz^2 = 1/sz_det^2 + 1/sheet^2)."""
    if na <= 0 or na >= n:
        raise ValueError("NA must be positive and below the refractive index")
    sxy = 0.21 * wl_um / na
    sz = 0.66 * wl_um * n / na ** 2
    if mode == "confocal":
        return sz / np.sqrt(2), sxy / np.sqrt(2)
    if mode == "light-sheet":
        return 1 / np.sqrt(1 / sz ** 2 + 1 / sheet_um ** 2), sxy
    return sz, sxy


def gaussian_psf(shape, voxel, sigma_um):
    """Sampled anisotropic Gaussian, centred in `shape`, normalised to sum 1."""
    g = np.meshgrid(*[(np.arange(n) - n // 2) * v for n, v in zip(shape, voxel)], indexing="ij")
    p = np.exp(-sum(gk ** 2 / (2 * s ** 2) for gk, s in zip(g, sigma_um)))
    return (p / p.sum()).astype(np.float32)


def scalar_psf(shape, voxel, na, wl_um, ni=1.33, ns=1.33, depth_um=0.0, mode="widefield", sheet_um=1.0):
    """Scalar defocus PSF (see module doc), sampled on `shape` with voxel (dz, dy, dx), centred, sum 1.

    The lateral grid is computed `os` times finer than dx (Nyquist for the pupil) and binned back."""
    nz, ny, nx = shape
    dz, dy, dx = voxel
    if na <= 0 or na >= ni:
        raise ValueError("NA must be positive and below the immersion index ni")
    na_eff = min(na, ns * 0.999)  # light beyond ns is evanescent in the sample
    os = int(np.clip(np.ceil(dx / (wl_um / (4 * na))), 1, 8))
    n = max(ny, nx) * os
    n += n % 2
    k = np.fft.fftfreq(n, d=dx / os)
    kx, ky = np.meshgrid(k, k, indexing="xy")
    kr2 = kx ** 2 + ky ** 2
    pupil = (kr2 <= (na_eff / wl_um) ** 2).astype(complex)
    kz = np.sqrt(np.maximum((ns / wl_um) ** 2 - kr2, 0))
    if depth_um and ni != ns:
        s2 = (wl_um ** 2) * kr2
        pupil = pupil * np.exp(1j * 2 * np.pi * depth_um / wl_um *
                               (np.sqrt(np.maximum(ns ** 2 - s2, 0)) - np.sqrt(np.maximum(ni ** 2 - s2, 0))))
    zs = (np.arange(nz) - nz // 2) * dz
    out = np.empty((nz, ny, nx), np.float64)
    for i, z in enumerate(zs):
        e = np.fft.fftshift(np.fft.ifft2(pupil * np.exp(2j * np.pi * z * kz)))
        inten = np.abs(e) ** 2
        c = n // 2
        hy, hx = ny * os // 2, nx * os // 2
        crop = inten[c - hy: c - hy + ny * os, c - hx: c - hx + nx * os]
        out[i] = crop.reshape(ny, os, nx, os).sum((1, 3))
    if mode == "confocal":
        out = out ** 2
    elif mode == "light-sheet":
        out = out * np.exp(-zs ** 2 / (2 * sheet_um ** 2))[:, None, None]
    return (out / out.sum()).astype(np.float32)


def fwhm_1d(profile, spacing):
    """FWHM of a peaked 1-D profile by linear interpolation of the half-maximum crossings (nan if not closed)."""
    p = np.asarray(profile, float)
    p = p - p.min()
    i = int(np.argmax(p))
    half = p[i] / 2
    lo = i
    while lo > 0 and p[lo] > half:
        lo -= 1
    hi = i
    while hi < len(p) - 1 and p[hi] > half:
        hi += 1
    if p[lo] > half or p[hi] > half:
        return float("nan")
    left = lo + (half - p[lo]) / (p[lo + 1] - p[lo])
    right = hi - 1 + (p[hi - 1] - half) / (p[hi - 1] - p[hi])
    return float((right - left) * spacing)


def psf_widths(psf, voxel):
    """(FWHM_z, FWHM_y, FWHM_x) in um through the brightest voxel."""
    c = np.unravel_index(np.argmax(psf), psf.shape)
    return (fwhm_1d(psf[:, c[1], c[2]], voxel[0]), fwhm_1d(psf[c[0], :, c[2]], voxel[1]),
            fwhm_1d(psf[c[0], c[1], :], voxel[2]))


def textbook_fwhm(na, wl_um, n):
    """Widefield textbook FWHMs: lateral 0.51 lambda / NA, axial 0.88 lambda / (n - sqrt(n^2 - NA^2))."""
    return 0.88 * wl_um / (n - np.sqrt(n ** 2 - na ** 2)), 0.51 * wl_um / na


def make_psf(model, shape, voxel, na, wl_um, n=1.33, mode="light-sheet", sheet_um=1.0, ns=None, depth_um=0.0):
    """PSF by name: 'gaussian' or 'scalar'."""
    if model == "gaussian":
        sz, sxy = gaussian_sigmas(na, wl_um, n, mode, sheet_um)
        return gaussian_psf(shape, voxel, (sz, sxy, sxy))
    return scalar_psf(shape, voxel, na, wl_um, n, ns or n, depth_um, mode, sheet_um)
