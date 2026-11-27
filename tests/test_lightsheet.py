"""Light-sheet tools: stripe removal, bead PSF / sheet thickness, deskewing."""
import numpy as np
import pytest

from volkit import registry, synth_lightsheet as sl
from volkit.core_deskew import deskew_coverslip, deskew_shear, object_centroids, shear_to_coverslip
from volkit.core_destripe import destripe, haar2, ihaar2, stripe_error


def metric(res, label):
    return next(m["value"] for m in res.metrics if m["label"] == label)


def test_haar_is_exact():
    a = np.random.default_rng(0).random((32, 48))
    assert np.allclose(ihaar2(*haar2(a)), a)


def test_destripe_removes_most_stripes():
    d = sl.nuclei_stack(shape=(24, 128, 128), voxel=(1.0, 0.4, 0.4), n=26, seed=21, stripes=0.6, photons=300,
                        tissue=0.3)
    ref = d["clean"] * d["photons"] + d["bg"]
    before = stripe_error(d["volume"], ref)
    after = stripe_error(destripe(d["volume"], 4, 1.0), ref)
    assert after < 0.6 * before


def test_destripe_flat_image_unchanged():
    v = np.full((2, 32, 32), 50.0, np.float32)
    assert np.allclose(destripe(v), v, rtol=1e-4)


def test_sheet_profile_recovered():
    res = registry.get("sheet_psf").execute()
    assert abs(metric(res, "Waist error")) < 0.1
    assert abs(metric(res, "Rayleigh length error")) < 0.2
    assert abs(metric(res, "FWHM x (median)") - 0.11 * 2.3548) < 0.03


def test_sheet_psf_no_beads():
    res = registry.get("sheet_psf").execute(np.random.default_rng(0).normal(100, 1, (20, 30, 30)))
    assert metric(res, "Beads fitted") == 0


@pytest.mark.parametrize("frame", ["coverslip", "objective"])
def test_deskew_centroids(frame):
    d = sl.oblique_scan(seed=4)
    if frame == "coverslip":
        vol, vox = deskew_coverslip(d["volume"], d["dx"], d["ds"], d["angle"])
        found = object_centroids(vol) * np.array(vox)
    else:
        vol, vox = deskew_shear(d["volume"], d["dx"], d["ds"], d["angle"])
        found = shear_to_coverslip(object_centroids(vol), d["dx"], d["ds"], d["angle"])
    dist = np.linalg.norm(found[:, None] - d["centres"][None], axis=2).min(0)
    assert np.all(dist < 0.15)  # every true centre recovered to < 0.15 um (voxel 0.2 um)


def test_deskew_bad_angle():
    with pytest.raises(ValueError):
        deskew_coverslip(np.zeros((4, 4, 4)), 0.1, 0.2, 95)
