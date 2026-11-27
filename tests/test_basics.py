"""Volume basics: resampling, background, attenuation, projections (quantitative checks against synthetic truth)."""
import numpy as np
import pytest

from volkit import registry, synth_lightsheet as sl
from volkit.core_basics import (correct_attenuation, estimate_background, estimate_offset, fit_attenuation,
                                plane_signal, resample)
from volkit.core_views import as_volume, nrmse, ortho_panel


def metric(res, label):
    return next(m["value"] for m in res.metrics if m["label"] == label)


def test_resample_close_to_isotropic_truth():
    t = registry.get("resample_iso")
    d = t.demo()
    res = t.execute(d)
    assert metric(res, "NRMSE vs truth") < 0.05
    out = resample(d["volume"], (2.0, 0.4, 0.4), (0.4, 0.4, 0.4), 1)
    n = np.minimum(out.shape, d["truth_iso"].shape)
    sl_ = tuple(slice(0, k) for k in n)
    near = resample(d["volume"], (2.0, 0.4, 0.4), (0.4, 0.4, 0.4), 0)[sl_]
    assert nrmse(out[sl_], d["truth_iso"][sl_]) < nrmse(near, d["truth_iso"][sl_])


def test_resample_identity_and_bad_voxel():
    v = np.random.default_rng(0).random((5, 6, 7)).astype(np.float32)
    assert np.allclose(resample(v, (1, 1, 1), (1, 1, 1)), v, atol=1e-5)
    with pytest.raises(ValueError):
        resample(v, (0, 1, 1), (1, 1, 1))


def test_background_estimate_accuracy():
    d = sl.nuclei_stack(shape=(40, 128, 128), voxel=(1.0, 0.4, 0.4), n=28, seed=7, background=0.8)
    bg = estimate_background(d["volume"], d["voxel"], 8.0)
    rel = np.sqrt(np.mean((bg - d["background"]) ** 2)) / d["background"].mean()
    assert rel < 0.08


def test_attenuation_length_recovered():
    d = sl.nuclei_stack(shape=(48, 112, 112), voxel=(1.0, 0.4, 0.4), n=34, seed=11, atten_um=30.0)
    sig, frac, off = plane_signal(d["volume"])
    L, _, _ = fit_attenuation(sig, frac, 1.0)
    assert abs(L - 30) / 30 < 0.2
    out, g = correct_attenuation(d["volume"], 1.0, L, off, max_gain=3.0)
    assert g.max() <= 3.0 and out.shape == d["volume"].shape


def test_attenuation_needs_objects():
    with pytest.raises(ValueError):
        fit_attenuation(np.ones(5), np.zeros(5), 1.0)


def test_depth_code_reads_depth():
    res = registry.get("depth_code").execute()
    assert metric(res, "Median depth error") <= 1.0  # within one z step (1 um)


def test_offset_estimate():
    rng = np.random.default_rng(1)
    v = rng.poisson(10, (8, 32, 32)).astype(np.float32)
    v[:, 10:20, 10:20] += 200
    assert abs(estimate_offset(v) - 10) < 1.5


def test_volume_helpers_edge_cases():
    with pytest.raises(ValueError):
        as_volume(np.zeros((2, 3, 4, 5)))
    with pytest.raises(ValueError):
        as_volume(np.zeros((0, 3, 3)))
    p = ortho_panel(np.ones((4, 10, 12)), aspect=2.0)
    assert p.shape == (10 + 3 + 8, 12 + 3 + 8)
