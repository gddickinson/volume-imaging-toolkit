"""Registration, stitching, multiview fusion and expansion factor (quantitative checks)."""
import numpy as np
import pytest

from volkit import registry, synth_multi as sm, synth_tissue as stt
from volkit.core_register import fuse_tiles, phase_correlation, solve_positions, stitch


def metric(res, label):
    return next(m["value"] for m in res.metrics if m["label"] == label)


def test_phase_correlation_subvoxel():
    d = sm.shifted_pair(seed=5)
    s, _ = phase_correlation(d["volume"][0], d["volume"][1])
    assert np.linalg.norm(s - d["shift"]) < 0.15


def test_phase_correlation_2d_and_shape_mismatch():
    rng = np.random.default_rng(0)
    from scipy import ndimage as ndi
    big = ndi.gaussian_filter(rng.random((96, 96)), 2)
    a = big[16:80, 16:80]
    b = ndi.shift(big, (3.4, -2.2), order=3)[16:80, 16:80]
    s, _ = phase_correlation(a, b)
    assert np.allclose(s, (3.4, -2.2), atol=0.1)
    with pytest.raises(ValueError):
        phase_correlation(np.zeros((4, 4)), np.zeros((4, 5)))


def test_stitch_positions_exact():
    d = sm.tiles(seed=3)
    pos, _ = stitch(list(d["volume"]), 2, 2, 0.25)
    assert np.abs(np.round(pos) - d["positions"]).max() <= 1


def test_solve_positions_chain():
    pos = solve_positions(3, [(0, 1, np.array([0, 0, 10.0]), 1), (1, 2, np.array([0, 5, 0.0]), 1)])
    assert np.allclose(pos[2], [0, 5, 10], atol=1e-6)


def test_fuse_single_tile_identity():
    t = np.random.default_rng(1).random((3, 8, 8)).astype(np.float32)
    out, origin = fuse_tiles([t], np.zeros((1, 3)))
    assert np.allclose(out, t) and np.all(origin == 0)


def test_stitch_grid_mismatch():
    with pytest.raises(ValueError):
        registry.get("stitch").execute(np.zeros((3, 4, 16, 16), np.float32), {"rows": 2, "cols": 2})


def test_multiview_joint_beats_average():
    res = registry.get("multiview_fusion").execute()
    assert abs(metric(res, "Attenuation length") - 25) / 25 < 0.15
    assert metric(res, "NRMSE joint RL") < metric(res, "NRMSE weighted average")


def test_expansion_factor_recovered():
    d = stt.expansion_pair()
    res = registry.get("expansion_factor").execute(d)
    assert abs(metric(res, "Factor error")) < 0.02
    assert abs(metric(res, "Rotation") - d["angle"]) < 2.0
    assert metric(res, "Distortion vectors vs truth (r)") > 0.5


def test_expansion_bad_input():
    with pytest.raises(ValueError):
        registry.get("expansion_factor").execute(np.zeros((3, 32, 32), np.float32))
