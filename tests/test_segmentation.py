"""Segmentation, measurement, tracking and density (quantitative checks against synthetic truth)."""
import numpy as np

from volkit import registry, synth, synth_multi as sm
from volkit.core_seg import match_scores, measure, segment_nuclei
from volkit.core_track import detect, score, track
from volkit.tools.density import local_density


def metric(res, label):
    return next(m["value"] for m in res.metrics if m["label"] == label)


def test_segmentation_f1():
    res = registry.get("segment_nuclei").execute()
    assert metric(res, "Object F1 (IoU >= 0.5)") > 0.9
    assert metric(res, "Voxel Dice") > 0.85


def test_segment_empty_volume():
    lab, seeds = segment_nuclei(np.zeros((8, 16, 16), np.float32), (1, 0.5, 0.5))
    assert lab.max() == 0 and len(seeds) == 0


def test_match_scores_perfect_and_empty():
    _, lab, _, _ = synth.nuclei((20, 48, 48), (1, 0.5, 0.5), n=5, seed=1)
    s = match_scores(lab, lab)
    assert s["f1"] == 1 and s["dice"] == 1
    assert match_scores(np.zeros_like(lab), lab)["f1"] == 0


def test_measure_volumes_and_sphericity():
    res = registry.get("measure_objects").execute()
    assert metric(res, "Volume error (median)") < 0.03
    assert metric(res, "Sphericity error (median)") < 0.03
    assert metric(res, "Centroid error (max)") < 0.1


def test_measure_sphere_and_empty():
    _, lab = synth.soft_ellipsoids((40, 40, 40), (0.25, 0.25, 0.25), [[5, 5, 5]], [3.0])
    r = measure(lab, (0.25, 0.25, 0.25))[0]
    assert abs(r["volume"] / (4 / 3 * np.pi * 27) - 1) < 0.03 and r["sphericity"] > 0.97
    assert abs(r["a1"] - 3) < 0.15
    assert measure(np.zeros((4, 4, 4), np.int32), (1, 1, 1)) == []


def test_tracking_links_and_divisions():
    d = sm.time_series(seed=4)
    vox = d["voxel"]
    dets = [detect(f, vox, 3.0) for f in d["volume"]]
    xyz, vols = [x[0] for x in dets], [x[1] for x in dets]
    tracks, links, divs, drifts = track(xyz, vols, 4.0, 7.0, 3.5)
    s = score(xyz, links, divs, d["frames"], d["parents"])
    assert s["link_recall"] > 0.85 and s["link_precision"] > 0.9
    assert s["div_tp"] == s["div_true"] == 3
    assert np.allclose(np.mean(drifts, 0), d["drift"], atol=0.25)


def test_density_estimates_gradient():
    res = registry.get("density_map").execute()
    assert metric(res, "Detection recall") > 0.95
    assert metric(res, "Correlation with true density") > 0.4
    assert metric(res, "Median relative error") < metric(res, "Error without edge correction")


def test_local_density_uniform_points():
    rng = np.random.default_rng(3)
    g = rng.uniform(0, 60, (1080, 3))  # 5 per 1000 um^3
    dens, frac = local_density(g, 10.0, edge_correct=True)
    raw, _ = local_density(g, 10.0, edge_correct=False)
    assert abs(np.median(dens) / 5.0 - 1) < 0.15
    edge = frac < 0.7
    assert np.median(raw[edge]) < 0.8 * np.median(dens[edge])  # without correction, surface points look sparse
