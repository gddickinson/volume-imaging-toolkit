"""Input loaders for the kinds this toolkit adds: hyperstack (n, z, y, x) and labels."""
import io

import numpy as np
import pytest
import tifffile

from volkit import io as vio


def _tif(arr, **kw):
    buf = io.BytesIO()
    tifffile.imwrite(buf, arr, **kw)
    return buf.getvalue()


def test_hyperstack_roundtrip():
    a = np.random.default_rng(0).random((3, 4, 8, 9)).astype(np.float32)
    out = vio.load("hyperstack", _tif(a, imagej=True, metadata={"axes": "TZYX"}), "x.tif")
    assert out.shape == (3, 4, 8, 9) and np.allclose(out, a)


def test_hyperstack_rejects_3d():
    with pytest.raises(ValueError):
        vio.load("hyperstack", _tif(np.zeros((4, 8, 8), np.float32)), "x.tif")


def test_labels_loader():
    lab = np.zeros((2, 5, 5), np.uint16)
    lab[0, 1:3, 1:3] = 1
    lab[1, 2:4, 2:4] = 2
    out = vio.load("labels", _tif(lab), "lab.tif")
    assert out.dtype == np.int32 and out.max() == 2


def test_labels_reject_fractional():
    with pytest.raises(ValueError):
        vio.load("labels", _tif(np.full((2, 3, 3), 0.5, np.float32)), "bad.tif")


def test_volume_loader():
    a = np.arange(2 * 3 * 4, dtype=np.uint16).reshape(2, 3, 4)
    assert vio.load("volume", _tif(a), "v.tif").shape == (2, 3, 4)
