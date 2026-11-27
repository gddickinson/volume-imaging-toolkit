"""Input loaders: bytes (an upload or a file) -> the data a tool's `run` expects, chosen by the tool's `input_kind`.

Kinds:  image  -> 2-D float array (first plane / channel of a TIFF, PNG or JPEG)
        stack  -> 3-D float array (t or z, y, x) from a multi-page TIFF
        volume -> same as stack (z, y, x); tools document the voxel size parameter they need
        hyperstack -> 4-D float array (n, z, y, x): time points, tiles or views of one volume (multi-page TIFF
                  saved with an n x z page order, e.g. ImageJ "TZYX"; a 3-D TIFF needs the `n_volumes` hint)
        labels -> 3-D integer array (z, y, x) of object labels (0 = background) from a TIFF
        table  -> pandas DataFrame from CSV / TSV
        text   -> str (FASTA, VCF, PDB, ... parsed by the tool itself)
        none   -> no upload (the tool simulates or uses only parameters)
Projects add kinds here (one function each) and list them in KINDS.
"""
from __future__ import annotations

import io as _io
from pathlib import Path

import numpy as np

MAX_UPLOAD = 200 * 1024 * 1024


def _tiff(data: bytes) -> np.ndarray:
    import tifffile
    return tifffile.imread(_io.BytesIO(data)).astype(np.float32)


def _raster(data: bytes, name: str) -> np.ndarray:
    if name.lower().endswith((".tif", ".tiff")):
        return _tiff(data)
    from PIL import Image
    im = Image.open(_io.BytesIO(data))
    return np.asarray(im.convert("F") if im.mode not in ("I;16", "I") else im, dtype=np.float32)


def load_image(data: bytes, name: str = "") -> np.ndarray:
    a = _raster(data, name)
    while a.ndim > 2:  # first plane; an RGB(A) last axis becomes its first channel
        a = a[..., 0] if a.shape[-1] in (3, 4) and a.ndim == 3 and a.shape[0] > 4 else a[0]
    return a


def load_stack(data: bytes, name: str = "") -> np.ndarray:
    a = _raster(data, name)
    if a.ndim == 2:
        a = a[None]
    while a.ndim > 3:
        a = a[:, 0]
    return a


def load_hyperstack(data: bytes, name: str = "", n_volumes: int | None = None) -> np.ndarray:
    """4-D (n, z, y, x). A 5-D TIFF keeps its first channel; a 3-D page stack is split into `n_volumes` if given."""
    a = _raster(data, name)
    if a.ndim == 5:  # (t, z, c, y, x) as ImageJ writes it
        a = a[:, :, 0]
    if a.ndim == 3:
        if not n_volumes or a.shape[0] % n_volumes:
            raise ValueError("a 3-D TIFF must be saved as 4-D (n, z, y, x), e.g. ImageJ hyperstack with frames")
        a = a.reshape(n_volumes, a.shape[0] // n_volumes, *a.shape[1:])
    if a.ndim != 4:
        raise ValueError(f"expected a 4-D stack (n, z, y, x), got shape {a.shape}")
    return a


def load_labels(data: bytes, name: str = "") -> np.ndarray:
    a = load_stack(data, name)
    if np.any(a < 0) or np.any(a != np.round(a)):
        raise ValueError("a label image must hold non-negative integers (0 = background)")
    return a.astype(np.int32)


def load_table(data: bytes, name: str = ""):
    import pandas as pd
    sep = "\t" if name.lower().endswith((".tsv", ".txt")) else ","
    return pd.read_csv(_io.BytesIO(data), sep=sep)


def load_text(data: bytes, name: str = "") -> str:
    return data.decode("utf-8", errors="replace")


KINDS = {"image": load_image, "stack": load_stack, "volume": load_stack, "hyperstack": load_hyperstack,
         "labels": load_labels, "table": load_table, "text": load_text}


def load(kind: str, data: bytes, name: str = ""):
    if kind == "none":
        raise ValueError("this tool takes no input file")
    if kind not in KINDS:
        raise ValueError(f"no loader for input kind {kind!r}")
    if len(data) > MAX_UPLOAD:
        raise ValueError("file too large (limit 200 MB)")
    return KINDS[kind](data, name)


def load_path(kind: str, path: str | Path):
    p = Path(path)
    return load(kind, p.read_bytes(), p.name)
