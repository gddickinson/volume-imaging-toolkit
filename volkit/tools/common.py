"""Small helpers shared by tool modules: the voxel-size parameters every 3-D tool needs, and truth lookups."""
from __future__ import annotations

from ..registry import Param

VOLUME_HELP = ("A 3-D stack as a multi-page TIFF (z, y, x), one channel. Give its voxel size below: the TIFF's own "
               "metadata is not read.")


def voxel_params(dz=1.0, dxy=0.4):
    """Axial step and lateral pixel size parameters (micrometres)."""
    return [
        Param("dz", "Axial step (dz)", "float", dz,
              "Distance between z planes in micrometres (the stage or piezo step). Usually larger than the pixel size.",
              0.01, 20, 0.01, unit="um"),
        Param("dxy", "Pixel size (dx = dy)", "float", dxy,
              "Lateral pixel size in the sample in micrometres (camera pixel / total magnification).",
              0.01, 10, 0.01, unit="um"),
    ]


def truth(data, key):
    """The ground-truth item `key` when `data` is a demo dict, else None (uploaded data has no truth)."""
    return data.get(key) if isinstance(data, dict) else None
