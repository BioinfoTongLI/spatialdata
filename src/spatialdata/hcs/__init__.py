"""High-content screening (HCS): plates of SpatialData objects and screens (collections of plates).

See :mod:`spatialdata._core.hcs` for an overview. Plates are stored with the OME-NGFF 0.5 HCS layout (readable by
OME-Zarr tools and Fractal), in any zarr v3 store (local, S3, Icechunk, ...).
"""

from __future__ import annotations

from spatialdata._core.hcs import (
    SpatialDataPlate,
    SpatialDataScreen,
    roi_table_to_shapes,
    shapes_to_roi_table,
)
from spatialdata._io.io_hcs import append_plate, read_plate, read_screen, register_plate

__all__ = [
    "SpatialDataPlate",
    "SpatialDataScreen",
    "append_plate",
    "read_plate",
    "read_screen",
    "register_plate",
    "roi_table_to_shapes",
    "shapes_to_roi_table",
]
