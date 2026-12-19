"""Icechunk repositories referencing existing Zarr data (SpatialData stores, OME-Zarr plates) without copying it.

See :mod:`spatialdata._io.io_icechunk`. To add existing HCS plates, see :func:`spatialdata.hcs.register_plate`.
"""

from __future__ import annotations

from spatialdata._io.io_icechunk import (
    ReferenceReport,
    create_repository,
    open_repository,
    reference_spatialdata,
    reference_zarr,
    upgrade_ome_attrs,
)

__all__ = [
    "ReferenceReport",
    "create_repository",
    "open_repository",
    "reference_spatialdata",
    "reference_zarr",
    "upgrade_ome_attrs",
]
