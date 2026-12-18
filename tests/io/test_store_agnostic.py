"""Writing and reading SpatialData objects to/from zarr stores that are not a local directory (e.g. Icechunk)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import zarr
from zarr.storage import MemoryStore

from spatialdata import SpatialData, read_zarr
from spatialdata._io._utils import get_dask_backing_files
from spatialdata._io.format import (
    PointsFormatV02,
    PointsFormatV03,
    ShapesFormatV03,
    ShapesFormatV04,
    SpatialDataContainerFormatV02,
)
from spatialdata.testing import assert_spatial_data_objects_are_identical

icechunk = pytest.importorskip("icechunk")


def _icechunk_repo(path: Path):
    return icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))


def _assert_no_parquet(path: Path) -> None:
    assert not list(path.rglob("*.parquet"))


def test_roundtrip_memory_store(full_sdata: SpatialData) -> None:
    store = MemoryStore()
    full_sdata.write(store)
    sdata = read_zarr(store)
    assert sdata.path is None
    assert_spatial_data_objects_are_identical(full_sdata, sdata)


def test_roundtrip_icechunk(full_sdata: SpatialData, tmp_path: Path) -> None:
    repo = _icechunk_repo(tmp_path / "repo")
    session = repo.writable_session("main")
    full_sdata.write(session.store)
    snapshot = session.commit("write full_sdata")
    assert snapshot

    read_session = repo.readonly_session("main")
    sdata = read_zarr(read_session.store)
    assert sdata.path is None
    assert_spatial_data_objects_are_identical(full_sdata, sdata)
    # lazily loaded data from icechunk is not backed by files
    assert get_dask_backing_files(sdata) == []


def test_icechunk_versioning(full_sdata: SpatialData, tmp_path: Path) -> None:
    repo = _icechunk_repo(tmp_path / "repo")
    session = repo.writable_session("main")
    SpatialData(images=dict(full_sdata.images)).write(session.store)
    first = session.commit("images only")

    session = repo.writable_session("main")
    full_sdata.write(session.store, overwrite=True)
    session.commit("all elements")

    old = read_zarr(repo.readonly_session(snapshot_id=first).store)
    new = read_zarr(repo.readonly_session("main").store)
    assert set(old.images) == set(full_sdata.images) and len(old.points) == 0
    assert_spatial_data_objects_are_identical(full_sdata, new)


def test_write_to_store_refuses_parquet_formats(points: SpatialData, shapes: SpatialData) -> None:
    with pytest.raises(ValueError, match="Parquet"):
        points.write(MemoryStore(), sdata_formats=[PointsFormatV02()])
    with pytest.raises(ValueError, match="Parquet"):
        shapes.write(MemoryStore(), sdata_formats=[ShapesFormatV03()])


def test_write_to_store_not_empty(points: SpatialData) -> None:
    store = MemoryStore()
    points.write(store)
    with pytest.raises(ValueError, match="not empty"):
        points.write(store)
    points.write(store, overwrite=True)


def test_write_into_subgroup(full_sdata: SpatialData) -> None:
    store = MemoryStore()
    root = zarr.create_group(store)
    sub = root.create_group("experiment/sample_1")
    full_sdata.write(sub)
    assert_spatial_data_objects_are_identical(full_sdata, read_zarr(zarr.open_group(store, path="experiment/sample_1")))


@pytest.mark.parametrize("sdata_container_format", [SpatialDataContainerFormatV02()])
def test_zarr_native_formats_local(full_sdata: SpatialData, tmp_path: Path, sdata_container_format) -> None:
    """The Zarr-native points and shapes formats can also be used for local stores."""
    path = tmp_path / "data.zarr"
    full_sdata.write(path, sdata_formats=[PointsFormatV03(), ShapesFormatV04(), sdata_container_format])
    _assert_no_parquet(path)
    sdata = SpatialData.read(path)
    assert_spatial_data_objects_are_identical(full_sdata, sdata)
    # points read lazily from a local zarr store are backed by the store, so the object is self-contained
    assert sdata.is_self_contained()
    for name in sdata.points:
        files = get_dask_backing_files(sdata[name])
        assert files and all(Path(f).is_relative_to(path.resolve()) for f in files)


def test_zarr_native_points_partitions(points: SpatialData, tmp_path: Path) -> None:
    name = next(iter(points.points))
    ddf = points[name].repartition(npartitions=3)
    ddf.attrs.update(points[name].attrs)
    points[name] = ddf
    path = tmp_path / "data.zarr"
    points.write(path, sdata_formats=[PointsFormatV03()])
    read = SpatialData.read(path)[name]
    assert read.npartitions == 3
    pd.testing.assert_frame_equal(read.compute(), ddf.compute())


def test_zarr_native_shapes_column_types(shapes: SpatialData, tmp_path: Path) -> None:
    name = next(iter(shapes.shapes))
    gdf = shapes[name]
    n = len(gdf)
    gdf["cat"] = pd.Categorical(np.array(["a", "b"])[np.arange(n) % 2])
    gdf["text"] = [f"cell_{i}" for i in range(n)]
    gdf["nullable"] = pd.array([None if i % 3 == 0 else i for i in range(n)], dtype="Int64")
    path = tmp_path / "data.zarr"
    shapes.write(path, sdata_formats=[ShapesFormatV04()])
    read = SpatialData.read(path)[name]
    assert list(read.columns) == list(gdf.columns)
    pd.testing.assert_frame_equal(
        pd.DataFrame(read.drop(columns="geometry")), pd.DataFrame(gdf.drop(columns="geometry"))
    )
    assert read.geometry.geom_equals_exact(gdf.geometry, tolerance=0).all()


def test_raster_readers_agree(images: SpatialData, labels: SpatialData, tmp_path: Path) -> None:
    """The ome-zarr-py based reader (local stores) and the zarr-group based reader (other stores) give the same result."""
    sdata = SpatialData(images=dict(images.images), labels=dict(labels.labels))
    path = tmp_path / "data.zarr"
    sdata.write(path)
    from_local = SpatialData.read(path)
    # writing to a memory store forces the zarr-group based reader
    memory = MemoryStore()
    sdata.write(memory)
    from_group = read_zarr(memory)
    assert_spatial_data_objects_are_identical(from_local, from_group)
