from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import zarr
from dask.dataframe import DataFrame as DaskDataFrame
from dask.dataframe import read_parquet
from zarr.storage import LocalStore

from spatialdata._io._utils import (
    _get_transformations_from_ngff_dict,
    _write_metadata,
    overwrite_coordinate_transformations_non_raster,
)
from spatialdata._io.exceptions import WritingToZarrV2DeprecationWarning
from spatialdata._io.format import (
    CurrentPointsFormat,
    PointsFormats,
    PointsFormatType,
    PointsFormatV03,
    _parse_version,
)
from spatialdata.models import get_axes_names
from spatialdata.transformations._utils import (
    _get_transformations,
    _set_transformations,
)


def _read_points(
    store: str | Path | zarr.Group,
) -> DaskDataFrame:
    """Read points from a zarr store (a path to the element group, or the element group itself)."""
    # Path avoids zarr v3 URL-parsing special chars (e.g. #) in names
    f = store if isinstance(store, zarr.Group) else zarr.open(Path(store), mode="r")
    if not isinstance(f, zarr.Group):
        raise TypeError(f"Expected a zarr group holding a points element, got {type(f).__name__}.")

    version = _parse_version(f, expect_attrs_key=True)
    assert version is not None
    points_format = PointsFormats[version]

    if isinstance(points_format, PointsFormatV03):
        from spatialdata._io._dataframe_zarr import read_dataframe_lazy

        df_group = f["points"]
        if not isinstance(df_group, zarr.Group):
            raise TypeError(f"Expected a zarr group holding the points dataframe, got {type(df_group).__name__}.")
        points = read_dataframe_lazy(df_group)
    else:
        element_store = f.store_path.store
        if not isinstance(element_store, LocalStore):
            raise TypeError(
                f"Reading a points element stored with the Parquet-based format {version} requires a local zarr "
                f"store, got {type(element_store).__name__}."
            )
        store_root = element_store.root
        path = store_root / f.path / "points.parquet"
        # cache on remote file needed for parquet reader to work
        # TODO: allow reading in the metadata without caching all the data
        points = read_parquet("simplecache::" + str(path) if str(path).startswith("http") else path)
    assert isinstance(points, DaskDataFrame)

    ngff_transformations = f.attrs.asdict()["coordinateTransformations"]
    if not isinstance(ngff_transformations, list):
        raise TypeError(f"Expected coordinateTransformations to be a list, got {type(ngff_transformations).__name__}.")
    transformations = _get_transformations_from_ngff_dict(ngff_transformations)
    _set_transformations(points, transformations)

    attrs = points_format.attrs_from_dict(f.attrs.asdict())
    if len(attrs):
        points.attrs["spatialdata_attrs"] = attrs
    return points


def write_points(
    points: DaskDataFrame,
    group: zarr.Group,
    group_type: str = "ngff:points",
    element_format: PointsFormatType = CurrentPointsFormat(),
) -> None:
    """Write a points element to a zarr store.

    Parameters
    ----------
    points
        The dataframe of the points element.
    group
        The zarr group in the 'points' zarr group to write the points element to.
    group_type
        The type of the element.
    element_format
        The format of the points element used to store it.
    """
    if element_format.zarr_format == 2:
        warnings.warn(
            message=WritingToZarrV2DeprecationWarning.message, category=WritingToZarrV2DeprecationWarning, stacklevel=2
        )
    axes = get_axes_names(points)
    transformations = _get_transformations(points)
    assert transformations is not None  # mypy: validate_element() in _write_element guarantees this

    zarr_native = isinstance(element_format, PointsFormatV03)
    if not zarr_native:
        element_store = group.store_path.store
        if not isinstance(element_store, LocalStore):
            raise TypeError(
                f"Writing a points element with the Parquet-based format {element_format.spatialdata_format_version} "
                f"requires a local zarr store, got {type(element_store).__name__}. Use the Zarr-native format "
                "`PointsFormatV03` to write to other stores."
            )
        store_root = element_store.root
        path = store_root / group.path / "points.parquet"

    # The following code iterates through all columns in the 'points' DataFrame. If the column's datatype is
    # 'category', it checks whether the categories of this column are known. If not, it explicitly converts the
    # categories to known categories using 'c.cat.as_known()' and assigns the transformed Series back to the original
    # DataFrame. This step is crucial when the number of categories exceeds 127, as pyarrow defaults to int8 for
    # unknown categories which can only hold values from -128 to 127.
    for column_name in points.columns:
        c = points[column_name]
        if c.dtype == "category" and not c.cat.known:
            c = c.cat.as_known()
            points[column_name] = c

    points_without_transform = points.copy()
    del points_without_transform.attrs["transform"]
    if zarr_native:
        from spatialdata._io._dataframe_zarr import write_dataframe

        write_dataframe(group, "points", points_without_transform)
    else:
        points_without_transform.to_parquet(path)

    attrs: dict[str, Any] = dict(element_format.attrs_to_dict(points.attrs))
    attrs["version"] = element_format.spatialdata_format_version

    _write_metadata(
        group,
        group_type=group_type,
        axes=list(axes),
        attrs=attrs,
    )
    overwrite_coordinate_transformations_non_raster(group=group, axes=axes, transformations=transformations)
