from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Literal

import numpy as np
import zarr
from geopandas import GeoDataFrame, read_parquet
from natsort import natsorted
from shapely import from_ragged_array, to_ragged_array
from zarr.storage import LocalStore

from spatialdata._io._utils import (
    _get_transformations_from_ngff_dict,
    _write_metadata,
    overwrite_coordinate_transformations_non_raster,
)
from spatialdata._io.exceptions import WritingToZarrV2DeprecationWarning
from spatialdata._io.format import (
    CurrentShapesFormat,
    ShapesFormats,
    ShapesFormatType,
    ShapesFormatV01,
    ShapesFormatV02,
    ShapesFormatV03,
    ShapesFormatV04,
    _parse_version,
)
from spatialdata.models import ShapesModel, get_axes_names
from spatialdata.transformations._utils import (
    _get_transformations,
    _set_transformations,
)


def _read_shapes(
    store: str | Path | zarr.Group,
) -> GeoDataFrame:
    """Read shapes from a zarr store (a path to the element group, or the element group itself)."""
    # Path avoids zarr v3 URL-parsing special chars (e.g. #) in names
    f = store if isinstance(store, zarr.Group) else zarr.open(Path(store), mode="r")
    if not isinstance(f, zarr.Group):
        raise TypeError(f"Expected a zarr group holding a shapes element, got {type(f).__name__}.")
    version = _parse_version(f, expect_attrs_key=True)
    assert version is not None
    shape_format = ShapesFormats[version]

    if isinstance(shape_format, ShapesFormatV01):
        coords = np.array(f["coords"])
        index = np.array(f["Index"])
        typ = shape_format.attrs_from_dict(f.attrs.asdict())
        if typ.name == "POINT":
            radius = np.array(f["radius"])
            geometry = from_ragged_array(typ, coords)
            geo_df = GeoDataFrame({"geometry": geometry, "radius": radius}, index=index)
        else:
            offsets_keys = [k for k in f if k.startswith("offset")]
            offsets_keys = natsorted(offsets_keys)
            offsets = tuple(np.array(f[k]).flatten() for k in offsets_keys)
            geometry = from_ragged_array(typ, coords, offsets)
            geo_df = GeoDataFrame({"geometry": geometry}, index=index)
    elif isinstance(shape_format, ShapesFormatV02 | ShapesFormatV03):
        element_store = f.store_path.store
        if not isinstance(element_store, LocalStore):
            raise TypeError(
                f"Reading a shapes element requires a local zarr store, got {type(element_store).__name__}."
            )
        store_root = element_store.root
        path = Path(store_root) / f.path / "shapes.parquet"
        geo_df = read_parquet(path)
    elif isinstance(shape_format, ShapesFormatV04):
        geo_df = _read_shapes_v04(f)
    else:
        raise ValueError(
            f"Unsupported shapes format {shape_format} from version {version}. Please update the spatialdata library."
        )

    ngff_transformations = f.attrs.asdict()["coordinateTransformations"]
    if not isinstance(ngff_transformations, list):
        raise TypeError(f"Expected coordinateTransformations to be a list, got {type(ngff_transformations).__name__}.")
    transformations = _get_transformations_from_ngff_dict(ngff_transformations)
    _set_transformations(geo_df, transformations)
    return geo_df


def write_shapes(
    shapes: GeoDataFrame,
    group: zarr.Group,
    group_type: str = "ngff:shapes",
    element_format: ShapesFormatType = CurrentShapesFormat(),
    geometry_encoding: Literal["WKB", "geoarrow"] | None = None,
) -> None:
    """Write shapes to spatialdata zarr store.

    Note that the parquet file is not recognized as part of the zarr hierarchy as it is not a valid component of a
    zarr store, e.g. group, array or metadata file.

    Parameters
    ----------
    shapes
        The shapes dataframe
    group
        The zarr group in the 'shapes' zarr group to write the shapes element to.
    group_type
        The type of the element.
    element_format
        The format of the shapes element used to store it.
    geometry_encoding
        Whether to use the WKB or geoarrow encoding for GeoParquet. See :meth:`geopandas.GeoDataFrame.to_parquet` for
        details. If None, uses the value from ``spatialdata.settings.shapes_geometry_encoding``.
    """
    if element_format.zarr_format == 2:
        warnings.warn(
            message=WritingToZarrV2DeprecationWarning.message, category=WritingToZarrV2DeprecationWarning, stacklevel=2
        )

    from spatialdata.config import settings

    if geometry_encoding is None:
        geometry_encoding = settings.shapes_geometry_encoding

    axes = get_axes_names(shapes)
    transformations = _get_transformations(shapes)
    assert transformations is not None  # mypy: validate_element() in _write_element guarantees this
    if isinstance(element_format, ShapesFormatV01):
        attrs = _write_shapes_v01(shapes, group, element_format)
    elif isinstance(element_format, ShapesFormatV02 | ShapesFormatV03):
        attrs = _write_shapes_v02_v03(shapes, group, element_format, geometry_encoding=geometry_encoding)
    elif isinstance(element_format, ShapesFormatV04):
        attrs = _write_shapes_v04(shapes, group, element_format)
    else:
        raise ValueError(f"Unsupported format version {element_format.version}. Please update the spatialdata library.")

    _write_metadata(
        group,
        group_type=group_type,
        axes=list(axes),
        attrs=attrs,
    )
    overwrite_coordinate_transformations_non_raster(group=group, axes=axes, transformations=transformations)


def _write_shapes_v01(shapes: GeoDataFrame, group: zarr.Group, element_format: ShapesFormatV01) -> Any:
    """Write shapes to spatialdata zarr store using format ShapesFormatV01.

    Parameters
    ----------
    shapes
        The shapes dataframe
    group
        The zarr group in the 'shapes' zarr group to write the shapes element to.
    element_format
        The format of the shapes element used to store it.

    Returns
    -------
    The attributes (metadata) to write for the shapes element.
    """
    # np.array() creates a writable copy, needed for pandas 3.0 CoW compatibility
    # https://github.com/geopandas/geopandas/issues/3697
    geometry, coords, offsets = to_ragged_array(np.array(shapes.geometry))
    group.create_array(name="coords", data=coords)
    for i, o in enumerate(offsets):
        group.create_array(name=f"offset{i}", data=o)
    index_values = shapes.index.to_numpy()
    if shapes.index.dtype.kind == "U" or shapes.index.dtype.kind == "O":
        index_array = group.create_array(name="Index", shape=index_values.shape, dtype="string")
        index_array[:] = index_values
    else:
        group.create_array(name="Index", data=index_values)
    if geometry.name == "POINT":
        group.create_array(name=ShapesModel.RADIUS_KEY, data=shapes[ShapesModel.RADIUS_KEY].to_numpy())

    attrs = element_format.attrs_to_dict(geometry)
    attrs["version"] = element_format.spatialdata_format_version
    return attrs


def _write_shapes_v02_v03(
    shapes: GeoDataFrame,
    group: zarr.Group,
    element_format: ShapesFormatV02 | ShapesFormatV03,
    geometry_encoding: Literal["WKB", "geoarrow"],
) -> Any:
    """Write shapes to spatialdata zarr store using format ShapesFormatV02 or ShapesFormatV03.

    Parameters
    ----------
    shapes
        The shapes dataframe
    group
        The zarr group in the 'shapes' zarr group to write the shapes element to.
    element_format
        The format of the shapes element used to store it.
    geometry_encoding
        Whether to use the WKB or geoarrow encoding for GeoParquet. See :meth:`geopandas.GeoDataFrame.to_parquet` for
        details.

    Returns
    -------
    The attributes (metadata) to write for the shapes element.
    """
    from spatialdata.models._utils import TRANSFORM_KEY

    element_store = group.store_path.store
    if not isinstance(element_store, LocalStore):
        raise TypeError(f"Writing a shapes element requires a local zarr store, got {type(element_store).__name__}.")
    store_root = element_store.root
    path = store_root / group.path / "shapes.parquet"

    # Temporarily remove transformations from attrs to avoid serialization issues
    transforms = shapes.attrs[TRANSFORM_KEY]
    del shapes.attrs[TRANSFORM_KEY]
    shapes.to_parquet(path, geometry_encoding=geometry_encoding)
    shapes.attrs[TRANSFORM_KEY] = transforms

    attrs = element_format.attrs_to_dict({str(k): v for k, v in shapes.attrs.items()})
    attrs["version"] = element_format.spatialdata_format_version
    return attrs


GEOMETRY_ARRAY = "geometry"
ATTRIBUTES_GROUP = "attributes"


def _write_shapes_v04(shapes: GeoDataFrame, group: zarr.Group, element_format: ShapesFormatV04) -> Any:
    """Write shapes using the Zarr-native format ShapesFormatV04.

    The geometries are stored as WKB in a variable-length bytes array; the index and the other columns are stored as a
    dataframe following the AnnData encoding specification.

    Parameters
    ----------
    shapes
        The shapes dataframe
    group
        The zarr group in the 'shapes' zarr group to write the shapes element to.
    element_format
        The format of the shapes element used to store it.

    Returns
    -------
    The attributes (metadata) to write for the shapes element.
    """
    from shapely import to_wkb
    from zarr.dtype import VariableLengthBytes

    from spatialdata._io._dataframe_zarr import write_dataframe

    geometry_column = str(shapes.geometry.name)
    wkb = to_wkb(np.array(shapes.geometry), hex=False, output_dimension=3)
    geometry_array = group.create_array(
        name=GEOMETRY_ARRAY, shape=(len(shapes),), chunks=(max(len(shapes), 1),), dtype=VariableLengthBytes()
    )
    if len(shapes):
        geometry_array[:] = np.asarray(wkb, dtype=object)
    geometry_array.attrs["encoding"] = "WKB"
    geometry_array.attrs["column_name"] = geometry_column
    geometry_array.attrs["column_position"] = int([str(c) for c in shapes.columns].index(geometry_column))
    import pandas as pd

    write_dataframe(group, ATTRIBUTES_GROUP, pd.DataFrame(shapes.drop(columns=[geometry_column])))

    attrs = element_format.attrs_to_dict({str(k): v for k, v in shapes.attrs.items()})
    attrs["version"] = element_format.spatialdata_format_version
    return attrs


def _read_shapes_v04(f: zarr.Group) -> GeoDataFrame:
    """Read shapes stored with the Zarr-native format ShapesFormatV04."""
    from shapely import from_wkb

    from spatialdata._io._dataframe_zarr import read_dataframe

    geometry_array = f[GEOMETRY_ARRAY]
    attributes_group = f[ATTRIBUTES_GROUP]
    if not isinstance(geometry_array, zarr.Array) or not isinstance(attributes_group, zarr.Group):
        raise TypeError("Corrupted shapes element: expected a 'geometry' array and an 'attributes' group.")
    if geometry_array.attrs.get("encoding") != "WKB":
        raise ValueError(f"Unsupported geometry encoding {geometry_array.attrs.get('encoding')!r}.")
    geometry_column = str(geometry_array.attrs.get("column_name", "geometry"))
    attributes = read_dataframe(attributes_group)
    wkb = np.asarray(geometry_array[:], dtype=object) if geometry_array.shape[0] else np.empty(0, dtype=object)
    geometry = from_wkb(wkb)
    stored_position = geometry_array.attrs.get("column_position", len(attributes.columns))
    position = int(stored_position) if isinstance(stored_position, int | float) else len(attributes.columns)
    attributes.insert(min(position, len(attributes.columns)), geometry_column, geometry)
    return GeoDataFrame(attributes, geometry=geometry_column, crs=None)
