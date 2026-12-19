"""Reading and writing high-content screening (HCS) plates.

On-disk layout (OME-NGFF 0.5 HCS, Zarr v3)::

    plate.zarr/                      ome.plate metadata (+ "spatialdata_plate")
    ├── tables/<name>                plate-level tables (AnnData), e.g. conditions or aggregated features
    └── <row>/<column>/              ome.well metadata
        └── <field>/                 one SpatialData object per field of view
            ├── 0, 1, ... / s0, ...  primary image: a standard OME-NGFF multiscales image at the root of the field
            ├── labels/<name>        OME-NGFF labels (also the SpatialData labels elements)
            ├── tables/<name>        AnnData tables (Fractal table attributes + SpatialData annotation metadata)
            ├── images/<name>        additional images (SpatialData only)
            ├── points/<name>        points (SpatialData only)
            └── shapes/<name>        shapes (SpatialData only)

Each field is simultaneously a valid OME-NGFF image (readable by OME-Zarr viewers and by Fractal/ngio) and a SpatialData
container. The primary image and the labels carry standard OME-NGFF 0.5 metadata (the pixel size is in the scale of
each resolution level); the full SpatialData coordinate transformations (named coordinate systems, affine
transformations, ...) are additionally stored, losslessly, under ``spatialdata_attrs``. Tables annotating a labels
element of the field get the attributes of the Fractal table specification (``type``, ``region.path``,
``instance_key``, ...), and the root ``tables`` group lists the tables.

Plates written by Fractal/ngio (OME-NGFF 0.4 or 0.5, AnnData table backend) can be read: images and labels become
SpatialData raster elements (in the ``global`` coordinate system, in physical units), Fractal feature and masking ROI
tables become SpatialData tables annotating the corresponding labels element.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, assert_type, cast

import numpy as np
import pandas as pd
import zarr
import zarr.abc.store
import zarr.storage
from anndata import AnnData
from xarray import DataArray, DataTree

from spatialdata._io._utils import (
    _get_local_store_root,
    _get_transformations_from_ngff_dict,
    _resolve_zarr_store,
    _supports_consolidated_metadata,
)
from spatialdata._logging import logger
from spatialdata._types import JSONValue
from spatialdata._utils import get_pyramid_levels
from spatialdata.models import TableModel, get_axes_names, get_table_keys
from spatialdata.models.models import ATTRS_KEY

if TYPE_CHECKING:
    import icechunk

    from spatialdata._core.hcs import SpatialDataPlate, SpatialDataScreen
    from spatialdata._core.spatialdata import SpatialData
    from spatialdata._io.format import SpatialDataFormatType
    from spatialdata._io.io_icechunk import RasterReferencer, ReferenceReport
    from spatialdata.models import SpatialElement
    from spatialdata.transformations import BaseTransformation

PLATE_ATTRS_KEY = "spatialdata_plate"
SCREEN_ATTRS_KEY = "spatialdata_screen"
FIELD_ATTRS_KEY = "spatialdata_field"
PLATE_FORMAT_VERSION = "0.1"
OME_VERSION = "0.5"

# key of AnnData.uns used to keep the Fractal attributes of a table (type, index_key, ...) when reading a plate, so that
# writing the plate again preserves them
FRACTAL_TABLE_ATTRS_KEY = "fractal_table_attrs"
# obs column used to keep the original obs names of a table, when they had to be replaced by the label values to comply
# with the Fractal table specification (the index of feature tables is the label value)
ORIGINAL_OBS_NAMES_KEY = "_spatialdata_obs_names"
FRACTAL_TABLE_ATTRS = ("type", "table_version", "backend", "index_key", "index_type", "region", "instance_key")
FRACTAL_EXTRA_TABLE_ATTRS = ("categorical_columns", "measurement_columns", "metadata_columns")
FRACTAL_LABEL_TABLE_TYPES = ("feature_table", "masking_roi_table")


# ---------------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------------


def _attrs(group: zarr.Group) -> dict[str, Any]:
    """The attributes of a group, as a plain dictionary (they are JSON metadata, validated where used)."""
    return cast("dict[str, Any]", group.attrs.asdict())


def _ome_attrs(group: zarr.Group) -> dict[str, Any]:
    """OME-NGFF attributes of a group (nested under "ome" for OME-NGFF >= 0.5, at the top level for 0.4)."""
    attrs = _attrs(group)
    ome = attrs.get("ome")
    return dict(ome) if isinstance(ome, Mapping) else attrs


def _get_group(parent: zarr.Group, key: str) -> zarr.Group:
    node = parent[key]
    if not isinstance(node, zarr.Group):
        raise TypeError(f"Expected a zarr group at {node.path!r}, got {type(node).__name__}.")
    return node


def _get_array(parent: zarr.Group, key: str) -> zarr.Array[Any]:
    node = parent[key]
    if not isinstance(node, zarr.Array):
        raise TypeError(f"Expected a zarr array at {node.path!r}, got {type(node).__name__}.")
    return node


def _fresh(group: zarr.Group) -> zarr.Group:
    """Re-open a group to see attributes written through other handles (zarr writes attributes as a whole document)."""
    return zarr.open_group(store=group.store, path=group.path, mode="r+", use_consolidated=False)


def _child_groups(group: zarr.Group) -> list[str]:
    return [k for k, v in group.groups() if not k.startswith(".")]


def _sorted_field_keys(keys: Iterable[str]) -> list[str]:
    def key(k: str) -> tuple[Any, ...]:
        return tuple((0, int(p), "") if p.isdigit() else (1, 0, p) for p in k.split("/"))

    return sorted(keys, key=key)


def _get_transformations(element: SpatialElement) -> dict[str, BaseTransformation]:
    from spatialdata.transformations import BaseTransformation, get_transformation

    transformations = get_transformation(element, get_all=True)
    assert not isinstance(transformations, BaseTransformation)
    assert_type(transformations, dict[str, BaseTransformation])
    return transformations


def split_field_key(key: str) -> tuple[str, str, str]:
    """Split a field key ``"<row>/<column>/<field>"`` into its components."""
    parts = key.strip("/").split("/")
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"Invalid field key {key!r}; expected '<row>/<column>/<field>', e.g. 'B/03/0'.")
    return parts[0], parts[1], parts[2]


# ---------------------------------------------------------------------------------------------------------------------
# raster metadata: standard OME-NGFF 0.5 + lossless SpatialData transformations
# ---------------------------------------------------------------------------------------------------------------------


def _physical_scale_translation(
    element: DataArray | DataTree, coordinate_system: str
) -> tuple[dict[str, float], dict[str, float], bool]:
    """Pixel size and offset (per spatial axis) of a raster element in a coordinate system.

    Returns the scale and translation, and whether the transformation is exactly represented by them (i.e. is a scaling
    followed by a translation, without rotation, shear or axis permutation).
    """
    spatial_axes = tuple(ax for ax in get_axes_names(element) if ax in ("x", "y", "z"))
    transformations = _get_transformations(element)
    if coordinate_system not in transformations:
        return dict.fromkeys(spatial_axes, 1.0), dict.fromkeys(spatial_axes, 0.0), len(transformations) == 0
    t = transformations[coordinate_system]
    matrix = t.to_affine_matrix(input_axes=spatial_axes, output_axes=spatial_axes)
    linear = matrix[:-1, :-1]
    exact = bool(np.allclose(linear, np.diag(np.diag(linear))) and np.all(np.diag(linear) > 0))
    if not exact:
        return dict.fromkeys(spatial_axes, 1.0), dict.fromkeys(spatial_axes, 0.0), False
    scale = {ax: float(linear[i, i]) for i, ax in enumerate(spatial_axes)}
    translation = {ax: float(matrix[i, -1]) for i, ax in enumerate(spatial_axes)}
    return scale, translation, True


_CHANNEL_COLORS = ["0000FF", "00FF00", "FF0000", "FF00FF", "00FFFF", "FFFF00", "FFFFFF"]


def _complete_omero_metadata(omero: Any, array: zarr.Array[Any], axis_names: list[str]) -> dict[str, Any]:
    """Complete the (transitional) OME-NGFF ``omero`` metadata: every channel gets a label, a color and a window.

    SpatialData only stores the channel names; OME-Zarr viewers and Fractal/ngio expect the full channel metadata.
    """
    omero = dict(omero) if isinstance(omero, Mapping) else {}
    n_channels = int(array.shape[axis_names.index("c")]) if "c" in axis_names else 1
    channels = list(omero.get("channels", []))
    channels += [{} for _ in range(n_channels - len(channels))]
    dtype = np.dtype(array.dtype)
    if dtype.kind in "iu":
        info = np.iinfo(dtype)
        dtype_min, dtype_max = float(info.min), float(info.max)
    else:
        dtype_min, dtype_max = 0.0, 1.0
    completed = []
    for i, channel in enumerate(channels[:n_channels]):
        channel = dict(channel)
        channel["label"] = str(channel.get("label", i))
        channel.setdefault("color", _CHANNEL_COLORS[i % len(_CHANNEL_COLORS)])
        window = dict(channel.get("window", {}))
        window.setdefault("min", dtype_min)
        window.setdefault("max", dtype_max)
        window.setdefault("start", window["min"])
        window.setdefault("end", window["max"])
        channel["window"] = window
        channel.setdefault("active", True)
        completed.append(channel)
    omero["channels"] = completed
    return cast("dict[str, Any]", omero)


def _standardize_raster_metadata(
    group: zarr.Group,
    element: DataArray | DataTree,
    raster_type: Literal["image", "labels"],
    coordinate_system: str,
    space_unit: str | None,
) -> None:
    """Rewrite the metadata of a raster element written by SpatialData as standard OME-NGFF 0.5.

    The SpatialData coordinate transformations (stored by SpatialData at the top level of the multiscales metadata, with
    named input/output coordinate systems, as proposed for OME-NGFF 0.6) are moved to ``spatialdata_attrs``; the scale
    of each resolution level is set to the physical pixel size in ``coordinate_system``.
    """
    group = _fresh(group)
    attrs = _attrs(group)
    ome = dict(attrs["ome"])
    multiscales = dict(ome["multiscales"][0])
    sdata_transformations = multiscales.pop("coordinateTransformations", None)

    scale, translation, exact = _physical_scale_translation(element, coordinate_system)
    if not exact:
        logger.warning(
            f"The transformation of the raster element to the coordinate system {coordinate_system!r} is not a "
            "scaling followed by a translation; OME-NGFF readers will see the element in pixel units (SpatialData "
            "keeps the full transformation)."
        )
    axes = []
    for axis in multiscales["axes"]:
        axis = dict(axis)
        if axis.get("type") == "space" and space_unit is not None:
            axis["unit"] = space_unit
        elif "unit" in axis and axis.get("unit") == "unit":
            del axis["unit"]
        axes.append(axis)
    multiscales["axes"] = axes
    axis_names = [a["name"] for a in axes]

    datasets = []
    shape0: tuple[int, ...] | None = None
    for dataset in multiscales["datasets"]:
        dataset = dict(dataset)
        array = _get_array(group, str(dataset["path"]))
        shape0 = shape0 or tuple(array.shape)
        level_scale = []
        for ax, n0, n in zip(axis_names, shape0, array.shape, strict=True):
            if ax in scale:
                level_scale.append(scale[ax] * (n0 / n))
            else:
                level_scale.append(1.0)
        dataset["coordinateTransformations"] = [{"type": "scale", "scale": level_scale}]
        datasets.append(dataset)
    multiscales["datasets"] = datasets
    if any(v != 0.0 for v in translation.values()):
        multiscales["coordinateTransformations"] = [
            {"type": "translation", "translation": [translation.get(ax, 0.0) for ax in axis_names]}
        ]
    ome["multiscales"] = [multiscales]
    ome["version"] = OME_VERSION
    sdata_attrs = dict(attrs.get(ATTRS_KEY, {}))
    if raster_type == "image":
        first = _get_array(group, str(datasets[0]["path"]))
        ome["omero"] = _complete_omero_metadata(ome.get("omero"), first, axis_names)
        # OME-NGFF channel labels are strings: keep the original channel names if they are not
        if isinstance(element, DataArray):
            channel_names = list(element.coords["c"].values.tolist())
        else:
            scale0 = element["scale0"]
            assert isinstance(scale0, DataTree)
            channel_names = list(scale0.ds.coords["c"].values.tolist())
        if channel_names is not None and not all(isinstance(c, str) for c in channel_names):
            sdata_attrs["channel_names"] = channel_names
    if raster_type == "labels":
        image_label = dict(ome.get("image-label", {}))
        image_label.setdefault("version", OME_VERSION)
        image_label.setdefault("source", {"image": "../../"})
        image_label["version"] = OME_VERSION
        ome["image-label"] = image_label
    attrs["ome"] = ome

    if sdata_transformations is not None:
        sdata_attrs["coordinateTransformations"] = sdata_transformations
    attrs[ATTRS_KEY] = sdata_attrs
    group.attrs.put(attrs)


def _read_raster(group: zarr.Group, raster_type: Literal["image", "labels"]) -> DataArray | DataTree:
    """Read a raster element of a field: SpatialData-written or generic OME-NGFF (e.g. Fractal)."""
    from spatialdata._io.io_raster import _read_multiscale_from_group
    from spatialdata.transformations._utils import _set_transformations

    element = _read_multiscale_from_group(group, raster_type, generic_ome=True)
    sdata_attrs = _attrs(group).get(ATTRS_KEY)
    if isinstance(sdata_attrs, Mapping) and sdata_attrs.get("coordinateTransformations"):
        encoded = sdata_attrs["coordinateTransformations"]
        assert isinstance(encoded, list)
        transformations = _get_transformations_from_ngff_dict(encoded)
        _set_transformations(element, transformations)
    if raster_type == "image" and isinstance(sdata_attrs, Mapping) and "channel_names" in sdata_attrs:
        channel_names = list(sdata_attrs["channel_names"])
        if isinstance(element, DataTree):
            element = element.map_over_datasets(lambda ds: ds.assign_coords(c=channel_names) if "c" in ds.dims else ds)
        else:
            element = element.assign_coords(c=channel_names)
    return element


# ---------------------------------------------------------------------------------------------------------------------
# tables: Fractal table specification <-> SpatialData table annotation
# ---------------------------------------------------------------------------------------------------------------------


def _labels_name_from_region_path(path: str) -> str | None:
    parts = [p for p in path.strip("/").split("/") if p not in ("", ".")]
    if len(parts) >= 2 and parts[-2] == "labels":
        return parts[-1]
    return None


def _table_from_fractal(table: AnnData, table_attrs: Mapping[str, Any], label_names: Iterable[str]) -> AnnData:
    """Make a table read from a field usable in SpatialData, interpreting its Fractal attributes.

    - restores the original obs names saved by :func:`_table_to_fractal`;
    - for Fractal tables annotating a labels element (feature tables, masking ROI tables), sets the SpatialData
      annotation metadata (region, region_key, instance_key), creating the region and instance columns if missing;
    - keeps the Fractal attributes in ``table.uns`` so that they are preserved when writing the table again.
    """
    # SpatialData also writes "region" and "instance_key" attributes (strings, or None): only tables with the markers of
    # the Fractal table specification are interpreted as Fractal tables
    is_fractal = "type" in table_attrs or "table_version" in table_attrs
    fractal_attrs = (
        {
            k: table_attrs[k]
            for k in (*FRACTAL_TABLE_ATTRS, *FRACTAL_EXTRA_TABLE_ATTRS)
            if table_attrs.get(k) is not None and not (k == "region" and not isinstance(table_attrs[k], Mapping))
        }
        if is_fractal
        else {}
    )
    if ORIGINAL_OBS_NAMES_KEY in table.obs:
        original = table.obs[ORIGINAL_OBS_NAMES_KEY].astype(str).tolist()
        obs = table.obs
        assert isinstance(obs, pd.DataFrame)
        table.obs = obs.drop(columns=[ORIGINAL_OBS_NAMES_KEY])
        table.obs_names = original
    if not fractal_attrs:
        return table

    if TableModel.ATTRS_KEY in table.uns:
        # already annotated (written by SpatialData): keep the Fractal attributes only if they carry information that
        # cannot be derived from the SpatialData annotation when writing (e.g. a specific Fractal table type)
        _, derived = _table_to_fractal(table, label_names)
        if derived != fractal_attrs:
            table.uns[FRACTAL_TABLE_ATTRS_KEY] = fractal_attrs
        return table
    table.uns[FRACTAL_TABLE_ATTRS_KEY] = fractal_attrs
    region = fractal_attrs.get("region")
    if fractal_attrs.get("type") not in FRACTAL_LABEL_TABLE_TYPES or not isinstance(region, Mapping):
        return table
    labels_name = _labels_name_from_region_path(str(region.get("path", "")))
    if labels_name is None or labels_name not in set(label_names):
        return table
    instance_key = str(fractal_attrs.get("instance_key") or fractal_attrs.get("index_key") or "label")
    if instance_key not in table.obs:
        values = table.obs_names.to_numpy()
        table.obs[instance_key] = values.astype(np.int64) if fractal_attrs.get("index_type", "int") == "int" else values
    region_key = "region"
    while region_key in table.obs and region_key != instance_key:
        if (table.obs[region_key].astype(str) == labels_name).all():
            break
        region_key = f"_{region_key}"
    table.obs[region_key] = pd.Categorical([labels_name] * table.n_obs)
    if table.obs.index.name in table.obs.columns:
        # Fractal names the index after the index key (e.g. "label"), which would clash with the instance column
        table.obs.index.name = None
    return TableModel.parse(table, region=labels_name, region_key=region_key, instance_key=instance_key)


def _table_to_fractal(table: AnnData, label_names: Iterable[str]) -> tuple[AnnData, dict[str, Any]]:
    """Prepare a table of a field for writing, together with its Fractal attributes.

    If the table annotates a single labels element of the field, it is written as a Fractal feature table (or with the
    Fractal type it was read with): the region path points to the labels element and the obs names are the label
    values (the original obs names are saved in an obs column and restored when reading).
    """
    fractal_attrs: dict[str, Any] = dict(table.uns.get(FRACTAL_TABLE_ATTRS_KEY, {}))
    table_out = table
    if FRACTAL_TABLE_ATTRS_KEY in table.uns:
        table_out = table.copy()
        del table_out.uns[FRACTAL_TABLE_ATTRS_KEY]

    annotated_labels = None
    if TableModel.ATTRS_KEY in table.uns:
        region, _, instance_key = get_table_keys(table)
        regions = region if isinstance(region, list) else [region]
        if len(regions) == 1 and regions[0] in set(label_names):
            annotated_labels = regions[0]

    if annotated_labels is not None:
        fractal_attrs.setdefault("type", "feature_table")
        if fractal_attrs["type"] not in FRACTAL_LABEL_TABLE_TYPES:
            fractal_attrs["type"] = "feature_table"
        instance_values = table.obs[instance_key]
        index_type = "int" if pd.api.types.is_integer_dtype(instance_values.dtype) else "str"
        fractal_attrs.update(
            {
                "region": {"path": f"../labels/{annotated_labels}"},
                "instance_key": instance_key,
                "index_key": instance_key,
                "index_type": index_type,
            }
        )
        label_obs_names = instance_values.astype(str).to_numpy()
        if not np.array_equal(table.obs_names.to_numpy().astype(str), label_obs_names):
            if table_out is table:
                table_out = table.copy()
            table_out.obs[ORIGINAL_OBS_NAMES_KEY] = table.obs_names.to_numpy().astype(str)
            table_out.obs_names = label_obs_names.tolist()
    elif fractal_attrs.get("type") in FRACTAL_LABEL_TABLE_TYPES:
        # the table was a Fractal label table but is no longer annotating a labels element of this field
        for key in ("region", "instance_key"):
            fractal_attrs.pop(key, None)
        fractal_attrs["type"] = "generic_table" if "region" not in fractal_attrs else fractal_attrs["type"]

    if fractal_attrs:
        fractal_attrs.setdefault("table_version", "1")
        fractal_attrs["backend"] = "anndata_v1"
    return table_out, fractal_attrs


def _write_tables(
    tables: Mapping[str, AnnData],
    parent: zarr.Group,
    label_names: Iterable[str],
    convert_table_strings_to_categoricals: bool,
) -> None:
    from spatialdata._io.io_table import write_table

    tables_group = parent.require_group("tables")
    label_names = list(label_names)
    for name, table in tables.items():
        table_out, fractal_attrs = _table_to_fractal(table, label_names)
        write_table(
            table=table_out,
            group=tables_group,
            name=name,
            convert_strings_to_categoricals=convert_table_strings_to_categoricals,
        )
        if fractal_attrs:
            table_group = _fresh(tables_group[name])  # type: ignore[arg-type]
            table_group.attrs.update(fractal_attrs)
    # the list of tables is required by the Fractal table specification to discover the tables
    _fresh(tables_group).attrs["tables"] = list(tables.keys())


def _read_tables(parent: zarr.Group, label_names: Iterable[str]) -> dict[str, AnnData]:
    from spatialdata._io.io_table import _read_table

    if "tables" not in parent:
        return {}
    tables_group = parent["tables"]
    assert isinstance(tables_group, zarr.Group)
    listed = tables_group.attrs.get("tables")
    names = [str(n) for n in listed] if isinstance(listed, list) else _child_groups(tables_group)
    label_names = list(label_names)
    tables: dict[str, AnnData] = {}
    for name in names:
        if name not in tables_group:
            logger.warning(f"Table {name!r} is listed in {tables_group.path!r} but is not present; skipping it.")
            continue
        table_group = tables_group[name]
        assert isinstance(table_group, zarr.Group)
        table_attrs = table_group.attrs.asdict()
        backend = table_attrs.get("backend")
        if table_attrs.get("encoding-type") != "anndata":
            logger.warning(
                f"Table {table_group.path!r} uses the table backend {backend!r}, which is not supported by "
                "SpatialData (only the AnnData backend is); skipping it."
            )
            continue
        if "version" in table_attrs:
            table = _read_table(table_group)
        else:
            # tables written by other tools (e.g. Fractal) do not have the SpatialData version attribute
            from anndata import read_zarr as read_anndata_zarr

            table = read_anndata_zarr(table_group)
        tables[name] = _table_from_fractal(table, table_attrs, label_names)
    return tables


# ---------------------------------------------------------------------------------------------------------------------
# fields
# ---------------------------------------------------------------------------------------------------------------------


def _n_levels(element: DataArray | DataTree) -> int:
    return len(element.children) if isinstance(element, DataTree) else 1


def _datatree_with_level_data(element: DataTree, levels: list[Any]) -> DataTree:
    """A copy of a multiscale image or labels element with new data (dask arrays) for its scale levels."""
    new = element.copy()
    for (scale, node), data in zip(new.children.items(), levels, strict=True):
        dataset = node.to_dataset()
        var = next(iter(dataset.data_vars))
        new[scale] = dataset.assign({var: dataset[var].copy(data=data)})
    return new


def _write_raster_with_references(
    element: DataArray | DataTree,
    write: Callable[[DataArray | DataTree], zarr.Group],
    referencer: RasterReferencer | None,
) -> None:
    """Write an image or labels element, referencing its scale levels read from Zarr (see `RasterReferencer`).

    `write` writes the element it is given and returns the group of the written element.
    """
    if referencer is None:
        write(element)
        return
    levels = [element.data] if isinstance(element, DataArray) else get_pyramid_levels(element, attr="data")
    placeholders, sources = referencer.detach(levels)
    if all(source is None for source in sources):
        write(element)
        return
    if isinstance(element, DataArray):
        written = write(element.copy(data=placeholders[0]))
    else:
        assert_type(element, DataTree)
        written = write(_datatree_with_level_data(element, placeholders))
    referencer.attach(_fresh(written), sources)


def write_field(
    sdata: SpatialData,
    group: zarr.Group,
    primary_image: str | None = None,
    coordinate_system: str = "global",
    space_unit: str | None = "micrometer",
    parsed_formats: dict[str, SpatialDataFormatType] | None = None,
    shapes_geometry_encoding: Literal["WKB", "geoarrow"] | None = None,
    raster_compressor: dict[Literal["lz4", "zstd"], int] | None = None,
    convert_table_strings_to_categoricals: bool = False,
    referencer: RasterReferencer | None = None,
) -> None:
    """Write a SpatialData object as a field of an HCS plate (see the module docstring for the layout).

    Parameters
    ----------
    sdata
        The SpatialData object of the field.
    group
        The (empty) zarr group of the field, i.e. ``plate/<row>/<column>/<field>``.
    primary_image
        Name of the image written as the OME-NGFF image of the field. If None, or if the field has no image with this
        name, the first image of the field (which is the primary image for fields read from a plate).
    coordinate_system
        The coordinate system (in physical units) used to compute the pixel size written in the OME-NGFF metadata.
    space_unit
        The unit of the spatial axes written in the OME-NGFF metadata.
    parsed_formats
        Element formats (see :func:`spatialdata._io.format._parse_formats`).
    shapes_geometry_encoding
        See :meth:`spatialdata.SpatialData.write`.
    raster_compressor
        See :meth:`spatialdata.SpatialData.write`.
    convert_table_strings_to_categoricals
        See :meth:`spatialdata.SpatialData.write`.
    referencer
        If given, the images and labels read from Zarr (and unchanged) are referenced instead of copied.
    """
    from spatialdata._core.spatialdata import SpatialData
    from spatialdata._io.format import _parse_formats

    if parsed_formats is None:
        parsed_formats = _parse_formats(None)
    if len(sdata.images) == 0:
        raise ValueError("A field of an HCS plate must contain at least one image (written as its OME-NGFF image).")
    if primary_image is None or primary_image not in sdata.images:
        # when reading a field, its primary image is the first image
        primary_image = next(iter(sdata.images))
    if primary_image not in sdata.images:
        raise KeyError(f"The primary image {primary_image!r} is not an image of the field.")
    sdata._validate_all_elements()

    write = SpatialData._write_element_to_groups
    common = {
        "parsed_formats": parsed_formats,
        "shapes_geometry_encoding": shapes_geometry_encoding,
        "raster_compressor": raster_compressor,
        "convert_table_strings_to_categoricals": convert_table_strings_to_categoricals,
    }
    # primary image: at the root of the field group
    image = sdata.images[primary_image]

    def write_primary_image(element: DataArray | DataTree) -> zarr.Group:
        write(element, "images", primary_image, group, group, group, **common)  # type: ignore[arg-type]
        _standardize_raster_metadata(group, element, "image", coordinate_system, space_unit)
        return group

    _write_raster_with_references(image, write_primary_image, referencer)

    for element_type, name, element in sdata.gen_elements():
        if element_type == "tables" or (element_type == "images" and name == primary_image):
            continue
        type_group = group.require_group(element_type)
        element_group = type_group.require_group(name)
        if element_type not in ("images", "labels"):
            write(element, element_type, name, group, type_group, element_group, **common)  # type: ignore[arg-type]
            continue

        def write_raster(
            raster: DataArray | DataTree, element_type: str = element_type, name: str = name
        ) -> zarr.Group:
            type_group = group.require_group(element_type)
            write(raster, element_type, name, group, type_group, type_group.require_group(name), **common)  # type: ignore[arg-type]
            written = _get_group(_fresh(type_group), name)
            if element_type == "labels":
                _standardize_raster_metadata(written, raster, "labels", coordinate_system, space_unit)
            return written

        assert isinstance(element, DataArray | DataTree)
        _write_raster_with_references(element, write_raster, referencer)

    # OME-NGFF requires the image-labels to have the same number of resolution levels as the image: the other labels
    # are only listed in the SpatialData metadata of the field (OME-NGFF readers ignore them)
    n_levels = _n_levels(image)
    ome_labels = [name for name, labels in sdata.labels.items() if _n_levels(labels) == n_levels]
    other_labels = [name for name in sdata.labels if name not in ome_labels]
    if other_labels:
        logger.info(
            f"The labels {other_labels} do not have the same number of resolution levels as the image "
            f"{primary_image!r} ({n_levels}): they are not listed as OME-NGFF image-labels (only SpatialData reads them)."
        )
    if len(sdata.labels):
        # OME-NGFF 0.5 requires the version in every group holding OME metadata
        labels_group = _fresh(_get_group(group, "labels"))
        labels_attrs = _attrs(labels_group)
        labels_attrs["ome"] = {"version": OME_VERSION, "labels": ome_labels}
        labels_group.attrs.put(labels_attrs)

    if len(sdata.tables):
        # only tables annotating OME-NGFF image-labels get the Fractal table attributes
        _write_tables(sdata.tables, group, ome_labels, convert_table_strings_to_categoricals)

    from spatialdata import __version__

    field = _fresh(group)
    field.attrs[FIELD_ATTRS_KEY] = {
        "version": PLATE_FORMAT_VERSION,
        "primary_image": primary_image,
        "spatialdata_software_version": __version__,
        "attrs": dict(sdata.attrs),
        **({"other_labels": other_labels} if other_labels else {}),
    }


def read_field(
    group: zarr.Group,
    selection: Iterable[str] | None = None,
    primary_image_name: str = "image",
) -> SpatialData:
    """Read a field of an HCS plate (written by SpatialData, or a generic OME-NGFF/Fractal field) as SpatialData.

    Parameters
    ----------
    group
        The zarr group of the field.
    selection
        Element types to read (``images``, ``labels``, ``points``, ``shapes``, ``tables``). Default: all.
    primary_image_name
        Name given to the OME-NGFF image of the field when it was not written by SpatialData.

    Returns
    -------
    The SpatialData object of the field.
    """
    from spatialdata._core.spatialdata import SpatialData
    from spatialdata._io.io_points import _read_points
    from spatialdata._io.io_shapes import _read_shapes

    selector = {"images", "labels", "points", "shapes", "tables"} if selection is None else set(selection)
    field_attrs = _attrs(group).get(FIELD_ATTRS_KEY)
    field_attrs = dict(field_attrs) if isinstance(field_attrs, Mapping) else {}
    primary = str(field_attrs.get("primary_image", primary_image_name))

    images: dict[str, Any] = {}
    labels: dict[str, Any] = {}
    points: dict[str, Any] = {}
    shapes: dict[str, Any] = {}

    if "images" in selector:
        if "multiscales" in _ome_attrs(group):
            images[primary] = _read_raster(group, "image")
        if "images" in group:
            images_group = group["images"]
            assert isinstance(images_group, zarr.Group)
            for name in _child_groups(images_group):
                images[name] = _read_raster(images_group[name], "image")  # type: ignore[arg-type]

    label_names: list[str] = []
    if "labels" in group:
        labels_group = group["labels"]
        assert isinstance(labels_group, zarr.Group)
        listed = _ome_attrs(labels_group).get("labels")
        label_names = [str(n) for n in listed] if isinstance(listed, list) else _child_groups(labels_group)
        label_names += [str(n) for n in field_attrs.get("other_labels", []) if str(n) not in label_names]
        if "labels" in selector:
            for name in label_names:
                if name in labels_group:
                    labels[name] = _read_raster(_get_group(labels_group, name), "labels")
                else:
                    logger.warning(f"Labels {name!r} listed in {labels_group.path!r} are not present; skipping.")

    for element_type, reader, container in (("points", _read_points, points), ("shapes", _read_shapes, shapes)):
        if element_type in selector and element_type in group:
            type_group = _get_group(group, element_type)
            for name in _child_groups(type_group):
                container[name] = reader(_get_group(type_group, name))  # type: ignore[operator]

    tables = _read_tables(group, label_names) if "tables" in selector else {}

    attrs = cast("dict[str, JSONValue]", dict(field_attrs.get("attrs", {})))
    with warnings.catch_warnings():
        if "labels" not in selector:
            warnings.filterwarnings("ignore", message="The table is annotating")
        return SpatialData(images=images, labels=labels, points=points, shapes=shapes, tables=tables, attrs=attrs)


# ---------------------------------------------------------------------------------------------------------------------
# plates
# ---------------------------------------------------------------------------------------------------------------------


def is_plate_group(group: zarr.Group) -> bool:
    """Whether a zarr group holds an OME-NGFF HCS plate (``ome.plate`` for OME-NGFF 0.5, ``plate`` for 0.4)."""
    return isinstance(_ome_attrs(group).get("plate"), Mapping)


def is_screen_group(group: zarr.Group) -> bool:
    """Whether a zarr group holds a screen (a collection of plates) written by SpatialData."""
    return isinstance(_attrs(group).get(SCREEN_ATTRS_KEY), Mapping)


def _validate_ome(model: Any, attrs: Mapping[str, Any], what: str) -> None:
    """Validate OME-NGFF metadata with ``ome-zarr-models``; invalid metadata is reported but tolerated when reading."""
    import pydantic

    try:
        model.model_validate(dict(attrs))
    except pydantic.ValidationError as e:
        logger.warning(f"The OME-NGFF metadata of {what} is not valid; reading it anyway. Details: {e}")


def _validate_plate_attrs(root: zarr.Group) -> None:
    attrs = _attrs(root)
    ome = attrs.get("ome")
    if isinstance(ome, Mapping):
        from ome_zarr_models.v05.hcs import HCSAttrs as HCSAttrsV05

        _validate_ome(HCSAttrsV05, ome, f"the plate {root.path!r}")
    else:
        from ome_zarr_models.v04.hcs import HCSAttrs as HCSAttrsV04

        _validate_ome(HCSAttrsV04, {k: v for k, v in attrs.items() if k == "plate"}, f"the plate {root.path!r}")


def _validate_well_attrs(well: zarr.Group) -> None:
    attrs = _attrs(well)
    ome = attrs.get("ome")
    if isinstance(ome, Mapping):
        from ome_zarr_models.v05.well import WellAttrs as WellAttrsV05

        _validate_ome(WellAttrsV05, ome, f"the well {well.path!r}")
    else:
        from ome_zarr_models.v04.well import WellAttrs as WellAttrsV04

        _validate_ome(WellAttrsV04, {k: v for k, v in attrs.items() if k == "well"}, f"the well {well.path!r}")


def _open_root(target: str | Path | zarr.abc.store.Store | zarr.Group, overwrite: bool) -> tuple[zarr.Group, bool]:
    """Open (create) the root group of a plate or screen; returns the group and whether it is in a local directory."""
    from spatialdata._core.spatialdata import _open_or_create_root_group

    if isinstance(target, zarr.storage.LocalStore):
        target = Path(target.root)
    if isinstance(target, str | Path):
        path = Path(target)
        if path.exists() and not overwrite:
            raise ValueError(f"The path {path} already exists. Use `overwrite=True` to overwrite it.")
        if path.exists() and overwrite:
            import shutil

            shutil.rmtree(path) if path.is_dir() else path.unlink()
        store = _resolve_zarr_store(path)
        return zarr.create_group(store=store, overwrite=True, zarr_format=3), True
    root = _open_or_create_root_group(target, overwrite=overwrite, zarr_format=3)
    return root, _get_local_store_root(root.store) is not None


def _open_for_reading(store: str | Path | zarr.abc.store.Store | zarr.Group) -> zarr.Group:
    return store if isinstance(store, zarr.Group) else zarr.open_group(_resolve_zarr_store(store), mode="r")


def _parse_write_formats(
    sdata_formats: SpatialDataFormatType | list[SpatialDataFormatType] | None,
    raster_compressor: dict[Literal["lz4", "zstd"], int] | None,
) -> dict[str, SpatialDataFormatType]:
    from spatialdata._io._utils import _validate_compressor_args
    from spatialdata._io.format import _parse_formats

    _validate_compressor_args(raster_compressor)
    parsed = _parse_formats(sdata_formats)
    if parsed["SpatialData"].zarr_format != 3:
        raise ValueError("HCS plates are written with OME-NGFF 0.5 (Zarr v3); please use a Zarr v3 container format.")
    return parsed


def _referencer(root: zarr.Group, reference: bool) -> RasterReferencer | None:
    """The referencer used to write to `root`: only for Icechunk stores, and if referencing is requested."""
    from spatialdata._io.io_icechunk import RasterReferencer

    return RasterReferencer.for_store(root.store) if reference else None


def _log_references(referencer: RasterReferencer | None) -> None:
    if referencer is not None and referencer.report.virtual_chunks:
        logger.info(f"Images and labels read from Zarr were referenced instead of copied: {referencer.report}.")


def _consolidate(root: zarr.Group, consolidate_metadata: bool) -> None:
    if consolidate_metadata and _supports_consolidated_metadata(root.store):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=zarr.errors.ZarrUserWarning)
            zarr.consolidate_metadata(root.store, path=root.path or None)


def _plate_metadata(plate: SpatialDataPlate) -> dict[str, Any]:
    """OME-NGFF 0.5 plate metadata, validated with ``ome-zarr-models``."""
    from ome_zarr_models.v05.hcs import HCSAttrs

    wells = []
    for well_key in plate.well_keys:
        row, column = well_key.split("/")
        wells.append({"path": well_key, "rowIndex": plate.rows.index(row), "columnIndex": plate.columns.index(column)})
    field_count = max((len(f) for f in plate.wells.values()), default=0)
    plate_meta: dict[str, Any] = {
        "name": plate.name,
        "rows": [{"name": r} for r in plate.rows],
        "columns": [{"name": c} for c in plate.columns],
        "wells": wells,
        "field_count": field_count or None,
        "acquisitions": plate.acquisitions or None,
        "version": OME_VERSION,
    }
    validated = HCSAttrs.model_validate({"version": OME_VERSION, "plate": plate_meta})
    return validated.model_dump(exclude_none=True, mode="json")


def _write_plate_to_group(
    plate: SpatialDataPlate,
    root: zarr.Group,
    parsed: dict[str, SpatialDataFormatType],
    coordinate_system: str,
    space_unit: str | None,
    primary_image: str | None,
    shapes_geometry_encoding: Literal["WKB", "geoarrow"] | None,
    raster_compressor: dict[Literal["lz4", "zstd"], int] | None,
    convert_table_strings_to_categoricals: bool,
    referencer: RasterReferencer | None,
) -> None:
    from ome_zarr_models.v05.well import WellAttrs

    from spatialdata import __version__

    root.attrs.put(
        {
            **plate.attrs,
            "ome": _plate_metadata(plate),
            PLATE_ATTRS_KEY: {"version": PLATE_FORMAT_VERSION, "spatialdata_software_version": __version__},
        }
    )
    for well_key, fields in plate.wells.items():
        row, column = well_key.split("/")
        well_group = root.require_group(row).require_group(column)
        images_meta = []
        for field_name in fields:
            image_meta: dict[str, Any] = {"path": field_name}
            acquisition = plate.field_acquisitions.get(f"{well_key}/{field_name}")
            if acquisition is not None:
                image_meta["acquisition"] = acquisition
            images_meta.append(image_meta)
        well_attrs = WellAttrs.model_validate(
            {"version": OME_VERSION, "well": {"images": images_meta, "version": OME_VERSION}}
        )
        well_group.attrs.put({"ome": well_attrs.model_dump(exclude_none=True, mode="json")})
        for field_name, sdata in fields.items():
            write_field(
                sdata,
                well_group.create_group(field_name),
                primary_image=primary_image,
                coordinate_system=coordinate_system,
                space_unit=space_unit,
                parsed_formats=parsed,
                shapes_geometry_encoding=shapes_geometry_encoding,
                raster_compressor=raster_compressor,
                convert_table_strings_to_categoricals=convert_table_strings_to_categoricals,
                referencer=referencer,
            )
    if len(plate.tables):
        _write_tables(plate.tables, root, (), convert_table_strings_to_categoricals)


def write_plate(
    plate: SpatialDataPlate,
    target: str | Path | zarr.abc.store.Store | zarr.Group,
    overwrite: bool = False,
    consolidate_metadata: bool = True,
    coordinate_system: str = "global",
    space_unit: str | None = "micrometer",
    primary_image: str | None = None,
    sdata_formats: SpatialDataFormatType | list[SpatialDataFormatType] | None = None,
    shapes_geometry_encoding: Literal["WKB", "geoarrow"] | None = None,
    raster_compressor: dict[Literal["lz4", "zstd"], int] | None = None,
    convert_table_strings_to_categoricals: bool = False,
    reference: bool = True,
) -> None:
    """Write a plate; see :meth:`spatialdata.hcs.SpatialDataPlate.write`."""
    from spatialdata._io.format import resolve_formats_for_store

    parsed = _parse_write_formats(sdata_formats, raster_compressor)
    root, is_local = _open_root(target, overwrite=overwrite)
    if not is_local:
        parsed = resolve_formats_for_store(parsed, sdata_formats)
    referencer = _referencer(root, reference)
    _write_plate_to_group(
        plate,
        root,
        parsed,
        coordinate_system=coordinate_system,
        space_unit=space_unit,
        primary_image=primary_image,
        shapes_geometry_encoding=shapes_geometry_encoding,
        raster_compressor=raster_compressor,
        convert_table_strings_to_categoricals=convert_table_strings_to_categoricals,
        referencer=referencer,
    )
    _consolidate(root, consolidate_metadata)
    _log_references(referencer)


def read_plate(
    store: str | Path | zarr.abc.store.Store | zarr.Group,
    wells: Iterable[str] | None = None,
    fields: Iterable[str] | None = None,
    selection: Iterable[str] | None = None,
    primary_image_name: str = "image",
) -> SpatialDataPlate:
    """Read an OME-NGFF HCS plate, written by SpatialData or by other tools such as Fractal/ngio.

    The plate and well metadata are validated with ``ome-zarr-models``; invalid metadata only raises a warning.

    Parameters
    ----------
    store
        Path, URL, zarr store (e.g. the store of an Icechunk session) or zarr group of the plate.
    wells
        Wells to read, as ``"<row>/<column>"`` (e.g. ``["B/03", "C/05"]``). Default: all the wells.
    fields
        Fields to read, as ``"<row>/<column>/<field>"`` (combined with ``wells``). Default: all the fields.
    selection
        Element types to read in each field (``images``, ``labels``, ``points``, ``shapes``, ``tables``). Default: all.
    primary_image_name
        Name given to the OME-NGFF image of each field when the plate was not written by SpatialData.

    Returns
    -------
    The plate. The images and labels are loaded lazily.
    """
    from spatialdata._core.hcs import SpatialDataPlate

    root = _open_for_reading(store)
    if not is_plate_group(root):
        raise ValueError(f"The zarr group {root.path!r} does not hold an OME-NGFF HCS plate (no 'plate' metadata).")
    _validate_plate_attrs(root)
    plate_meta = _ome_attrs(root)["plate"]
    assert isinstance(plate_meta, Mapping)

    well_filter = None if wells is None else {w.strip("/") for w in wells}
    field_filter = None if fields is None else {f.strip("/") for f in fields}
    plate_fields: dict[str, SpatialData] = {}
    field_acquisitions: dict[str, Any] = {}
    for well in plate_meta.get("wells", []):
        well_key = str(well["path"]).strip("/")
        if well_filter is not None and well_key not in well_filter:
            continue
        if field_filter is not None and not any(f.startswith(f"{well_key}/") for f in field_filter):
            continue
        if well_key not in root:
            logger.warning(f"Well {well_key!r} is listed in the plate metadata but is not present; skipping it.")
            continue
        well_group = _get_group(root, well_key)
        _validate_well_attrs(well_group)
        well_meta = _ome_attrs(well_group).get("well", {})
        assert isinstance(well_meta, Mapping)
        for image in well_meta.get("images", []):
            field_name = str(image["path"])
            key = f"{well_key}/{field_name}"
            if field_filter is not None and key not in field_filter:
                continue
            plate_fields[key] = read_field(
                _get_group(well_group, field_name), selection=selection, primary_image_name=primary_image_name
            )
            if image.get("acquisition") is not None:
                field_acquisitions[key] = image["acquisition"]

    tables = _read_tables(root, ()) if selection is None or "tables" in set(selection) else {}
    root_attrs = _attrs(root)
    attrs = {k: v for k, v in root_attrs.items() if k not in ("ome", PLATE_ATTRS_KEY, "plate", "multiscales")}
    return SpatialDataPlate(
        fields=plate_fields,
        name=plate_meta.get("name"),
        rows=[str(r["name"]) for r in plate_meta.get("rows", [])],
        columns=[str(c["name"]) for c in plate_meta.get("columns", [])],
        acquisitions=list(plate_meta.get("acquisitions", [])) or None,
        field_acquisitions=field_acquisitions,
        tables=tables,
        attrs=attrs,
    )


# ---------------------------------------------------------------------------------------------------------------------
# screens (collections of plates)
# ---------------------------------------------------------------------------------------------------------------------


def _screen_attrs(attrs: Mapping[str, Any], plate_names: list[str]) -> dict[str, Any]:
    from spatialdata import __version__

    return {
        **attrs,
        SCREEN_ATTRS_KEY: {
            "version": PLATE_FORMAT_VERSION,
            "plates": plate_names,
            "spatialdata_software_version": __version__,
        },
    }


def write_screen(
    screen: SpatialDataScreen,
    target: str | Path | zarr.abc.store.Store | zarr.Group,
    overwrite: bool = False,
    consolidate_metadata: bool = True,
    coordinate_system: str = "global",
    space_unit: str | None = "micrometer",
    primary_image: str | None = None,
    sdata_formats: SpatialDataFormatType | list[SpatialDataFormatType] | None = None,
    shapes_geometry_encoding: Literal["WKB", "geoarrow"] | None = None,
    raster_compressor: dict[Literal["lz4", "zstd"], int] | None = None,
    convert_table_strings_to_categoricals: bool = False,
    reference: bool = True,
) -> None:
    """Write a screen; see :meth:`spatialdata.hcs.SpatialDataScreen.write`."""
    from spatialdata._io.format import resolve_formats_for_store

    parsed = _parse_write_formats(sdata_formats, raster_compressor)
    root, is_local = _open_root(target, overwrite=overwrite)
    if not is_local:
        parsed = resolve_formats_for_store(parsed, sdata_formats)
    referencer = _referencer(root, reference)
    root.attrs.put(_screen_attrs(screen.attrs, screen.plate_names))
    for name in screen.plate_names:
        _write_plate_to_group(
            screen[name],
            root.create_group(name),
            parsed,
            coordinate_system=coordinate_system,
            space_unit=space_unit,
            primary_image=primary_image,
            shapes_geometry_encoding=shapes_geometry_encoding,
            raster_compressor=raster_compressor,
            convert_table_strings_to_categoricals=convert_table_strings_to_categoricals,
            referencer=referencer,
        )
    if len(screen.tables):
        _write_tables(screen.tables, root, (), convert_table_strings_to_categoricals)
    _consolidate(root, consolidate_metadata)
    _log_references(referencer)


def append_plate(
    target: str | Path | zarr.abc.store.Store | zarr.Group,
    name: str,
    plate: SpatialDataPlate,
    overwrite: bool = False,
    consolidate_metadata: bool = True,
    coordinate_system: str = "global",
    space_unit: str | None = "micrometer",
    primary_image: str | None = None,
    sdata_formats: SpatialDataFormatType | list[SpatialDataFormatType] | None = None,
    shapes_geometry_encoding: Literal["WKB", "geoarrow"] | None = None,
    raster_compressor: dict[Literal["lz4", "zstd"], int] | None = None,
    convert_table_strings_to_categoricals: bool = False,
    reference: bool = True,
) -> None:
    """Add a plate to a screen on disk (creating the screen if the target is empty), without rewriting other plates.

    Combined with Icechunk, each new plate can be added in its own commit, e.g. as plates are acquired.

    Parameters
    ----------
    target
        Path, zarr store (e.g. the store of a writable Icechunk session) or zarr group of the screen.
    name
        Name of the plate in the screen (a valid zarr group name, e.g. ``"plate_001"``).
    plate
        The plate.
    overwrite
        Whether to replace a plate with the same name.
    consolidate_metadata
        Whether to consolidate the zarr metadata (only for stores supporting it).
    coordinate_system
        See :meth:`spatialdata.hcs.SpatialDataPlate.write`.
    space_unit
        See :meth:`spatialdata.hcs.SpatialDataPlate.write`.
    primary_image
        See :meth:`spatialdata.hcs.SpatialDataPlate.write`.
    sdata_formats
        See :meth:`spatialdata.SpatialData.write`.
    shapes_geometry_encoding
        See :meth:`spatialdata.SpatialData.write`.
    raster_compressor
        See :meth:`spatialdata.SpatialData.write`.
    convert_table_strings_to_categoricals
        See :meth:`spatialdata.SpatialData.write`.
    reference
        See :meth:`spatialdata.hcs.SpatialDataPlate.write`.
    """
    from spatialdata._core.hcs import _validate_plate_name
    from spatialdata._io.format import resolve_formats_for_store

    _validate_plate_name(name)
    parsed = _parse_write_formats(sdata_formats, raster_compressor)
    if isinstance(target, zarr.Group):
        root = target
    else:
        store = _resolve_zarr_store(Path(target.root) if isinstance(target, zarr.storage.LocalStore) else target)
        root = zarr.open_group(store, mode="a", zarr_format=3, use_consolidated=False)
    if _get_local_store_root(root.store) is None:
        parsed = resolve_formats_for_store(parsed, sdata_formats)
    referencer = _referencer(root, reference)
    plate_names = _prepare_screen_for_plate(root, name, overwrite)
    _write_plate_to_group(
        plate,
        root.create_group(name),
        parsed,
        coordinate_system=coordinate_system,
        space_unit=space_unit,
        primary_image=primary_image,
        shapes_geometry_encoding=shapes_geometry_encoding,
        raster_compressor=raster_compressor,
        convert_table_strings_to_categoricals=convert_table_strings_to_categoricals,
        referencer=referencer,
    )
    _register_plate_in_screen(root, name, plate_names, consolidate_metadata)
    _log_references(referencer)


def _prepare_screen_for_plate(root: zarr.Group, name: str, overwrite: bool) -> list[str]:
    """Make `root` a screen (if empty) ready to receive the plate `name`; returns the names of its plates."""
    if not is_screen_group(root):
        if len(list(root.keys())) or is_plate_group(root):
            raise ValueError(f"The zarr group {root.path!r} is not empty and is not a screen.")
        root.attrs.put(_screen_attrs({}, []))
    screen_meta = dict(_attrs(root)[SCREEN_ATTRS_KEY])
    plate_names = [str(n) for n in screen_meta.get("plates", [])]
    if name in root:
        if not overwrite:
            raise ValueError(f"The screen already has a plate {name!r}. Use `overwrite=True` to replace it.")
        del root[name]
    return plate_names


def _register_plate_in_screen(root: zarr.Group, name: str, plate_names: list[str], consolidate_metadata: bool) -> None:
    if name not in plate_names:
        plate_names.append(name)
    root = _fresh(root)
    attrs = {k: v for k, v in _attrs(root).items() if k != SCREEN_ATTRS_KEY}
    root.attrs.put(_screen_attrs(attrs, plate_names))
    _consolidate(root, consolidate_metadata)


def register_plate(
    store: icechunk.IcechunkStore,
    source: str | Path,
    name: str | None = None,
    storage_options: Mapping[str, Any] | None = None,
    checksum: bool = True,
    upgrade_ome: bool = True,
    overwrite: bool = False,
) -> ReferenceReport:
    """Add an existing OME-NGFF HCS plate (e.g. written by Fractal, on S3) to an Icechunk repository without copying it.

    The metadata of the plate is written into the repository (OME-NGFF 0.4 plates are converted to OME-NGFF 0.5),
    its images and labels are referenced (the data stays where it is), and the arrays that cannot be referenced (the
    strings of Zarr v2 tables) are copied. See :func:`spatialdata.icechunk.reference_zarr`. The plate can then be read
    with :func:`read_plate` or, as part of a screen, with :func:`read_screen`.

    Parameters
    ----------
    store
        The store of a writable Icechunk session (call ``session.commit()`` afterwards). The repository must be allowed
        to reference the location of the plate (see :func:`spatialdata.icechunk.create_repository`).
    source
        URL or path of the plate, e.g. ``"s3://bucket-a/plate_1.zarr"``.
    name
        Name of the plate in the screen held by the repository (e.g. ``"plate_001"``); the plate is added to the
        screen, which is created if the repository is empty. If None, the plate is placed at the root of the
        repository (which must be empty).
    storage_options
        Options of the ``fsspec`` filesystem used to list the source (e.g. S3 credentials).
    checksum
        Whether to store the last-modified time of each referenced object, so that reading fails if it is modified.
    upgrade_ome
        Whether to convert OME-NGFF 0.4 metadata to OME-NGFF 0.5.
    overwrite
        Whether to replace a plate with the same name.

    Returns
    -------
    A summary of what was referenced and copied.
    """
    from spatialdata._core.hcs import _validate_plate_name
    from spatialdata._io.io_icechunk import _open_source_group, reference_zarr

    if not is_plate_group(_open_source_group(source, storage_options)):
        raise ValueError(f"{source!r} is not an OME-NGFF HCS plate.")
    root = zarr.open_group(store, mode="a", zarr_format=3, use_consolidated=False)
    if name is None:
        if len(list(root.keys())) or len(root.attrs):
            raise ValueError("The store is not empty: give a `name` to add the plate to the screen of the store.")
        report = reference_zarr(
            source, store, storage_options=storage_options, checksum=checksum, upgrade_ome=upgrade_ome
        )
    else:
        _validate_plate_name(name)
        plate_names = _prepare_screen_for_plate(root, name, overwrite)
        report = reference_zarr(
            source, store, path=name, storage_options=storage_options, checksum=checksum, upgrade_ome=upgrade_ome
        )
        _register_plate_in_screen(root, name, plate_names, consolidate_metadata=False)
    return report


def _discover_plates(root: zarr.Group) -> list[str]:
    """The plates of a screen: those listed in its metadata, then any other child group holding a plate."""
    listed = _attrs(root).get(SCREEN_ATTRS_KEY, {}).get("plates", [])
    names = [str(n) for n in listed if str(n) in root]
    for name in sorted(_child_groups(root)):
        if name not in names and name != "tables" and is_plate_group(_get_group(root, name)):
            names.append(name)
    return names


def read_screen(
    store: str | Path | zarr.abc.store.Store | zarr.Group,
    plates: Iterable[str] | None = None,
    wells: Iterable[str] | None = None,
    fields: Iterable[str] | None = None,
    selection: Iterable[str] | None = None,
    primary_image_name: str = "image",
) -> SpatialDataScreen:
    """Read a screen: a zarr group whose child groups are OME-NGFF HCS plates (e.g. written by SpatialData or Fractal).

    The plates are read lazily: each plate is only read when it is first accessed (``screen["plate_001"]``).

    Parameters
    ----------
    store
        Path, URL, zarr store (e.g. the store of an Icechunk session) or zarr group of the screen.
    plates
        Plates to include. Default: all the plates.
    wells
        Wells to read in each plate; see :func:`spatialdata.hcs.read_plate`.
    fields
        Fields to read in each plate; see :func:`spatialdata.hcs.read_plate`.
    selection
        Element types to read in each field; see :func:`spatialdata.hcs.read_plate`.
    primary_image_name
        See :func:`spatialdata.hcs.read_plate`.

    Returns
    -------
    The screen.
    """
    from spatialdata._core.hcs import SpatialDataScreen

    root = _open_for_reading(store)
    names = _discover_plates(root)
    if plates is not None:
        wanted = list(plates)
        missing = [p for p in wanted if p not in names]
        if missing:
            raise KeyError(f"The screen has no plates {missing}; available plates: {names}.")
        names = [n for n in names if n in wanted]
    wells = None if wells is None else list(wells)
    fields = None if fields is None else list(fields)
    selection = None if selection is None else list(selection)

    def loader(name: str) -> Callable[[], SpatialDataPlate]:
        return lambda: read_plate(
            _get_group(root, name),
            wells=wells,
            fields=fields,
            selection=selection,
            primary_image_name=primary_image_name,
        )

    tables = _read_tables(root, ()) if selection is None or "tables" in selection else {}
    attrs = {k: v for k, v in _attrs(root).items() if k != SCREEN_ATTRS_KEY}
    return SpatialDataScreen({name: loader(name) for name in names}, tables=tables, attrs=attrs)
