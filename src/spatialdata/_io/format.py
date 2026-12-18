from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import ome_zarr.format
import zarr
from ome_zarr.format import (
    Format,
    FormatV01,
    FormatV02,
    FormatV03,
    FormatV04,
    FormatV05,
)
from shapely import GeometryType

from spatialdata.models.models import ATTRS_KEY, PointsModel, ShapesModel

CoordinateTransform_t = list[dict[str, Any]]

Shapes_s = ShapesModel()
Points_s = PointsModel()


def _parse_version(group: zarr.Group, expect_attrs_key: bool) -> str | None:
    """
    Parse the version of the spatialdata encoding for the given element.

    Parameters
    ----------
    group
        The Zarr group where the element is stored.
    expect_attrs_key
        Boolean flag indicating where the version key-value store is located:

            - If True: the version is stored under .attrs[ATTRS_KEY] of the Zarr group.
            - If False: the version is stored directly in .attrs of the Zarr group.

    Returns
    -------
    str | None
        The encoding version string if found, otherwise None.
    """
    if expect_attrs_key and ATTRS_KEY not in group.attrs:
        return None
    attrs_key_group = group.attrs[ATTRS_KEY] if expect_attrs_key else group.attrs
    if not isinstance(attrs_key_group, Mapping):
        raise TypeError(f"Expected a mapping of attributes, got {type(attrs_key_group)!r}.")
    version_found = "version" in attrs_key_group
    if not version_found:
        return None
    version = attrs_key_group["version"]
    assert isinstance(version, str)
    return version


class CoordinateMixinV01:
    def generate_coordinate_transformations(self, shapes: list[tuple[Any]]) -> None | list[list[dict[str, Any]]]:
        data_shape = shapes[0]
        coordinate_transformations: list[list[dict[str, Any]]] = []
        # calculate minimal 'scale' transform based on pyramid dims
        for shape in shapes:
            assert len(shape) == len(data_shape)
            scale = [full / level for full, level in zip(data_shape, shape, strict=True)]
            from spatialdata.transformations.ngff.ngff_transformations import NgffScale

            coordinate_transformations.append([NgffScale(scale=scale).to_dict()])
        return coordinate_transformations

    def validate_coordinate_transformations(
        self,
        ndim: int,
        nlevels: int,
        coordinate_transformations: None | list[list[dict[str, Any]]] = None,
    ) -> None:
        """
        Validate that a list of dicts contains a 'scale' transformation.

        Raises ValueError if no 'scale' found or doesn't match ndim
        :param ndim:Number of image dimensions.
        """
        if coordinate_transformations is None:
            raise ValueError("coordinate_transformations must be provided")
        ct_count = len(coordinate_transformations)
        if ct_count != nlevels:
            raise ValueError(f"coordinate_transformations count: {ct_count} must match datasets {nlevels}")
        for transformations in coordinate_transformations:
            assert isinstance(transformations, list)
            types = [t.get("type", None) for t in transformations]
            if any(t is None for t in types):
                raise ValueError(f"Missing type in: {transformations}")

            # new validation
            import json

            json0 = [json.dumps(t) for t in transformations]
            from spatialdata.transformations.ngff.ngff_transformations import (
                NgffBaseTransformation,
            )

            parsed = [NgffBaseTransformation.from_dict(t) for t in transformations]
            json1 = [json.dumps(p.to_dict()) for p in parsed]
            import numpy as np

            assert np.all([j0 == j1 for j0, j1 in zip(json0, json1, strict=True)])


class PointsAttrsMixinV01:
    def attrs_from_dict(self, metadata: dict[str, Any]) -> dict[str, dict[str, Any]]:
        if Points_s.ATTRS_KEY not in metadata:
            raise KeyError(f"Missing key {Points_s.ATTRS_KEY} in points metadata.")
        metadata_ = metadata[Points_s.ATTRS_KEY]
        assert self.spatialdata_format_version == metadata_["version"]  # type: ignore[attr-defined]
        d = {}
        if Points_s.FEATURE_KEY in metadata_:
            d[Points_s.FEATURE_KEY] = metadata_[Points_s.FEATURE_KEY]
        if Points_s.INSTANCE_KEY in metadata_:
            d[Points_s.INSTANCE_KEY] = metadata_[Points_s.INSTANCE_KEY]
        return d

    def attrs_to_dict(self, data: dict[str, Any]) -> dict[str, dict[str, Any]]:
        d = {}
        if Points_s.ATTRS_KEY in data:
            if Points_s.INSTANCE_KEY in data[Points_s.ATTRS_KEY]:
                d[Points_s.INSTANCE_KEY] = data[Points_s.ATTRS_KEY][Points_s.INSTANCE_KEY]
            if Points_s.FEATURE_KEY in data[Points_s.ATTRS_KEY]:
                d[Points_s.FEATURE_KEY] = data[Points_s.ATTRS_KEY][Points_s.FEATURE_KEY]
        return d


class SpatialDataContainerFormatV01(FormatV04):
    @property
    def spatialdata_format_version(self) -> str:
        return "0.1"

    def attrs_from_dict(self, metadata: dict[str, Any]) -> dict[str, Any]:
        return {}

    def attrs_to_dict(self) -> dict[str, str | dict[str, Any]]:
        from spatialdata import __version__

        return {"spatialdata_software_version": __version__}


class SpatialDataContainerFormatV02(FormatV05):
    @property
    def spatialdata_format_version(self) -> str:
        return "0.2"

    def attrs_from_dict(self, metadata: dict[str, Any]) -> dict[str, Any]:
        return {}

    def attrs_to_dict(self) -> dict[str, str | dict[str, Any]]:
        from spatialdata import __version__

        return {"spatialdata_software_version": __version__}


class RasterFormatV01(FormatV04, CoordinateMixinV01):
    """Formatter for raster data."""

    # eventually we are fully compliant with NGFF and we can drop SPATIALDATA_FORMAT_VERSION and simply rely on
    # "version"; still, until the coordinate transformations make it into NGFF, we need to have our extension
    @property
    def spatialdata_format_version(self) -> str:
        return "0.1"

    @property
    def version(self) -> str:
        return "0.4"


class RasterFormatV02(RasterFormatV01):
    @property
    def spatialdata_format_version(self) -> str:
        return "0.2"

    @property
    def version(self) -> str:
        # 0.1 -> 0.2 changed the version string for the NGFF format, from 0.4 to 0.6-dev-spatialdata as discussed here
        # https://github.com/scverse/spatialdata/pull/849
        return "0.4-dev-spatialdata"


class RasterFormatV03(FormatV05, CoordinateMixinV01):
    @property
    def spatialdata_format_version(self) -> str:
        return "0.3"

    @property
    def version(self) -> str:
        # 0.1 -> 0.2 changed the version string for the NGFF format, from 0.4 to 0.6-dev-spatialdata as discussed here
        # https://github.com/scverse/spatialdata/pull/849
        return "0.5-dev-spatialdata"


class ShapesFormatV01(FormatV04):
    """Formatter for shapes."""

    @property
    def spatialdata_format_version(self) -> str:
        return "0.1"

    def attrs_from_dict(self, metadata: dict[str, Any]) -> GeometryType:
        if Shapes_s.ATTRS_KEY not in metadata:
            raise KeyError(f"Missing key {Shapes_s.ATTRS_KEY} in shapes metadata.")
        metadata_ = metadata[Shapes_s.ATTRS_KEY]
        if Shapes_s.GEOS_KEY not in metadata_:
            raise KeyError(f"Missing key {Shapes_s.GEOS_KEY} in shapes metadata.")
        for k in [Shapes_s.TYPE_KEY, Shapes_s.NAME_KEY]:
            if k not in metadata_[Shapes_s.GEOS_KEY]:
                raise KeyError(f"Missing key {k} in shapes metadata.")

        typ = GeometryType(metadata_[Shapes_s.GEOS_KEY][Shapes_s.TYPE_KEY])
        assert typ.name == metadata_[Shapes_s.GEOS_KEY][Shapes_s.NAME_KEY]
        assert self.spatialdata_format_version == metadata_["version"]
        return typ

    def attrs_to_dict(self, geometry: GeometryType) -> dict[str, str | dict[str, Any]]:
        return {
            Shapes_s.GEOS_KEY: {
                Shapes_s.NAME_KEY: geometry.name,
                Shapes_s.TYPE_KEY: geometry.value,
            }
        }


class ShapesFormatV02(FormatV04):
    """Formatter for shapes."""

    @property
    def spatialdata_format_version(self) -> str:
        return "0.2"

    # no need for attrs_from_dict as we are not saving metadata except for the coordinate transformations
    def attrs_to_dict(self, data: dict[str, Any]) -> dict[str, str | dict[str, Any]]:
        return {}


class ShapesFormatV03(FormatV05):
    """Formatter for shapes."""

    @property
    def spatialdata_format_version(self) -> str:
        return "0.3"

    # no need for attrs_from_dict as we are not saving metadata except for the coordinate transformations
    def attrs_to_dict(self, data: dict[str, Any]) -> dict[str, str | dict[str, Any]]:
        return {}


class ShapesFormatV04(FormatV05):
    """Formatter for shapes, encoded natively in Zarr (no Parquet file).

    The geometries are stored as a variable-length bytes array of WKB-encoded geometries and all the other columns,
    together with the index, are stored following the AnnData ``dataframe`` encoding specification. Since only Zarr
    arrays and groups are used, this format can be written to any Zarr v3 store, including object stores and
    transactional stores such as Icechunk, which cannot hold Parquet files.
    """

    @property
    def spatialdata_format_version(self) -> str:
        return "0.4"

    # no need for attrs_from_dict as we are not saving metadata except for the coordinate transformations
    def attrs_to_dict(self, data: dict[str, Any]) -> dict[str, str | dict[str, Any]]:
        return {}


class PointsFormatV01(FormatV04, PointsAttrsMixinV01):
    """Formatter for points."""

    @property
    def spatialdata_format_version(self) -> str:
        return "0.1"


class PointsFormatV02(FormatV05, PointsAttrsMixinV01):
    """Formatter for points."""

    @property
    def spatialdata_format_version(self) -> str:
        return "0.2"


class PointsFormatV03(FormatV05, PointsAttrsMixinV01):
    """Formatter for points, encoded natively in Zarr (no Parquet file).

    The columns and the index of the dataframe are stored following the AnnData ``dataframe`` encoding specification,
    chunked along the rows. Since only Zarr arrays and groups are used, this format can be written to any Zarr v3
    store, including object stores and transactional stores such as Icechunk, which cannot hold Parquet files.
    """

    @property
    def spatialdata_format_version(self) -> str:
        return "0.3"


class TablesFormatV01(FormatV04):
    """Formatter for the table."""

    @property
    def spatialdata_format_version(self) -> str:
        return "0.1"


class TablesFormatV02(FormatV05):
    """Formatter for the table."""

    @property
    def spatialdata_format_version(self) -> str:
        return "0.2"


CurrentRasterFormat = RasterFormatV03
CurrentShapesFormat = ShapesFormatV03
CurrentPointsFormat = PointsFormatV02
CurrentTablesFormat = TablesFormatV02
CurrentSpatialDataContainerFormat = SpatialDataContainerFormatV02

RasterFormatType = RasterFormatV01 | RasterFormatV02 | RasterFormatV03
ShapesFormatType = ShapesFormatV01 | ShapesFormatV02 | ShapesFormatV03 | ShapesFormatV04
PointsFormatType = PointsFormatV01 | PointsFormatV02 | PointsFormatV03
TablesFormatType = TablesFormatV01 | TablesFormatV02
SpatialDataContainerFormatType = SpatialDataContainerFormatV01 | SpatialDataContainerFormatV02
SpatialDataFormatType = (
    RasterFormatType | ShapesFormatType | PointsFormatType | TablesFormatType | SpatialDataContainerFormatType
)

# the keys are the version values for the OME-Zarr version used to store the raster data. Until we fully implement 0.6,
# we had a spatialdata suffix to signal that we are using a dev version of NGFF
sdata_zarr_version_to_ome_zarr_format = {
    "0.4": FormatV04(),
    "0.4-dev-spatialdata": FormatV04(),
    "0.5-dev-spatialdata": FormatV05(),
}
sdata_zarr_version_to_raster_format: dict[str, FormatV04 | FormatV05] = {
    fmt.version: fmt  # type: ignore[attr-defined]
    for fmt in [RasterFormatV01(), RasterFormatV02(), RasterFormatV03()]
}
RasterFormats: dict[str, RasterFormatType] = {
    "0.1": RasterFormatV01(),
    "0.2": RasterFormatV02(),
    "0.3": RasterFormatV03(),
}
ShapesFormats: dict[str, ShapesFormatType] = {
    "0.1": ShapesFormatV01(),
    "0.2": ShapesFormatV02(),
    "0.3": ShapesFormatV03(),
    "0.4": ShapesFormatV04(),
}
PointsFormats: dict[str, PointsFormatType] = {
    "0.1": PointsFormatV01(),
    "0.2": PointsFormatV02(),
    "0.3": PointsFormatV03(),
}
TablesFormats: dict[str, TablesFormatType] = {
    "0.1": TablesFormatV01(),
    "0.2": TablesFormatV02(),
}
SpatialDataContainerFormats: dict[str, SpatialDataContainerFormatType] = {
    "0.1": SpatialDataContainerFormatV01(),
    "0.2": SpatialDataContainerFormatV02(),
}
ContainerFormatValidElements = {
    SpatialDataContainerFormatV01().__str__(): [
        RasterFormatV01().__str__(),
        RasterFormatV02().__str__(),
        ShapesFormatV01().__str__(),
        ShapesFormatV02().__str__(),
        PointsFormatV01().__str__(),
        TablesFormatV01().__str__(),
    ],
    SpatialDataContainerFormatV02().__str__(): [
        RasterFormatV03().__str__(),
        ShapesFormatV03().__str__(),
        ShapesFormatV04().__str__(),
        PointsFormatV02().__str__(),
        PointsFormatV03().__str__(),
        TablesFormatV02().__str__(),
    ],
}

# Element formats that only use Zarr arrays and groups (no Parquet files written next to the Zarr metadata). These are
# the only formats that can be written to stores that are not a local directory, e.g. Icechunk repositories.
ZarrNativeShapesFormat = ShapesFormatV04
ZarrNativePointsFormat = PointsFormatV03


def is_zarr_native_format(element_format: SpatialDataFormatType) -> bool:
    """Whether an element format stores its data only as Zarr arrays and groups.

    Raster, tables and the legacy shapes format ``0.1`` are always stored as Zarr arrays. Points and shapes formats
    based on (Geo)Parquet are not, and cannot be written to non-filesystem stores such as Icechunk.
    """
    return not isinstance(element_format, PointsFormatV01 | PointsFormatV02 | ShapesFormatV02 | ShapesFormatV03)


ContainerV01DefaultTypes: dict[str, SpatialDataFormatType] = {
    "raster": RasterFormatV02(),
    "shapes": ShapesFormatV02(),
    "points": PointsFormatV01(),
    "tables": TablesFormatV01(),
}


def format_implementations() -> Iterator[Format]:
    """Return an instance of each format implementation, newest to oldest."""
    yield RasterFormatV03()
    yield RasterFormatV02()
    yield RasterFormatV01()  # same format string as FormatV04

    yield FormatV05()
    yield FormatV04()
    yield FormatV03()
    yield FormatV02()
    yield FormatV01()


# monkeypatch the ome_zarr.format module to include the SpatialDataFormatType (we want to use the APIs from ome_zarr to
# read, but signal that the format we are using is a dev version of NGFF, since it builds on some open PR that are
# not released yet)
ome_zarr.format.format_implementations = format_implementations


def _parse_formats(
    formats: SpatialDataFormatType | list[SpatialDataFormatType] | None,
) -> dict[str, SpatialDataFormatType]:
    parsed: dict[str, SpatialDataFormatType] = {
        "raster": CurrentRasterFormat(),
        "shapes": CurrentShapesFormat(),
        "points": CurrentPointsFormat(),
        "tables": CurrentTablesFormat(),
        "SpatialData": CurrentSpatialDataContainerFormat(),
    }
    if formats is None:
        return parsed
    if not isinstance(formats, list):
        formats = [formats]

    # this is to ensure that the variable `formats`, which is passed by the user, does not contain multiple versions
    # of the same format
    modified = {
        "raster": False,
        "shapes": False,
        "points": False,
        "tables": False,
        "SpatialData": False,
    }

    def _check_modified(element_type: str) -> None:
        if modified[element_type]:
            raise ValueError(f"Duplicate format {element_type} in input argument.")
        modified[element_type] = True

    for fmt in formats:
        if any(isinstance(fmt, type(v)) for v in ShapesFormats.values()):
            _check_modified("shapes")
            parsed["shapes"] = fmt
        elif any(isinstance(fmt, type(v)) for v in PointsFormats.values()):
            _check_modified("points")
            parsed["points"] = fmt
        elif any(isinstance(fmt, type(v)) for v in TablesFormats.values()):
            _check_modified("tables")
            parsed["tables"] = fmt
        elif any(isinstance(fmt, type(v)) for v in RasterFormats.values()):
            _check_modified("raster")
            parsed["raster"] = fmt
        elif any(isinstance(fmt, type(v)) for v in SpatialDataContainerFormats.values()):
            _check_modified("SpatialData")
            parsed["SpatialData"] = fmt
        else:
            raise ValueError(f"Unsupported format {fmt}")

    if parsed["SpatialData"].__str__() == "SpatialDataContainerFormatV01":
        # defaulting undefined element formats to element formats valid for 'SpatialDataContainerFormatV01'
        for el_type, value in modified.items():
            if el_type != "SpatialData" and not value:
                parsed[el_type] = ContainerV01DefaultTypes[el_type]

    if any(
        (invalid := el_format.__str__()) not in ContainerFormatValidElements[parsed["SpatialData"].__str__()]
        for el_type, el_format in parsed.items()
        if el_type != "SpatialData"
    ):
        raise ValueError(
            f"Unsupported format '{invalid}' for SpatialDataContainerFormat '{parsed['SpatialData'].__str__()}'. "
            f"Please ensure all element formats are either of these: "
            f"'{' '.join(f for f in ContainerFormatValidElements[parsed['SpatialData'].__str__()])}'"
        )

    return parsed


def get_ome_zarr_format(raster_format: RasterFormatType) -> Format:
    if isinstance(raster_format, RasterFormatV01 | RasterFormatV02):
        return FormatV04()
    if isinstance(raster_format, RasterFormatV03):
        return FormatV05()
    raise ValueError(f"Unsupported raster format {raster_format}")


def resolve_formats_for_store(
    parsed: dict[str, SpatialDataFormatType],
    requested: SpatialDataFormatType | list[SpatialDataFormatType] | None,
) -> dict[str, SpatialDataFormatType]:
    """Adapt the parsed element formats for writing to a store that is not a local directory.

    Parquet-based points and shapes formats cannot be written to such stores (e.g. Icechunk, object stores accessed via
    zarr): when the user did not explicitly request them, they are replaced by the Zarr-native formats; otherwise an
    error is raised.
    """
    requested_list = [] if requested is None else (requested if isinstance(requested, list) else [requested])
    resolved = dict(parsed)
    for element_type, native in (("points", ZarrNativePointsFormat()), ("shapes", ZarrNativeShapesFormat())):
        fmt = resolved[element_type]
        if is_zarr_native_format(fmt):
            continue
        if any(f is fmt for f in requested_list):
            raise ValueError(
                f"The format {fmt} stores {element_type} as (Geo)Parquet files, which can only be written to a local "
                f"directory, not to the requested zarr store. Use {native} instead."
            )
        if native.__str__() not in ContainerFormatValidElements[resolved["SpatialData"].__str__()]:
            raise ValueError(
                f"The container format {resolved['SpatialData']} does not support Zarr-native {element_type}; use "
                f"{SpatialDataContainerFormatV02()} (or newer) to write to stores that are not a local directory."
            )
        resolved[element_type] = native
    return resolved
