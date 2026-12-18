"""High-content screening (HCS) plates of SpatialData objects."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import zarr
import zarr.abc.store
from anndata import AnnData

from spatialdata._io.io_hcs import FRACTAL_TABLE_ATTRS_KEY, _sorted_field_keys, split_field_key

if TYPE_CHECKING:
    from geopandas import GeoDataFrame

    from spatialdata._core.spatialdata import SpatialData
    from spatialdata._io.format import SpatialDataFormatType
    from spatialdata._types import JSONValue

ROI_COLUMNS = [
    "x_micrometer",
    "y_micrometer",
    "z_micrometer",
    "len_x_micrometer",
    "len_y_micrometer",
    "len_z_micrometer",
]


class SpatialDataPlate:
    """A high-content screening (HCS) plate: a grid of wells, each containing one or more fields of view.

    Each field is a :class:`~spatialdata.SpatialData` object. On disk the plate follows the OME-NGFF 0.5 HCS layout
    (``plate/<row>/<column>/<field>``), so that it can be opened with OME-Zarr tools and exchanged with Fractal/ngio:
    each field is a standard OME-NGFF image (its *primary image*) with its labels and tables (Fractal table
    specification), plus any other SpatialData element (images, points, shapes). Plates can be written to any zarr v3
    store, including Icechunk repositories.

    Parameters
    ----------
    fields
        The fields, keyed by ``"<row>/<column>/<field>"``, e.g. ``{"B/03/0": sdata_0, "B/03/1": sdata_1}``.
    name
        Name of the plate.
    rows
        Names of the rows of the plate, in order. Default: the rows of the fields, sorted.
    columns
        Names of the columns of the plate, in order. Default: the columns of the fields, sorted.
    acquisitions
        OME-NGFF acquisitions metadata (list of dictionaries with at least an ``id``).
    field_acquisitions
        Acquisition id of each field, keyed like ``fields``.
    tables
        Plate-level tables (e.g. experimental conditions, or features aggregated across fields).
    attrs
        Additional (JSON-serializable) metadata, stored in the root group of the plate.

    Examples
    --------
    >>> plate = SpatialDataPlate({"B/03/0": sdata_b03, "C/05/0": sdata_c05}, name="screen_1")
    >>> plate.write("screen_1.zarr")
    >>> plate = read_plate("screen_1.zarr", wells=["B/03"])
    >>> plate["B/03/0"]  # a SpatialData object
    """

    def __init__(
        self,
        fields: Mapping[str, SpatialData],
        name: str | None = None,
        rows: list[str] | None = None,
        columns: list[str] | None = None,
        acquisitions: list[dict[str, Any]] | None = None,
        field_acquisitions: Mapping[str, Any] | None = None,
        tables: Mapping[str, AnnData] | None = None,
        attrs: Mapping[str, Any] | None = None,
    ) -> None:
        from spatialdata._core.spatialdata import SpatialData

        self._fields: dict[str, SpatialData] = {}
        for key in _sorted_field_keys(fields.keys()):
            row, column, field = split_field_key(key)
            sdata = fields[key]
            if not isinstance(sdata, SpatialData):
                raise TypeError(f"Field {key!r} must be a SpatialData object, got {type(sdata).__name__}.")
            self._fields[f"{row}/{column}/{field}"] = sdata
        field_rows = sorted({split_field_key(k)[0] for k in self._fields})
        field_columns = _sorted_field_keys({split_field_key(k)[1] for k in self._fields})
        self.rows = list(rows) if rows is not None else field_rows
        self.columns = list(columns) if columns is not None else field_columns
        missing = [r for r in field_rows if r not in self.rows] + [c for c in field_columns if c not in self.columns]
        if missing:
            raise ValueError(f"The rows/columns {missing} of the fields are not in the rows/columns of the plate.")
        self.name = name
        self.acquisitions = list(acquisitions) if acquisitions else None
        self.field_acquisitions = dict(field_acquisitions or {})
        self.tables: dict[str, AnnData] = dict(tables or {})
        self.attrs: dict[str, Any] = dict(attrs or {})

    # -----------------------------------------------------------------------------------------------------------------
    # access
    # -----------------------------------------------------------------------------------------------------------------

    @property
    def fields(self) -> dict[str, SpatialData]:
        """The fields of the plate, keyed by ``"<row>/<column>/<field>"``."""
        return self._fields

    @property
    def well_keys(self) -> list[str]:
        """The wells containing at least one field, as ``"<row>/<column>"``, in row-major order."""
        keys = {"/".join(split_field_key(k)[:2]) for k in self._fields}
        return sorted(keys, key=lambda k: (self.rows.index(k.split("/")[0]), self.columns.index(k.split("/")[1])))

    @property
    def wells(self) -> dict[str, dict[str, SpatialData]]:
        """The fields grouped by well: ``{"<row>/<column>": {"<field>": sdata}}``."""
        wells: dict[str, dict[str, SpatialData]] = {k: {} for k in self.well_keys}
        for key, sdata in self._fields.items():
            row, column, field = split_field_key(key)
            wells[f"{row}/{column}"][field] = sdata
        return wells

    def __getitem__(self, key: str) -> SpatialData | dict[str, SpatialData]:
        """Get a field (``plate["B/03/0"]``) or the fields of a well (``plate["B/03"]``)."""
        key = key.strip("/")
        if key.count("/") == 2:
            return self._fields[key]
        if key.count("/") == 1:
            well = self.wells.get(key)
            if well is None:
                raise KeyError(key)
            return well
        raise KeyError(f"Invalid key {key!r}; use '<row>/<column>/<field>' or '<row>/<column>'.")

    def __setitem__(self, key: str, sdata: SpatialData) -> None:
        row, column, field = split_field_key(key)
        if row not in self.rows:
            self.rows.append(row)
        if column not in self.columns:
            self.columns.append(column)
        self._fields[f"{row}/{column}/{field}"] = sdata
        self._fields = {k: self._fields[k] for k in _sorted_field_keys(self._fields)}

    def __delitem__(self, key: str) -> None:
        del self._fields[key.strip("/")]

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and (key.strip("/") in self._fields or key.strip("/") in self.wells)

    def __iter__(self) -> Iterator[str]:
        return iter(self._fields)

    def __len__(self) -> int:
        return len(self._fields)

    def __repr__(self) -> str:
        n_wells = len(self.well_keys)
        lines = [
            f"SpatialDataPlate {self.name!r}: {len(self.rows)} rows x {len(self.columns)} columns, "
            f"{n_wells} wells, {len(self)} fields"
        ]
        for key, sdata in list(self._fields.items())[:10]:
            elements = [f"{len(getattr(sdata, t))} {t}" for t in ("images", "labels", "points", "shapes", "tables")]
            lines.append(f"  {key}: " + ", ".join(e for e in elements if not e.startswith("0 ")))
        if len(self) > 10:
            lines.append(f"  ... ({len(self) - 10} more fields)")
        if self.tables:
            lines.append(f"  plate tables: {', '.join(self.tables)}")
        return "\n".join(lines)

    # -----------------------------------------------------------------------------------------------------------------
    # io
    # -----------------------------------------------------------------------------------------------------------------

    def write(
        self,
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
    ) -> None:
        """Write the plate (OME-NGFF 0.5 HCS layout, Zarr v3).

        Parameters
        ----------
        target
            Path of the plate, or any zarr v3 store or group, e.g. the store of a writable Icechunk session
            (``session.store``; call ``session.commit()`` afterwards). Points and shapes are written with Zarr-native
            formats when the target is not a local directory (see :meth:`spatialdata.SpatialData.write`).
        overwrite
            Whether to overwrite existing data at the target.
        consolidate_metadata
            Whether to consolidate the zarr metadata (only for stores supporting it; Icechunk does not need it).
        coordinate_system
            The coordinate system, in physical units, used to compute the pixel sizes in the OME-NGFF metadata of
            the images and labels (the full SpatialData transformations are always kept).
        space_unit
            The unit of the spatial axes in the OME-NGFF metadata (``micrometer`` is expected by Fractal).
        primary_image
            Name of the image written as the OME-NGFF image of each field (at the root of the field group, where
            OME-Zarr viewers and Fractal expect it). Fields without an image with this name, or all fields if None, use
            their first image. When reading a plate, the primary image of each field is its first image.
        sdata_formats
            See :meth:`spatialdata.SpatialData.write`.
        shapes_geometry_encoding
            See :meth:`spatialdata.SpatialData.write`.
        raster_compressor
            See :meth:`spatialdata.SpatialData.write`.
        convert_table_strings_to_categoricals
            See :meth:`spatialdata.SpatialData.write`.

        """
        from spatialdata._io.io_hcs import write_plate

        write_plate(
            self,
            target,
            overwrite=overwrite,
            consolidate_metadata=consolidate_metadata,
            coordinate_system=coordinate_system,
            space_unit=space_unit,
            primary_image=primary_image,
            sdata_formats=sdata_formats,
            shapes_geometry_encoding=shapes_geometry_encoding,
            raster_compressor=raster_compressor,
            convert_table_strings_to_categoricals=convert_table_strings_to_categoricals,
        )

    # -----------------------------------------------------------------------------------------------------------------
    # conversion
    # -----------------------------------------------------------------------------------------------------------------

    def to_spatialdata(
        self,
        coordinate_system: str = "global",
        plate_coordinate_system: str = "plate",
        spacing: float | None = None,
        separator: str = "_",
    ) -> SpatialData:
        """Merge all the fields into a single SpatialData object, e.g. for visualization or plate-wide analyses.

        The element names are prefixed with the field (``"B03_0_image"``); the coordinate systems of each field are
        renamed accordingly (``"B03_0_global"``), and a ``plate_coordinate_system`` is added in which the wells are
        laid out on a grid, as on the physical plate, and the fields of each well are placed side by side. Tables
        annotating elements of a field are updated to the new element names; plate-level tables are added as is.

        Parameters
        ----------
        coordinate_system
            The coordinate system of the fields used to lay them out in the plate coordinate system.
        plate_coordinate_system
            Name of the coordinate system with the plate layout.
        spacing
            Distance between the origins of adjacent fields (and wells). Default: 110% of the largest field extent.
        separator
            Separator between the parts of the prefixes.

        Returns
        -------
        A SpatialData object with the elements of all the fields.
        """
        from spatialdata._core.data_extent import get_extent
        from spatialdata._core.spatialdata import SpatialData
        from spatialdata.models import TableModel, get_table_keys
        from spatialdata.transformations import Sequence, Translation, get_transformation, set_transformation

        if spacing is None:
            extents = []
            for sdata in self._fields.values():
                if coordinate_system in sdata.coordinate_systems:
                    extent = get_extent(sdata, coordinate_system=coordinate_system)
                    extents.append(max(extent["x"][1] - extent["x"][0], extent["y"][1] - extent["y"][0]))
            spacing = 1.1 * max(extents) if extents else 1.0

        n_fields_per_well = max((len(f) for f in self.wells.values()), default=1)
        elements: dict[str, dict[str, Any]] = {t: {} for t in ("images", "labels", "points", "shapes", "tables")}
        for key, sdata in self._fields.items():
            row, column, field = split_field_key(key)
            prefix = separator.join([f"{row}{column}", field]) + separator
            fields_in_well = list(self.wells[f"{row}/{column}"])
            offset_x = (self.columns.index(column) * n_fields_per_well + fields_in_well.index(field)) * spacing
            offset_y = self.rows.index(row) * spacing
            plate_translation = Translation([offset_x, offset_y], axes=("x", "y"))
            for element_type, name, element in sdata.gen_spatial_elements():
                transformations = get_transformation(element, get_all=True)
                assert isinstance(transformations, dict)
                new = {f"{prefix}{cs}": t for cs, t in transformations.items()}
                if coordinate_system in transformations:
                    new[plate_coordinate_system] = Sequence([transformations[coordinate_system], plate_translation])
                element = element.copy() if hasattr(element, "copy") else element
                set_transformation(element, new, set_all=True)
                elements[element_type][f"{prefix}{name}"] = element
            for name, table in sdata.tables.items():
                table = table.copy()
                if TableModel.ATTRS_KEY in table.uns:
                    region, region_key, instance_key = get_table_keys(table)
                    regions = region if isinstance(region, list) else [region]
                    mapping = {r: f"{prefix}{r}" for r in regions}
                    table.obs[region_key] = table.obs[region_key].astype(str).map(mapping).astype("category")
                    table.uns[TableModel.ATTRS_KEY]["region"] = (
                        [mapping[r] for r in regions] if len(regions) > 1 else mapping[regions[0]]
                    )
                elements["tables"][f"{prefix}{name}"] = table
        for name, table in self.tables.items():
            elements["tables"][name if name not in elements["tables"] else f"plate{separator}{name}"] = table
        attrs: dict[str, JSONValue] = {
            "plate": {"name": self.name, "rows": list(self.rows), "columns": list(self.columns)}
        }
        return SpatialData(**elements, attrs=attrs)


# ---------------------------------------------------------------------------------------------------------------------
# Fractal ROI tables <-> SpatialData shapes
# ---------------------------------------------------------------------------------------------------------------------


def _roi_dataframe(table: AnnData) -> pd.DataFrame:
    df = table.to_df() if set(ROI_COLUMNS[:2]).issubset(table.var_names) else pd.DataFrame(index=table.obs_names)
    for column in table.obs.columns:
        if column not in df:
            df[column] = table.obs[column].to_numpy()
    missing = [c for c in ("x_micrometer", "y_micrometer", "len_x_micrometer", "len_y_micrometer") if c not in df]
    if missing:
        raise ValueError(f"The table is not a Fractal ROI table: the columns {missing} are missing.")
    return df


def roi_table_to_shapes(table: AnnData, coordinate_system: str = "global") -> GeoDataFrame:
    """Convert a Fractal ROI table (or masking ROI table) into a SpatialData shapes element of rectangles.

    The rectangles are defined by the ``x_micrometer``, ``y_micrometer``, ``len_x_micrometer`` and
    ``len_y_micrometer`` columns (in the ``coordinate_system``, assumed in micrometers, like the images read from
    Fractal plates); the other columns are kept, and the index is the index of the table.

    Parameters
    ----------
    table
        The ROI table, e.g. ``plate["B/03/0"]["FOV_ROI_table"]``.
    coordinate_system
        The coordinate system of the returned shapes.

    Returns
    -------
    The shapes element, with one rectangle per ROI.
    """
    from geopandas import GeoDataFrame
    from shapely import box

    from spatialdata.models import ShapesModel
    from spatialdata.transformations import Identity

    df = _roi_dataframe(table)
    x0 = df["x_micrometer"].to_numpy(dtype=float)
    y0 = df["y_micrometer"].to_numpy(dtype=float)
    x1 = x0 + df["len_x_micrometer"].to_numpy(dtype=float)
    y1 = y0 + df["len_y_micrometer"].to_numpy(dtype=float)
    geometry = box(x0, y0, x1, y1)
    gdf = GeoDataFrame(df, geometry=list(geometry))
    gdf.index = pd.Index(table.obs_names.astype(str), name=None)
    return ShapesModel.parse(gdf, transformations={coordinate_system: Identity()})


def shapes_to_roi_table(
    shapes: GeoDataFrame,
    coordinate_system: str = "global",
    table_type: Literal["roi_table", "masking_roi_table"] = "roi_table",
    labels_name: str | None = None,
    z_micrometer: float = 0.0,
    len_z_micrometer: float = 1.0,
) -> AnnData:
    """Convert shapes into a Fractal ROI table, using the bounding box of each geometry.

    Parameters
    ----------
    shapes
        The shapes element.
    coordinate_system
        The coordinate system (assumed in micrometers) in which the bounding boxes are computed.
    table_type
        The Fractal table type. For ``masking_roi_table``, ``labels_name`` must be given and the index of the shapes
        must be the label values.
    labels_name
        The labels element (of the same field) that the masking ROI table refers to.
    z_micrometer
        Position of the ROIs along z.
    len_z_micrometer
        Size of the ROIs along z.

    Returns
    -------
    The table; when written as a table of a field of a :class:`SpatialDataPlate`, it gets the attributes of the Fractal
    table specification.
    """
    from spatialdata import transform

    transformed = transform(shapes, to_coordinate_system=coordinate_system)
    bounds = transformed.geometry.bounds
    x = np.stack(
        [
            bounds["minx"].to_numpy(),
            bounds["miny"].to_numpy(),
            np.full(len(bounds), z_micrometer),
            (bounds["maxx"] - bounds["minx"]).to_numpy(),
            (bounds["maxy"] - bounds["miny"]).to_numpy(),
            np.full(len(bounds), len_z_micrometer),
        ],
        axis=1,
    ).astype(np.float32)
    table = AnnData(X=x, obs=pd.DataFrame(index=shapes.index.astype(str)), var=pd.DataFrame(index=ROI_COLUMNS))
    attrs: dict[str, Any] = {"type": table_type, "table_version": "1"}
    if table_type == "masking_roi_table":
        if labels_name is None:
            raise ValueError("`labels_name` is required for masking ROI tables.")
        from spatialdata.models import TableModel

        table.obs["label"] = shapes.index.to_numpy().astype(np.int64)
        table.obs["region"] = pd.Categorical([labels_name] * table.n_obs)
        table.uns[FRACTAL_TABLE_ATTRS_KEY] = attrs
        return TableModel.parse(table, region=labels_name, region_key="region", instance_key="label")
    attrs.update({"index_key": "FieldIndex", "index_type": "str"})
    table.uns[FRACTAL_TABLE_ATTRS_KEY] = attrs
    return table
