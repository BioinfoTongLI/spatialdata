"""High-content screening (HCS): plates of SpatialData objects, and screens (collections of plates).

- A :class:`SpatialDataPlate` holds one :class:`~spatialdata.SpatialData` object per field of view of a multi-well
  plate, plus plate-level tables and metadata. On disk it follows the OME-NGFF 0.5 HCS layout.
- A :class:`SpatialDataScreen` holds several plates, loaded lazily. The plates can be stored together (one zarr group
  per plate) or anywhere else, e.g. in different S3 buckets or Icechunk repositories.
- :meth:`SpatialDataPlate.to_spatialdata` and :meth:`SpatialDataScreen.to_spatialdata` flatten (a subset of) a plate or
  screen into a single SpatialData object, e.g. for visualization; ``from_spatialdata`` splits it back.
- :meth:`SpatialDataPlate.gather_tables` and :meth:`SpatialDataScreen.gather_tables` concatenate a table (e.g. the
  features) across fields and plates, for plate- and screen-wide analyses.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import zarr
import zarr.abc.store
from anndata import AnnData

from spatialdata._io.io_hcs import FRACTAL_TABLE_ATTRS_KEY, _get_transformations, _sorted_field_keys, split_field_key

if TYPE_CHECKING:
    from geopandas import GeoDataFrame

    from spatialdata._core.spatialdata import SpatialData
    from spatialdata._io.format import SpatialDataFormatType
    from spatialdata._types import JSONValue
    from spatialdata.models import SpatialElement

ROI_COLUMNS = [
    "x_micrometer",
    "y_micrometer",
    "z_micrometer",
    "len_x_micrometer",
    "len_y_micrometer",
    "len_z_micrometer",
]
# key of SpatialData.attrs describing how a flattened plate or screen maps to its fields (see `to_spatialdata`)
HCS_ATTRS_KEY = "hcs"
HCS_VIEW_VERSION = "0.1"
_ELEMENT_TYPES = ("images", "labels", "points", "shapes", "tables")
_PLATE_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
# obs columns added by `gather_tables`
GATHER_COLUMNS = ("plate", "well", "field")

ZarrTarget = str | Path | zarr.abc.store.Store | zarr.Group


def _validate_plate_name(name: str) -> None:
    if not _PLATE_NAME_PATTERN.match(name) or name == "tables":
        raise ValueError(
            f"Invalid plate name {name!r}: use letters, digits, '_', '-' and '.', starting with a letter or digit "
            "(and not 'tables')."
        )


class SpatialDataPlate:
    """A high-content screening (HCS) plate: a grid of wells, each containing one or more fields of view.

    Each field is a :class:`~spatialdata.SpatialData` object. On disk the plate follows the OME-NGFF 0.5 HCS layout
    (``plate/<row>/<column>/<field>``, metadata validated with ``ome-zarr-models``), so that it can be opened with
    OME-Zarr tools and exchanged with Fractal/ngio: each field is a standard OME-NGFF image (its *primary image*) with
    its labels and tables (Fractal table specification), plus any other SpatialData element (images, points, shapes).
    Plates can be written to any zarr v3 store, including Icechunk repositories.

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
    >>> from spatialdata.hcs import SpatialDataPlate, read_plate
    >>> plate = SpatialDataPlate({"B/03/0": sdata_b03, "C/05/0": sdata_c05}, name="plate_1")
    >>> plate.write("plate_1.zarr")
    >>> plate = read_plate("plate_1.zarr", wells=["B/03"])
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
            sdata = fields[key]
            if not isinstance(sdata, SpatialData):
                raise TypeError(f"Field {key!r} must be a SpatialData object, got {type(sdata).__name__}.")
            self._fields["/".join(split_field_key(key))] = sdata
        field_rows = sorted({split_field_key(k)[0] for k in self._fields})
        field_columns = _sorted_field_keys({split_field_key(k)[1] for k in self._fields})
        self.rows = list(rows) if rows is not None else field_rows
        self.columns = list(columns) if columns is not None else field_columns
        missing = [r for r in field_rows if r not in self.rows] + [c for c in field_columns if c not in self.columns]
        if missing:
            raise ValueError(f"The rows/columns {missing} of the fields are not in the rows/columns of the plate.")
        self.name = name
        self.acquisitions = list(acquisitions) if acquisitions else None
        self.field_acquisitions = {"/".join(split_field_key(k)): v for k, v in (field_acquisitions or {}).items()}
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

    def get_well(self, key: str) -> dict[str, SpatialData]:
        """The fields of a well (``"<row>/<column>"``), keyed by field name.

        Parameters
        ----------
        key
            The well, e.g. ``"B/03"``.

        Returns
        -------
        The fields of the well.
        """
        well = self.wells.get(key.strip("/"))
        if well is None:
            raise KeyError(f"The plate has no well {key!r}.")
        return well

    def __getitem__(self, key: str) -> SpatialData:
        """Get a field: ``plate["B/03/0"]``."""
        return self._fields["/".join(split_field_key(key))]

    def __setitem__(self, key: str, sdata: SpatialData) -> None:
        row, column, field = split_field_key(key)
        if row not in self.rows:
            self.rows.append(row)
        if column not in self.columns:
            self.columns.append(column)
        self._fields[f"{row}/{column}/{field}"] = sdata
        self._fields = {k: self._fields[k] for k in _sorted_field_keys(self._fields)}

    def __delitem__(self, key: str) -> None:
        del self._fields["/".join(split_field_key(key))]

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and (key.strip("/") in self._fields or key.strip("/") in self.wells)

    def __iter__(self) -> Iterator[str]:
        return iter(self._fields)

    def __len__(self) -> int:
        return len(self._fields)

    def __repr__(self) -> str:
        lines = [
            f"SpatialDataPlate {self.name!r}: {len(self.rows)} rows x {len(self.columns)} columns, "
            f"{len(self.well_keys)} wells, {len(self)} fields"
        ]
        for key, sdata in list(self._fields.items())[:10]:
            elements = [f"{len(getattr(sdata, t))} {t}" for t in _ELEMENT_TYPES]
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
        target: ZarrTarget,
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
            their first image. When reading a plate, the primary image of each field is its first image. Labels with a
            different number of resolution levels than the primary image are not listed as OME-NGFF image-labels
            (OME-NGFF requires the same number of levels); SpatialData still reads them.
        sdata_formats
            See :meth:`spatialdata.SpatialData.write`.
        shapes_geometry_encoding
            See :meth:`spatialdata.SpatialData.write`.
        raster_compressor
            See :meth:`spatialdata.SpatialData.write`.
        convert_table_strings_to_categoricals
            See :meth:`spatialdata.SpatialData.write`.
        reference
            When writing to an Icechunk store: whether the images and labels that are unchanged since they were read
            from Zarr (e.g. from a plate written by Fractal on S3) are referenced instead of copied: the repository then
            stores, for each chunk, the location of the object holding it, and the data stays where it is. This
            requires the repository to be allowed to reference that location (see
            :func:`spatialdata.icechunk.create_repository`); other images and labels are copied. The referenced data
            should be treated as write-once: reading a chunk whose object was modified after writing fails.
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
            reference=reference,
        )

    # -----------------------------------------------------------------------------------------------------------------
    # analysis and conversion
    # -----------------------------------------------------------------------------------------------------------------

    def _select(self, wells: Iterable[str] | None, fields: Iterable[str] | None) -> list[str]:
        well_set = None if wells is None else {w.strip("/") for w in wells}
        field_set = None if fields is None else {"/".join(split_field_key(f)) for f in fields}
        selected = [
            k
            for k in self._fields
            if (well_set is None or "/".join(k.split("/")[:2]) in well_set) and (field_set is None or k in field_set)
        ]
        if not selected:
            raise ValueError("No field of the plate matches the selection.")
        return selected

    def gather_tables(
        self,
        name: str,
        wells: Iterable[str] | None = None,
        fields: Iterable[str] | None = None,
        join: Literal["inner", "outer"] = "inner",
    ) -> AnnData:
        """Concatenate a table (e.g. the features) across the fields of the plate.

        Parameters
        ----------
        name
            Name of the table in the fields (fields without it are skipped).
        wells
            Wells to include. Default: all.
        fields
            Fields to include. Default: all.
        join
            How to join the variables of the tables (see :func:`anndata.concat`).

        Returns
        -------
        The concatenated table, with the obs columns ``plate`` (the name of the plate), ``well`` and ``field`` (the field
        key) and obs names prefixed with the field key. The SpatialData annotation metadata is dropped, since the
        table does not annotate the elements of a single SpatialData object (see :meth:`to_spatialdata` for that).
        """
        entries = [
            ({"plate": self.name or "", "well": "/".join(k.split("/")[:2]), "field": k}, self._fields[k].tables[name])
            for k in self._select(wells, fields)
            if name in self._fields[k].tables
        ]
        return _gather(entries, name, join)

    def to_spatialdata(
        self,
        wells: Iterable[str] | None = None,
        fields: Iterable[str] | None = None,
        coordinate_system: str = "global",
        spacing: float | None = None,
    ) -> SpatialData:
        """Flatten (a subset of) the plate into a single SpatialData object, e.g. for visualization.

        The element names are prefixed with the field (``"B03_0_image"``) and the coordinate systems of each field are
        renamed after it (``"global"`` -> ``"B03_0"``, ``"<other>"`` -> ``"B03_0_<other>"``); tables are updated to the
        new element names. All the elements are also in the ``"plate"`` coordinate system, in which the wells are laid
        out as on the physical plate and the fields of each well side by side. Plate-level tables are added as is.
        ``attrs["hcs"]`` records how to split the object back (:meth:`from_spatialdata`).

        Parameters
        ----------
        wells
            Wells to include. Default: all.
        fields
            Fields to include. Default: all.
        coordinate_system
            The coordinate system of the fields used to lay them out in the ``"plate"`` coordinate system.
        spacing
            Distance between the origins of adjacent fields. Default: 110% of the largest extent of the fields.

        Returns
        -------
        A SpatialData object with the elements of the selected fields.
        """
        keys = self._select(wells, fields)
        flat = _flat_fields(self, None, keys, row_offset=0)
        return _flatten(
            flat,
            {"": (self, keys)},
            screen=None,
            coordinate_system=coordinate_system,
            layout_coordinate_system="plate",
            spacing=spacing,
        )

    @classmethod
    def from_spatialdata(cls, sdata: SpatialData) -> SpatialDataPlate:
        """Split a SpatialData object created by :meth:`to_spatialdata` back into a plate.

        Parameters
        ----------
        sdata
            The SpatialData object (elements can have been modified, removed or added: added tables become plate-level
            tables, other added elements are ignored with a warning).

        Returns
        -------
        The plate.
        """
        plates, _ = _unflatten(sdata)
        if len(plates) != 1:
            raise ValueError(
                f"The SpatialData object holds {len(plates)} plates; use `SpatialDataScreen.from_spatialdata()`."
            )
        return next(iter(plates.values()))


class SpatialDataScreen:
    """A screen: a collection of HCS plates, loaded lazily.

    The plates can be stored together (one zarr group per plate, see :meth:`write`, :func:`append_plate` and
    :func:`read_screen`) or anywhere else, e.g. each plate in its own S3 bucket or Icechunk repository (see
    :meth:`from_plate_stores`). Each plate is only read when it is first accessed.

    Parameters
    ----------
    plates
        The plates, keyed by name, as :class:`SpatialDataPlate` objects or as functions returning them (called on first
        access).
    tables
        Screen-level tables (e.g. the plate map: compounds and concentrations of every well of every plate).
    attrs
        Additional (JSON-serializable) metadata.

    Examples
    --------
    >>> from spatialdata.hcs import SpatialDataScreen
    >>> screen = SpatialDataScreen.from_plate_stores(
    ...     {"plate_1": "s3://bucket-a/plate_1.zarr", "plate_2": repo_b.readonly_session("main").store}
    ... )
    >>> features = screen.gather_tables("nuclei_features")  # one AnnData for the whole screen
    >>> sdata = screen.to_spatialdata(plates=["plate_1"], wells=["B/03"])  # for visualization
    """

    def __init__(
        self,
        plates: Mapping[str, SpatialDataPlate | Callable[[], SpatialDataPlate]] | None = None,
        tables: Mapping[str, AnnData] | None = None,
        attrs: Mapping[str, Any] | None = None,
    ) -> None:
        self._plates: dict[str, SpatialDataPlate | Callable[[], SpatialDataPlate]] = {}
        for name, plate in (plates or {}).items():
            self[name] = plate
        self.tables: dict[str, AnnData] = dict(tables or {})
        self.attrs: dict[str, Any] = dict(attrs or {})

    @classmethod
    def from_plate_stores(
        cls,
        stores: Mapping[str, ZarrTarget],
        wells: Iterable[str] | None = None,
        fields: Iterable[str] | None = None,
        selection: Iterable[str] | None = None,
        primary_image_name: str = "image",
        tables: Mapping[str, AnnData] | None = None,
        attrs: Mapping[str, Any] | None = None,
    ) -> SpatialDataScreen:
        """Create a screen from plates stored in different locations (e.g. different S3 buckets or Icechunk repos).

        Parameters
        ----------
        stores
            The location of each plate, keyed by plate name: a path or URL, a zarr store (e.g. a
            :class:`zarr.storage.FsspecStore` with the credentials of its bucket, or the store of an Icechunk session)
            or a zarr group.
        wells
            Wells to read in each plate; see :func:`read_plate`.
        fields
            Fields to read in each plate; see :func:`read_plate`.
        selection
            Element types to read in each field; see :func:`read_plate`.
        primary_image_name
            See :func:`read_plate`.
        tables
            Screen-level tables.
        attrs
            Additional metadata.

        Returns
        -------
        The screen; each plate is read when it is first accessed.
        """
        from spatialdata._io.io_hcs import read_plate

        wells = None if wells is None else list(wells)
        fields = None if fields is None else list(fields)
        selection = None if selection is None else list(selection)

        def loader(store: ZarrTarget) -> Callable[[], SpatialDataPlate]:
            return lambda: read_plate(
                store, wells=wells, fields=fields, selection=selection, primary_image_name=primary_image_name
            )

        return cls({name: loader(store) for name, store in stores.items()}, tables=tables, attrs=attrs)

    # -----------------------------------------------------------------------------------------------------------------
    # access
    # -----------------------------------------------------------------------------------------------------------------

    @property
    def plate_names(self) -> list[str]:
        """The names of the plates."""
        return list(self._plates)

    def is_loaded(self, name: str) -> bool:
        """Whether a plate has already been read.

        Parameters
        ----------
        name
            The name of the plate.

        Returns
        -------
        Whether the plate is in memory (its images and labels are still loaded lazily).
        """
        return isinstance(self._plates[name], SpatialDataPlate)

    def __getitem__(self, name: str) -> SpatialDataPlate:
        plate = self._plates[name]
        if not isinstance(plate, SpatialDataPlate):
            plate = plate()
            if plate.name is None:
                plate.name = name
            self._plates[name] = plate
        return plate

    def __setitem__(self, name: str, plate: SpatialDataPlate | Callable[[], SpatialDataPlate]) -> None:
        _validate_plate_name(name)
        if not isinstance(plate, SpatialDataPlate) and not callable(plate):
            raise TypeError(f"Plate {name!r} must be a SpatialDataPlate (or a function returning one).")
        self._plates[name] = plate

    def __delitem__(self, name: str) -> None:
        del self._plates[name]

    def __contains__(self, name: object) -> bool:
        return name in self._plates

    def __iter__(self) -> Iterator[str]:
        return iter(self._plates)

    def __len__(self) -> int:
        return len(self._plates)

    def __repr__(self) -> str:
        lines = [f"SpatialDataScreen: {len(self)} plates"]
        for name in self.plate_names[:20]:
            if self.is_loaded(name):
                plate = self[name]
                lines.append(f"  {name}: {len(plate.well_keys)} wells, {len(plate)} fields")
            else:
                lines.append(f"  {name}: (not loaded)")
        if len(self) > 20:
            lines.append(f"  ... ({len(self) - 20} more plates)")
        if self.tables:
            lines.append(f"  screen tables: {', '.join(self.tables)}")
        return "\n".join(lines)

    # -----------------------------------------------------------------------------------------------------------------
    # io
    # -----------------------------------------------------------------------------------------------------------------

    def write(
        self,
        target: ZarrTarget,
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
        """Write the screen to a single location: one OME-NGFF HCS plate per child group (``<target>/<plate name>``).

        All the plates are read (and copied) if they are not loaded yet. To add plates one at a time, or to keep the
        plates in different locations, use :func:`append_plate` or :meth:`SpatialDataPlate.write` instead.

        Parameters
        ----------
        target
            Path, or any zarr v3 store or group (e.g. the store of a writable Icechunk session).
        overwrite
            Whether to overwrite existing data at the target.
        consolidate_metadata
            Whether to consolidate the zarr metadata (only for stores supporting it).
        coordinate_system
            See :meth:`SpatialDataPlate.write`.
        space_unit
            See :meth:`SpatialDataPlate.write`.
        primary_image
            See :meth:`SpatialDataPlate.write`.
        sdata_formats
            See :meth:`spatialdata.SpatialData.write`.
        shapes_geometry_encoding
            See :meth:`spatialdata.SpatialData.write`.
        raster_compressor
            See :meth:`spatialdata.SpatialData.write`.
        convert_table_strings_to_categoricals
            See :meth:`spatialdata.SpatialData.write`.
        reference
            See :meth:`SpatialDataPlate.write`.
        """
        from spatialdata._io.io_hcs import write_screen

        write_screen(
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
            reference=reference,
        )

    # -----------------------------------------------------------------------------------------------------------------
    # analysis and conversion
    # -----------------------------------------------------------------------------------------------------------------

    def _select(self, plates: Iterable[str] | None) -> list[str]:
        if plates is None:
            return self.plate_names
        names = list(plates)
        missing = [p for p in names if p not in self._plates]
        if missing:
            raise KeyError(f"The screen has no plates {missing}; available plates: {self.plate_names}.")
        return names

    def gather_tables(
        self,
        name: str,
        plates: Iterable[str] | None = None,
        wells: Iterable[str] | None = None,
        join: Literal["inner", "outer"] = "inner",
    ) -> AnnData:
        """Concatenate a table (e.g. the features) across the fields of the plates of the screen.

        Parameters
        ----------
        name
            Name of the table in the fields (fields without it are skipped).
        plates
            Plates to include. Default: all (they are read if they are not loaded yet).
        wells
            Wells to include in each plate. Default: all.
        join
            How to join the variables of the tables (see :func:`anndata.concat`).

        Returns
        -------
        The concatenated table, with the obs columns ``plate``, ``well`` and ``field``; see
        :meth:`SpatialDataPlate.gather_tables`.
        """
        entries = []
        well_set = None if wells is None else {w.strip("/") for w in wells}
        for plate_name in self._select(plates):
            for key, sdata in self[plate_name].fields.items():
                well = "/".join(key.split("/")[:2])
                if name in sdata.tables and (well_set is None or well in well_set):
                    entries.append(({"plate": plate_name, "well": well, "field": key}, sdata.tables[name]))
        return _gather(entries, name, join)

    def to_spatialdata(
        self,
        plates: Iterable[str] | None = None,
        wells: Iterable[str] | None = None,
        fields: Iterable[str] | None = None,
        coordinate_system: str = "global",
        spacing: float | None = None,
    ) -> SpatialData:
        """Flatten (a subset of) the screen into a single SpatialData object, e.g. for visualization.

        Like :meth:`SpatialDataPlate.to_spatialdata`, with the plate name in the prefixes (``"plate_1_B03_0_image"``,
        coordinate system ``"plate_1_B03_0"``) and the plates stacked vertically in the ``"screen"`` coordinate system.
        Plate-level tables are prefixed with the plate name; screen-level tables are added as is. Only flatten what
        you need: a single SpatialData object is not meant to hold thousands of fields.

        Parameters
        ----------
        plates
            Plates to include. Default: all.
        wells
            Wells to include in each plate (plates without any of them are skipped). Default: all.
        fields
            Fields to include in each plate. Default: all.
        coordinate_system
            The coordinate system of the fields used to lay them out in the ``"screen"`` coordinate system.
        spacing
            Distance between the origins of adjacent fields. Default: 110% of the largest extent of the fields.

        Returns
        -------
        A SpatialData object with the elements of the selected fields.
        """
        flat: list[_FlatField] = []
        selected: dict[str, tuple[SpatialDataPlate, list[str]]] = {}
        row_offset = 0
        for plate_name in self._select(plates):
            plate = self[plate_name]
            try:
                keys = plate._select(wells, fields)
            except ValueError:
                continue
            selected[plate_name] = (plate, keys)
            flat += _flat_fields(plate, plate_name, keys, row_offset=row_offset)
            row_offset += len(plate.rows) + 1
        if not flat:
            raise ValueError("No field of the screen matches the selection.")
        return _flatten(
            flat,
            selected,
            screen=self,
            coordinate_system=coordinate_system,
            layout_coordinate_system="screen",
            spacing=spacing,
        )

    @classmethod
    def from_spatialdata(cls, sdata: SpatialData) -> SpatialDataScreen:
        """Split a SpatialData object created by ``to_spatialdata`` back into a screen.

        Parameters
        ----------
        sdata
            The SpatialData object.

        Returns
        -------
        The screen (with the plates and fields present in the object).
        """
        plates, (tables, attrs) = _unflatten(sdata)
        return cls(plates, tables=tables, attrs=attrs)


# ---------------------------------------------------------------------------------------------------------------------
# gathering tables
# ---------------------------------------------------------------------------------------------------------------------


def _gather(entries: list[tuple[dict[str, str], AnnData]], name: str, join: Literal["inner", "outer"]) -> AnnData:
    import anndata as ad

    from spatialdata.models import TableModel

    if not entries:
        raise ValueError(f"No field has a table {name!r}.")
    tables = []
    for labels, table in entries:
        clash = [c for c in GATHER_COLUMNS if c in table.obs]
        if clash:
            raise ValueError(f"The table {name!r} of {labels['field']!r} already has the obs columns {clash}.")
        table = table.copy()
        for key in (TableModel.ATTRS_KEY, FRACTAL_TABLE_ATTRS_KEY):
            table.uns.pop(key, None)
        for column in GATHER_COLUMNS:
            table.obs[column] = pd.Categorical([labels[column]] * table.n_obs)
        prefix = f"{labels['plate']}/{labels['field']}:" if labels["plate"] else f"{labels['field']}:"
        table.obs_names = [f"{prefix}{n}" for n in table.obs_names]
        tables.append(table)
    # anndata merges the categories of the categorical columns
    return ad.concat(tables, join=join)


# ---------------------------------------------------------------------------------------------------------------------
# flattening plates and screens into a single SpatialData object (and back)
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class _FlatField:
    plate: str | None  # name of the plate in the screen (None when flattening a single plate)
    key: str  # "<row>/<column>/<field>"
    sdata: SpatialData
    slot: tuple[int, int]  # position (x, y) in units of `spacing` in the layout coordinate system

    @property
    def id(self) -> str:
        row, column, field = split_field_key(self.key)
        return f"{self.plate}_{row}{column}_{field}" if self.plate is not None else f"{row}{column}_{field}"

    @property
    def path(self) -> str:
        return f"{self.plate}/{self.key}" if self.plate is not None else self.key


def _flat_fields(plate: SpatialDataPlate, plate_name: str | None, keys: list[str], row_offset: int) -> list[_FlatField]:
    wells = plate.wells
    fields_per_well = max((len(f) for f in wells.values()), default=1)
    flat = []
    for key in keys:
        row, column, field = split_field_key(key)
        x = plate.columns.index(column) * fields_per_well + list(wells[f"{row}/{column}"]).index(field)
        flat.append(_FlatField(plate_name, key, plate[key], (x, row_offset + plate.rows.index(row))))
    return flat


def _rename_table_regions(table: AnnData, mapping: Mapping[str, str]) -> AnnData:
    """Copy of a table annotating renamed elements."""
    from spatialdata.models import TableModel, get_table_keys

    table = table.copy()
    if TableModel.ATTRS_KEY not in table.uns:
        return table
    region, region_key, _ = get_table_keys(table)
    regions = region if isinstance(region, list) else [region]
    if not any(r in mapping for r in regions):
        return table
    new_regions = [mapping.get(r, r) for r in regions]
    table.obs[region_key] = pd.Categorical(table.obs[region_key].astype(str).map(lambda r: mapping.get(r, r)))
    table.uns[TableModel.ATTRS_KEY]["region"] = new_regions if len(new_regions) > 1 else new_regions[0]
    return table


def _with_transformations(element: SpatialElement, rename: Mapping[str, str | None]) -> SpatialElement:
    """Copy of a spatial element with renamed coordinate systems (a value of None drops the coordinate system)."""
    from spatialdata.transformations import set_transformation

    new = {}
    for cs, t in _get_transformations(element).items():
        target = rename.get(cs, cs)
        if target is not None:
            new[target] = t
    element = element.copy()
    set_transformation(element, new, set_all=True)
    return element


def _default_spacing(flat: list[_FlatField], coordinate_system: str) -> float:
    from spatialdata._core.data_extent import get_extent

    extents = []
    for f in flat:
        candidates = [*f.sdata.images.values(), *f.sdata.labels.values()]
        element = next((e for e in candidates if coordinate_system in _get_transformations(e)), None)
        if element is not None:
            extent = get_extent(element, coordinate_system=coordinate_system)
        elif coordinate_system in f.sdata.coordinate_systems:
            extent = get_extent(f.sdata, coordinate_system=coordinate_system)
        else:
            continue
        extents.append(max(extent["x"][1] - extent["x"][0], extent["y"][1] - extent["y"][0]))
    return 1.1 * max(extents) if extents else 1.0


def _flatten(
    flat: list[_FlatField],
    plates: Mapping[str, tuple[SpatialDataPlate, list[str]]],
    screen: SpatialDataScreen | None,
    coordinate_system: str,
    layout_coordinate_system: str,
    spacing: float | None,
) -> SpatialData:
    from spatialdata._core.spatialdata import SpatialData
    from spatialdata.transformations import Sequence, Translation, set_transformation

    if spacing is None:
        spacing = _default_spacing(flat, coordinate_system)
    elements: dict[str, dict[str, Any]] = {t: {} for t in _ELEMENT_TYPES}

    def add(element_type: str, name: str, element: Any) -> None:
        if any(name in d for d in elements.values()):
            raise ValueError(f"Two elements would be named {name!r} in the flattened object; please rename one.")
        elements[element_type][name] = element

    fields_meta: dict[str, Any] = {}
    for f in flat:
        cs_id = f.id
        names = {n: f"{cs_id}_{n}" for _, n, _ in f.sdata.gen_elements()}
        offset = Translation([f.slot[0] * spacing, f.slot[1] * spacing], axes=("x", "y"))
        for element_type, name, element in f.sdata.gen_spatial_elements():
            transformations = _get_transformations(element)
            rename: dict[str, str | None] = {c: (cs_id if c == "global" else f"{cs_id}_{c}") for c in transformations}
            new = _with_transformations(element, rename)
            if coordinate_system in transformations:
                set_transformation(
                    new,
                    Sequence([transformations[coordinate_system], offset]),
                    to_coordinate_system=layout_coordinate_system,
                )
            add(element_type, names[name], new)
        for name, table in f.sdata.tables.items():
            add("tables", names[name], _rename_table_regions(table, names))
        meta: dict[str, Any] = {
            "key": f.key,
            "coordinate_system": cs_id,
            "elements": {new: old for old, new in names.items()},
        }
        if f.plate is not None:
            meta["plate"] = f.plate
        if len(f.sdata.attrs):
            meta["attrs"] = dict(f.sdata.attrs)
        fields_meta[f.path] = meta

    plates_meta: dict[str, Any] = {}
    for plate_name, (plate, keys) in plates.items():
        table_names = {}
        for name, table in plate.tables.items():
            new_name = f"{plate_name}_{name}" if screen is not None else name
            add("tables", new_name, table)
            table_names[new_name] = name
        plates_meta[plate_name] = {
            "name": plate.name,
            "rows": list(plate.rows),
            "columns": list(plate.columns),
            "acquisitions": plate.acquisitions,
            "field_acquisitions": {k: v for k, v in plate.field_acquisitions.items() if k in keys},
            "tables": table_names,
            "attrs": dict(plate.attrs),
        }
    hcs: dict[str, Any] = {
        "version": HCS_VIEW_VERSION,
        "kind": "screen" if screen is not None else "plate",
        "layout_coordinate_system": layout_coordinate_system,
        "spacing": float(spacing),
        "plates": plates_meta,
        "fields": fields_meta,
    }
    if screen is not None:
        for name, table in screen.tables.items():
            add("tables", name, table)
        hcs["tables"] = list(screen.tables)
        hcs["attrs"] = dict(screen.attrs)
    attrs: dict[str, JSONValue] = {HCS_ATTRS_KEY: hcs}
    return SpatialData(**elements, attrs=attrs)


def _unflatten(
    sdata: SpatialData,
) -> tuple[dict[str, SpatialDataPlate], tuple[dict[str, AnnData], dict[str, Any]]]:
    """Split a flattened plate or screen; returns the plates and the screen-level tables and attrs."""
    from spatialdata._core.spatialdata import SpatialData
    from spatialdata._logging import logger

    hcs_attrs = sdata.attrs.get(HCS_ATTRS_KEY)
    if not isinstance(hcs_attrs, Mapping) or "fields" not in hcs_attrs or "plates" not in hcs_attrs:
        raise ValueError("The SpatialData object was not created by `to_spatialdata()` (missing `attrs['hcs']`).")
    # JSON metadata written by `_flatten`
    hcs: dict[str, Any] = dict(hcs_attrs)
    layout_cs = str(hcs.get("layout_coordinate_system", "plate"))
    spatial = {name: (t, e) for t, name, e in sdata.gen_spatial_elements()}
    used: set[str] = set()

    plate_fields: dict[str, dict[str, SpatialData]] = {name: {} for name in hcs["plates"]}
    for meta in hcs["fields"].values():
        cs_id = str(meta["coordinate_system"])
        mapping = {str(k): str(v) for k, v in meta["elements"].items() if k in sdata}
        elements: dict[str, dict[str, Any]] = {t: {} for t in _ELEMENT_TYPES}
        for flat_name, name in mapping.items():
            used.add(flat_name)
            if flat_name in sdata.tables:
                elements["tables"][name] = _rename_table_regions(sdata.tables[flat_name], mapping)
                continue
            element_type, element = spatial[flat_name]
            rename: dict[str, str | None] = {layout_cs: None, cs_id: "global"}
            rename.update({c: c[len(cs_id) + 1 :] for c in _get_transformations(element) if c.startswith(f"{cs_id}_")})
            elements[element_type][name] = _with_transformations(element, rename)
        if any(elements.values()):
            plate_fields[str(meta.get("plate", ""))][str(meta["key"])] = SpatialData(
                **elements, attrs=dict(meta.get("attrs", {}))
            )

    plates: dict[str, SpatialDataPlate] = {}
    for plate_name, meta in hcs["plates"].items():
        tables = {}
        for flat_name, name in meta.get("tables", {}).items():
            if flat_name in sdata.tables:
                tables[name] = sdata.tables[flat_name]
                used.add(flat_name)
        if not plate_fields[plate_name] and not tables:
            continue
        plates[plate_name] = SpatialDataPlate(
            plate_fields[plate_name],
            name=meta.get("name"),
            rows=meta.get("rows"),
            columns=meta.get("columns"),
            acquisitions=meta.get("acquisitions"),
            field_acquisitions=meta.get("field_acquisitions"),
            tables=tables,
            attrs=meta.get("attrs"),
        )
    screen_tables = {name: sdata.tables[name] for name in hcs.get("tables", []) if name in sdata.tables}
    used |= set(screen_tables)
    unknown = [name for _, name, _ in sdata.gen_elements() if name not in used]
    added_tables = [name for name in unknown if name in sdata.tables]
    if added_tables:
        target = screen_tables if hcs.get("kind") == "screen" else next(iter(plates.values())).tables
        target.update({name: sdata.tables[name] for name in added_tables})
    ignored = [name for name in unknown if name not in sdata.tables]
    if ignored:
        logger.warning(f"The elements {ignored} do not belong to any field; they are ignored.")
    return plates, (screen_tables, dict(hcs.get("attrs", {})))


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
    gdf = GeoDataFrame(df.reset_index(drop=True), geometry=list(box(x0, y0, x1, y1)))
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
