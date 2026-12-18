# Data formats (advanced)

The SpatialData format is defined as a set of versioned subclasses of `ome_zarr.format.Format`, one per type of element. The `spatialdata.SpatialDataFormatType` is a union type encompassing the possible valid formats.
These format subclasses are useful to ensure backward compatibility whenever a major version change is introduced. We also provide pointers to the latest format.

`PointsFormatV03` and `ShapesFormatV04` store points and shapes using only Zarr arrays and groups (no (Geo)Parquet files). They are used automatically when writing to a store that is not a local directory, such as an Icechunk repository or a remote object store, and can be requested explicitly via `sdata_formats` for local stores.

```{eval-rst}
.. currentmodule:: spatialdata._io.format

.. autoclass:: CurrentRasterFormat
.. autoclass:: RasterFormatV01
.. autoclass:: RasterFormatV02
.. autoclass:: RasterFormatV03
.. autoclass:: CurrentShapesFormat
.. autoclass:: ShapesFormatV01
.. autoclass:: ShapesFormatV02
.. autoclass:: ShapesFormatV03
.. autoclass:: ShapesFormatV04
.. autoclass:: CurrentPointsFormat
.. autoclass:: PointsFormatV01
.. autoclass:: PointsFormatV02
.. autoclass:: PointsFormatV03
.. autoclass:: CurrentTablesFormat
.. autoclass:: TablesFormatV01
.. autoclass:: TablesFormatV02
.. autoclass:: CurrentSpatialDataContainerFormat
.. autoclass:: SpatialDataContainerFormatV01
.. autoclass:: SpatialDataContainerFormatV02
```
