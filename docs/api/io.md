# Input/Output

To read the data from a specific technology (e.g., Xenium, MERSCOPE, …), you can
use any of the [spatialdata-io readers](https://spatialdata.scverse.org/projects/io/en/stable/api.html).

```{eval-rst}
.. currentmodule:: spatialdata

.. autofunction:: read_zarr
.. autofunction:: get_dask_backing_files
```

## Cloud and versioned storage (Icechunk)

{func}`spatialdata.read_zarr`, {meth}`spatialdata.SpatialData.write` and the plate functions below accept any Zarr v3
store, in addition to paths. In particular, the store of an [Icechunk](https://icechunk.io) session can be used to
version SpatialData objects and to write them transactionally to object storage:

```python
import icechunk
import spatialdata as sd

repo = icechunk.Repository.create(icechunk.s3_storage(bucket="my-bucket", prefix="my-dataset", from_env=True))
session = repo.writable_session("main")
sdata.write(session.store)
session.commit("first version")

sdata = sd.read_zarr(repo.readonly_session("main").store)
```

When the target is not a local directory, points and shapes are written with Zarr-native formats (see
{doc}`data_formats`), and consolidated metadata is skipped for stores that do not support it.

## High-content screening (HCS) plates

A {class}`spatialdata.SpatialDataPlate` holds one SpatialData object per field of view of a multi-well plate. Plates are
stored following the OME-NGFF 0.5 HCS layout (`plate/<row>/<column>/<field>`): each field is a standard OME-NGFF image
with its labels and tables, which keeps plates readable by OME-Zarr tools and exchangeable with
[Fractal](https://fractal-analytics-platform.github.io/) (via [ngio](https://biovisioncenter.github.io/ngio/)). Plates
written by Fractal can be read directly; Fractal feature and masking ROI tables become SpatialData tables annotating the
corresponding labels.

```{eval-rst}
.. currentmodule:: spatialdata

.. autoclass:: SpatialDataPlate
    :members: write, to_spatialdata, fields, wells, well_keys
.. autofunction:: read_plate
.. autofunction:: roi_table_to_shapes
.. autofunction:: shapes_to_roi_table
```
