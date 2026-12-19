# Input/Output

To read the data from a specific technology (e.g., Xenium, MERSCOPE, …), you can
use any of the [spatialdata-io readers](https://spatialdata.scverse.org/projects/io/en/stable/api.html).

```{eval-rst}
.. currentmodule:: spatialdata

.. autofunction:: read_zarr
.. autofunction:: get_dask_backing_files
```

## Cloud and versioned storage (Icechunk)

{func}`spatialdata.read_zarr`, {meth}`spatialdata.SpatialData.write` and the HCS functions below accept any Zarr v3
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

## High-content screening (HCS) plates and screens

The {mod}`spatialdata.hcs` module represents multi-well plates as a layer on top of SpatialData objects:

- a {class}`~spatialdata.hcs.SpatialDataPlate` holds one SpatialData object per field of view, plus plate-level tables;
- a {class}`~spatialdata.hcs.SpatialDataScreen` holds many plates, read lazily. The plates can be stored together (one
  zarr group per plate, e.g. in one Icechunk repository, see {func}`~spatialdata.hcs.append_plate`) or in different
  locations, e.g. different S3 buckets ({meth}`~spatialdata.hcs.SpatialDataScreen.from_plate_stores`).

Plates are stored following the OME-NGFF 0.5 HCS layout (`plate/<row>/<column>/<field>`, metadata validated with
[ome-zarr-models](https://ome-zarr-models-py.readthedocs.io)): each field is a standard OME-NGFF image with its labels
and tables, which keeps plates readable by OME-Zarr tools and exchangeable with
[Fractal](https://fractal-analytics-platform.github.io/) (via [ngio](https://biovisioncenter.github.io/ngio/)). Plates
written by Fractal can be read directly; Fractal feature and masking ROI tables become SpatialData tables annotating the
corresponding labels.

```python
from spatialdata.hcs import SpatialDataScreen, read_plate

plate = read_plate("s3://bucket-a/plate_1.zarr", wells=["B/03"])
plate["B/03/0"]  # a SpatialData object

screen = SpatialDataScreen.from_plate_stores({"plate_1": "s3://bucket-a/plate_1.zarr", "plate_2": icechunk_store})
features = screen.gather_tables("nuclei_features")  # one AnnData, with plate/well/field columns
sdata = screen.to_spatialdata(plates=["plate_1"], wells=["B/03"])  # a single SpatialData object, e.g. to visualize
```

```{eval-rst}
.. currentmodule:: spatialdata.hcs

.. autoclass:: SpatialDataPlate
    :members: write, to_spatialdata, from_spatialdata, gather_tables, get_well, fields, wells, well_keys
.. autoclass:: SpatialDataScreen
    :members: from_plate_stores, write, to_spatialdata, from_spatialdata, gather_tables, plate_names, is_loaded
.. autofunction:: read_plate
.. autofunction:: read_screen
.. autofunction:: append_plate
.. autofunction:: roi_table_to_shapes
.. autofunction:: shapes_to_roi_table
```
