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

### Referencing existing data without copying it

Writing to a repository copies the data. Data that already exists as Zarr (e.g. OME-Zarr plates written by Fractal on
S3) can instead be *referenced*: the {mod}`spatialdata.icechunk` module writes the metadata into the repository and
stores, for each chunk, a reference to the object that holds it (Icechunk "virtual chunks"). The data stays where it is,
and the repository, typically a few kilobytes, adds versioning and a single entry point for data spread over several
locations (e.g. several buckets).

```python
import icechunk
from spatialdata.hcs import append_plate, read_plate, read_screen, register_plate
from spatialdata.icechunk import create_repository, open_repository

storage = icechunk.s3_storage(bucket="catalog", prefix="screen_1", from_env=True)
# the repository may only reference the locations it is created for
repo = create_repository(storage, sources=["s3://bucket-a/", "s3://bucket-b/"])
session = repo.writable_session("main")
register_plate(session.store, "s3://bucket-a/plate_1.zarr", name="plate_1")
register_plate(session.store, "s3://bucket-b/plate_2.zarr", name="plate_2")
session.commit("register plates 1 and 2")

# later, or elsewhere
screen = read_screen(open_repository(storage).readonly_session("main").store)
```

- OME-NGFF 0.4 (Zarr v2) metadata is converted to OME-NGFF 0.5 (Zarr v3) in the repository; the chunks of Zarr v2
  arrays are referenced as they are when their codecs exist in Zarr v3 (Blosc, Zstd, Gzip, no compression), and are
  copied otherwise (e.g. the strings of Zarr v2 tables). Sharded Zarr v3 arrays are referenced shard by shard.
- References assume write-once data: by default the last-modified time of each referenced object is stored, and
  reading a chunk whose object has been modified since fails instead of returning different data. Register the data
  again after modifying it.
- Credentials to read the referenced data are not stored in the repository: they are read from the environment by
  default, or passed to {func}`~spatialdata.icechunk.open_repository`. Non-default object store settings (e.g. an S3
  region or endpoint) are passed to {func}`~spatialdata.icechunk.create_repository` and stored in the repository.
- Plates and screens that were read from Zarr and then modified in memory (e.g. with new tables or labels, or a
  selection of wells) are written to a repository the same way: {meth}`~spatialdata.hcs.SpatialDataPlate.write`,
  {meth}`~spatialdata.hcs.SpatialDataScreen.write` and {func}`~spatialdata.hcs.append_plate` reference each scale
  level of an image or labels element that is unchanged since it was read, and copy the rest (new or modified
  elements, and data in locations the repository may not reference). Images and labels read from an Icechunk
  repository are copied too. Pass `reference=False` to copy everything.

  ```python
  plate = read_plate("s3://bucket-a/plate_1.zarr")
  plate["B/03/0"].tables["nuclei_features"] = features  # new results
  session = repo.writable_session("main")
  append_plate(session.store, "plate_1", plate, overwrite=True)  # only the metadata and the table are written
  session.commit("add nuclei features")
  ```

- {func}`~spatialdata.icechunk.reference_spatialdata` does the same for a SpatialData object written as Zarr v3; its
  Parquet points and shapes cannot be referenced (Icechunk only stores Zarr) and are converted to Zarr-native formats,
  which requires a local source. {func}`~spatialdata.icechunk.reference_zarr` references any Zarr hierarchy.
- To export plain Zarr instead (e.g. to share a self-contained copy), write to a path as usual.

```{eval-rst}
.. currentmodule:: spatialdata.icechunk

.. autofunction:: create_repository
.. autofunction:: open_repository
.. autofunction:: reference_spatialdata
.. autofunction:: reference_zarr
.. autofunction:: upgrade_ome_attrs
.. autoclass:: ReferenceReport
```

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
.. autofunction:: register_plate
.. autofunction:: roi_table_to_shapes
.. autofunction:: shapes_to_roi_table
```
