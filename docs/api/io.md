# Input/Output

To read the data from a specific technology (e.g., Xenium, MERSCOPE, …), you can
use any of the [spatialdata-io readers](https://spatialdata.scverse.org/projects/io/en/stable/api.html).

```{eval-rst}
.. currentmodule:: spatialdata

.. autofunction:: read_zarr
.. autofunction:: get_dask_backing_files
```

## Cloud and versioned storage (Icechunk)

{func}`spatialdata.read_zarr` and {meth}`spatialdata.SpatialData.write` accept any Zarr v3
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
