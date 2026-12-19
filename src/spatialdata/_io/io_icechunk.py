"""Reference existing Zarr data from Icechunk repositories, without copying it ("virtual" chunks).

An Icechunk repository can store, instead of the bytes of a chunk, a reference to an existing object (URL, offset and
length). :func:`reference_zarr` mirrors an existing Zarr hierarchy (Zarr v2 or v3, local or in object storage, e.g. an
OME-Zarr plate on S3) into an Icechunk store:

- the metadata (groups, arrays, attributes) is written into the repository: Zarr v3 metadata is kept as is, Zarr v2
  metadata is converted to Zarr v3 (and OME-NGFF 0.4 metadata to OME-NGFF 0.5, if requested);
- the chunks of the arrays are referenced: the data stays where it is, and the repository versions the references.
  Each reference stores the last-modified time of its object, so that reading fails (instead of returning wrong data)
  if the referenced object is modified: the referenced data should be treated as write-once;
- arrays that cannot be referenced (e.g. Zarr v2 variable-length strings, as in AnnData tables) are copied; they are
  small in practice.

Readers of the repository need access to the referenced locations: see :func:`create_repository` and
:func:`open_repository`.
"""

from __future__ import annotations

import datetime
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import zarr

from spatialdata._logging import logger

if TYPE_CHECKING:
    import icechunk

# metadata files of Zarr v2 and v3
_V2_METADATA = (".zgroup", ".zarray", ".zattrs", ".zmetadata")
_V3_METADATA = ("zarr.json",)
# OME-NGFF keys that are nested under "ome" from OME-NGFF 0.5
_OME_KEYS = ("multiscales", "omero", "labels", "image-label", "plate", "well", "bioformats2raw.layout")
_V2_TO_V3_DTYPES = {
    "b1": "bool",
    "i1": "int8",
    "i2": "int16",
    "i4": "int32",
    "i8": "int64",
    "u1": "uint8",
    "u2": "uint16",
    "u4": "uint32",
    "u8": "uint64",
    "f2": "float16",
    "f4": "float32",
    "f8": "float64",
    "c8": "complex64",
    "c16": "complex128",
}


@dataclass
class ReferenceReport:
    """What :func:`reference_zarr` (and the functions built on it) did."""

    virtual_chunks: int = 0
    """Number of chunks referenced (not copied)."""
    virtual_bytes: int = 0
    """Total size of the referenced chunks."""
    copied_arrays: list[str] = field(default_factory=list)
    """Arrays that could not be referenced and were copied."""
    converted_elements: list[str] = field(default_factory=list)
    """SpatialData elements converted to Zarr-native formats (e.g. points and shapes stored as Parquet)."""
    skipped_files: list[str] = field(default_factory=list)
    """Files of the source that are not part of the Zarr hierarchy and were ignored."""

    def __repr__(self) -> str:
        return (
            f"ReferenceReport({self.virtual_chunks} chunks referenced ({self.virtual_bytes / 1e6:.1f} MB), "
            f"{len(self.copied_arrays)} arrays copied, {len(self.converted_elements)} elements converted, "
            f"{len(self.skipped_files)} files skipped)"
        )


# ---------------------------------------------------------------------------------------------------------------------
# repositories
# ---------------------------------------------------------------------------------------------------------------------


def _normalize_prefix(prefix: str | Path) -> str:
    prefix = str(prefix)
    if "://" not in prefix:
        prefix = Path(prefix).absolute().as_uri()
    return prefix if prefix.endswith("/") else f"{prefix}/"


def _default_object_store(prefix: str) -> Any:
    import icechunk

    scheme = prefix.split("://", 1)[0]
    if scheme == "file":
        return icechunk.local_filesystem_store(prefix.removeprefix("file://"))
    if scheme == "s3":
        return icechunk.s3_store()
    if scheme in ("gs", "gcs"):
        return icechunk.gcs_store()
    raise ValueError(
        f"No default configuration for the location {prefix!r}: pass an Icechunk object store configuration "
        "(e.g. `icechunk.s3_store(region=..., endpoint_url=...)`) for it."
    )


def _default_credentials(prefix: str) -> Any:
    import icechunk

    scheme = prefix.split("://", 1)[0]
    if scheme == "file":
        return icechunk.credentials.LocalFileSystemAccess
    if scheme == "s3":
        return icechunk.s3_credentials(from_env=True)
    if scheme in ("gs", "gcs"):
        return icechunk.gcs_credentials(from_env=True)
    if scheme in ("http", "https"):
        return icechunk.credentials.HttpAccess
    raise ValueError(f"No default credentials for the location {prefix!r}: pass them in `credentials`.")


def _authorization(prefixes: Iterable[str], credentials: Mapping[str, Any] | None) -> dict[str, Any]:
    import icechunk

    credentials = {_normalize_prefix(k): v for k, v in (credentials or {}).items()}
    by_prefix = {p: credentials[p] if p in credentials else _default_credentials(p) for p in prefixes}
    return icechunk.containers_credentials(by_prefix)


def create_repository(
    storage: icechunk.Storage,
    sources: Iterable[str | Path] | Mapping[str, Any] = (),
    credentials: Mapping[str, Any] | None = None,
    config: icechunk.RepositoryConfig | None = None,
) -> icechunk.Repository:
    """Create an Icechunk repository allowed to reference data in the given locations.

    Parameters
    ----------
    storage
        Where the repository is stored, e.g. ``icechunk.s3_storage(bucket="catalog", prefix="my_screen")``.
    sources
        Locations (URL prefixes, e.g. ``"s3://bucket-a/"`` or a local directory) whose data the repository may
        reference. Either an iterable of prefixes (with a default configuration: local directories, S3 with the
        default region, Google Cloud Storage), or a mapping from prefixes to Icechunk object store configurations
        (e.g. ``{"s3://bucket-a/": icechunk.s3_store(region="eu-west-2")}``). The configuration is stored in the
        repository; credentials are not.
    credentials
        Credentials to read the referenced data, keyed by prefix. Default: no credentials needed for local
        directories, and credentials from the environment for S3 and Google Cloud Storage.
    config
        Base repository configuration.

    Returns
    -------
    The repository.
    """
    import icechunk

    stores = (
        {_normalize_prefix(k): v for k, v in sources.items()}
        if isinstance(sources, Mapping)
        else {_normalize_prefix(p): None for p in sources}
    )
    config = config if config is not None else icechunk.RepositoryConfig.default()
    for prefix, store in stores.items():
        config.set_virtual_chunk_container(
            icechunk.VirtualChunkContainer(prefix, store if store is not None else _default_object_store(prefix))
        )
    return icechunk.Repository.create(
        storage, config=config, authorize_virtual_chunk_access=_authorization(stores, credentials) or None
    )


def open_repository(storage: icechunk.Storage, credentials: Mapping[str, Any] | None = None) -> icechunk.Repository:
    """Open an Icechunk repository, authorizing access to all the locations it references.

    Parameters
    ----------
    storage
        Where the repository is stored.
    credentials
        Credentials to read the referenced data, keyed by prefix; see :func:`create_repository`.

    Returns
    -------
    The repository.
    """
    import icechunk

    config = icechunk.Repository.fetch_config(storage)
    containers = (config.virtual_chunk_containers or {}) if config is not None else {}
    prefixes = [c.url_prefix for c in containers.values()]
    return icechunk.Repository.open(
        storage, authorize_virtual_chunk_access=_authorization(prefixes, credentials) or None
    )


# ---------------------------------------------------------------------------------------------------------------------
# metadata conversion
# ---------------------------------------------------------------------------------------------------------------------


def upgrade_ome_attrs(attrs: Mapping[str, Any]) -> dict[str, Any]:
    """Convert OME-NGFF 0.4 attributes (at the top level) to OME-NGFF 0.5 (under ``"ome"``).

    Parameters
    ----------
    attrs
        The attributes of a group.

    Returns
    -------
    The converted attributes (unchanged if they are not OME-NGFF 0.4).
    """
    out = dict(attrs)
    if "ome" in out or not any(k in out for k in _OME_KEYS):
        return out
    ome: dict[str, Any] = {"version": "0.5"}
    for key in _OME_KEYS:
        if key not in out:
            continue
        value = out.pop(key)
        if key == "multiscales":
            value = [{k: v for k, v in m.items() if k != "version"} for m in value]
        elif key in ("plate", "well", "image-label") and isinstance(value, Mapping):
            value = {**value, "version": "0.5"}
        ome[key] = value
    out["ome"] = ome
    return out


def _v2_codecs(meta: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    """Zarr v3 codecs equivalent to the encoding of a Zarr v2 array, or None if there is no equivalent."""
    if meta.get("filters"):
        return None
    dtype = np.dtype(meta["dtype"])
    codecs: list[dict[str, Any]] = []
    if meta.get("order", "C") == "F" and len(meta["shape"]) > 1:
        codecs.append({"name": "transpose", "configuration": {"order": list(range(len(meta["shape"])))[::-1]}})
    if dtype.itemsize > 1:
        codecs.append({"name": "bytes", "configuration": {"endian": "big" if dtype.byteorder == ">" else "little"}})
    else:
        codecs.append({"name": "bytes"})
    compressor = meta.get("compressor")
    if compressor is None:
        return codecs
    codec_id = compressor.get("id")
    if codec_id == "blosc":
        shuffle = compressor.get("shuffle", 1)
        if shuffle == -1:  # numcodecs AUTOSHUFFLE
            shuffle = 2 if dtype.itemsize == 1 else 1
        configuration: dict[str, Any] = {
            "cname": compressor.get("cname", "lz4"),
            "clevel": compressor.get("clevel", 5),
            "shuffle": {0: "noshuffle", 1: "shuffle", 2: "bitshuffle"}[shuffle],
            "typesize": dtype.itemsize,
            "blocksize": compressor.get("blocksize", 0),
        }
        codecs.append({"name": "blosc", "configuration": configuration})
    elif codec_id == "zstd":
        codecs.append({"name": "zstd", "configuration": {"level": compressor.get("level", 0), "checksum": False}})
    elif codec_id == "gzip":
        codecs.append({"name": "gzip", "configuration": {"level": compressor.get("level", 5)}})
    else:
        return None
    return codecs


def _v2_fill_value(fill_value: Any, dtype: np.dtype[Any]) -> Any:
    if fill_value is None:
        return False if dtype.kind == "b" else 0
    if dtype.kind == "b":
        return bool(fill_value)
    return fill_value


def _v2_array_to_v3(meta: Mapping[str, Any], attrs: Mapping[str, Any]) -> dict[str, Any] | None:
    """Zarr v3 metadata of a Zarr v2 array (with the default chunk key encoding), or None if it cannot be converted."""
    dtype = np.dtype(meta["dtype"])
    data_type = _V2_TO_V3_DTYPES.get(f"{dtype.kind}{dtype.itemsize}")
    codecs = _v2_codecs(meta)
    if data_type is None or codecs is None:
        return None
    attributes = dict(attrs)
    dimension_names = attributes.pop("_ARRAY_DIMENSIONS", None)
    v3: dict[str, Any] = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": list(meta["shape"]),
        "data_type": data_type,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": list(meta["chunks"])}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": _v2_fill_value(meta.get("fill_value"), dtype),
        "codecs": codecs,
        "attributes": attributes,
        "storage_transformers": [],
    }
    if dimension_names is not None:
        v3["dimension_names"] = dimension_names
    return v3


def _chunk_index(key: str, encoding: Mapping[str, Any], ndim: int, zarr_format: int) -> tuple[str, ...] | None:
    """Chunk index of a chunk key (relative to its array), or None if the key is not a chunk key."""
    if zarr_format == 2 or encoding.get("name") == "v2":
        separator = encoding.get("configuration", {}).get("separator", ".") if zarr_format == 3 else encoding["sep"]
        parts = tuple(key.replace("/", separator).split(separator)) if key else ()
        if ndim == 0:
            return () if key == "0" else None
    else:
        separator = encoding.get("configuration", {}).get("separator", "/")
        if key == "c":
            return () if ndim == 0 else None
        if not key.startswith(f"c{separator}"):
            return None
        parts = tuple(key[2:].split(separator))
    if len(parts) != ndim or not all(p.isdigit() for p in parts):
        return None
    return parts


# ---------------------------------------------------------------------------------------------------------------------
# mirroring a Zarr hierarchy
# ---------------------------------------------------------------------------------------------------------------------


def _set_json(store: Any, key: str, document: Mapping[str, Any]) -> None:
    from zarr.core.buffer import default_buffer_prototype
    from zarr.core.sync import sync

    buffer = default_buffer_prototype().buffer.from_bytes(json.dumps(document).encode())
    sync(store.set(key, buffer))


def _join(*parts: str) -> str:
    return "/".join(p.strip("/") for p in parts if p.strip("/"))


def _source_root_store(fs: Any, root: str) -> zarr.abc.store.Store:
    """A read-only Zarr store at `root` of the ``fsspec`` filesystem `fs` (``fsspec`` ships no type information)."""
    from zarr.storage import FsspecStore, LocalStore

    if "file" in (fs.protocol if isinstance(fs.protocol, tuple) else (fs.protocol,)):
        return LocalStore(root, read_only=True)
    return FsspecStore.from_url(fs.unstrip_protocol(root), storage_options=fs.storage_options, read_only=True)


def _open_source_group(source: str | Path, storage_options: Mapping[str, Any] | None = None) -> zarr.Group:
    """Open the root group of a Zarr hierarchy (v2 or v3, local or remote) read-only."""
    import fsspec

    fs, root = fsspec.core.url_to_fs(str(source), **(storage_options or {}))
    return zarr.open_group(_source_root_store(fs, root), mode="r", use_consolidated=False)


def _last_modified(info: Mapping[str, Any]) -> datetime.datetime | None:
    """Last-modified time of an object, rounded up to the second.

    Icechunk refuses to read a virtual chunk whose object was modified after this time. Filesystems report times with a
    sub-second precision that is not preserved exactly, so the time is rounded up (object stores such as S3 have a
    precision of one second anyway).
    """
    value = info.get("LastModified", info.get("last_modified", info.get("mtime")))
    if isinstance(value, int | float):
        value = datetime.datetime.fromtimestamp(value, tz=datetime.UTC)
    if not isinstance(value, datetime.datetime):
        return None
    # Icechunk requires `datetime.UTC` (S3 clients return other timezone objects)
    value = value.replace(tzinfo=datetime.UTC) if value.tzinfo is None else value.astimezone(datetime.UTC)
    if value.microsecond:
        value = value.replace(microsecond=0) + datetime.timedelta(seconds=1)
    return value


def _copy_array(source_root: zarr.abc.store.Store, rel: str, store: Any, dest: str, attrs: Mapping[str, Any]) -> None:
    source = zarr.open_array(store=source_root, path=rel, mode="r")
    data = np.asarray(source[...])
    if data.dtype == object:
        data = np.asarray(data, dtype=str)
    zarr.create_array(
        store,
        name=dest,
        data=data,
        chunks=source.chunks if data.ndim else "auto",
        attributes=dict(attrs),
        overwrite=True,
    )


def _reference_chunks(
    store: icechunk.IcechunkStore,
    dest: str,
    fs: Any,
    array_root: str,
    files: Mapping[str, Mapping[str, Any]],
    zarr_format: int,
    meta: Mapping[str, Any],
    checksum: bool,
    report: ReferenceReport,
) -> list[str]:
    """Reference the chunk files of a source array from the array `dest` of the store (whose metadata is written).

    Parameters
    ----------
    store
        The store of a writable Icechunk session.
    dest
        Path of the array in the store.
    fs
        The ``fsspec`` filesystem of the source.
    array_root
        Path of the source array in `fs`.
    files
        The files of the source array (keys relative to `array_root`) with their ``fsspec`` information.
    zarr_format
        The Zarr format of the source array.
    meta
        The metadata of the source array (``zarr.json`` or ``.zarray``).
    checksum
        Whether to store the last-modified time of each referenced object.
    report
        Updated with the referenced chunks.

    Returns
    -------
    The files (relative to `array_root`) that are not chunks of the array.
    """
    import icechunk

    encoding = meta.get("chunk_key_encoding", {}) if zarr_format == 3 else {"sep": meta.get("dimension_separator", ".")}
    specs = []
    not_chunks = []
    for key, info in files.items():
        index = _chunk_index(key, encoding, len(meta["shape"]), zarr_format)
        if index is None:
            not_chunks.append(key)
            continue
        size = int(info["size"])
        specs.append(
            icechunk.VirtualChunkSpec(
                index=[int(i) for i in index],
                location=fs.unstrip_protocol(f"{array_root}/{key}"),
                offset=0,
                length=size,
                last_updated_at_checksum=_last_modified(info) if checksum else None,
            )
        )
        report.virtual_bytes += size
    if specs:
        failed = store.set_virtual_refs(f"/{dest}", specs)
        if failed:
            raise ValueError(
                f"{len(failed)} chunks of {fs.unstrip_protocol(array_root)!r} could not be referenced: the repository "
                "is not allowed to reference this location (see `spatialdata.icechunk.create_repository`)."
            )
    report.virtual_chunks += len(specs)
    return not_chunks


def reference_zarr(
    source: str | Path,
    store: icechunk.IcechunkStore,
    path: str = "",
    storage_options: Mapping[str, Any] | None = None,
    checksum: bool = True,
    upgrade_ome: bool = True,
) -> ReferenceReport:
    """Mirror an existing Zarr hierarchy into an Icechunk store, referencing its chunks instead of copying them.

    Parameters
    ----------
    source
        URL or path of the root of the Zarr hierarchy, e.g. ``"s3://bucket-a/plate_1.zarr"`` (Zarr v2 or v3).
    store
        The store of a writable Icechunk session (call ``session.commit()`` afterwards). The repository must be allowed
        to reference the location of the source (see :func:`create_repository`).
    path
        Path, in the store, at which the hierarchy is placed. The target must not contain data.
    storage_options
        Options of the ``fsspec`` filesystem used to list the source (e.g. S3 credentials).
    checksum
        Whether to store the last-modified time of each referenced object, so that reading fails if it is modified.
    upgrade_ome
        Whether to convert OME-NGFF 0.4 metadata (Zarr v2) to OME-NGFF 0.5.

    Returns
    -------
    A summary of what was referenced, copied and skipped.
    """
    import fsspec

    fs, root = fsspec.core.url_to_fs(str(source), **(storage_options or {}))
    root = root.rstrip("/")
    listing: dict[str, dict[str, Any]] = {
        p: info for p, info in fs.find(root, detail=True, withdirs=False).items() if info.get("type") != "directory"
    }
    if not listing:
        raise FileNotFoundError(f"No files found at {source!r}.")
    files = {str(p)[len(root) :].lstrip("/"): info for p, info in listing.items()}
    if path:
        target = zarr.open_group(store, mode="a", zarr_format=3, use_consolidated=False)
        if path in target:
            raise ValueError(f"The store already contains {path!r}.")

    # nodes of the hierarchy: path -> (zarr format, metadata, attributes)
    nodes: dict[str, tuple[int, dict[str, Any], dict[str, Any]]] = {}
    for rel in files:
        directory, _, name = rel.rpartition("/")
        if name == "zarr.json":
            meta = json.loads(fs.cat_file(f"{root}/{rel}"))
            nodes[directory] = (3, meta, dict(meta.get("attributes", {})))
        elif name in (".zarray", ".zgroup"):
            meta = json.loads(fs.cat_file(f"{root}/{rel}"))
            meta["node_type"] = "array" if name == ".zarray" else "group"
            attrs_key = _join(directory, ".zattrs")
            attrs = json.loads(fs.cat_file(f"{root}/{attrs_key}")) if attrs_key in files else {}
            nodes[directory] = (2, meta, attrs)
    if "" not in nodes:
        raise ValueError(f"{source!r} is not the root of a Zarr hierarchy (no metadata at its root).")

    report = ReferenceReport()
    source_root: zarr.abc.store.Store | None = None
    arrays: dict[str, tuple[int, dict[str, Any]]] = {}
    # OME-NGFF 0.5 requires the dimension names of the arrays of multiscales images (absent in Zarr v2) to be the axes
    dimension_names: dict[str, list[str]] = {}
    for rel, (zarr_format, meta, attrs) in sorted(nodes.items()):
        if upgrade_ome and zarr_format == 2 and meta["node_type"] == "group":
            attrs = upgrade_ome_attrs(attrs)
            nodes[rel] = (zarr_format, meta, attrs)
            for multiscale in attrs.get("ome", {}).get("multiscales", []):
                axes = [str(a["name"]) for a in multiscale.get("axes", [])]
                for dataset in multiscale.get("datasets", []):
                    dimension_names[_join(rel, str(dataset["path"]))] = axes
    for rel, (zarr_format, meta, attrs) in sorted(nodes.items()):
        dest = _join(path, rel)
        if meta["node_type"] == "group":
            document: dict[str, Any] = {"zarr_format": 3, "node_type": "group", "attributes": attrs}
            _set_json(store, _join(dest, "zarr.json"), document)
            continue
        if zarr_format == 3:
            document = {k: v for k, v in meta.items() if k != "consolidated_metadata"}
            document["chunk_key_encoding"] = {"name": "default", "configuration": {"separator": "/"}}
        else:
            converted = _v2_array_to_v3(meta, attrs)
            if converted is None:
                source_root = source_root or _source_root_store(fs, root)
                _copy_array(source_root, rel, store, dest, attrs)
                report.copied_arrays.append(rel)
                continue
            document = converted
            if rel in dimension_names and len(dimension_names[rel]) == len(document["shape"]):
                document["dimension_names"] = dimension_names[rel]
        _set_json(store, _join(dest, "zarr.json"), document)
        arrays[rel] = (zarr_format, meta)

    # chunks: assign each file to the deepest node containing it
    chunk_files: dict[str, dict[str, Mapping[str, Any]]] = {}
    for rel, info in files.items():
        name = rel.rpartition("/")[2]
        if name in _V2_METADATA or name in _V3_METADATA:
            continue
        owner = next((n for n in _ancestors(rel) if n in nodes), None)
        if owner is None or owner not in arrays:
            if owner is None or nodes[owner][1]["node_type"] != "array":
                report.skipped_files.append(rel)
            continue
        chunk_files.setdefault(owner, {})[rel[len(owner) :].lstrip("/") if owner else rel] = info
    for owner, owned in chunk_files.items():
        zarr_format, meta = arrays[owner]
        array_root = f"{root}/{owner}" if owner else root
        not_chunks = _reference_chunks(
            store, _join(path, owner), fs, array_root, owned, zarr_format, meta, checksum, report
        )
        report.skipped_files.extend(_join(owner, key) for key in not_chunks)
    if report.skipped_files:
        logger.info(f"{len(report.skipped_files)} files of {source!r} are not part of the Zarr hierarchy; skipped.")
    return report


def _ancestors(rel: str) -> list[str]:
    """The directories containing a file, deepest first (the root is "")."""
    parts = rel.split("/")[:-1]
    return ["/".join(parts[:i]) for i in range(len(parts), -1, -1)]


# ---------------------------------------------------------------------------------------------------------------------
# SpatialData stores
# ---------------------------------------------------------------------------------------------------------------------


def reference_spatialdata(
    source: str | Path,
    store: icechunk.IcechunkStore,
    path: str = "",
    storage_options: Mapping[str, Any] | None = None,
    checksum: bool = True,
) -> ReferenceReport:
    """Mirror a SpatialData Zarr store into an Icechunk store, referencing the chunks instead of copying them.

    Images, labels and tables are referenced (see :func:`reference_zarr`). Points and shapes stored as (Geo)Parquet,
    which Icechunk cannot hold, are converted to the Zarr-native formats (and copied); this requires a local source.
    The result can be read with :func:`spatialdata.read_zarr`.

    Parameters
    ----------
    source
        URL or path of the SpatialData store (Zarr v3, i.e. written by SpatialData >= 0.5 with the default formats).
    store
        The store of a writable Icechunk session (call ``session.commit()`` afterwards).
    path
        Path, in the store, at which the SpatialData object is placed.
    storage_options
        Options of the ``fsspec`` filesystem used to list the source.
    checksum
        See :func:`reference_zarr`.

    Returns
    -------
    A summary of what was referenced, copied, converted and skipped.
    """
    import fsspec

    from spatialdata._core.spatialdata import SpatialData
    from spatialdata._io.format import _parse_formats, resolve_formats_for_store
    from spatialdata._io.io_points import _read_points
    from spatialdata._io.io_shapes import _read_shapes

    fs, root = fsspec.core.url_to_fs(str(source), **(storage_options or {}))
    root = root.rstrip("/")
    if not fs.exists(f"{root}/zarr.json"):
        raise ValueError(
            f"{source!r} is not a Zarr v3 SpatialData store; write it again with `sdata.write()` (SpatialData >= 0.5) "
            "or copy it to Icechunk with `sdata.write(session.store)`."
        )
    report = reference_zarr(source, store, path=path, storage_options=storage_options, checksum=checksum)
    # points and shapes stored as (Geo)Parquet: convert them to the Zarr-native formats
    to_convert = sorted(
        {
            "/".join(f.split("/")[:2])
            for f in report.skipped_files
            if f.split("/")[0] in ("points", "shapes") and len(f.split("/")) > 2
        }
    )
    if not to_convert:
        return report
    source_root = _source_root_store(fs, root)
    if not isinstance(source_root, zarr.storage.LocalStore):
        raise ValueError(
            f"The elements {to_convert} are stored as (Geo)Parquet, which Icechunk cannot hold; converting them "
            "requires a local source. Read the SpatialData object and write it to Icechunk with "
            "`sdata.write(session.store)` instead (or convert these elements first)."
        )
    parsed = resolve_formats_for_store(_parse_formats(None), None)
    source_group = zarr.open_group(source_root, mode="r")
    target = zarr.open_group(store, path=path or None, mode="a", zarr_format=3, use_consolidated=False)
    for element_path in to_convert:
        element_type, name = element_path.split("/")
        element_group = source_group[element_path]
        assert isinstance(element_group, zarr.Group)
        element = _read_points(element_group) if element_type == "points" else _read_shapes(element_group)
        type_group = target.require_group(element_type)
        if name in type_group:
            del type_group[name]
        SpatialData._write_element_to_groups(
            element=element,
            element_type=element_type,
            element_name=name,
            root_group=target,
            element_type_group=type_group,
            element_group=type_group.require_group(name),
            parsed_formats=parsed,
        )
        report.converted_elements.append(element_path)
        report.skipped_files = [f for f in report.skipped_files if not f.startswith(f"{element_path}/")]
    return report


# ---------------------------------------------------------------------------------------------------------------------
# writing images and labels read from Zarr
# ---------------------------------------------------------------------------------------------------------------------

# the keys of the Zarr v3 metadata of an array that describe how its chunks are encoded
_ENCODING_KEYS = ("data_type", "chunk_grid", "fill_value", "codecs", "storage_transformers")


@dataclass
class _ArraySource:
    """A Zarr array whose chunks can be referenced, and how they are encoded."""

    fs: Any
    root: str
    zarr_format: int
    meta: dict[str, Any]
    encoding: dict[str, Any]


def _source_zarr_array(data: Any) -> zarr.Array[Any] | None:
    """The Zarr array a dask array reads, if the dask array is exactly that array (read, but not modified)."""
    import dask.array as da

    if not isinstance(data, da.Array) or not data.name.startswith("from-zarr-"):
        return None
    layers = getattr(data.__dask_graph__(), "layers", None)
    original_key = f"original-{data.name}"
    if layers is None or set(layers) != {data.name, original_key}:
        return None
    original = dict(layers[original_key]).get(original_key)
    if not isinstance(original, zarr.Array) or original.shape != data.shape or original.dtype != data.dtype:
        return None
    return original


def _zarr_array_location(array: zarr.Array[Any]) -> tuple[Any, str] | None:
    """The ``fsspec`` filesystem and path of a Zarr array stored in files or objects (None for other stores)."""
    import fsspec
    from zarr.storage import FsspecStore, LocalStore

    store = array.store
    if isinstance(store, LocalStore):
        url = (Path(store.root) / array.path).absolute().as_uri()
        fs, path = fsspec.core.url_to_fs(url)
        return fs, str(path)
    if isinstance(store, FsspecStore):
        # zarr wraps synchronous filesystems; asynchronous ones are listed through a synchronous instance
        fs = getattr(store.fs, "sync_fs", store.fs)
        options = {k: v for k, v in fs.storage_options.items() if k not in ("asynchronous", "loop")}
        fs, path = fsspec.core.url_to_fs(fs.unstrip_protocol(_join(store.path, array.path)), **options)
        return fs, str(path)
    return None


class RasterReferencer:
    """Write images and labels that are unchanged since they were read from Zarr as references to the read data.

    Used when writing to an Icechunk store: each scale level of an image or labels element that is exactly a Zarr array
    stored in a location the repository may reference (see :func:`create_repository`) is written as a placeholder that
    Zarr does not store (all chunks equal to the fill value), whose metadata is then given the encoding of the source
    array and whose chunks are referenced. The other scale levels are written (copied) as usual.
    """

    def __init__(self, store: icechunk.IcechunkStore, checksum: bool = True) -> None:
        containers = store.session.config.virtual_chunk_containers or {}
        self.store = store
        self.prefixes = [c.url_prefix for c in containers.values()]
        self.checksum = checksum
        self.report = ReferenceReport()

    @classmethod
    def for_store(cls, store: zarr.abc.store.Store, checksum: bool = True) -> RasterReferencer | None:
        """A referencer for an Icechunk store, or None for other stores (whose data is always copied)."""
        try:
            import icechunk
        except ImportError:
            return None
        if not isinstance(store, icechunk.IcechunkStore) or store.read_only:
            return None
        return cls(store, checksum=checksum)

    def _source(self, data: Any) -> _ArraySource | None:
        array = _source_zarr_array(data)
        location = None if array is None else _zarr_array_location(array)
        if location is None:
            return None
        fs, root = location
        root = root.rstrip("/")
        if not any(fs.unstrip_protocol(root).startswith(p) for p in self.prefixes):
            return None
        if fs.exists(f"{root}/zarr.json"):
            meta = json.loads(fs.cat_file(f"{root}/zarr.json"))
            encoding = {k: meta[k] for k in _ENCODING_KEYS if k in meta}
            return _ArraySource(fs=fs, root=root, zarr_format=3, meta=meta, encoding=encoding)
        meta = json.loads(fs.cat_file(f"{root}/.zarray"))
        converted = _v2_array_to_v3(meta, {})
        if converted is None:
            return None
        encoding = {k: converted[k] for k in _ENCODING_KEYS if k in converted}
        return _ArraySource(fs=fs, root=root, zarr_format=2, meta=meta, encoding=encoding)

    def detach(self, levels: list[Any]) -> tuple[list[Any], list[_ArraySource | None]]:
        """Replace the scale levels (dask arrays) that can be referenced by placeholders.

        Parameters
        ----------
        levels
            The data of the scale levels of an image or labels element.

        Returns
        -------
        The data to write, and for each scale level the source array to reference (None if the level is copied).
        """
        import dask.array as da

        sources = [self._source(data) for data in levels]
        placeholders = [
            data if source is None else da.zeros(data.shape, dtype=data.dtype, chunks=data.chunks)
            for data, source in zip(levels, sources, strict=True)
        ]
        return placeholders, sources

    def attach(self, group: zarr.Group, sources: list[_ArraySource | None]) -> None:
        """Turn the written placeholders of an image or labels element into references to their source arrays.

        Parameters
        ----------
        group
            The group of the written element (holding its OME-NGFF multiscales metadata).
        sources
            For each scale level, the source array returned by :meth:`detach` (None if the level was copied).
        """
        from zarr.core.buffer import default_buffer_prototype
        from zarr.core.sync import sync

        from spatialdata._io.io_raster import _get_ome_attrs

        datasets = _get_ome_attrs(group)["multiscales"][0]["datasets"]
        for dataset, source in zip(datasets, sources, strict=True):
            if source is None:
                continue
            dest = _join(group.path, str(dataset["path"]))
            buffer = sync(self.store.get(_join(dest, "zarr.json"), prototype=default_buffer_prototype()))
            assert buffer is not None
            document = json.loads(buffer.to_bytes())
            document.update(source.encoding)
            document["chunk_key_encoding"] = {"name": "default", "configuration": {"separator": "/"}}
            # the placeholder normally stores no chunks; remove any (e.g. if Zarr was configured to write empty chunks)
            sync(self.store.delete_dir(_join(dest, "c")))
            _set_json(self.store, _join(dest, "zarr.json"), document)
            files = {
                str(p)[len(source.root) :].lstrip("/"): info
                for p, info in source.fs.find(source.root, detail=True, withdirs=False).items()
                if info.get("type") != "directory" and str(p).rpartition("/")[2] not in _V2_METADATA + _V3_METADATA
            }
            _reference_chunks(
                self.store,
                dest,
                source.fs,
                source.root,
                files,
                source.zarr_format,
                source.meta,
                self.checksum,
                self.report,
            )
