"""Zarr-native (de)serialization of (dask) dataframes.

The on-disk layout follows the AnnData ``dataframe`` encoding specification (encoding-version ``0.2.0``), so that the
data can also be read with :func:`anndata.io.read_elem`. Compared to AnnData we additionally support writing
:class:`dask.dataframe.DataFrame` objects chunk by chunk, and reading them back lazily, one partition per Zarr chunk.

Only Zarr arrays and groups are used, which makes this encoding suitable for any Zarr v3 store (local directories,
object stores accessed via fsspec, or transactional stores such as Icechunk), contrary to Parquet files, which can
only be placed next to the Zarr metadata when the store is a local directory.

Supported column types: numeric and boolean NumPy dtypes, strings (with or without missing values), categoricals and
pandas nullable integer/boolean dtypes.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import dask.array as da
import dask.dataframe as dd
import numpy as np
import pandas as pd
import zarr
from dask.dataframe import DataFrame as DaskDataFrame

DATAFRAME_ENCODING = {"encoding-type": "dataframe", "encoding-version": "0.2.0"}
INDEX_KEY = "_index"

# label of the dask tasks that read a partition from a Zarr-encoded dataframe; used to find the backing store of
# lazily loaded points (see spatialdata._io._utils._search_for_backing_files_recursively)
READ_TASK_LABEL = "read-zarr-dataframe"


# encoding versions defined by the AnnData on-disk specification
_ENCODING_VERSIONS = {
    "array": "0.2.0",
    "string-array": "0.2.0",
    "categorical": "0.2.0",
    "nullable-integer": "0.1.0",
    "nullable-boolean": "0.1.0",
    "nullable-string-array": "0.1.0",
}


def _encoding(encoding_type: str) -> dict[str, str]:
    return {"encoding-type": encoding_type, "encoding-version": _ENCODING_VERSIONS[encoding_type]}


def _is_string_dtype(dtype: Any) -> bool:
    return isinstance(dtype, pd.StringDtype) or (dtype == object)  # noqa: E721


def _column_kind(series: pd.Series | dd.Series) -> str:
    dtype = series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return "categorical"
    if isinstance(dtype, pd.BooleanDtype):
        return "nullable-boolean"
    if isinstance(dtype, pd.api.extensions.ExtensionDtype) and pd.api.types.is_integer_dtype(dtype):
        return "nullable-integer"
    if _is_string_dtype(dtype):
        return "string"
    if isinstance(dtype, np.dtype) and dtype.kind in "biuf":
        return "array"
    raise TypeError(
        f"Column {series.name!r} has dtype {dtype}, which cannot be stored with the Zarr-native dataframe encoding. "
        "Supported dtypes are numeric, boolean, string, categorical and pandas nullable integer/boolean dtypes. "
        "Please convert the column, or write the element using a Parquet-based format to a local store."
    )


def _series_to_dask(series: pd.Series | dd.Series, func: Any, dtype: Any, lengths: tuple[int, ...] | None) -> Any:
    """Apply ``func`` (pandas Series -> numpy array) per partition and return a numpy/dask array."""
    if isinstance(series, pd.Series):
        return func(series)
    # wrap the result in a pandas Series so that dask can attach the known partition lengths as chunk sizes
    meta = pd.Series(np.empty(0, dtype=dtype), dtype=object if dtype is object else dtype)
    transformed = series.map_partitions(
        lambda s: pd.Series(func(s), index=s.index, dtype=object if dtype is object else None), meta=meta
    )
    return transformed.to_dask_array(lengths=lengths)


def _create_array(
    group: zarr.Group, name: str, data: Any, chunks: int, dtype: Any = None
) -> tuple[zarr.Array[Any], Any]:
    if dtype is None:
        dtype = data.dtype
    if dtype == object:  # noqa: E721
        dtype = str
    array = group.create_array(name=name, shape=(int(data.shape[0]),), chunks=(max(int(chunks), 1),), dtype=dtype)
    return array, data


def _string_values(s: pd.Series) -> np.ndarray:
    return np.asarray(s.astype(object).where(s.notna(), "").to_numpy(dtype=object))


def _string_mask(s: pd.Series) -> np.ndarray:
    return np.asarray(s.isna().to_numpy(dtype=bool))


def _encode_column(
    group: zarr.Group,
    name: str,
    series: pd.Series | dd.Series,
    chunks: int,
    lengths: tuple[int, ...] | None,
) -> list[tuple[Any, zarr.Array[Any]]]:
    """Create the Zarr arrays for a column and return the (source, target) pairs to fill them."""
    kind = _column_kind(series)
    pending: list[tuple[Any, zarr.Array[Any]]] = []

    def add(sub_group: zarr.Group, sub_name: str, data: Any, dtype: Any = None) -> zarr.Array[Any]:
        array, source = _create_array(sub_group, sub_name, data, chunks=chunks, dtype=dtype)
        pending.append((source, array))
        return array

    if kind == "array":
        np_dtype = series.dtype
        data = _series_to_dask(series, lambda s: s.to_numpy(), np_dtype, lengths)
        array = add(group, name, data)
        array.attrs.update(_encoding("array"))
    elif kind == "string":
        values = _series_to_dask(series, _string_values, object, lengths)
        mask = _series_to_dask(series, _string_mask, bool, lengths)
        has_missing = bool(mask.any().compute() if isinstance(mask, da.Array) else mask.any())
        if has_missing:
            sub = group.create_group(name)
            sub.attrs.update(_encoding("nullable-string-array"))
            add(sub, "values", values, dtype=str)
            add(sub, "mask", mask, dtype=bool)
        else:
            array = add(group, name, values, dtype=str)
            array.attrs.update(_encoding("string-array"))
    elif kind in ("nullable-integer", "nullable-boolean"):
        np_dtype = np.dtype(bool) if kind == "nullable-boolean" else np.dtype(cast(Any, series.dtype).numpy_dtype)
        fill = False if kind == "nullable-boolean" else 0
        values = _series_to_dask(series, lambda s: s.to_numpy(dtype=np_dtype, na_value=fill), np_dtype, lengths)
        mask = _series_to_dask(series, lambda s: s.isna().to_numpy(dtype=bool), bool, lengths)
        sub = group.create_group(name)
        sub.attrs.update(_encoding(kind))
        add(sub, "values", values, dtype=np_dtype)
        add(sub, "mask", mask, dtype=bool)
    elif kind == "categorical":
        cat_dtype = cast(pd.CategoricalDtype, series.dtype)
        categories = pd.Index(cat_dtype.categories)
        codes_dtype = np.dtype(pd.Categorical([], categories=categories).codes.dtype)
        codes = _series_to_dask(
            series, lambda s: np.asarray(s.cat.codes.to_numpy(), dtype=codes_dtype), codes_dtype, lengths
        )
        sub = group.create_group(name)
        sub.attrs.update({**_encoding("categorical"), "ordered": bool(cat_dtype.ordered)})
        add(sub, "codes", codes, dtype=codes_dtype)
        categories_series = pd.Series(categories)
        _write_in_memory_column(sub, "categories", categories_series)
    else:  # pragma: no cover
        raise AssertionError(kind)
    return pending


def _write_in_memory_column(group: zarr.Group, name: str, series: pd.Series) -> None:
    pending = _encode_column(group, name, series, chunks=max(len(series), 1), lengths=None)
    for source, target in pending:
        target[:] = source


def write_dataframe(
    group: zarr.Group,
    name: str,
    df: pd.DataFrame | DaskDataFrame,
    chunk_size: int | None = None,
) -> zarr.Group:
    """Write a (dask) dataframe into ``group[name]`` using the AnnData dataframe encoding.

    Parameters
    ----------
    group
        Parent group.
    name
        Name of the subgroup that will hold the dataframe.
    df
        The dataframe. Dask dataframes are written chunk by chunk without being loaded in memory as a whole.
    chunk_size
        Number of rows per Zarr chunk. By default, for dask dataframes, the length of the largest partition (so that
        reading the data back gives approximately the same partitioning), and the full length for pandas dataframes.

    Returns
    -------
    The group holding the dataframe.
    """
    if any(not isinstance(c, str) for c in df.columns):
        raise ValueError("Only string column names are supported by the Zarr-native dataframe encoding.")
    if INDEX_KEY in df.columns:
        raise ValueError(f"The column name {INDEX_KEY!r} is reserved for the index.")

    lengths: tuple[int, ...] | None
    if isinstance(df, DaskDataFrame):
        # make categories known (cheap if already known), so that codes are consistent across partitions
        for column_name in df.columns:
            c = df[column_name]
            if isinstance(c.dtype, pd.CategoricalDtype) and not c.cat.known:
                df[column_name] = c.cat.as_known()
        lengths = tuple(int(n) for n in df.map_partitions(len).compute())
        default_chunks = max(lengths) if len(lengths) else 1
        index_series: pd.Series | dd.Series = df.index.to_series()
    else:
        lengths = None
        default_chunks = len(df)
        index_series = df.index.to_series()
    chunks = max(int(chunk_size if chunk_size is not None else default_chunks), 1)

    df_group = group.create_group(name)
    pending: list[tuple[Any, zarr.Array[Any]]] = []
    index_series = index_series.rename(INDEX_KEY)
    pending.extend(_encode_column(df_group, INDEX_KEY, index_series, chunks, lengths))
    for column_name in df.columns:
        pending.extend(_encode_column(df_group, column_name, df[column_name], chunks, lengths))

    lazy = [(s, t) for s, t in pending if isinstance(s, da.Array)]
    for source, target in pending:
        if not isinstance(source, da.Array):
            target[:] = source
    if lazy:
        sources = [s.rechunk((chunks,)) for s, _ in lazy]
        targets = [t for _, t in lazy]
        da.store(sources, cast(Any, targets), lock=False)

    df_group.attrs.update(
        {
            **DATAFRAME_ENCODING,
            "_index": INDEX_KEY,
            "column-order": [str(c) for c in df.columns],
            # not part of the AnnData specification: the original name of the index
            "spatialdata_index_name": None if df.index.name is None else str(df.index.name),
        }
    )
    return df_group


# ---------------------------------------------------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------------------------------------------------


def _encoding_type(node: zarr.Array[Any] | zarr.Group) -> str:
    encoding_type = node.attrs.get("encoding-type")
    if not isinstance(encoding_type, str):
        raise ValueError(f"Missing 'encoding-type' attribute for the Zarr node {node.path!r}.")
    return encoding_type


def _strings_to_series(values: np.ndarray, mask: np.ndarray | None, name: str, index: pd.Index | None) -> pd.Series:
    values = np.asarray(values, dtype=object)
    if mask is not None and mask.any():
        values = values.copy()
        values[mask] = None
    # let pandas infer the default string dtype (object in pandas 2, "str" in pandas 3), consistently with Parquet
    return pd.Series(values, name=name, index=index)


class _ColumnReader:
    """Read a row slice of a column encoded according to the AnnData specification."""

    def __init__(self, node: zarr.Array[Any] | zarr.Group, name: str):
        self.name = name
        self.kind = _encoding_type(node)
        self.node = node
        if self.kind == "categorical":
            assert isinstance(node, zarr.Group)
            categories_node = node["categories"]
            categories = _ColumnReader(categories_node, "categories").read(slice(None)).tolist()
            self.categorical_dtype = pd.CategoricalDtype(categories=categories, ordered=bool(node.attrs["ordered"]))

    def _child(self, key: str) -> zarr.Array[Any]:
        node = self.node
        assert isinstance(node, zarr.Group)
        child = node[key]
        if not isinstance(child, zarr.Array):
            raise TypeError(f"Expected a zarr array at {child.path!r}, got {type(child).__name__}.")
        return child

    @property
    def length(self) -> int:
        node = self.node
        if isinstance(node, zarr.Array):
            return int(node.shape[0])
        key = "codes" if self.kind == "categorical" else "values"
        child = node[key]
        assert isinstance(child, zarr.Array)
        return int(child.shape[0])

    @property
    def chunk_size(self) -> int:
        node = self.node
        if isinstance(node, zarr.Group):
            key = "codes" if self.kind == "categorical" else "values"
            child = node[key]
            assert isinstance(child, zarr.Array)
            node = child
        return int(node.chunks[0])

    def read(self, rows: slice, index: pd.Index | None = None) -> pd.Series:
        node = self.node
        if self.kind == "array":
            assert isinstance(node, zarr.Array)
            return pd.Series(np.asarray(node[rows]), name=self.name, index=index)
        if self.kind == "string-array":
            assert isinstance(node, zarr.Array)
            return _strings_to_series(np.asarray(node[rows]), None, self.name, index)
        assert isinstance(node, zarr.Group)
        if self.kind == "nullable-string-array":
            return _strings_to_series(
                np.asarray(self._child("values")[rows]), np.asarray(self._child("mask")[rows]), self.name, index
            )
        if self.kind in ("nullable-integer", "nullable-boolean"):
            values = np.asarray(self._child("values")[rows])
            mask = np.asarray(self._child("mask")[rows])
            array = (
                pd.arrays.BooleanArray(values, mask)
                if self.kind == "nullable-boolean"
                else pd.arrays.IntegerArray(values, mask)
            )
            return pd.Series(array, name=self.name, index=index)
        if self.kind == "categorical":
            codes = np.asarray(self._child("codes")[rows])
            return pd.Series(
                pd.Categorical.from_codes(codes, dtype=self.categorical_dtype), name=self.name, index=index
            )
        raise ValueError(f"Unsupported encoding-type {self.kind!r} for column {self.name!r}.")


class ZarrDataFrameReader:
    """Callable reading a row range of a Zarr-encoded dataframe into a pandas dataframe.

    Instances are used as the partition function of :func:`dask.dataframe.from_map`; they are picklable as long as the
    underlying Zarr store is.
    """

    def __init__(self, group: zarr.Group):
        attrs = group.attrs.asdict()
        if attrs.get("encoding-type") != "dataframe":
            raise ValueError(f"The Zarr group {group.path!r} does not hold a dataframe.")
        self.group = group
        index_key = attrs.get("_index", INDEX_KEY)
        assert isinstance(index_key, str)
        self.index_name = attrs.get("spatialdata_index_name")
        column_order = attrs.get("column-order", [])
        assert isinstance(column_order, list)
        self.columns = [str(c) for c in column_order]
        self.index_reader = _ColumnReader(group[index_key], index_key)
        self.column_readers = [_ColumnReader(group[c], c) for c in self.columns]

    @property
    def n_rows(self) -> int:
        return self.index_reader.length

    @property
    def chunk_size(self) -> int:
        return self.index_reader.chunk_size

    def __call__(self, rows: tuple[int, int]) -> pd.DataFrame:
        sl = slice(int(rows[0]), int(rows[1]))
        index_values = self.index_reader.read(sl)
        index = pd.Index(index_values.array, name=self.index_name)
        data = {r.name: r.read(sl, index=index) for r in self.column_readers}
        return pd.DataFrame(data, index=index, columns=self.columns)

    def store_root(self) -> str | None:
        """The local path or URL of the store backing the dataframe, if any."""
        store = self.group.store
        root = getattr(store, "root", None) or getattr(store, "path", None)
        if root is None:
            return None
        return f"{str(root).rstrip('/')}/{self.group.path}"


def read_dataframe(group: zarr.Group) -> pd.DataFrame:
    """Read a Zarr-encoded dataframe in memory."""
    reader = ZarrDataFrameReader(group)
    return reader((0, reader.n_rows))


def read_dataframe_lazy(group: zarr.Group) -> DaskDataFrame:
    """Read a Zarr-encoded dataframe lazily, with one partition per Zarr chunk."""
    reader = ZarrDataFrameReader(group)
    n_rows = reader.n_rows
    chunk = max(reader.chunk_size, 1)
    ranges: Sequence[tuple[int, int]] = [(start, min(start + chunk, n_rows)) for start in range(0, n_rows, chunk)]
    if not ranges:
        ranges = [(0, 0)]
    meta = reader((0, 0))
    points = dd.from_map(reader, ranges, meta=meta, label=READ_TASK_LABEL, enforce_metadata=False)
    assert isinstance(points, DaskDataFrame)
    return points
