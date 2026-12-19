"""Icechunk repositories referencing existing Zarr data (SpatialData stores, OME-Zarr plates) instead of copying it."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
import zarr
from xarray import DataArray, DataTree

from spatialdata import SpatialData, read_zarr
from spatialdata._utils import get_pyramid_levels
from spatialdata.hcs import SpatialDataPlate, SpatialDataScreen, append_plate, read_plate, read_screen, register_plate
from spatialdata.icechunk import (
    create_repository,
    open_repository,
    reference_spatialdata,
    reference_zarr,
    upgrade_ome_attrs,
)
from spatialdata.testing import assert_spatial_data_objects_are_identical

icechunk = pytest.importorskip("icechunk")

# Icechunk warns that local repositories are not safe for concurrent commits
pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


def _size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _repository(tmp_path: Path, name: str, sources: list[Path]) -> tuple[icechunk.Storage, icechunk.Repository]:
    storage = icechunk.local_filesystem_storage(str(tmp_path / name))
    return storage, create_repository(storage, sources=sources)


def test_reference_spatialdata(full_sdata: SpatialData, tmp_path: Path) -> None:
    source = tmp_path / "data" / "sdata.zarr"
    full_sdata.write(source)
    storage, repo = _repository(tmp_path, "repo", [tmp_path / "data"])
    session = repo.writable_session("main")
    report = reference_spatialdata(source, session.store)
    session.commit("reference")

    assert report.virtual_chunks > 0 and not report.copied_arrays and not report.skipped_files
    # points and shapes are stored as (Geo)Parquet, which Icechunk cannot hold: they are converted
    assert set(report.converted_elements) == {f"points/{n}" for n in full_sdata.points} | {
        f"shapes/{n}" for n in full_sdata.shapes
    }
    read = read_zarr(open_repository(storage).readonly_session("main").store)
    assert_spatial_data_objects_are_identical(read_zarr(source), read)
    # the images, labels and tables are not copied
    assert _size(tmp_path / "repo") < _size(source) / 2


def test_reference_spatialdata_errors(tmp_path: Path) -> None:
    zarr.create_group(tmp_path / "v2.zarr", zarr_format=2)
    _, repo = _repository(tmp_path, "repo", [tmp_path])
    with pytest.raises(ValueError, match="not a Zarr v3 SpatialData store"):
        reference_spatialdata(tmp_path / "v2.zarr", repo.writable_session("main").store)


def test_reference_zarr_v2(tmp_path: Path) -> None:
    """Zarr v2 arrays are converted to Zarr v3, referencing the original chunks; variable-length strings are copied."""
    import numcodecs

    source = tmp_path / "data" / "v2.zarr"
    root = zarr.open_group(source, mode="w", zarr_format=2)
    rng = np.random.default_rng(0)
    data = {
        "blosc": rng.integers(0, 1000, (20, 30)).astype("uint16"),
        "zstd_fortran": rng.random((20, 30)).astype(">f4"),
        "gzip_bool": rng.random(50) > 0.5,
        "raw": rng.integers(-100, 100, (10, 10), dtype="int8"),
        "nested/sub": np.arange(12, dtype="int64").reshape(3, 4),
    }
    compressors = {
        "blosc": numcodecs.Blosc(cname="zstd", clevel=3, shuffle=numcodecs.Blosc.BITSHUFFLE),
        "zstd_fortran": numcodecs.Zstd(level=2),
        "gzip_bool": numcodecs.GZip(level=4),
        "raw": None,
        "nested/sub": numcodecs.Blosc(),
    }
    for name, values in data.items():
        array = root.create_array(
            name,
            shape=values.shape,
            chunks=tuple(max(1, s // 3) for s in values.shape),
            dtype=values.dtype,
            compressors=compressors[name],
            order="F" if name == "zstd_fortran" else "C",
            chunk_key_encoding={"name": "v2", "separator": "/" if name == "raw" else "."},
        )
        array[...] = values
    strings = root.create_array("strings", shape=(4,), dtype=str, chunks=(4,))
    strings[...] = np.array(["a", "bb", "", "dddd"])
    root.attrs["foo"] = "bar"

    storage, repo = _repository(tmp_path, "repo", [tmp_path / "data"])
    session = repo.writable_session("main")
    report = reference_zarr(source, session.store)
    session.commit("reference")
    assert report.copied_arrays == ["strings"]
    assert report.virtual_chunks > 0

    read = zarr.open_group(open_repository(storage).readonly_session("main").store, mode="r")
    assert read.metadata.zarr_format == 3 and read.attrs["foo"] == "bar"
    for name, values in data.items():
        array = read[name]
        assert isinstance(array, zarr.Array) and array.metadata.zarr_format == 3
        np.testing.assert_array_equal(array[...], values, err_msg=name)
    np.testing.assert_array_equal(read["strings"][...], ["a", "bb", "", "dddd"])


def test_reference_sharded_and_modified_source(tmp_path: Path) -> None:
    source = tmp_path / "data" / "sharded.zarr"
    array = zarr.create_array(source, shape=(100, 100), chunks=(10, 10), shards=(50, 50), dtype="uint16")
    array[...] = np.arange(10_000, dtype="uint16").reshape(100, 100)
    storage, repo = _repository(tmp_path, "repo", [tmp_path / "data"])
    session = repo.writable_session("main")
    assert reference_zarr(source, session.store).virtual_chunks == 4  # the shards
    session.commit("reference")

    def read() -> zarr.Array:
        node = zarr.open_array(open_repository(storage).readonly_session("main").store, mode="r")
        assert isinstance(node, zarr.Array)
        return node

    np.testing.assert_array_equal(read()[...], array[...])
    np.testing.assert_array_equal(read()[5, 5:8], [505, 506, 507])  # partial read of a shard
    # the referenced data must not change: modifying it makes reading fail instead of returning wrong data
    time.sleep(1.1)
    array[0, 0] = 7
    with pytest.raises(icechunk.StorageError, match="checksum"):
        read()[0, 0]


def test_upgrade_ome_attrs() -> None:
    attrs = {
        "multiscales": [{"version": "0.4", "axes": [], "datasets": []}],
        "image-label": {"version": "0.4", "source": {"image": "../../"}},
        "other": 1,
    }
    assert upgrade_ome_attrs(attrs) == {
        "other": 1,
        "ome": {
            "version": "0.5",
            "multiscales": [{"axes": [], "datasets": []}],
            "image-label": {"version": "0.5", "source": {"image": "../../"}},
        },
    }
    assert upgrade_ome_attrs({"ome": {"version": "0.5"}}) == {"ome": {"version": "0.5"}}
    assert upgrade_ome_attrs({"a": 1}) == {"a": 1}


# ---------------------------------------------------------------------------------------------------------------------
# HCS plates
# ---------------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fractal_plates(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pytest.importorskip("ngio")
    from tests.io.test_hcs import _ngio_plate

    directory = tmp_path_factory.mktemp("fractal")
    for version in ("0.4", "0.5"):
        _ngio_plate(directory / f"plate_{version}.zarr", version)
    return directory


def assert_plates_have_identical_fields(source: Path, plate: SpatialDataPlate) -> None:
    reference = read_plate(source)
    assert list(plate) == list(reference)
    for key in reference:
        assert_spatial_data_objects_are_identical(reference[key], plate[key], check_transformations=False)


def test_register_plates(fractal_plates: Path, tmp_path: Path) -> None:
    from ome_zarr_models import open_ome_zarr
    from ome_zarr_models.v05.hcs import HCS

    storage, repo = _repository(tmp_path, "repo", [fractal_plates])
    for version in ("0.4", "0.5"):
        session = repo.writable_session("main")
        report = register_plate(session.store, fractal_plates / f"plate_{version}.zarr", name=f"p{version[-1]}")
        session.commit(f"register {version}")
        assert report.virtual_chunks > 0
        # only the strings of the Zarr v2 tables cannot be referenced
        assert all("/tables/" in a for a in report.copied_arrays)
        assert bool(report.copied_arrays) == (version == "0.4")

    repo = open_repository(storage)
    store = repo.readonly_session("main").store
    screen = read_screen(store)
    assert screen.plate_names == ["p4", "p5"]
    for version in ("0.4", "0.5"):
        assert_plates_have_identical_fields(fractal_plates / f"plate_{version}.zarr", screen[f"p{version[-1]}"])
        # the plate in the repository is a valid OME-NGFF 0.5 plate (OME-NGFF 0.4 plates are converted)
        assert isinstance(open_ome_zarr(zarr.open_group(store, path=f"p{version[-1]}", mode="r")), HCS)
    assert _size(tmp_path / "repo") < _size(fractal_plates) / 2

    session = repo.writable_session("main")
    with pytest.raises(ValueError, match="already has a plate"):
        register_plate(session.store, fractal_plates / "plate_0.5.zarr", name="p5")
    with pytest.raises(ValueError, match="not empty"):
        register_plate(session.store, fractal_plates / "plate_0.5.zarr")


def test_register_plate_at_root_and_errors(fractal_plates: Path, full_sdata: SpatialData, tmp_path: Path) -> None:
    storage, repo = _repository(tmp_path, "repo", [fractal_plates, tmp_path])
    session = repo.writable_session("main")
    register_plate(session.store, fractal_plates / "plate_0.5.zarr")
    session.commit("plate at the root")
    assert_plates_have_identical_fields(
        fractal_plates / "plate_0.5.zarr", read_plate(open_repository(storage).readonly_session("main").store)
    )

    full_sdata.write(tmp_path / "sdata.zarr")
    session = icechunk.Repository.create(icechunk.in_memory_storage()).writable_session("main")
    with pytest.raises(ValueError, match="not an OME-NGFF HCS plate"):
        register_plate(session.store, tmp_path / "sdata.zarr", name="p1", checksum=False)


def test_register_plate_from_s3(fractal_plates: Path) -> None:
    """A plate in one bucket, referenced by a repository in another bucket (local S3 server)."""
    pytest.importorskip("moto")
    boto3 = pytest.importorskip("boto3")
    s3fs = pytest.importorskip("s3fs")
    from moto.server import ThreadedMotoServer

    server = ThreadedMotoServer(ip_address="127.0.0.1", port=0)
    server.start()
    try:
        host, port = server.get_host_and_port()
        endpoint = f"http://{host}:{port}"
        keys = {"aws_access_key_id": "testing", "aws_secret_access_key": "testing"}
        client = boto3.client("s3", endpoint_url=endpoint, region_name="us-east-1", **keys)
        for bucket in ("plates", "catalog"):
            client.create_bucket(Bucket=bucket)
        storage_options = {
            "key": "testing",
            "secret": "testing",
            "client_kwargs": {"endpoint_url": endpoint, "region_name": "us-east-1"},
        }
        s3fs.S3FileSystem(**storage_options).put(
            str(fractal_plates / "plate_0.4.zarr"), "plates/plate_0.4.zarr", recursive=True
        )

        s3 = {"region": "us-east-1", "endpoint_url": endpoint, "allow_http": True, "force_path_style": True}
        credentials = {
            "s3://plates/": icechunk.s3_static_credentials(access_key_id="testing", secret_access_key="testing")
        }
        storage = icechunk.s3_storage(
            bucket="catalog", prefix="screen", access_key_id="testing", secret_access_key="testing", **s3
        )
        repo = create_repository(
            storage,
            sources={"s3://plates/": icechunk.s3_store(s3_compatible=True, **s3)},
            credentials=credentials,
        )
        session = repo.writable_session("main")
        report = register_plate(session.store, "s3://plates/plate_0.4.zarr", name="p1", storage_options=storage_options)
        session.commit("register")
        assert report.virtual_chunks > 0

        # a plate read from S3 and written to the repository: its images and labels are referenced
        plate = read_plate(
            zarr.storage.FsspecStore.from_url(
                "s3://plates/plate_0.4.zarr", storage_options=storage_options, read_only=True
            )
        )
        session = open_repository(storage, credentials=credentials).writable_session("main")
        append_plate(session.store, "p2", plate)
        assert _virtual_locations(session) == {
            loc for loc in _virtual_locations(session) if loc.startswith("s3://plates/plate_0.4.zarr/")
        }
        assert len(_virtual_locations(session)) == report.virtual_chunks
        session.commit("write")

        screen = read_screen(open_repository(storage, credentials=credentials).readonly_session("main").store)
        for name in ("p1", "p2"):
            assert_plates_have_identical_fields(fractal_plates / "plate_0.4.zarr", screen[name])
    finally:
        server.stop()


# ---------------------------------------------------------------------------------------------------------------------
# writing plates read from Zarr: the unchanged images and labels are referenced
# ---------------------------------------------------------------------------------------------------------------------


def _virtual_locations(session: icechunk.Session) -> set[str]:
    return set(session.all_virtual_chunk_locations())


def _levels(element: DataArray | DataTree) -> list[np.ndarray]:
    data = [element.data] if isinstance(element, DataArray) else get_pyramid_levels(element, attr="data")
    return [np.asarray(d.compute()) for d in data]


def assert_rasters_are_equal(plate: SpatialDataPlate, other: SpatialDataPlate) -> None:
    assert set(plate.fields) == set(other.fields)
    for key, field in plate.fields.items():
        for element_type in ("images", "labels"):
            elements = getattr(field, element_type)
            other_elements = getattr(other.fields[key], element_type)
            assert set(elements) == set(other_elements)
            for name, element in elements.items():
                levels, other_levels = _levels(element), _levels(other_elements[name])
                assert len(levels) == len(other_levels)
                for level, other_level in zip(levels, other_levels, strict=True):
                    np.testing.assert_array_equal(level, other_level)


@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_write_plate_references_unchanged_rasters(fractal_plates: Path, tmp_path: Path, version: str) -> None:
    source = fractal_plates / f"plate_{version}.zarr"
    plate = read_plate(source)
    field_key = next(iter(plate.fields))
    field = plate.fields[field_key]
    # a modified image and a labels element with a scale level less: copied (respectively, partially referenced)
    image = field.images["image"]
    assert isinstance(image, DataTree)
    field.images["image"] = image.map_over_datasets(lambda ds: ds + 1)
    labels = field.labels["nuclei"]
    assert isinstance(labels, DataTree)
    field.labels["nuclei"] = DataTree.from_dict({k: labels[k] for k in list(labels.children)[:-1]})

    storage, repo = _repository(tmp_path, "repo", [fractal_plates])
    session = repo.writable_session("main")
    plate.write(session.store)
    locations = _virtual_locations(session)
    session.commit("plate")

    assert locations and all(loc.startswith(source.absolute().as_uri()) for loc in locations)
    modified_image = f"{source.absolute().as_uri()}/{field_key}/0/"
    assert not any(loc.startswith(modified_image) for loc in locations)
    written = read_plate(open_repository(storage).readonly_session("main").store)
    assert_rasters_are_equal(plate, written)
    # the written plate is a valid OME-NGFF 0.5 plate
    from ome_zarr_models import open_ome_zarr
    from ome_zarr_models.v05.hcs import HCS

    assert isinstance(open_ome_zarr(zarr.open_group(repo.readonly_session("main").store, mode="r")), HCS)


def test_write_plate_without_modifications_stores_no_chunks(fractal_plates: Path, tmp_path: Path) -> None:
    plate = read_plate(fractal_plates / "plate_0.5.zarr")
    storage, repo = _repository(tmp_path, "repo", [fractal_plates])
    session = repo.writable_session("main")
    plate.write(session.store)
    session.commit("plate")
    # the images and labels are only referenced; the tables are small enough to be stored inline in the manifests
    assert not (tmp_path / "repo" / "chunks").exists() or not any((tmp_path / "repo" / "chunks").iterdir())
    assert_rasters_are_equal(plate, read_plate(open_repository(storage).readonly_session("main").store))


def test_write_plate_copies_when_referencing_is_not_possible(fractal_plates: Path, tmp_path: Path) -> None:
    plate = read_plate(fractal_plates / "plate_0.5.zarr")
    # the repository is not allowed to reference the location of the plate
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(tmp_path / "repo")))
    session = repo.writable_session("main")
    plate.write(session.store)
    assert not _virtual_locations(session)
    session.commit("plate")
    assert_rasters_are_equal(plate, read_plate(repo.readonly_session("main").store))

    # referencing is disabled
    _, repo = _repository(tmp_path, "repo_2", [fractal_plates])
    session = repo.writable_session("main")
    plate.write(session.store, reference=False)
    assert not _virtual_locations(session)

    # an in-memory plate (not read from Zarr) and a plate written to a directory
    in_memory = SpatialDataPlate(fields={k: SpatialData(images=dict(f.images)) for k, f in plate.fields.items()})
    for field in in_memory.fields.values():
        field.images["image"] = field.images["image"].map_over_datasets(lambda ds: ds.compute().chunk())
    session = repo.writable_session("main")
    in_memory.write(session.store)
    assert not _virtual_locations(session)
    plate.write(tmp_path / "plate.zarr")
    assert_rasters_are_equal(plate, read_plate(tmp_path / "plate.zarr"))


def test_write_screen_references_plates_in_several_locations(fractal_plates: Path, tmp_path: Path) -> None:
    screen = SpatialDataScreen.from_plate_stores(
        {"p4": fractal_plates / "plate_0.4.zarr", "p5": fractal_plates / "plate_0.5.zarr"}
    )
    storage, repo = _repository(tmp_path, "repo", [fractal_plates])
    session = repo.writable_session("main")
    screen.write(session.store)
    locations = _virtual_locations(session)
    session.commit("screen")
    for version in ("0.4", "0.5"):
        assert any(loc.startswith((fractal_plates / f"plate_{version}.zarr").absolute().as_uri()) for loc in locations)

    session = repo.writable_session("main")
    append_plate(session.store, "p5_again", read_plate(fractal_plates / "plate_0.5.zarr"))
    session.commit("append")
    written = read_screen(open_repository(storage).readonly_session("main").store)
    assert written.plate_names == ["p4", "p5", "p5_again"]
    for name, version in (("p4", "0.4"), ("p5", "0.5"), ("p5_again", "0.5")):
        assert_rasters_are_equal(read_plate(fractal_plates / f"plate_{version}.zarr"), written[name])
