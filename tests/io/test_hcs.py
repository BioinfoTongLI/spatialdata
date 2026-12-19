"""High-content screening (HCS) plates and screens: OME-NGFF HCS layout, Fractal/ngio interoperability, Icechunk."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import zarr
from anndata import AnnData

from spatialdata import SpatialData, get_values, read_zarr
from spatialdata.datasets import blobs
from spatialdata.hcs import (
    SpatialDataPlate,
    SpatialDataScreen,
    append_plate,
    read_plate,
    read_screen,
    roi_table_to_shapes,
    shapes_to_roi_table,
)
from spatialdata.models import TableModel, get_axes_names
from spatialdata.testing import assert_spatial_data_objects_are_identical
from spatialdata.transformations import Affine, Identity, Scale, get_transformation, set_transformation

FIELD_KEYS = ["B/03/0", "B/03/1", "C/05/0"]


def _field(pixel_size: float = 0.5) -> SpatialData:
    sdata = blobs(length=64)
    for name in [*sdata.images, *sdata.labels]:
        set_transformation(sdata[name], Scale([pixel_size, pixel_size], axes=("y", "x")), to_coordinate_system="global")
    for name in [*sdata.points, *sdata.shapes]:
        set_transformation(sdata[name], Scale([pixel_size, pixel_size], axes=("x", "y")), to_coordinate_system="global")
    return sdata


@pytest.fixture
def plate() -> SpatialDataPlate:
    return SpatialDataPlate({k: _field() for k in FIELD_KEYS}, name="test_plate")


def _attrs(path: Path) -> dict:
    return json.loads(path.read_text())["attributes"]


def assert_fields_are_identical(sdata0: SpatialData, sdata1: SpatialData) -> None:
    """Like `assert_spatial_data_objects_are_identical`, comparing transformations by their effect on space.

    (SpatialData reads a `Scale(y, x)` of an image back as `Scale(c, y, x)`, also for regular SpatialData stores.)
    """
    assert_spatial_data_objects_are_identical(sdata0, sdata1, check_transformations=False)
    for _, name, element in sdata0.gen_spatial_elements():
        t0 = get_transformation(element, get_all=True)
        t1 = get_transformation(sdata1[name], get_all=True)
        assert isinstance(t0, dict) and isinstance(t1, dict)
        assert set(t0) == set(t1), name
        axes = tuple(ax for ax in ("x", "y", "z") if ax in get_axes_names(element))
        for cs in t0:
            np.testing.assert_allclose(
                t0[cs].to_affine_matrix(input_axes=axes, output_axes=axes),
                t1[cs].to_affine_matrix(input_axes=axes, output_axes=axes),
                err_msg=f"{name} -> {cs}",
            )


def assert_plates_are_identical(plate0: SpatialDataPlate, plate1: SpatialDataPlate) -> None:
    assert plate0.name == plate1.name
    assert plate0.rows == plate1.rows
    assert plate0.columns == plate1.columns
    assert list(plate0.fields) == list(plate1.fields)
    for key in plate0.fields:
        assert_fields_are_identical(plate0[key], plate1[key])


# ---------------------------------------------------------------------------------------------------------------------
# container
# ---------------------------------------------------------------------------------------------------------------------


def test_plate_container(plate: SpatialDataPlate) -> None:
    assert plate.rows == ["B", "C"]
    assert plate.columns == ["03", "05"]
    assert plate.well_keys == ["B/03", "C/05"]
    assert list(plate.get_well("B/03")) == ["0", "1"]
    assert isinstance(plate["C/05/0"], SpatialData)
    assert "B/03" in plate and "B/03/1" in plate and "D/01" not in plate
    plate["D/01/0"] = _field()
    assert plate.rows == ["B", "C", "D"] and plate.columns == ["03", "05", "01"]
    del plate["D/01/0"]
    assert len(plate) == 3
    assert "test_plate" in repr(plate)
    with pytest.raises(ValueError, match="Invalid field key"):
        SpatialDataPlate({"B03": _field()})


# ---------------------------------------------------------------------------------------------------------------------
# io
# ---------------------------------------------------------------------------------------------------------------------


def test_plate_roundtrip(plate: SpatialDataPlate, tmp_path: Path) -> None:
    path = tmp_path / "plate.zarr"
    plate.write(path)
    read = read_plate(path)
    assert_plates_are_identical(plate, read)
    # writing the read plate again gives an identical plate
    read.write(tmp_path / "plate2.zarr")
    assert_plates_are_identical(plate, read_plate(tmp_path / "plate2.zarr"))
    with pytest.raises(ValueError, match="already exists"):
        plate.write(path)
    plate.write(path, overwrite=True)


def test_plate_layout_is_ome_ngff(plate: SpatialDataPlate, tmp_path: Path) -> None:
    path = tmp_path / "plate.zarr"
    plate.write(path)
    ome = _attrs(path / "zarr.json")["ome"]
    assert ome["version"] == "0.5"
    assert [w["path"] for w in ome["plate"]["wells"]] == ["B/03", "C/05"]
    assert ome["plate"]["field_count"] == 2
    well = _attrs(path / "B" / "03" / "zarr.json")["ome"]["well"]
    assert [i["path"] for i in well["images"]] == ["0", "1"]

    field = path / "B" / "03" / "0"
    image = _attrs(field / "zarr.json")["ome"]
    assert image["version"] == "0.5"
    multiscales = image["multiscales"][0]
    # standard OME-NGFF: no SpatialData-specific (input/output) transformations, physical pixel size in the scales
    assert "coordinateTransformations" not in multiscales
    assert multiscales["datasets"][0]["coordinateTransformations"] == [{"type": "scale", "scale": [1.0, 0.5, 0.5]}]
    assert {a["unit"] for a in multiscales["axes"] if a["type"] == "space"} == {"micrometer"}
    assert all({"label", "color", "window"} <= set(c) for c in image["omero"]["channels"])
    # the full SpatialData transformations are kept
    assert _attrs(field / "zarr.json")["spatialdata_attrs"]["coordinateTransformations"]

    # OME-NGFF image-labels must have as many resolution levels as the image: the multiscale labels are SpatialData-only
    labels = _attrs(field / "labels" / "zarr.json")["ome"]
    assert labels == {"version": "0.5", "labels": ["blobs_labels"]}
    assert _attrs(field / "zarr.json")["spatialdata_field"]["other_labels"] == ["blobs_multiscale_labels"]
    label = _attrs(field / "labels" / "blobs_labels" / "zarr.json")["ome"]
    assert label["image-label"]["source"] == {"image": "../../"}
    # the other image, points and shapes are SpatialData elements in subgroups
    assert (field / "images" / "blobs_multiscale_image").exists()
    assert (field / "points" / "blobs_points").exists()
    assert (field / "shapes" / "blobs_circles").exists()

    tables = _attrs(field / "tables" / "zarr.json")
    assert tables["tables"] == ["table"]
    table = _attrs(field / "tables" / "table" / "zarr.json")
    assert table["type"] == "feature_table"
    assert table["region"] == {"path": "../labels/blobs_labels"}
    assert table["instance_key"] == "instance_id"


def test_plate_partial_read(plate: SpatialDataPlate, tmp_path: Path) -> None:
    path = tmp_path / "plate.zarr"
    plate.write(path)
    read = read_plate(path, wells=["B/03"])
    assert list(read.fields) == ["B/03/0", "B/03/1"]
    read = read_plate(path, fields=["C/05/0"], selection=["images", "labels"])
    assert list(read.fields) == ["C/05/0"]
    assert len(read["C/05/0"].points) == 0 and len(read["C/05/0"].tables) == 0
    assert set(read["C/05/0"].labels) == set(plate["C/05/0"].labels)


def test_plate_primary_image(plate: SpatialDataPlate, tmp_path: Path) -> None:
    path = tmp_path / "plate.zarr"
    plate.write(path, primary_image="blobs_multiscale_image")
    assert len(_attrs(path / "B" / "03" / "0" / "zarr.json")["ome"]["multiscales"][0]["datasets"]) == 3
    read = read_plate(path)
    # the primary image is the first image of the field
    assert list(read["B/03/0"].images) == ["blobs_multiscale_image", "blobs_image"]
    for key in plate:
        assert_fields_are_identical(plate[key], read[key])


def test_plate_non_scale_transformation(tmp_path: Path) -> None:
    field = _field()
    affine = Affine(np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]]), input_axes=("x", "y"), output_axes=("x", "y"))
    set_transformation(field["blobs_image"], affine, to_coordinate_system="global")
    set_transformation(field["blobs_image"], Identity(), to_coordinate_system="pixels")
    plate = SpatialDataPlate({"A/01/0": field})
    plate.write(tmp_path / "plate.zarr")
    read = read_plate(tmp_path / "plate.zarr")["A/01/0"]
    transformations = get_transformation(read["blobs_image"], get_all=True)
    assert set(transformations) == {"global", "pixels"}
    np.testing.assert_allclose(
        transformations["global"].to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")),
        affine.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")),
    )


def test_plate_tables(plate: SpatialDataPlate, tmp_path: Path) -> None:
    conditions = AnnData(obs=pd.DataFrame({"compound": ["DMSO", "drug"]}, index=["B/03", "C/05"]))
    plate.tables["conditions"] = conditions
    field = plate["B/03/0"]
    # a table whose obs names differ from the label values
    table = field["table"]
    table.obs_names = [f"cell_{i}" for i in range(table.n_obs)]
    # a table annotating shapes (not a Fractal table)
    circles = field["blobs_circles"]
    field["circles_table"] = TableModel.parse(
        AnnData(obs=pd.DataFrame({"region": pd.Categorical(["blobs_circles"] * len(circles)), "id": circles.index})),
        region="blobs_circles",
        region_key="region",
        instance_key="id",
    )
    path = tmp_path / "plate.zarr"
    plate.write(path)
    table_attrs = _attrs(path / "B" / "03" / "0" / "tables" / "circles_table" / "zarr.json")
    assert "type" not in table_attrs
    read = read_plate(path)
    assert_plates_are_identical(plate, read)
    assert read.tables["conditions"].obs["compound"].tolist() == ["DMSO", "drug"]


# ---------------------------------------------------------------------------------------------------------------------
# icechunk / generic stores
# ---------------------------------------------------------------------------------------------------------------------


def test_plate_memory_store(plate: SpatialDataPlate) -> None:
    store = zarr.storage.MemoryStore()
    plate.write(store)
    assert_plates_are_identical(plate, read_plate(store))


def test_plate_icechunk(plate: SpatialDataPlate, tmp_path: Path) -> None:
    icechunk = pytest.importorskip("icechunk")
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(tmp_path / "repo")))
    session = repo.writable_session("main")
    plate.write(session.store)
    session.commit("write plate")
    read = read_plate(repo.readonly_session("main").store)
    assert_plates_are_identical(plate, read)

    # update one field in a new commit; the previous version stays available
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="r+")
    del root["C/05/0/shapes/blobs_polygons"]
    session.commit("remove polygons from C/05/0")
    assert "blobs_polygons" not in read_plate(repo.readonly_session("main").store)["C/05/0"].shapes
    first = next(iter(repo.ancestry(branch="main")))
    assert first.message == "remove polygons from C/05/0"


def test_plate_is_valid_ome_zarr(plate: SpatialDataPlate, tmp_path: Path) -> None:
    from ome_zarr_models import open_ome_zarr
    from ome_zarr_models.v05.hcs import HCS

    path = tmp_path / "plate.zarr"
    plate.write(path)
    model = open_ome_zarr(zarr.open_group(path, mode="r"))
    assert isinstance(model, HCS)
    assert model.n_wells == 2
    assert [image.path for image in model.get_well_group(0).ome_attributes.well.images] == ["0", "1"]
    with pytest.raises(ValueError, match="spatialdata.hcs.read_plate"):
        read_zarr(path)


# ---------------------------------------------------------------------------------------------------------------------
# screens
# ---------------------------------------------------------------------------------------------------------------------


@pytest.fixture
def screen() -> SpatialDataScreen:
    plate_map = AnnData(
        obs=pd.DataFrame(
            {"plate": ["p1", "p1", "p2"], "well": ["B/03", "C/05", "B/03"], "compound": ["DMSO", "drug", "DMSO"]}
        )
    )
    return SpatialDataScreen(
        {
            "p1": SpatialDataPlate({k: _field() for k in FIELD_KEYS}, name="plate_1"),
            "p2": SpatialDataPlate({"B/03/0": _field()}, name="plate_2"),
        },
        tables={"plate_map": plate_map},
        attrs={"screen": "test"},
    )


def assert_screens_are_identical(screen0: SpatialDataScreen, screen1: SpatialDataScreen) -> None:
    assert screen0.plate_names == screen1.plate_names
    assert set(screen0.tables) == set(screen1.tables)
    assert screen0.attrs == screen1.attrs
    for name in screen0:
        assert_plates_are_identical(screen0[name], screen1[name])


def test_screen_roundtrip(screen: SpatialDataScreen, tmp_path: Path) -> None:
    path = tmp_path / "screen.zarr"
    screen.write(path)
    assert (path / "p1" / "B" / "03" / "0").exists()
    read = read_screen(path)
    assert read.plate_names == ["p1", "p2"]
    # plates are read lazily
    assert not read.is_loaded("p1") and "not loaded" in repr(read)
    assert_screens_are_identical(screen, read)
    assert read.is_loaded("p1")
    assert read.tables["plate_map"].obs["compound"].tolist() == ["DMSO", "drug", "DMSO"]
    read = read_screen(path, plates=["p2"], wells=["B/03"])
    assert read.plate_names == ["p2"] and list(read["p2"]) == ["B/03/0"]
    with pytest.raises(ValueError, match="read_screen"):
        read_zarr(path)
    # each plate of the screen is a standard OME-NGFF plate
    assert_plates_are_identical(screen["p1"], read_plate(path / "p1"))


def test_append_plate_icechunk(screen: SpatialDataScreen, tmp_path: Path) -> None:
    icechunk = pytest.importorskip("icechunk")
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(tmp_path / "repo")))
    for name in screen:
        session = repo.writable_session("main")
        append_plate(session.store, name, screen[name])
        session.commit(f"add {name}")
    assert [s.message for s in repo.ancestry(branch="main")][:2] == ["add p2", "add p1"]
    read = read_screen(repo.readonly_session("main").store)
    assert read.plate_names == ["p1", "p2"]
    for name in screen:
        assert_plates_are_identical(screen[name], read[name])
    session = repo.writable_session("main")
    with pytest.raises(ValueError, match="already has a plate"):
        append_plate(session.store, "p1", screen["p1"])
    with pytest.raises(ValueError, match="Invalid plate name"):
        append_plate(session.store, "tables", screen["p1"])


def test_screen_from_plate_stores(screen: SpatialDataScreen, tmp_path: Path) -> None:
    """Plates in different locations, e.g. different buckets: a local directory, a memory store, an Icechunk repo."""
    icechunk = pytest.importorskip("icechunk")
    screen["p1"].write(tmp_path / "p1.zarr")
    memory = zarr.storage.MemoryStore()
    screen["p2"].write(memory)
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(tmp_path / "repo")))
    session = repo.writable_session("main")
    screen["p1"].write(session.store)
    session.commit("p3")
    stores = {"p1": tmp_path / "p1.zarr", "p2": memory, "p3": repo.readonly_session("main").store}
    read = SpatialDataScreen.from_plate_stores(stores)
    assert not any(read.is_loaded(n) for n in read)
    assert_plates_are_identical(screen["p2"], read["p2"])
    assert_plates_are_identical(screen["p1"], read["p3"])
    features = read.gather_tables("table")
    assert features.obs["plate"].value_counts().to_dict() == {"p1": 33, "p3": 33, "p2": 11}


def test_screen_to_spatialdata(screen: SpatialDataScreen) -> None:
    sdata = screen.to_spatialdata(wells=["B/03"], spacing=100.0)
    assert set(sdata.images) == {
        f"{p}_{f}_{i}"
        for p, f in [("p1", "B03_0"), ("p1", "B03_1"), ("p2", "B03_0")]
        for i in ("blobs_image", "blobs_multiscale_image")
    }
    assert set(sdata.coordinate_systems) == {"p1_B03_0", "p1_B03_1", "p2_B03_0", "screen"}
    assert "plate_map" in sdata.tables
    # p2 is placed below p1 (p1 has 2 rows, plus one empty row)
    t = get_transformation(sdata["p2_B03_0_blobs_image"], to_coordinate_system="screen")
    np.testing.assert_allclose(t.to_affine_matrix(("x", "y"), ("x", "y"))[:2, 2], [0, 3 * 100.0])
    back = SpatialDataScreen.from_spatialdata(sdata)
    assert back.plate_names == ["p1", "p2"]
    assert list(back["p1"]) == ["B/03/0", "B/03/1"]
    assert back.attrs == screen.attrs and set(back.tables) == {"plate_map"}
    for key in back["p1"]:
        assert_fields_are_identical(screen["p1"][key], back["p1"][key])
    with pytest.raises(ValueError, match="2 plates"):
        SpatialDataPlate.from_spatialdata(sdata)


# ---------------------------------------------------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------------------------------------------------


def test_plate_to_spatialdata(plate: SpatialDataPlate) -> None:
    plate.tables["conditions"] = AnnData(obs=pd.DataFrame({"compound": ["DMSO", "drug"]}, index=["B/03", "C/05"]))
    plate["B/03/0"].attrs["acquired_by"] = "robot"
    sdata = plate.to_spatialdata(spacing=100.0)
    assert "B03_1_blobs_image" in sdata.images and "conditions" in sdata.tables
    assert set(sdata.coordinate_systems) == {"plate", "B03_0", "B03_1", "C05_0"}
    assert sdata["B03_0_table"].uns["spatialdata_attrs"]["region"] == "B03_0_blobs_labels"

    def offset(name: str) -> np.ndarray:
        t = get_transformation(sdata[name], to_coordinate_system="plate")
        return t.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))[:2, 2]

    # well C/05 is in the second row and column of the plate grid; each well has room for 2 fields
    np.testing.assert_allclose(offset("C05_0_blobs_image"), [1 * 2 * 100.0, 1 * 100.0])
    np.testing.assert_allclose(offset("B03_1_blobs_image"), [100.0, 0])

    back = SpatialDataPlate.from_spatialdata(sdata)
    assert_plates_are_identical(plate, back)
    assert back["B/03/0"].attrs == {"acquired_by": "robot"}
    assert set(back.tables) == {"conditions"}

    # a subset; elements removed from or added to the flattened object
    sdata = plate.to_spatialdata(fields=["C/05/0"])
    assert set(sdata.coordinate_systems) == {"plate", "C05_0"}
    del sdata["C05_0_blobs_points"]
    sdata["summary"] = AnnData(obs=pd.DataFrame(index=["a"]))
    back = SpatialDataPlate.from_spatialdata(sdata)
    assert list(back) == ["C/05/0"] and "blobs_points" not in back["C/05/0"].points
    assert set(back.tables) == {"conditions", "summary"}
    with pytest.raises(ValueError, match="No field"):
        plate.to_spatialdata(wells=["D/01"])


def test_plate_gather_tables(plate: SpatialDataPlate) -> None:
    features = plate.gather_tables("table")
    n = plate["B/03/0"]["table"].n_obs
    assert features.n_obs == 3 * n
    assert features.obs["field"].value_counts().to_dict() == dict.fromkeys(FIELD_KEYS, n)
    assert features.obs["well"].cat.categories.tolist() == ["B/03", "C/05"]
    assert (features.obs["plate"] == "test_plate").all()
    assert features.obs_names.is_unique and "spatialdata_attrs" not in features.uns
    assert plate.gather_tables("table", wells=["C/05"]).n_obs == n
    with pytest.raises(ValueError, match="No field has a table"):
        plate.gather_tables("missing")


def test_roi_tables(plate: SpatialDataPlate) -> None:
    field = plate["B/03/0"]
    roi = shapes_to_roi_table(field["blobs_polygons"])
    assert roi.var_names.tolist()[:2] == ["x_micrometer", "y_micrometer"]
    shapes = roi_table_to_shapes(roi)
    np.testing.assert_allclose(
        shapes.geometry.bounds.to_numpy(),
        field["blobs_polygons"].geometry.bounds.to_numpy() * 0.5,
        rtol=1e-5,
    )


# ---------------------------------------------------------------------------------------------------------------------
# Fractal / ngio interoperability
# ---------------------------------------------------------------------------------------------------------------------


def _ngio_plate(path: Path, ngff_version: str) -> None:
    ngio = pytest.importorskip("ngio")
    from ngio.tables import FeatureTable

    images = [ngio.ImageInWellPath(row="B", column=3, path=p) for p in ("0", "1")]
    plate = ngio.create_empty_plate(path, name="fractal_plate", images=images, ngff_version=ngff_version)
    rng = np.random.default_rng(0)
    for image in images:
        store = plate.get_image_store(image.row, image.column, image.path)
        array = rng.integers(0, 1000, (2, 1, 64, 64)).astype("uint16")
        container = ngio.create_ome_zarr_from_array(
            store,
            array,
            pixelsize=0.5,
            axes_names=["c", "z", "y", "x"],
            channels_meta=["DAPI", "GFP"],
            levels=2,
            ngff_version=ngff_version,
            overwrite=True,
        )
        label = container.derive_label("nuclei")
        data = np.zeros((1, 64, 64), dtype="uint32")
        data[0, 5:15, 5:15] = 1
        data[0, 30:40, 30:50] = 2
        label.set_array(data)
        label.consolidate()
        container.add_table("FOV_ROI_table", container.build_image_roi_table("FOV_1"))
        container.add_table("nuclei_ROI_table", container.build_masking_roi_table("nuclei"))
        features = pd.DataFrame({"label": [1, 2], "area": [100.0, 200.0]}).set_index("label")
        container.add_table("nuclei_features", FeatureTable(features, reference_label="nuclei"))


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.parametrize("ngff_version", ["0.4", "0.5"])
def test_read_fractal_plate(tmp_path: Path, ngff_version: str) -> None:
    pytest.importorskip("ngio")
    path = tmp_path / "fractal.zarr"
    _ngio_plate(path, ngff_version)
    plate = read_plate(path)
    assert plate.name == "fractal_plate"
    assert list(plate.fields) == ["B/03/0", "B/03/1"]
    field = plate["B/03/0"]
    scale0 = next(iter(field["image"]["scale0"].values()))
    assert scale0.dims == ("c", "z", "y", "x")
    assert scale0.coords["c"].values.tolist() == ["DAPI", "GFP"]
    assert get_transformation(field["image"]) == Scale([1.0, 0.5, 0.5], axes=("z", "y", "x"))
    assert get_transformation(field["nuclei"]) == Scale([1.0, 0.5, 0.5], axes=("z", "y", "x"))
    features = field["nuclei_features"]
    assert features.uns["spatialdata_attrs"] == {"region": "nuclei", "region_key": "region", "instance_key": "label"}
    assert get_values("area", sdata=field, element_name="nuclei", table_name="nuclei_features")["area"].tolist() == [
        100.0,
        200.0,
    ]
    assert field["nuclei_ROI_table"].uns["fractal_table_attrs"]["type"] == "masking_roi_table"
    fov = roi_table_to_shapes(field["FOV_ROI_table"])
    assert fov.geometry.iloc[0].bounds == (0.0, 0.0, 32.0, 32.0)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_fractal_roundtrip(tmp_path: Path) -> None:
    """Fractal plate -> SpatialData -> plate written by SpatialData -> read by ngio and by SpatialData."""
    ngio = pytest.importorskip("ngio")
    source = tmp_path / "fractal.zarr"
    _ngio_plate(source, "0.5")
    plate = read_plate(source)
    path = tmp_path / "spatialdata.zarr"
    plate.write(path)

    assert_plates_are_identical(plate, read_plate(path))

    ngio_plate = ngio.open_ome_zarr_plate(path, mode="r")
    assert ngio_plate.images_paths() == ["B/03/0", "B/03/1"]
    container = ngio_plate.get_image("B", "03", "0")
    original = ngio.open_ome_zarr_plate(source, mode="r").get_image("B", "03", "0")
    assert container.get_image().pixel_size == original.get_image().pixel_size
    assert container.channel_labels == ["DAPI", "GFP"]
    np.testing.assert_array_equal(container.get_image().get_array(), original.get_image().get_array())
    np.testing.assert_array_equal(container.get_label("nuclei").get_array(), original.get_label("nuclei").get_array())
    assert sorted(container.list_tables()) == ["FOV_ROI_table", "nuclei_ROI_table", "nuclei_features"]
    assert container.get_feature_table("nuclei_features").dataframe["area"].tolist() == [100.0, 200.0]
    assert len(container.get_masking_roi_table("nuclei_ROI_table").rois()) == 2
    assert container.get_roi_table("FOV_ROI_table").rois()[0].name == "FOV_1"


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_ngio_reads_spatialdata_plate(plate: SpatialDataPlate, tmp_path: Path) -> None:
    ngio = pytest.importorskip("ngio")
    path = tmp_path / "plate.zarr"
    plate.write(path)
    ngio_plate = ngio.open_ome_zarr_plate(path, mode="r")
    assert ngio_plate.rows == ["B", "C"]
    container = ngio_plate.get_image("B", "03", "0")
    image = container.get_image()
    assert (image.pixel_size.x, image.pixel_size.y) == (0.5, 0.5)
    np.testing.assert_array_equal(image.get_array(), plate["B/03/0"]["blobs_image"].values)
    assert container.list_labels() == ["blobs_labels"]
    np.testing.assert_array_equal(
        container.get_label("blobs_labels").get_array(), plate["B/03/0"]["blobs_labels"].values
    )
    features = container.get_feature_table("table")
    table = plate["B/03/0"]["table"]
    np.testing.assert_array_equal(features.dataframe.index.to_numpy(), table.obs["instance_id"].to_numpy())
    x = table.X.toarray() if hasattr(table.X, "toarray") else table.X
    np.testing.assert_allclose(features.dataframe[table.var_names].to_numpy(), x)
