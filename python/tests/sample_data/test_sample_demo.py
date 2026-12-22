import zipfile
from datetime import date
from pathlib import Path

import polars as pl
import pytest
from pdstools import IH, ADMDatamart, Prediction, demo_data
from pdstools.sample_data import DemoData
from pdstools.sample_data._adm import model_snapshots
from pdstools.sample_data._prediction import prediction_snapshots
from polars.testing import assert_frame_equal


@pytest.fixture(scope="module")
def demo():
    return demo_data(end="canonical", interactions=5_000)


def test_bundle_views(demo):
    assert isinstance(demo, DemoData)
    assert isinstance(demo.datamart, ADMDatamart)
    assert isinstance(demo.prediction, Prediction)
    assert isinstance(demo.ih, IH)
    assert demo.prediction.predictions.select(pl.col("SnapshotTime").n_unique()).collect().item() == 182
    assert demo.ih.data.select(pl.col("InteractionID").n_unique()).collect().item() == 5_000


def test_views_match_from_mock_data(demo):
    assert_frame_equal(
        demo.datamart.model_data.collect(),
        ADMDatamart.from_mock_data(end="canonical").model_data.collect(),
    )
    assert_frame_equal(
        demo.prediction.predictions.collect(),
        Prediction.from_mock_data(days=182, end="canonical").predictions.collect(),
    )
    assert_frame_equal(
        demo.ih.data.collect(),
        IH.from_mock_data(n=5_000, end="canonical").data.collect(),
    )


def test_cached_per_process(demo):
    assert demo_data(end="canonical", interactions=5_000) is demo
    assert demo_data(end="canonical", interactions=5_000, seed=7) is not demo
    assert demo_data(end="canonical", seed=None) is not demo_data(end="canonical", seed=None)


def test_views_are_lazy():
    fresh = DemoData(demo_data(end="canonical").world)
    _ = fresh.prediction
    assert "datamart" not in vars(fresh)
    assert "ih" not in vars(fresh)


def test_minimum_window():
    with pytest.raises(ValueError, match="56"):
        demo_data(days=30)


def test_adm_and_prediction_views_shift_only_their_timestamps():
    end = date(2026, 11, 8)
    canonical = demo_data(days=56, end="canonical")
    shifted = demo_data(days=56, end=end)
    offset = end - date(2000, 7, 2)

    for original, moved in (
        (canonical.datamart.model_data, shifted.datamart.model_data),
        (canonical.datamart.predictor_data, shifted.datamart.predictor_data),
        (canonical.prediction.predictions, shifted.prediction.predictions),
    ):
        baseline = original.collect()
        temporal = (
            (pl.col(name) + offset).cast(dtype) for name, dtype in baseline.schema.items() if dtype.is_temporal()
        )
        assert_frame_equal(baseline.with_columns(temporal), moved.collect(), check_exact=True)


def test_write_ds_export_round_trip(demo, tmp_path):
    files = demo.write_ds_export(tmp_path / "exports")
    assert {k: v.name for k, v in files.items()} == {
        "model_data": "Data-Decision-ADM-ModelSnapshot_pyModelSnapshots_20000702T235959_GMT.zip",
        "predictor_data": "Data-Decision-ADM-PredictorBinningSnapshot_pyADMPredictorSnapshots_20000702T235959_GMT.zip",
        "prediction_data": "Data-DM-Snapshot_pyGetSnapshot_20000702T235959_GMT.zip",
        "ih_data": "Data-pxStrategyResult_pxInteractionHistory_20000702T235959_GMT.zip",
        "actuals_data": "Data-pxStrategyResult_Actuals_20000702T235959_GMT.zip",
    }
    for file in files.values():
        assert zipfile.ZipFile(file).namelist() == ["data.json"]

    raw = pl.read_ndjson(zipfile.ZipFile(files["model_data"]).read("data.json"))
    export_columns = ["pxObjClass", "pxInsName", "pxApplication", "pzInsKey"]
    assert_frame_equal(raw.drop(export_columns), model_snapshots(demo.world).collect())
    first = raw.row(0, named=True)
    assert first["pxObjClass"] == "Data-Decision-ADM-ModelSnapshot"
    assert (
        first["pzInsKey"]
        == (
            f"DATA-DECISION-ADM-MODELSNAPSHOT {first['pyModelID']}!{first['pySnapshotTime']}!{first['pxApplication']}"
        ).upper()
    )
    actuals = pl.read_ndjson(zipfile.ZipFile(files["actuals_data"]).read("data.json"), infer_schema_length=None)
    counts = demo.outcome_counts.collect()
    assert actuals.height == counts.height
    assert actuals["AggregateCount"].dtype == pl.Int64
    assert actuals["AggregateCount"].min() > 0
    assert actuals["AggregateCount"].sum() == counts["record_count"].sum()
    for column in ("Value", "pyPropensity", "FinalPropensity"):
        assert actuals[column].dtype == pl.Float64
        assert actuals[column].null_count() == counts[column].null_count()
        assert actuals[column].sum() == pytest.approx(counts[column].sum())
    assert actuals["pyPropensity"].sum() > 0
    assert actuals["pyApplication"].unique().to_list() == [demo.world.spec.application]
    assert actuals["pxOutcomeTime"].str.contains(r"^\d{8}T\d{6}\.\d{3} GMT$").all()
    assert set(actuals["pyOutcome"].unique()) == set(counts["pyOutcome"].unique())

    classes = {
        "model_data": "Data-Decision-ADM-ModelSnapshot",
        "predictor_data": "Data-Decision-ADM-PredictorBinningSnapshot",
        "prediction_data": "Data-DM-Snapshot",
    }
    for view, obj_class in classes.items():
        records = pl.read_ndjson(zipfile.ZipFile(files[view]).read("data.json"), infer_schema_length=None)
        assert records["pxObjClass"].unique().to_list() == [obj_class]
        assert records["pzInsKey"].null_count() == 0
        assert records["pzInsKey"].n_unique() == records.height
        assert records["pzInsKey"].str.starts_with(obj_class.upper() + " ").all()
        assert records["pzInsKey"].str.len_chars().max() <= 255

    dm = ADMDatamart.from_ds_export(files["model_data"].name, files["predictor_data"].name, tmp_path / "exports")
    # The readers keep the export's own columns, as they do for an export of a Pega system.
    read_columns = ["ObjClass", "InsName", "Application", "InsKey"]
    assert_frame_equal(dm.model_data.collect().drop(read_columns, strict=False), demo.datamart.model_data.collect())
    assert_frame_equal(
        dm.predictor_data.collect().drop(read_columns, strict=False), demo.datamart.predictor_data.collect()
    )
    score_categories = (
        dm.predictor_data.filter(pl.col("PredictorName") == "Customer.ChurnRiskModelScore")
        .select(pl.col("PredictorCategory").unique())
        .collect()["PredictorCategory"]
        .to_list()
    )
    assert score_categories == ["External Model"]

    pred = Prediction.from_ds_export(files["prediction_data"].name, tmp_path / "exports")
    assert_frame_equal(
        pred.predictions.collect().drop(read_columns, strict=False), demo.prediction.predictions.collect()
    )
    ih = IH.from_ds_export(files["ih_data"])
    ih_expected = demo.ih.data.collect().with_columns(pl.col("OutcomeTime").dt.truncate("1ms"))
    assert_frame_equal(
        ih.data.collect().sort(["InteractionID", "ExposureID", "OutcomeTime", "Outcome"]),
        ih_expected.sort(["InteractionID", "ExposureID", "OutcomeTime", "Outcome"]),
        check_dtypes=False,
    )
    assert (prediction_snapshots(demo.world).collect().height, pred.predictions.collect().height) == (3458, 910)


def test_versioned_snapshot_source_matches_generated_data():
    generated = demo_data(end=date(2026, 11, 15))
    snapshot = demo_data(source="snapshot")

    assert snapshot.source == "snapshot"
    assert snapshot.world is None
    assert_frame_equal(snapshot.datamart.model_data.collect(), generated.datamart.model_data.collect())
    # Groups are numbered over every predictor of the specification, which has fewer unused ones
    # than when the archives were written: the same groups in the same order, with other numbers.
    same_groups = pl.col("GroupIndex").rank("dense")
    assert_frame_equal(
        snapshot.datamart.predictor_data.with_columns(same_groups).collect(),
        generated.datamart.predictor_data.with_columns(same_groups).collect(),
    )
    assert_frame_equal(snapshot.prediction.predictions.collect(), generated.prediction.predictions.collect())
    snapshot_ih = snapshot.ih.data.collect()
    generated_ih = generated.ih.data.collect().with_columns(pl.col("OutcomeTime").dt.truncate("1ms"))
    assert_frame_equal(
        snapshot_ih.sort(["InteractionID", "ExposureID", "OutcomeTime", "Outcome"]),
        generated_ih.sort(["InteractionID", "ExposureID", "OutcomeTime", "Outcome"]),
        check_dtypes=False,
    )


def test_generated_demo_archives_load_with_standard_dataset_methods():
    data_dir = Path(__file__).parents[3] / "data"
    stamp = "20261115T235959_GMT_GeneratedDemoData.zip"

    datamart = ADMDatamart.from_ds_export(
        model_filename=f"Data-Decision-ADM-ModelSnapshot_pyModelSnapshots_{stamp}",
        predictor_filename=f"Data-Decision-ADM-PredictorBinningSnapshot_pyADMPredictorSnapshots_{stamp}",
        base_path=data_dir,
    )
    prediction = Prediction.from_ds_export(
        f"Data-DM-Snapshot_pyGetSnapshot_{stamp}",
        data_dir,
    )
    ih = IH.from_ds_export(data_dir / f"Data-pxStrategyResult_pxInteractionHistory_{stamp}")

    assert datamart.model_data.collect().height == 131845
    assert datamart.predictor_data.collect().height == 247757
    assert prediction.predictions.collect().height == 910
    assert ih.data.collect().height == 126918


def test_snapshot_source_rejects_generation_options():
    with pytest.raises(ValueError, match="fixed settings"):
        demo_data(source="snapshot", days=60)
