"""The public entry point: a specification from exported records through ``demo_data``."""

from dataclasses import replace

import polars as pl
import pytest
from pdstools import IH, ADMDatamart, Prediction, demo_data, sample_data
from pdstools.sample_data import (
    DEFAULT_SPEC,
    Action,
    ActionChannel,
    Channel,
    Configuration,
    Distribution,
    ModelCase,
    Predictor,
    PredictorGroup,
    SampleSpec,
    Treatment,
)


def test_exported_names():
    assert set(sample_data.__all__) == {
        "DEFAULT_SPEC",
        "DEMO_EXPERIMENTS",
        "Action",
        "ActionChannel",
        "Channel",
        "Configuration",
        "DemoData",
        "Distribution",
        "ExperimentLift",
        "IHOptions",
        "ModelCase",
        "OutcomeLabels",
        "Predictor",
        "PredictorGroup",
        "SamplePlan",
        "SampleSpec",
        "SeededCases",
        "Scope",
        "Story",
        "Treatment",
        "demo_data",
        "interaction_history",
        "simple_spec",
        "uplus_bank_spec",
    }
    assert SampleSpec() == DEFAULT_SPEC


def test_documented_example_gives_every_view():
    tags = ("example",)
    kiosk = Channel("Kiosk", "Inbound", 0.05, 4_000, None, "In-store screen.", tags)
    tenure = Predictor(
        "Subscriber.TenureMonths",
        "customer",
        "numeric",
        True,
        None,
        Distribution("binned_numeric", (0.5, 0.3, 0.2), (0, 12, 36, 120)),
        0.02,
        "relationship",
        "tenure",
        0.3,
    )
    models = Configuration(
        "Kiosk_Accept",
        "NaiveBayes",
        ("Issue", "Group", "Name", "Treatment"),
        (tenure.id,),
        0,
        True,
        "standard",
        "Kiosk models.",
        tags,
    )
    rate = kiosk.baseline_probability * 1.2
    treatment = Treatment("T-1", "A-1", "FamilyPlan_Kiosk", "Kiosk", "Inbound", "Kiosk_Accept", 1.0, 1.0, rate)
    action = Action(
        "A-1",
        "Grow",
        "Plans",
        "FamilyPlan",
        0,
        None,
        1.2,
        None,
        (ActionChannel("Kiosk", "Inbound", "Kiosk_Accept", None, rate, 1.0, ("T-1",)),),
        "Example action.",
        tags,
    )
    spec = SampleSpec(
        channels=(kiosk,),
        configurations=(models,),
        actions=(action,),
        treatments=(treatment,),
        predictors=(tenure,),
        predictor_groups=(PredictorGroup("customer", "Subscriber fields.", tags),),
        stories=(),
        cases=(),
    )
    demo = demo_data(spec=spec, end="canonical", interactions=2_000)
    assert demo.models.rows() == [
        (
            demo.models["ModelID"][0],
            "Kiosk_Accept",
            "NaiveBayes",
            "A-1",
            "Grow",
            "Plans",
            "FamilyPlan",
            "Kiosk",
            "Inbound",
            "T-1",
            "FamilyPlan_Kiosk",
            None,
        )
    ]
    model_data = demo.datamart.model_data.collect()
    assert model_data["ModelID"].unique().to_list() == demo.models["ModelID"].to_list()
    assert model_data.height == 182
    assert model_data["ResponseCount"].max() == pytest.approx(4_000 * (182 + 180), rel=0.3)
    assert demo.datamart.predictor_data.collect()["PredictorName"].unique().sort().to_list() == [
        "Classifier",
        "Subscriber.TenureMonths",
    ]
    assert demo.prediction.predictions.collect()["SnapshotTime"].n_unique() == 182
    assert demo.ih.data.select(pl.col("InteractionID").n_unique()).collect().item() == 2_000
    assert demo.ih.outcome_labels_used == {"Kiosk/Inbound": {"Impressions": ["Impression"], "Accepts": ["Clicked"]}}


def test_demo_data_takes_a_specification_and_lists_its_models(custom_spec):
    demo = demo_data(spec=custom_spec, end="canonical", interactions=2_000)
    assert demo_data(spec=custom_spec, end="canonical", interactions=2_000) is demo
    assert demo.world.spec is custom_spec
    assert isinstance(demo.datamart, ADMDatamart)
    assert isinstance(demo.prediction, Prediction)
    assert isinstance(demo.ih, IH)

    models = demo.models
    assert models.columns == [
        "ModelID",
        "Configuration",
        "ModelTechnique",
        "ActionID",
        "Issue",
        "Group",
        "Name",
        "Channel",
        "Direction",
        "TreatmentID",
        "Treatment",
        "Case",
    ]
    assert models.height == 45
    assert set(models["ActionID"]) == {a.id for a in custom_spec.actions}
    assert set(models["TreatmentID"].drop_nulls()) == {t.id for t in custom_spec.treatments}
    assert models["Case"].null_count() == 45
    joined = (
        demo.datamart.model_data.select("ModelID", "Name", "Treatment").unique().collect().join(models, on="ModelID")
    )
    assert joined.height == 45
    assert (joined["Name"] == joined["Name_right"]).all()

    case = ModelCase("stuck", "A:Grow/Devices/TradeIn", "Kiosk", "Inbound", ("T:TradeIn/Kiosk/Inbound/2",))
    planted = demo_data(spec=replace(custom_spec, cases=(case,)), end="canonical").models
    assert planted.filter(pl.col("Case").is_not_null()).select("ActionID", "TreatmentID", "Case").rows() == [
        ("A:Grow/Devices/TradeIn", "T:TradeIn/Kiosk/Inbound/2", "stuck")
    ]


def test_built_in_models_and_snapshot_guard():
    models = demo_data(end="canonical").models
    assert models.height == 864
    assert dict(models.group_by("Case").len().iter_rows()) == {
        None: 827,
        "stuck": 12,
        "weak": 12,
        "overfit": 4,
        "hidden_name": 2,
        "hidden_group": 3,
        "empty_group": 3,
        "showcase": 1,
    }
    with pytest.raises(ValueError, match="fixed settings"):
        demo_data(source="snapshot", spec=replace(DEFAULT_SPEC, stories=()))
    with pytest.raises(ValueError, match="generated"):
        _ = demo_data(source="snapshot").models
