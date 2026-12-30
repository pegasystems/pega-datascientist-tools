"""Views of a caller's own catalog: nothing may depend on the built-in names."""

from collections import Counter
from dataclasses import replace

import polars as pl
import pytest
from custom_catalog import (
    CUSTOM_CHANNELS,
    CUSTOM_GROUPS,
    CUSTOM_PREDICTORS,
    SERVES,
    build_catalog,
    custom_specification,
)
from pdstools import ADMDatamart
from pdstools.sample_data._adm import adm_models, default_report_model, model_snapshots, seeded_cases
from pdstools.sample_data._binning import predictor_binning
from pdstools.sample_data._ih import interaction_history, outcome_labels
from pdstools.sample_data._impact import impact_analyzer_data
from pdstools.sample_data._prediction import prediction_snapshots, predictions
from pdstools.sample_data._spec import SampleSpec
from pdstools.sample_data._world import OMNI, sample_world
from pdstools.sample_data.schema import Configuration, ModelCase, Scope, SeededCases
from polars.testing import assert_frame_equal


@pytest.fixture(scope="module")
def world(custom_spec):
    return sample_world(end="canonical", spec=custom_spec)


@pytest.fixture(scope="module")
def snapshots(world):
    return model_snapshots(world).collect()


def _with_challenger(spec, channel, start_day):
    """Give every action of a channel a Gradient Boost challenger from ``start_day``."""
    primary = spec.configurations[1]
    challenger = Configuration(
        f"{channel}_Challenger",
        "GradientBoost",
        primary.context_keys,
        primary.predictor_ids,
        start_day,
        False,
        "challenger",
        "Invented challenger.",
        SERVES,
    )
    actions = tuple(
        replace(
            action,
            channels=tuple(
                replace(m, challenger_configuration=challenger.name) if m.channel == channel else m
                for m in action.channels
            ),
        )
        for action in spec.actions
    )
    return replace(spec, configurations=(*spec.configurations, challenger), actions=actions)


def test_channel_days_follow_the_channel_parameters(world):
    for channel in CUSTOM_CHANNELS:
        monday, saturday = world.channel_days(channel.name)[0], world.channel_days(channel.name)[5]
        assert (monday.date.weekday(), saturday.date.weekday()) == (0, 5)
        assert (monday.ctr, monday.lift, monday.auc) == (
            channel.baseline_probability,
            channel.target_lift,
            channel.stable_auc,
        )
        assert saturday.ctr == pytest.approx(channel.baseline_probability * channel.weekend_rate_multiplier)
    assert world.channel_days("Portal")[5].ctr == pytest.approx(0.027)
    assert world.channel_days("Kiosk")[5].ctr == 0.05
    assert world.channel_days("Courier")[0].volume == pytest.approx(300)
    assert len(world.channel_days(OMNI)) == 182


def test_prediction_names_and_arms_follow_the_channels(world, custom_spec):
    assert [name for _, name in predictions(custom_spec)] == [
        "PredictInboundPortalPropensity",
        "PredictInboundKioskPropensity",
        "PredictOutboundPushPropensity",
        "PredictOutboundCourierPropensity",
        "PredictActionPropensity",
    ]
    raw = prediction_snapshots(world).collect()
    arms = raw.filter(pl.col("pyDataUsage").is_not_null()).group_by("pyModelId").agg(pl.col("pyDataUsage").unique())
    usages = {model.split("!")[1]: sorted(usage) for model, usage in arms.iter_rows()}
    assert usages == {
        "PREDICTINBOUNDPORTALPROPENSITY": ["Control", "NBA", "Test"],
        "PREDICTINBOUNDKIOSKPROPENSITY": ["Control", "NBA", "Test"],
        "PREDICTOUTBOUNDPUSHPROPENSITY": ["Control", "NBA", "Test"],
        "PREDICTOUTBOUNDCOURIERPROPENSITY": ["Control", "Test"],
        "PREDICTACTIONPROPENSITY": ["Control", "NBA", "Test"],
    }
    daily = raw.filter(pl.col("pySnapshotType") == "Daily", pl.col("pyModelId").str.ends_with("PUSHPROPENSITY"))
    assert daily.height == 182
    assert daily["pyValue"].mean() == pytest.approx(61.0, abs=1.0)


def test_interaction_history_uses_the_channel_parameters(world):
    interactions = interaction_history(world, 20_000)
    raw = interactions.collect()
    assert outcome_labels(world) == {
        "Portal/Inbound": {"Impressions": ["Impression"], "Accepts": ["Clicked"]},
        "Kiosk/Inbound": {"Impressions": ["Impression"], "Accepts": ["Clicked"]},
        "Push/Outbound": {"Impressions": ["Pending"], "Accepts": ["Accepted"]},
        "Courier/Outbound": {"Impressions": ["Pending"], "Accepts": ["Accepted"]},
    }
    outcomes = raw.group_by("pyChannel").agg(pl.col("pyOutcome").unique().sort())
    assert dict(outcomes.iter_rows()) == {
        "Portal": ["Clicked", "Conversion", "Impression"],
        "Kiosk": ["Clicked", "Conversion", "Impression"],
        "Push": ["Accepted", "Conversion", "Pending"],
        "Courier": ["Accepted", "Conversion", "Pending"],
    }
    decisions = raw.group_by("pyChannel").agg(pl.col("pxInteractionID").n_unique())
    share = {channel: count / 20_000 for channel, count in decisions.iter_rows()}
    assert share["Courier"] == pytest.approx(0.05, abs=0.005)
    assert share["Portal"] == pytest.approx(0.95 * 12_000 / 25_000, abs=0.01)
    offers = raw.group_by("pyChannel", "pxInteractionID").agg(pl.col("ExposureID").n_unique().alias("offers"))
    second = dict(offers.group_by("pyChannel").agg((pl.col("offers") > 1).mean()).iter_rows())
    assert second["Portal"] == pytest.approx(0.25, abs=0.03)
    assert second["Kiosk"] == second["Push"] == second["Courier"] == 0

    impact = impact_analyzer_data(interactions, world.spec).collect()
    shown = raw.filter(pl.col("pyOutcome").is_in(["Impression", "Pending"])).height
    assert impact["Impressions"].sum() == shown
    assert impact["Accepts"].sum() == raw.filter(pl.col("pyOutcome").is_in(["Clicked", "Accepted"])).height
    assert set(impact["Channel"].unique()) == {"Portal/Inbound", "Kiosk/Inbound", "Push/Outbound", "Courier/Outbound"}


@pytest.mark.parametrize(
    "changes",
    [
        {"stable_auc": 40.0},
        {"target_lift": -1.0},
        {"weekend_rate_multiplier": 1.5},
        {"initial_probability": -0.1},
        {"interaction_share": 1.0},
        {"affinity_sigma": -1.0},
        {"response_delay_minutes": 0.0},
        {"prehistory_days": (30.0, 10.0)},
    ],
)
def test_reject_invalid_channel_parameters(changes):
    changed = replace(CUSTOM_CHANNELS[0], **changes)
    with pytest.raises(ValueError, match="Portal|interaction shares"):
        custom_specification(channels=(changed, *CUSTOM_CHANNELS[1:]))


def test_reject_invalid_performance_plateau(custom_spec):
    changed = replace(custom_spec.configurations[0], performance_plateau=45.0)
    with pytest.raises(ValueError, match="plateau"):
        replace(custom_spec, configurations=(changed, *custom_spec.configurations[1:]))


def test_every_model_context_gets_a_model_keyed_by_the_callers_ids(custom_spec):
    models = adm_models(custom_spec)
    assert len(models) == len({m.model_id for m in models}) == 45
    assert Counter(m.context.configuration for m in models) == {
        "Portal_Engagement": 9,
        "Kiosk_Accept": 7,
        "Push_Tap_Rate": 7,
        "Courier_Accept": 3,
        "AllChannels_Engagement": 19,
    }
    assert {m.naming_case for m in models} == {None}
    assert {m.context.action_id for m in models} == {a.id for a in custom_spec.actions}
    assert {m.context.treatment_id for m in models} - {None} == {t.id for t in custom_spec.treatments}
    assert all(m.context.treatment_id is None for m in models if m.context.configuration == "AllChannels_Engagement")


def test_control_world_has_models_and_binning_without_planted_defects(world, snapshots):
    assert seeded_cases(world) == {}
    with pytest.raises(ValueError, match="showcase"):
        default_report_model(world.spec)
    assert snapshots.select(pl.col("pyModelID").n_unique()).item() == 46
    assert snapshots.select(pl.struct("pyModelID", "pySnapshotTime").is_unique().all()).item()
    last = snapshots.filter(pl.col("pySnapshotTime") == pl.col("pySnapshotTime").max(), pl.col("pyName").is_not_null())
    assert last.height == 45
    assert last["pyPerformance"].min() > 52.5 and last["pyPerformance"].max() < 82.5
    assert (last["pyPositives"] > 200).all()
    assert sorted(last["pyGroup"].unique()) == ["Devices", "Loyalty", "Plans", "Support"]
    assert last["pyName"].str.contains("[^A-Za-z]").sum() == 0

    datamart = ADMDatamart(model_df=snapshots.lazy(), predictor_df=predictor_binning(world))
    model_ids = set(datamart.model_data.select("ModelID").unique().collect()["ModelID"])
    assert model_ids == {m.model_id for m in adm_models(world.spec)}
    predictors = datamart.predictor_data.collect()
    assert set(predictors["ModelID"].unique()) == model_ids
    names = set(predictors.filter(pl.col("EntryType") != "Classifier")["PredictorName"].unique())
    assert {p.id for p in CUSTOM_PREDICTORS} <= names


def test_model_cases_change_only_their_models(custom_spec, snapshots):
    stuck = ModelCase("stuck", "A:Grow/Devices/TradeIn", "Kiosk", "Inbound", ("T:TradeIn/Kiosk/Inbound/2",))
    weak = ModelCase("weak", "A:Care/Support/BillExplainer", "Push", "Outbound", configuration="Push_Tap_Rate")
    overfit = ModelCase(
        "overfit", "A:Grow/Plans/DataBoost", "Portal", "Inbound", configuration="AllChannels_Engagement"
    )
    planted_world = sample_world(end="canonical", spec=replace(custom_spec, cases=(stuck, weak, overfit)))
    ids = {
        (m.context.configuration, m.context.treatment_id or m.context.channel): m.model_id
        for m in adm_models(custom_spec)
    }
    expected = {
        ids[("Kiosk_Accept", "T:TradeIn/Kiosk/Inbound/2")]: "stuck",
        ids[("Push_Tap_Rate", "T:BillExplainer/Push/Outbound/1")]: "weak",
        next(
            m.model_id
            for m in adm_models(custom_spec)
            if m.context.configuration == "AllChannels_Engagement"
            and (m.context.action_id, m.context.channel) == ("A:Grow/Plans/DataBoost", "Portal")
        ): "overfit",
    }
    assert seeded_cases(planted_world) == expected

    planted = model_snapshots(planted_world).collect()
    by_kind = {kind: planted.filter(pl.col("pyModelID") == model_id) for model_id, kind in expected.items()}
    assert (by_kind["stuck"]["pyPerformance"] == 50.0).all() and (by_kind["stuck"]["pyActivePredictors"] == 0).all()
    assert by_kind["weak"]["pyPerformance"].is_between(50.6, 51.8).all()
    assert by_kind["overfit"]["pyPerformance"].is_between(86.0, 92.0).all()

    # The summary row of the Gradient Boost configuration averages its models, none of which is planted.
    untouched = ~pl.col("pyModelID").is_in(list(expected))
    assert_frame_equal(planted.filter(untouched), snapshots.filter(untouched), check_exact=True)
    counts = ["pyModelID", "pySnapshotTime", "pyPositives", "pyNegatives", "pyResponseCount"]
    assert_frame_equal(planted.select(counts), snapshots.select(counts), check_exact=True)


def test_seeded_cases_are_drawn_per_seed_from_the_named_channels(custom_spec):
    seeded = SeededCases(stuck=2, weak=1, overfit=1, channels=("Portal", "Push"))
    spec = replace(custom_spec, cases=(seeded,))
    world = sample_world(end="canonical", spec=spec)
    cases = seeded_cases(world)
    assert Counter(cases.values()) == {"stuck": 2, "weak": 1, "overfit": 1}
    channels = {m.model_id: m.context.channel for m in adm_models(spec)}
    assert {channels[model_id] for model_id in cases} <= {"Portal", "Push"}
    assert seeded_cases(sample_world(end="canonical", spec=spec)) == cases
    assert seeded_cases(sample_world(end="canonical", seed=7, spec=spec)) != cases
    too_many = replace(custom_spec, cases=(replace(seeded, stuck=40),))
    with pytest.raises(ValueError, match="eligible"):
        seeded_cases(sample_world(end="canonical", spec=too_many))


def test_built_in_stories_and_cases_do_not_leak_into_another_catalog():
    actions, treatments = build_catalog()
    catalog = {
        "channels": CUSTOM_CHANNELS,
        "configurations": custom_specification().configurations,
        "actions": actions,
        "treatments": treatments,
        "predictors": CUSTOM_PREDICTORS,
        "predictor_groups": CUSTOM_GROUPS,
    }
    with pytest.raises(ValueError, match="unknown channel"):
        SampleSpec(**catalog)
    with pytest.raises(ValueError, match="matches no model"):
        SampleSpec(**catalog, stories=())
    assert SampleSpec(**catalog, stories=(), cases=()) == custom_specification()


def test_a_learning_channel_needs_no_fixed_name(custom_spec):
    learning = replace(CUSTOM_CHANNELS[1], initial_probability=0.01)
    spec = replace(custom_spec, channels=(CUSTOM_CHANNELS[0], learning, *CUSTOM_CHANNELS[2:]))
    world = sample_world(end="canonical", spec=spec)
    days = world.channel_days("Kiosk")
    assert world.challenger_day("Kiosk") is None
    assert days[0].ctr == pytest.approx(0.01)
    assert days[0].auc == 50
    assert days[-1].ctr == pytest.approx(0.05, rel=1e-3)
    assert [d.ctr for d in days] == sorted(d.ctr for d in days)

    first = model_snapshots(world).collect().filter(pl.col("pySnapshotTime") == pl.col("pySnapshotTime").min())
    kiosk = first.filter(pl.col("pyChannel") == "Kiosk")
    assert kiosk["pyResponseCount"].max() < 4_000
    assert (
        first.filter(pl.col("pyChannel") == "Portal", pl.col("pyName").is_not_null())["pyResponseCount"].min() > 50_000
    )


def test_a_challenger_can_run_on_any_channel(custom_spec):
    spec = _with_challenger(custom_spec, "Kiosk", 91)
    world = sample_world(end="canonical", spec=spec)
    assert world.challenger_day("Kiosk") == 91
    assert world.challenger_day("Portal") is None
    models = adm_models(spec)
    assert Counter(m.context.configuration for m in models)["Kiosk_Challenger"] == 7

    raw = model_snapshots(world).collect().filter(pl.col("pyName").is_not_null())
    kiosk = raw.filter(pl.col("pyChannel") == "Kiosk", pl.col("pyTreatment").is_not_null()).sort("pySnapshotTime")
    daily = kiosk.with_columns(new=pl.col("pyResponseCount").diff().over("pyModelID")).drop_nulls("new")
    day = pl.col("pySnapshotTime").str.slice(0, 8).str.to_date("%Y%m%d")
    switch = world.dates[91]
    per_day = daily.group_by("pyConfigurationName", day.alias("day")).agg(pl.col("new").sum())
    before = per_day.filter(pl.col("day") < switch)
    after = per_day.filter(pl.col("day") >= switch)
    assert set(before["pyConfigurationName"]) == {"Kiosk_Accept"}
    assert before["new"].mean() == pytest.approx(4_000, rel=0.02)
    means = dict(after.group_by("pyConfigurationName").agg(pl.col("new").mean()).iter_rows())
    assert means == {"Kiosk_Accept": pytest.approx(2_000, rel=0.02), "Kiosk_Challenger": pytest.approx(2_000, rel=0.02)}

    ih = interaction_history(world, 20_000).collect().filter(pl.col("pyChannel") == "Kiosk")
    techniques = ih.group_by((pl.col("pxOutcomeTime").dt.date() >= switch).alias("after")).agg(
        pl.col("pyModelTechnique").unique().sort()
    )
    assert dict(techniques.iter_rows()) == {False: ["NaiveBayes"], True: ["GradientBoost", "NaiveBayes"]}
    others = interaction_history(world, 20_000).collect().filter(pl.col("pyChannel") == "Push")
    assert others["pyModelTechnique"].unique().to_list() == ["NaiveBayes"]


def test_actions_of_one_channel_can_have_their_own_challenger(custom_spec):
    challenged = _with_challenger(custom_spec, "Kiosk", 91)
    action = next(a for a in challenged.actions if any(m.channel == "Kiosk" for m in a.channels))
    partial = replace(
        action,
        channels=tuple(
            replace(m, challenger_configuration=None) if m.channel == "Kiosk" else m for m in action.channels
        ),
    )
    spec = replace(challenged, actions=tuple(partial if a is action else a for a in challenged.actions))
    challengers = {m.context.action_id for m in adm_models(spec) if m.context.configuration == "Kiosk_Challenger"}
    assert challengers
    assert action.id not in challengers


def test_a_configuration_can_reserve_several_parts_of_the_catalog(custom_spec):
    places = {
        (m.channel, m.direction, a.issue, a.group)
        for a in custom_spec.actions
        for m in a.channels
        if m.configuration == custom_spec.configurations[0].name
    }
    reserved = replace(custom_spec.configurations[0], exclusive_to=tuple(Scope(*place) for place in sorted(places)))
    spec = replace(custom_spec, configurations=(reserved, *custom_spec.configurations[1:]))
    assert len(adm_models(spec)) == len(adm_models(custom_spec))


def test_reject_inconsistent_routes(custom_spec):
    reserved = replace(custom_spec.configurations[0], exclusive_to=(Scope("Portal", "Inbound", "Care", "Support"),))
    with pytest.raises(ValueError, match="exclusive routing"):
        replace(custom_spec, configurations=(reserved, *custom_spec.configurations[1:]))

    first = custom_spec.actions[0]
    multi = replace(
        first, channels=(replace(first.channels[0], configuration="AllChannels_Engagement"), *first.channels[1:])
    )
    with pytest.raises(ValueError, match="multi-channel|does not match"):
        replace(custom_spec, actions=(multi, *custom_spec.actions[1:]))

    with pytest.raises(ValueError, match="matches no model"):
        replace(custom_spec, cases=(ModelCase("stuck", "A:Grow/Plans/FamilyPlan", "Courier", "Outbound"),))
    with pytest.raises(ValueError, match="Seeded cases"):
        replace(custom_spec, cases=(SeededCases(1, 1, 1, ("Web",)),))
