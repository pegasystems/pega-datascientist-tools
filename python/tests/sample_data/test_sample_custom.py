"""Views of a caller's own catalog: nothing may depend on the built-in names."""

from dataclasses import replace

import polars as pl
import pytest
from custom_catalog import CUSTOM_CHANNELS, custom_specification
from pdstools.sample_data._ih import interaction_history, outcome_labels
from pdstools.sample_data._impact import impact_analyzer_data
from pdstools.sample_data._prediction import prediction_snapshots, predictions
from pdstools.sample_data._world import OMNI, sample_world


@pytest.fixture(scope="module")
def world(custom_spec):
    return sample_world(end="canonical", spec=custom_spec)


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

    impact = impact_analyzer_data(interactions).collect()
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
