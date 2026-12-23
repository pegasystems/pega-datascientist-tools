"""A channel is its name and direction: the same name can exist inbound and outbound."""

from collections import Counter
from dataclasses import replace

import polars as pl
import pytest
from custom_catalog import KIOSK_OUTBOUND, SERVES, dual_direction_specification
from pdstools.sample_data._adm import adm_models, model_snapshots
from pdstools.sample_data._ih import interaction_history, outcome_labels
from pdstools.sample_data._impact import impact_analyzer_data
from pdstools.sample_data._prediction import prediction_snapshots, predictions
from pdstools.sample_data._world import sample_world
from pdstools.sample_data.schema import Story
from polars.testing import assert_frame_equal


@pytest.fixture(scope="module")
def spec():
    return dual_direction_specification()


@pytest.fixture(scope="module")
def world(spec):
    return sample_world(end="canonical", spec=spec)


def test_the_direction_tells_two_channels_of_one_name_apart(world, spec):
    assert [(c.name, c.direction) for c in spec.channels].count(("Kiosk", "Inbound")) == 1
    assert world.channel("Kiosk", "Outbound") is KIOSK_OUTBOUND
    inbound, outbound = world.channel_days("Kiosk", "Inbound")[0], world.channel_days("Kiosk", "Outbound")[0]
    assert (inbound.ctr, inbound.volume) == (0.05, 4_000)
    assert (outbound.ctr, outbound.volume) == (0.035, 700)
    assert world.baseline("Kiosk", "Outbound") == 0.035
    assert world.channel_days("Portal") == world.channel_days("Portal", "Inbound")
    with pytest.raises(ValueError, match="both directions"):
        world.channel_days("Kiosk")
    with pytest.raises(ValueError, match="Unknown channel"):
        world.channel_days("Portal", "Outbound")


def test_reject_the_same_name_and_direction_twice(spec):
    with pytest.raises(ValueError, match="Channel identifiers must be unique"):
        replace(spec, channels=(*spec.channels, KIOSK_OUTBOUND))


def test_models_exist_per_direction_and_other_channels_keep_their_ids(spec, custom_spec):
    models = adm_models(spec)
    assert len(models) == len({m.model_id for m in models}) == 57
    kiosk = Counter((m.context.configuration, m.context.direction) for m in models if m.context.channel == "Kiosk")
    assert kiosk == {
        ("Kiosk_Accept", "Inbound"): 7,
        ("Kiosk_Outbound_Accept", "Outbound"): 7,
        ("AllChannels_Engagement", "Inbound"): 5,
        ("AllChannels_Engagement", "Outbound"): 5,
    }
    single = {m.model_id for m in adm_models(custom_spec) if m.context.channel != "Kiosk"}
    assert single == {m.model_id for m in models if m.context.channel != "Kiosk"}


def test_snapshots_follow_each_direction_and_leave_other_channels_alone(world, custom_spec):
    raw = model_snapshots(world).collect()
    last = raw.filter(pl.col("pySnapshotTime") == pl.col("pySnapshotTime").max(), pl.col("pyTreatment").is_not_null())
    first = raw.filter(pl.col("pySnapshotTime") == pl.col("pySnapshotTime").min(), pl.col("pyTreatment").is_not_null())
    grown = (
        last.join(first, on="pyModelID", suffix="_first")
        .filter(pl.col("pyChannel") == "Kiosk")
        .group_by("pyDirection")
        .agg((pl.col("pyResponseCount") - pl.col("pyResponseCount_first")).sum() / 181)
    )
    per_day = dict(grown.iter_rows())
    assert per_day["Inbound"] == pytest.approx(4_000, rel=0.01)
    assert per_day["Outbound"] == pytest.approx(700, rel=0.02)

    single = model_snapshots(sample_world(end="canonical", spec=custom_spec)).collect()
    other = pl.col("pyChannel").is_in(["Portal", "Push", "Courier"])
    assert_frame_equal(raw.filter(other), single.filter(other), check_exact=True)


def test_predictions_and_interactions_exist_per_direction(world, spec):
    names = [name for _, name in predictions(spec)]
    assert "PredictInboundKioskPropensity" in names and "PredictOutboundKioskPropensity" in names
    raw = prediction_snapshots(world).collect()
    assert raw["pyModelId"].n_unique() == 6

    assert outcome_labels(world)["Kiosk/Outbound"] == {"Impressions": ["Pending"], "Accepts": ["Accepted"]}
    interactions = interaction_history(world, 20_000)
    kiosk = interactions.collect().filter(pl.col("pyChannel") == "Kiosk")
    outcomes = dict(kiosk.group_by("pyDirection").agg(pl.col("pyOutcome").unique().sort()).iter_rows())
    assert outcomes == {
        "Inbound": ["Clicked", "Conversion", "Impression"],
        "Outbound": ["Accepted", "Conversion", "Pending"],
    }
    decisions = dict(kiosk.group_by("pyDirection").agg(pl.col("pxInteractionID").n_unique()).iter_rows())
    assert decisions["Inbound"] / decisions["Outbound"] == pytest.approx(4_000 / 700, rel=0.15)
    treatments = kiosk.group_by("pyDirection").agg(pl.col("pyTreatment").unique())
    for direction, names in treatments.iter_rows():
        assert all(f"_Kiosk_{direction}_" in name for name in names)
    impact = impact_analyzer_data(interactions, world.spec).collect()
    assert {"Kiosk/Inbound", "Kiosk/Outbound"} <= set(impact["Channel"].unique())


def test_a_story_can_name_one_direction(spec):
    dip = Story("kiosk_dip", "Kiosk", "NaiveBayes", 70, 14, 0, 0.5, False, "Invented dip.", SERVES)
    outbound_only = sample_world(end="canonical", spec=replace(spec, stories=(replace(dip, direction="Outbound"),)))
    assert [d.day for d in outbound_only.channel_days("Kiosk", "Outbound") if d.ctr < 0.03] == list(range(70, 84))
    assert {d.ctr for d in outbound_only.channel_days("Kiosk", "Inbound")} == {0.05}
    both = sample_world(end="canonical", spec=replace(spec, stories=(dip,)))
    assert [d.day for d in both.channel_days("Kiosk", "Inbound") if d.ctr < 0.05] == list(range(70, 84))
    assert [d.day for d in both.channel_days("Kiosk", "Outbound") if d.ctr < 0.03] == list(range(70, 84))
    with pytest.raises(ValueError, match="unknown channel"):
        replace(spec, stories=(replace(dip, channel="Portal", direction="Outbound"),))
