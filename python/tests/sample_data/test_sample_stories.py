"""Planted stories are in the numbers where and when they were planted, and nowhere else."""

from dataclasses import replace

import polars as pl
import pytest
from custom_catalog import CUSTOM_PREDICTORS, SERVES
from pdstools.sample_data._adm import model_snapshots
from pdstools.sample_data._binning import predictor_binning
from pdstools.sample_data._ih import interaction_history
from pdstools.sample_data._prediction import prediction_snapshots
from pdstools.sample_data._world import sample_world
from pdstools.sample_data.schema import Story
from polars.testing import assert_frame_equal

OUTAGE = Story("push_outage", "Push", "NaiveBayes", 126, 7, 0, 1, False, "Messages are not delivered.", SERVES)
BILL = "A:Care/Support/BillExplainer"
DAY = pl.col("pySnapshotTime").str.slice(0, 8).str.to_date("%Y%m%d")
KEYS = ["pyModelID", "pyConfigurationName", "pyName", "pyChannel", "pyTreatment", "day"]


def _daily(world):
    """New responses and positives of every model per day, after its first snapshot."""
    return (
        model_snapshots(world)
        .filter(pl.col("pyName").is_not_null())
        .with_columns(day=DAY)
        .sort("pySnapshotTime")
        .with_columns(
            responses=pl.col("pyResponseCount").diff().over("pyModelID"),
            positives=pl.col("pyPositives").diff().over("pyModelID"),
        )
        .drop_nulls("responses")
        .select(*KEYS, "responses", "positives")
        .collect()
    )


@pytest.fixture(scope="module")
def control(custom_spec):
    return sample_world(end="canonical", spec=custom_spec)


@pytest.fixture(scope="module")
def control_daily(control):
    return _daily(control)


def test_control_world_is_flat(control):
    for channel in control.spec.channels:
        days = control.channel_days(channel.name)
        assert {d.volume for d in days} == {days[0].volume}
        assert {(d.lift, d.auc, d.positive_only, d.negative_burst) for d in days} == {
            (channel.target_lift, channel.stable_auc, False, 1.0)
        }
        assert len({d.ctr for d in days}) == (1 if channel.weekend_rate_multiplier == 1 else 2)


def test_volume_outage_is_on_its_channel_and_days_only(custom_spec, control, control_daily):
    outage = replace(OUTAGE, volume_multiplier=0.1)
    world = sample_world(end="canonical", spec=replace(custom_spec, stories=(outage,)))
    window = [control.dates[day] for day in range(126, 133)]

    push = world.channel_days("Push")
    assert [d.day for d in push if d.volume != 9_000] == list(range(126, 133))
    assert {d.volume for d in push[126:133]} == {900.0}
    assert [(d.ctr, d.lift, d.auc) for d in push] == [(d.ctr, d.lift, d.auc) for d in control.channel_days("Push")]
    for channel in ("Portal", "Kiosk", "Courier"):
        assert world.channel_days(channel) == control.channel_days(channel)

    daily = _daily(world)
    inside = pl.col("day").is_in(window) & (pl.col("pyChannel") == "Push")
    assert_frame_equal(daily.filter(~inside), control_daily.filter(~inside), check_exact=True)
    planted = daily.filter(inside, pl.col("pyTreatment").is_not_null())
    usual = control_daily.filter(inside, pl.col("pyTreatment").is_not_null())
    assert planted["responses"].sum() == pytest.approx(7 * 900, rel=0.02)
    assert usual["responses"].sum() == pytest.approx(7 * 9_000, rel=0.02)
    per_model = (
        planted.group_by("pyModelID")
        .agg(pl.col("responses").sum())
        .join(usual.group_by("pyModelID").agg(pl.col("responses").sum()), on="pyModelID")
    )
    assert (per_model["responses"] / per_model["responses_right"]).is_between(0.07, 0.13).all()
    assert planted["positives"].sum() / planted["responses"].sum() == pytest.approx(
        usual["positives"].sum() / usual["responses"].sum(), rel=0.25
    )
    multi_channel = daily.filter(inside, pl.col("pyTreatment").is_null())
    assert multi_channel["responses"].sum() == pytest.approx(7 * 900, rel=0.02)

    counts = prediction_snapshots(world).filter(pl.col("pySnapshotType") == "Daily").collect()
    usual_counts = prediction_snapshots(control).filter(pl.col("pySnapshotType") == "Daily").collect()
    is_push = pl.col("pyModelId").str.ends_with("PUSHPROPENSITY")
    assert_frame_equal(counts.filter(~is_push), usual_counts.filter(~is_push), check_exact=True)
    stamps = [f"{day:%Y%m%d}" for day in window]
    in_window = pl.col("pySnapShotTime").str.slice(0, 8).is_in(stamps)
    assert counts.filter(is_push, in_window)["pyCount"].mean() == pytest.approx(900, rel=0.05)
    assert counts.filter(is_push, ~in_window)["pyCount"].mean() == pytest.approx(9_000, rel=0.02)

    shown = (
        interaction_history(world, 40_000)
        .filter(pl.col("pyChannel") == "Push", pl.col("pyOutcome") == "Pending")
        .group_by(pl.col("pxOutcomeTime").dt.date().is_in(window).alias("inside"))
        .len()
        .collect()
    )
    per_day = {inside: count / (7 if inside else 175) for inside, count in shown.iter_rows()}
    assert per_day[True] / per_day[False] == pytest.approx(0.1, abs=0.05)


def test_recovery_brings_the_volume_back_gradually(custom_spec):
    story = replace(OUTAGE, volume_multiplier=0.0, recovery_days=14)
    days = sample_world(end="canonical", spec=replace(custom_spec, stories=(story,))).channel_days("Push")
    assert {d.volume for d in days[126:133]} == {0.0}
    recovery = [d.volume for d in days[133:147]]
    assert recovery == sorted(recovery) and recovery[0] == 0.0 and recovery[-1] < 9_000
    assert days[147].volume == days[125].volume == 9_000


@pytest.mark.parametrize(
    ("changes", "responses", "positives"),
    [({"volume_multiplier": 0.3}, 0.3, 0.3), ({"ctr_multiplier": 0.5}, 1.0, 0.5)],
)
def test_action_story_is_on_its_action_channel_and_days_only(
    custom_spec, control, control_daily, changes, responses, positives
):
    story = Story("bill_drop", "Portal", "GradientBoost", 140, 42, 0, 1, False, "Shown less.", SERVES, action_id=BILL)
    world = sample_world(end="canonical", spec=replace(custom_spec, stories=(replace(story, **changes),)))
    assert world.channel_days("Portal") == control.channel_days("Portal")
    effects = world.action_effects(BILL, "Portal")
    assert set(effects[:140]) == {(1.0, 1.0)}
    assert set(effects[140:]) == {(changes.get("volume_multiplier", 1), changes.get("ctr_multiplier", 1))}
    assert world.action_effects(BILL, "Push") is None

    daily = _daily(world)
    inside = (
        (pl.col("day") >= control.dates[140])
        & (pl.col("pyChannel") == "Portal")
        & (pl.col("pyName") == "BillExplainer")
    )
    assert_frame_equal(daily.filter(~inside), control_daily.filter(~inside), check_exact=True)
    planted, usual = daily.filter(inside), control_daily.filter(inside)
    assert planted["pyModelID"].n_unique() == 3
    per_model = (
        planted.group_by("pyModelID")
        .agg(pl.col("responses", "positives").sum())
        .join(usual.group_by("pyModelID").agg(pl.col("responses", "positives").sum()), on="pyModelID")
    )
    assert (per_model["responses"] / per_model["responses_right"]).to_list() == pytest.approx([responses] * 3, rel=0.05)
    assert (per_model["positives"] / per_model["positives_right"]).to_list() == pytest.approx([positives] * 3, rel=0.2)
    if responses == 1.0:
        assert_frame_equal(planted.drop("positives"), usual.drop("positives"), check_exact=True)


def test_action_story_reaches_the_interaction_history(custom_spec, control):
    story = Story("bill_drop", "Portal", "GradientBoost", 140, 42, 0, 1, False, "Shown less.", SERVES, action_id=BILL)
    world = sample_world(end="canonical", spec=replace(custom_spec, stories=(replace(story, volume_multiplier=0.3),)))

    def share(of):
        shown = interaction_history(of, 60_000).filter(
            pl.col("pyChannel") == "Portal",
            pl.col("pyOutcome") == "Impression",
            pl.col("pxOutcomeTime").dt.date() >= control.dates[140],
        )
        return shown.select((pl.col("pyName") == "BillExplainer").mean()).collect().item()

    # A decision draws eight candidates from six actions, so being drawn less often
    # costs the action less than the factor: clearly down, not proportionally.
    assert 0.3 < share(world) / share(control) < 0.6


def test_a_mostly_missing_predictor_is_part_of_the_catalog(custom_spec, control):
    name = "Line.DataUsage"
    predictors = tuple(replace(p, missing_probability=0.85) if p.id == name else p for p in CUSTOM_PREDICTORS)
    world = sample_world(end="canonical", spec=replace(custom_spec, predictors=predictors))
    assert_frame_equal(model_snapshots(world).collect(), model_snapshots(control).collect(), check_exact=True)

    binning, usual = predictor_binning(world).collect(), predictor_binning(control).collect()
    share = (pl.col("pyBinPositives") + pl.col("pyBinNegatives")) / pl.col("pyResponseCount")
    missing = pl.col("pyBinType") == "MISSING"
    planted = binning.filter(missing, pl.col("pyPredictorName") == name).select(share.alias("share"))["share"]
    assert planted.len() == 36
    assert planted.min() > 0.5 and planted.mean() == pytest.approx(0.85, abs=0.05)
    assert usual.filter(missing).select(share.alias("share"))["share"].max() < 0.05
    assert binning.filter(missing, pl.col("pyPredictorName") != name).select(share.alias("share"))["share"].max() < 0.05
    assert (
        binning.filter(pl.col("pyPredictorName") != name).height
        == usual.filter(pl.col("pyPredictorName") != name).height
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"volume_multiplier": -0.1},
        {"volume_multiplier": float("inf")},
        {"action_id": "A:Unknown"},
        {"action_id": "A:Care/Loyalty/Anniversary", "channel": "Portal"},
        {"action_id": BILL, "channel": "Portal", "positive_only": True},
    ],
)
def test_reject_invalid_volume_and_action_stories(custom_spec, changes):
    with pytest.raises(ValueError, match="push_outage"):
        replace(custom_spec, stories=(replace(OUTAGE, **changes),))
