"""The aggregate Interaction History view: daily counts per treatment at full volume."""

import time
from dataclasses import replace

import polars as pl
import pytest
from custom_catalog import SERVES, dual_direction_specification
from pdstools import demo_data
from pdstools.sample_data._adm import model_snapshots
from pdstools.sample_data._counts import interaction_counts
from pdstools.sample_data._world import sample_world
from pdstools.sample_data.schema import Story
from polars.testing import assert_frame_equal


@pytest.fixture(scope="module")
def control(custom_spec):
    return sample_world(end="canonical", spec=custom_spec)


@pytest.fixture(scope="module")
def counts(control):
    return interaction_counts(control).collect()


def test_one_row_per_treatment_and_day_keyed_by_the_callers_ids(counts, custom_spec, control):
    assert counts.schema == {
        "Day": pl.Date,
        "ActionID": pl.String,
        "TreatmentID": pl.String,
        "Channel": pl.String,
        "Direction": pl.String,
        "Issue": pl.String,
        "Group": pl.String,
        "Name": pl.String,
        "Treatment": pl.String,
        "Impressions": pl.Int64,
        "Positives": pl.Int64,
    }
    assert counts.height == 26 * 182
    assert counts.select(pl.struct("TreatmentID", "Day").is_unique().all()).item()
    assert set(counts["TreatmentID"]) == {t.id for t in custom_spec.treatments}
    assert set(counts["ActionID"]) == {a.id for a in custom_spec.actions}
    assert (counts["Day"].min(), counts["Day"].max()) == (control.dates[0], control.dates[-1])
    assert (counts["Positives"] <= counts["Impressions"]).all()


def test_counts_follow_the_world(counts, custom_spec):
    per_day = counts.group_by("Channel", "Day").agg(pl.col("Impressions").sum())
    mean = dict(per_day.group_by("Channel").agg(pl.col("Impressions").mean()).iter_rows())
    assert mean == {
        "Portal": pytest.approx(12_000, rel=0.005),
        "Kiosk": pytest.approx(4_000, rel=0.005),
        "Push": pytest.approx(9_000, rel=0.005),
        "Courier": pytest.approx(300, rel=0.02),
    }
    rates = counts.group_by("TreatmentID").agg(pl.col("Positives").sum() / pl.col("Impressions").sum())
    observed = dict(rates.iter_rows())
    weekend = {"Portal": (5 + 2 * 0.9) / 7}
    for treatment in custom_spec.treatments:
        expected = treatment.baseline_probability * weekend.get(treatment.channel, 1.0)
        assert observed[treatment.id] == pytest.approx(expected, rel=0.08), treatment.id


def test_counts_agree_with_the_model_snapshots_in_expectation(counts, control):
    snapshots = model_snapshots(control).filter(pl.col("pyTreatment").is_not_null()).collect()
    grown = snapshots.group_by("pyTreatment").agg(
        (pl.col("pyResponseCount").max() - pl.col("pyResponseCount").min()).alias("responses")
    )
    totals = counts.group_by("Treatment").agg(pl.col("Impressions").sum())
    joined = totals.join(grown, left_on="Treatment", right_on="pyTreatment")
    assert joined.height == 26
    assert (joined["Impressions"] / joined["responses"]).is_between(0.95, 1.07).all()


def test_same_seed_same_counts(counts, control, custom_spec):
    assert_frame_equal(interaction_counts(control).collect(), counts, check_exact=True)
    other = interaction_counts(sample_world(end="canonical", seed=7, spec=custom_spec)).collect()
    assert not other.equals(counts)
    assert other.select("Day", "TreatmentID").equals(counts.select("Day", "TreatmentID"))


def test_stories_show_where_and_when_they_were_planted(counts, control, custom_spec):
    outage = Story("push_outage", "Push", "NaiveBayes", 126, 7, 0, 1, False, "Not delivered.", SERVES)
    drop = Story("bill_drop", "Portal", "GradientBoost", 140, 42, 0, 1, False, "Shown less.", SERVES)
    stories = (
        replace(outage, volume_multiplier=0.1),
        replace(drop, volume_multiplier=0.3, action_id="A:Care/Support/BillExplainer"),
    )
    planted = interaction_counts(sample_world(end="canonical", spec=replace(custom_spec, stories=stories))).collect()
    in_outage = (pl.col("Channel") == "Push") & pl.col("Day").is_between(control.dates[126], control.dates[132])
    in_drop = (
        (pl.col("Channel") == "Portal") & (pl.col("Name") == "BillExplainer") & (pl.col("Day") >= control.dates[140])
    )
    untouched = ~(in_outage | in_drop)
    assert_frame_equal(planted.filter(untouched), counts.filter(untouched), check_exact=True)

    for where, factor, treatments in ((in_outage, 0.1, 7), (in_drop, 0.3, 2)):
        ratio = (
            planted.filter(where)
            .group_by("TreatmentID")
            .agg(pl.col("Impressions", "Positives").sum())
            .join(
                counts.filter(where).group_by("TreatmentID").agg(pl.col("Impressions", "Positives").sum()),
                on="TreatmentID",
            )
        )
        assert ratio.height == treatments
        assert (ratio["Impressions"] / ratio["Impressions_right"]).to_list() == pytest.approx(
            [factor] * treatments, rel=0.08
        )
        rate, usual = (
            ratio["Positives"].sum() / ratio["Impressions"].sum(),
            ratio["Positives_right"].sum() / ratio["Impressions_right"].sum(),
        )
        assert rate == pytest.approx(usual, rel=0.2)


def test_counts_exist_per_direction():
    world = sample_world(end="canonical", spec=dual_direction_specification())
    kiosk = interaction_counts(world).filter(pl.col("Channel") == "Kiosk").collect()
    per_day = kiosk.group_by("Direction", "Day").agg(pl.col("Impressions").sum())
    mean = dict(per_day.group_by("Direction").agg(pl.col("Impressions").mean()).iter_rows())
    assert mean == {"Inbound": pytest.approx(4_000, rel=0.005), "Outbound": pytest.approx(700, rel=0.01)}


def test_built_in_world_has_counts_within_its_time_budget():
    demo = demo_data(end="canonical")
    started = time.perf_counter()
    counts = demo.interaction_counts.collect()
    elapsed = time.perf_counter() - started
    assert counts.height == 80626
    assert counts["TreatmentID"].n_unique() == 532
    mean = dict(
        counts.group_by("Channel", "Day")
        .agg(pl.col("Impressions").sum())
        .group_by("Channel")
        .agg(pl.col("Impressions").mean())
        .iter_rows()
    )
    assert mean["Web"] == pytest.approx(150_000, rel=0.002)
    assert mean["Mobile"] == pytest.approx(60_000, rel=0.002)
    assert mean["Email"] == pytest.approx(100_000, rel=0.002)
    launched = counts.group_by("TreatmentID").agg(pl.col("Day").min()).filter(pl.col("Day") > demo.world.dates[0])
    late = {a.id for a in demo.world.spec.actions if a.start_day > 0}
    assert launched.height == sum(t.action_id in late for t in demo.world.spec.treatments) == 149
    assert elapsed < 10
    with pytest.raises(ValueError, match="generated"):
        _ = demo_data(source="snapshot").interaction_counts
