"""The outcome counts view: daily counts per treatment and outcome."""

from datetime import date

import polars as pl
import pytest
from pdstools.sample_data import demo_data
from pdstools.sample_data._actuals import outcome_counts
from pdstools.sample_data._counts import interaction_counts
from pdstools.sample_data._ih import action_value, interaction_history
from pdstools.sample_data._world import sample_world
from polars.testing import assert_frame_equal

HEIGHTS = (65237, 13851)
PINNED = {
    "Accepted": 40746,
    "Clicked": 148910,
    "Conversion": 52882,
    "Impression": 5883911,
    "Opened": 400029,
    "Pending": 2800363,
}
CUSTOM_PINNED = {"Accepted": 33422, "Clicked": 103162, "Conversion": 38402, "Impression": 2912182, "Pending": 1691914}
KEYS = ["Day", "Channel", "Direction", "Issue", "Group", "Name", "Treatment"]


@pytest.fixture(scope="module")
def world():
    return sample_world(seed=7, days=56, end=date(2026, 11, 8), scale=0.5)


@pytest.fixture(scope="module")
def counts(world):
    return outcome_counts(world).collect()


@pytest.fixture(scope="module")
def custom_world(custom_spec):
    return sample_world(end="canonical", spec=custom_spec)


@pytest.fixture(scope="module")
def custom_counts(custom_world):
    return outcome_counts(custom_world).collect()


def _per_outcome(frame):
    return dict(sorted(frame.group_by("pyOutcome").agg(pl.col("record_count").sum().cast(pl.Int64)).iter_rows()))


def test_views_are_pinned(counts, custom_counts):
    assert (counts.height, custom_counts.height) == HEIGHTS
    assert _per_outcome(counts) == PINNED
    assert _per_outcome(custom_counts) == CUSTOM_PINNED


def test_view_is_deterministic(world, counts):
    assert_frame_equal(outcome_counts(world).collect(), counts)


@pytest.mark.parametrize(("name", "world_name"), [("counts", "world"), ("custom_counts", "custom_world")])
def test_impressions_and_positives_are_the_interaction_counts(name, world_name, request):
    frame, sample = request.getfixturevalue(name), request.getfixturevalue(world_name)
    daily = interaction_counts(sample).collect()
    mine = frame.select(
        Day=pl.col("truncated_timestamp").dt.date(),
        Channel="pyChannel",
        Direction="pyDirection",
        Issue="pyIssue",
        Group="pyGroup",
        Name="pyName",
        Treatment="pyTreatment",
        outcome="pyOutcome",
        count=pl.col("record_count").cast(pl.Int64),
    )
    for column, outcomes in (("Impressions", ["Impression", "Pending"]), ("Positives", ["Clicked", "Accepted"])):
        expected = daily.filter(pl.col(column) > 0).select(*KEYS, column)
        joined = mine.filter(pl.col("outcome").is_in(outcomes)).join(expected, on=KEYS, how="full")
        assert joined.height == expected.height
        assert (joined["count"] == joined[column]).all()
    assert (frame["truncated_timestamp"] == frame["pxDecisionTime"]).all()
    assert set(frame["granularity"]) == {"day"}
    assert set(frame["pyApplication"]) == {sample.spec.application}
    assert (frame["record_count"] > 0).all()


@pytest.mark.parametrize(("name", "world_name"), [("counts", "world"), ("custom_counts", "custom_world")])
def test_outcomes_are_those_of_the_interaction_history(name, world_name, request):
    frame, sample = request.getfixturevalue(name), request.getfixturevalue(world_name)
    ih = interaction_history(sample, 20_000).collect()
    mine = set(frame.select("pyChannel", "pyDirection", "pyOutcome").unique().iter_rows())
    assert set(ih.select("pyChannel", "pyDirection", "pyOutcome").unique().iter_rows()) <= mine
    inbound = frame.filter(pl.col("pyDirection") == "Inbound")
    assert not {"Pending", "Accepted"} & set(inbound["pyOutcome"])
    outbound = frame.filter(pl.col("pyDirection") == "Outbound")
    assert not {"Impression", "Clicked"} & set(outbound["pyOutcome"])
    opening = {(c.name, c.direction) for c in sample.spec.channels if c.open_event}
    assert set(frame.filter(pl.col("pyOutcome") == "Opened").select("pyChannel", "pyDirection").iter_rows()) == opening


@pytest.mark.parametrize(("name", "world_name"), [("counts", "world"), ("custom_counts", "custom_world")])
def test_dependent_outcomes_stay_within_their_bounds(name, world_name, request):
    frame, sample = request.getfixturevalue(name), request.getfixturevalue(world_name)
    keys = ["truncated_timestamp", "pyChannel", "pyDirection", "pyIssue", "pyGroup", "pyName", "pyTreatment"]
    wide = frame.with_columns(
        kind=pl.col("pyOutcome").replace(
            {"Impression": "shown", "Pending": "shown", "Clicked": "positive", "Accepted": "positive"}
        )
    ).pivot(on="kind", index=keys, values="record_count")
    wide = wide.with_columns(pl.col(pl.Float64).fill_null(0.0))
    assert (wide["positive"] <= wide["shown"]).all()
    assert (wide["Conversion"] <= wide["positive"]).all()
    if "Opened" in wide.columns:
        opened = wide.filter(pl.col("Opened") > 0)
        assert (opened["positive"] <= opened["Opened"]).all()
        assert (opened["Opened"] <= opened["shown"]).all()
    share = wide["Conversion"].sum() / wide["positive"].sum()
    assert share == pytest.approx(0.28, abs=0.02)
    # The value of an action is summed over its positive responses only.
    values = {(a.issue, a.group, a.name): action_value(a.id) for a in sample.spec.actions}
    valued = frame.filter(pl.col("Value").is_not_null())
    assert set(valued["pyOutcome"]) <= {"Clicked", "Accepted"}
    for issue, group, action, count, value in (
        valued.select("pyIssue", "pyGroup", "pyName", "record_count", "Value").head(500).iter_rows()
    ):
        assert value == pytest.approx(count * values[(issue, group, action)])


def test_shape_follows_the_table_contract(counts):
    assert dict(counts.schema) == {
        "granularity": pl.Utf8,
        "pyChannel": pl.Utf8,
        "truncated_timestamp": pl.Datetime("ms"),
        "pxDecisionTime": pl.Datetime("ms"),
        "pyIssue": pl.Utf8,
        "pyGroup": pl.Utf8,
        "pyName": pl.Utf8,
        "record_count": pl.Float64,
        "pyApplication": pl.Utf8,
        "pyTreatment": pl.Utf8,
        "pyOutcome": pl.Utf8,
        "pyDirection": pl.Utf8,
        "pyTag": pl.Utf8,
        "pyLabel": pl.Utf8,
        "PlacementType": pl.Utf8,
        "IsUniqueResponse": pl.Boolean,
        "Value": pl.Float64,
        "pyPropensity": pl.Float64,
        "FinalPropensity": pl.Float64,
    }
    empty = counts.select(pl.col("pyTag", "pyLabel", "PlacementType", "IsUniqueResponse").is_null().all())
    assert empty.row(0) == (True, True, True, True)


def test_demo_bundle_has_the_view():
    demo = demo_data(days=56, seed=7, end="canonical", interactions=2_000)
    assert_frame_equal(demo.outcome_counts.collect(), outcome_counts(demo.world).collect())
    with pytest.raises(ValueError, match="outcome counts"):
        _ = demo_data(source="snapshot").outcome_counts


def test_every_row_has_a_summed_propensity_with_an_average_between_zero_and_one(counts):
    assert counts["pyPropensity"].null_count() == 0
    assert (counts["pyPropensity"] / counts["record_count"]).is_between(0, 1, closed="none").all()
    # A sum over the events of the row: above one where a row counts many events.
    assert counts["pyPropensity"].max() > 1
    assert_frame_equal(counts.select(p="pyPropensity"), counts.select(p="FinalPropensity"))


def test_the_average_propensity_of_the_impressions_is_close_to_the_success_rate(counts):
    # The KPI of the table: the sum of the propensity column over the sum of record_count.
    def total(outcomes, column):
        rows = counts.filter(pl.col("pyOutcome").is_in(outcomes))
        return rows.group_by("pyChannel", "pyDirection").agg(pl.col(column).sum()).sort("pyChannel", "pyDirection")

    weighted = counts.with_columns(weighted=pl.col("pyPropensity"))
    shown = total(["Impression", "Pending"], "record_count")
    positive = total(["Clicked", "Accepted"], "record_count")
    expected = weighted.filter(pl.col("pyOutcome").is_in(["Impression", "Pending"]))
    expected = (
        expected.group_by("pyChannel", "pyDirection").agg(pl.col("weighted").sum()).sort("pyChannel", "pyDirection")
    )
    assert expected.height == shown.height == positive.height > 1
    for propensity, impressions, responses in zip(
        expected["weighted"], shown["record_count"], positive["record_count"], strict=True
    ):
        # A small channel has few responses in 56 days, so its rate is itself a rough draw.
        assert propensity / impressions == pytest.approx(responses / impressions, rel=0.1)


def test_responders_had_a_higher_propensity_than_the_average_customer(counts):
    keys = ["truncated_timestamp", "pyChannel", "pyDirection", "pyIssue", "pyGroup", "pyName", "pyTreatment"]
    average = pl.col("pyPropensity") / pl.col("record_count")
    shown = counts.filter(pl.col("pyOutcome").is_in(["Impression", "Pending"])).select(*keys, shown=average)
    for outcomes in (["Clicked", "Accepted"], ["Conversion"], ["Opened"]):
        rows = counts.filter(pl.col("pyOutcome").is_in(outcomes)).join(shown, on=keys, how="left")
        rows = rows.with_columns(pyPropensity=average)
        assert rows.height > 0
        assert rows["shown"].null_count() == 0
        # An offer can be opened on a day without a response: those openers are average customers.
        # The averages come from sums, so equal ones can differ in the last digits.
        assert (rows["pyPropensity"] >= rows["shown"] * (1 - 1e-9)).all()
        assert (rows["pyPropensity"] > rows["shown"] * 1.01).any()


def test_the_propensities_do_not_move_the_counts(counts):
    by_outcome = counts.group_by("pyOutcome").agg(pl.col("record_count").sum()).sort("pyOutcome")
    assert dict(zip(by_outcome["pyOutcome"], by_outcome["record_count"].cast(pl.Int64), strict=True)) == PINNED
