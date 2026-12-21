"""The score distribution view: propensities of the predictions per tenth."""

from dataclasses import replace
from datetime import date

import polars as pl
import pytest
from pdstools.sample_data._distribution import BUCKETS, _spread, bucket_shares, score_distributions
from pdstools.sample_data._prediction import prediction_snapshots, predictions
from pdstools.sample_data._random import entity_rng
from pdstools.sample_data._world import sample_world
from pdstools.sample_data.schema import Story
from polars.testing import assert_frame_equal

PINNED = {
    "0.05": 9639899,
    "0.15": 136146,
    "0.25": 15630,
    "0.35": 2721,
    "0.45": 551,
    "0.55": 117,
    "0.65": 29,
    "0.75": 5,
    "0.85": 1,
    "0.95": 0,
    "missing": 0,
}
KEYS = ["pyIdentifier", "pySnapshotType", "pysnapshotday", "pyFieldName"]


@pytest.fixture(scope="module")
def world():
    return sample_world(seed=7, days=56, end=date(2026, 11, 8), scale=0.5)


@pytest.fixture(scope="module")
def distribution(world):
    return score_distributions(world).collect()


@pytest.fixture(scope="module")
def custom_world(custom_spec):
    return sample_world(end="canonical", spec=custom_spec)


@pytest.fixture(scope="module")
def custom_distribution(custom_world):
    return score_distributions(custom_world).collect()


def test_built_in_distribution_is_pinned(distribution):
    assert distribution.height == 4690
    assert dict(distribution.group_by("pySnapshotType").len().iter_rows()) == {
        "Daily": 3920,
        "Weekly": 560,
        "Monthly": 210,
    }
    daily = distribution.filter((pl.col("pySnapshotType") == "Daily") & (pl.col("pyFieldName") == "PROPENSITY"))
    assert int(daily["pyRelativeCount"].sum()) == 9795099
    assert dict(daily.group_by("pyLabel").agg(pl.col("pyRelativeCount").sum().cast(pl.Int64)).iter_rows()) == PINNED


def test_custom_distribution_is_pinned(custom_distribution):
    assert custom_distribution.height == 15050
    daily = custom_distribution.filter(pl.col("pySnapshotType") == "Daily")
    assert int(daily.filter(pl.col("pyFieldName") == "PROPENSITY")["pyRelativeCount"].sum()) == 11870566
    assert custom_distribution["pyIdentifier"].n_unique() == 5


def test_shares_in_the_far_tail_are_not_rounding_noise():
    low, high = bucket_shares(0.03, 70), bucket_shares(0.97, 70)
    assert sum(low) == pytest.approx(1.0)
    assert 0 < low[-1] < low[-2] < 1e-9
    assert 0 < high[0] < high[1] < 1e-9


@pytest.mark.parametrize("shares", [(0.2, 0.3, 0.5), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.5, 0.5, 0.0)])
def test_every_bucket_but_the_last_takes_one_draw(shares):
    used, fresh = entity_rng(1, "draws"), entity_rng(1, "draws")
    counts = _spread(1000, shares, used)
    assert sum(counts) == 1000
    assert all(count == 0 for count, share in zip(counts, shares, strict=True) if share == 0)
    for _ in shares[:-1]:
        fresh.gauss(0.0, 1.0)
    assert used.random() == fresh.random()


def test_distribution_is_deterministic(world, distribution):
    assert_frame_equal(score_distributions(world).collect(), distribution)


@pytest.mark.parametrize(("name", "world_name"), [("distribution", "world"), ("custom_distribution", "custom_world")])
def test_labels_add_up_to_the_prediction_snapshots(name, world_name, request):
    frame, sample = request.getfixturevalue(name), request.getfixturevalue(world_name)
    snapshots = prediction_snapshots(sample).collect()
    assert set(frame["pyIdentifier"]) == set(snapshots["pyModelId"])
    assert set(frame["pyPurpose"]) == {prediction.upper() for _, prediction in predictions(sample.spec)}
    assert set(frame["pyFieldName"]) == {"PROPENSITY", "modelControlGroup"}
    per_output = frame.group_by(KEYS).agg(
        labelled=pl.col("pyRelativeCount").sum(), total=pl.col("pyCount").first(), totals=pl.col("pyCount").n_unique()
    )
    assert (per_output["totals"] == 1).all()
    assert (per_output["labelled"] == per_output["total"]).all()
    assert frame.filter(pl.col("pyLabel") == "missing")["pyRelativeCount"].sum() == 0
    daily = frame.filter(pl.col("pySnapshotType") == "Daily")
    totals = snapshots.filter(pl.col("pySnapshotType") == "Daily").select(
        pyIdentifier="pyModelId", pysnapshotday=pl.col("pySnapShotTime").str.slice(0, 8), expected="pyCount"
    )
    joined = (
        daily.select("pyIdentifier", "pysnapshotday", "pyCount")
        .unique()
        .join(totals, on=["pyIdentifier", "pysnapshotday"], how="full")
    )
    assert joined.height == totals.height
    assert (joined["pyCount"] == joined["expected"]).all()
    control = snapshots.filter(pl.col("pyDataUsage") == "Control").select(
        pyIdentifier="pyModelId", pysnapshotday=pl.col("pySnapShotTime").str.slice(0, 8), expected="pyCount"
    )
    mine = daily.filter((pl.col("pyFieldName") == "modelControlGroup") & (pl.col("pyLabel") == "Control"))
    joined = mine.join(control, on=["pyIdentifier", "pysnapshotday"], how="inner")
    assert joined.height == mine.height == control.height
    assert (joined["pyRelativeCount"] == joined["expected"]).all()


@pytest.mark.parametrize("name", ["distribution", "custom_distribution"])
def test_weeks_and_months_are_sums_of_their_days(name, request):
    frame = request.getfixturevalue(name)
    day = pl.col("pysnapshotday").str.to_date("%Y%m%d")
    daily = frame.filter(pl.col("pySnapshotType") == "Daily").with_columns(
        week=(day + pl.duration(days=6 - day.dt.weekday() + 1)).dt.strftime("%Y%m%d"),
        month=day.dt.month_start().dt.strftime("%Y%m%d"),
    )
    keys = ["pyIdentifier", "pyFieldName", "pyLabel"]
    for kind, column in (("Weekly", "week"), ("Monthly", "month")):
        expected = daily.group_by(*keys, pysnapshotday=column).agg(expected=pl.col("pyRelativeCount").sum())
        mine = frame.filter(pl.col("pySnapshotType") == kind)
        joined = mine.join(expected, on=[*keys, "pysnapshotday"], how="full")
        assert joined.height == mine.height == expected.height
        assert (joined["pyRelativeCount"] == joined["expected"]).all()
    weekly = frame.filter(pl.col("pySnapshotType") == "Weekly")
    assert (weekly["pysnapshotday"].str.to_date("%Y%m%d").dt.weekday() == 7).all()
    assert (weekly["pySnapShotTime"].str.slice(0, 8) == weekly["pysnapshotday"]).all()


def test_shape_follows_the_product_export(distribution):
    assert distribution.columns == [
        "pySnapShotTime",
        "pysnapshotday",
        "pySnapshotType",
        "pyIdentifier",
        "pyModelType",
        "pyPurpose",
        "pyClassName",
        "pyFieldName",
        "pyFieldUsage",
        "pydistributiontype",
        "pyLabel",
        "pyCount",
        "pyRelativeCount",
    ]
    assert set(distribution["pyModelType"]) == {"PREDICTION"}
    assert set(distribution["pyFieldUsage"]) == {"OUTPUT"}
    assert dict(distribution.select("pyFieldName", "pydistributiontype").unique().iter_rows()) == {
        "PROPENSITY": "NUMERIC",
        "modelControlGroup": "SYMBOLIC",
    }
    labels = distribution.filter(pl.col("pyFieldName") == "PROPENSITY")["pyLabel"].unique()
    assert set(labels) == {*BUCKETS, "missing"}
    assert BUCKETS == ("0.05", "0.15", "0.25", "0.35", "0.45", "0.55", "0.65", "0.75", "0.85", "0.95")
    assert set(distribution.filter(pl.col("pyFieldName") == "modelControlGroup")["pyLabel"]) == {
        "Control",
        "Test",
        "missing",
    }


def test_bucket_shares_follow_rate_and_quality():
    low = bucket_shares(0.03, 65)
    assert sum(low) == pytest.approx(1.0)
    assert all(share >= 0 for share in low)
    assert low[0] > 0.9
    # A better model spreads its propensities wider; a higher rate moves them up.
    assert bucket_shares(0.03, 80)[0] < low[0]
    assert bucket_shares(0.3, 65)[0] < low[0]
    assert bucket_shares(0.03, 50)[0] == pytest.approx(1.0)
    middle = [(2 * i + 1) / 20 for i in range(10)]
    for rate, auc in ((0.03, 65), (0.1, 75), (0.3, 60)):
        mean = sum(m * s for m, s in zip(middle, bucket_shares(rate, auc), strict=True))
        assert mean == pytest.approx(rate, abs=0.035)


def test_a_rate_story_moves_the_propensities(custom_spec):
    story = Story("portal_dip", "Portal", "GradientBoost", 112, 14, 0, 0.4, False, "Lower rate.", ("test",))
    told = score_distributions(sample_world(end="canonical", spec=replace(custom_spec, stories=(story,)))).collect()
    plain = score_distributions(sample_world(end="canonical", spec=custom_spec)).collect()

    def lowest_share(frame):
        first = frame["pysnapshotday"].str.to_date("%Y%m%d").min()
        rows = frame.filter(
            (pl.col("pySnapshotType") == "Daily")
            & (pl.col("pyPurpose") == "PREDICTINBOUNDPORTALPROPENSITY")
            & (pl.col("pyFieldName") == "PROPENSITY")
            & ((pl.col("pysnapshotday").str.to_date("%Y%m%d") - first).dt.total_days().is_between(112, 125))
        )
        return rows.filter(pl.col("pyLabel") == "0.05")["pyRelativeCount"].sum() / rows["pyRelativeCount"].sum()

    assert 1 - lowest_share(told) < 0.5 * (1 - lowest_share(plain))
    other = pl.col("pyPurpose") != "PREDICTINBOUNDPORTALPROPENSITY"
    assert_frame_equal(told.filter(other), plain.filter(other))
