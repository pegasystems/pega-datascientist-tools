"""A plan: counts per day, channel and action that the views take as given."""

from datetime import date, timedelta

import polars as pl
import pytest
from pdstools import demo_data
from pdstools.sample_data import SamplePlan
from pdstools.sample_data._actuals import outcome_counts
from pdstools.sample_data._adm import model_snapshots
from pdstools.sample_data._counts import interaction_counts
from pdstools.sample_data._plan import _split, resolved_plan
from pdstools.sample_data._prediction import prediction_snapshots, predictions
from pdstools.sample_data._world import sample_world
from polars.testing import assert_frame_equal

END = date(2026, 11, 29)
KEY = ["Day", "ActionID", "TreatmentID", "Channel", "Direction"]


@pytest.fixture(scope="module")
def source():
    return sample_world(seed=7, days=56, end=END)


@pytest.fixture(scope="module")
def counts(source):
    return interaction_counts(source).collect().sort(KEY)


@pytest.fixture(scope="module")
def planned(counts):
    return sample_world(seed=99, days=56, end=END, plan=SamplePlan.from_frame(counts))


def test_counts_of_another_seed_repeat_the_plan(counts, planned):
    assert_frame_equal(interaction_counts(planned).collect().sort(KEY), counts)
    free = interaction_counts(sample_world(seed=99, days=56, end=END)).collect().sort(KEY)
    assert not free.equals(counts)


def test_outcome_counts_carry_the_impressions_and_positives_of_the_plan(counts, planned):
    outcomes = outcome_counts(planned).collect().filter(pl.col("granularity") == "day")
    totals = dict(outcomes.group_by("pyOutcome").agg(pl.col("record_count").sum()).iter_rows())
    assert totals["Impression"] + totals["Pending"] == counts["Impressions"].sum()
    assert totals["Clicked"] + totals["Accepted"] == counts["Positives"].sum()


def test_models_learn_from_the_responses_of_the_plan(counts, planned):
    snapshots = (
        model_snapshots(planned)
        .collect()
        .filter(pl.col("pyTreatment").is_not_null() & (pl.col("pyTreatment") != ""))
        .with_columns(Day=pl.col("pySnapshotTime").str.slice(0, 8).str.to_date("%Y%m%d"))
        .sort("pyModelID", "Day")
        .with_columns(
            Responses=pl.col("pyResponseCount").diff().over("pyModelID"),
            NewPositives=pl.col("pyPositives").diff().over("pyModelID"),
        )
        .drop_nulls("Responses")
    )
    primary = {(t.name, t.channel, t.direction, t.configuration) for t in planned.spec.treatments}
    joined = snapshots.join(
        counts,
        left_on=["Day", "pyName", "pyTreatment", "pyChannel", "pyDirection"],
        right_on=["Day", "Name", "Treatment", "Channel", "Direction"],
    ).filter(
        pl.struct("pyTreatment", "pyChannel", "pyDirection", "pyConfigurationName").map_elements(
            lambda row: tuple(row.values()) in primary, return_dtype=pl.Boolean
        )
    )
    assert joined.height > 0.9 * counts.height
    assert joined.filter(pl.col("Responses") != pl.col("Impressions")).height == 0
    assert joined.filter(pl.col("NewPositives") != pl.col("Positives")).height == 0


def test_predictions_count_the_channel_total_of_the_plan(counts, planned):
    names = {name.upper(): (channel.name, channel.direction) for channel, name in predictions(planned.spec) if channel}
    daily = (
        prediction_snapshots(planned)
        .collect()
        .filter(pl.col("pySnapshotType") == "Daily")
        .with_columns(Day=pl.col("pySnapShotTime").str.slice(0, 8).str.to_date("%Y%m%d"))
    )
    expected = {
        (day, channel, direction): total
        for day, channel, direction, total in counts.group_by("Day", "Channel", "Direction")
        .agg(pl.col("Impressions").sum())
        .iter_rows()
    }
    checked = 0
    for model_id, day, count in daily.select("pyModelId", "Day", "pyCount").iter_rows():
        name = model_id.rsplit("!", 1)[-1]
        if name in names:
            assert count == expected[(day, *names[name])]
            checked += 1
    assert checked == len(expected)


def test_a_day_without_a_row_for_an_action_has_no_volume_for_it(counts, source):
    action = counts["ActionID"][0]
    day = counts.filter(pl.col("ActionID") == action)["Day"].max()
    world = sample_world(
        seed=3,
        days=56,
        end=END,
        plan=SamplePlan.from_frame(counts.filter((pl.col("ActionID") != action) | (pl.col("Day") != day))),
    )
    there = interaction_counts(world).collect().filter((pl.col("ActionID") == action) & (pl.col("Day") == day))
    assert there.height > 0
    assert there["Impressions"].sum() == 0


def test_a_day_without_rows_inside_the_plan_is_a_quiet_day(counts):
    quiet = END - timedelta(days=20)
    holed = counts.filter((pl.col("Day") != quiet) | (pl.col("Channel") != "Web"))
    world = sample_world(seed=3, days=56, end=END, plan=SamplePlan.from_frame(holed))
    that_day = interaction_counts(world).collect().filter(pl.col("Day") == quiet)
    assert that_day.filter(pl.col("Channel") == "Web")["Impressions"].sum() == 0
    assert_frame_equal(
        that_day.filter(pl.col("Channel") != "Web").sort(KEY),
        counts.filter((pl.col("Day") == quiet) & (pl.col("Channel") != "Web")),
    )
    web = [name.upper() for channel, name in predictions(world.spec) if channel and channel.name == "Web"]
    daily = (
        prediction_snapshots(world)
        .collect()
        .filter(
            (pl.col("pySnapshotType") == "Daily")
            & pl.col("pySnapShotTime").str.starts_with(f"{quiet:%Y%m%d}")
            & pl.col("pyModelId").str.ends_with(web[0])
        )
    )
    assert daily["pyCount"].to_list() == [0.0]


def test_days_that_the_plan_does_not_cover_are_simulated(counts):
    cut = END - timedelta(days=13)
    world = sample_world(seed=7, days=56, end=END, plan=SamplePlan.from_frame(counts.filter(pl.col("Day") > cut)))
    result = interaction_counts(world).collect().sort(KEY)
    assert_frame_equal(result.filter(pl.col("Day") > cut), counts.filter(pl.col("Day") > cut))
    assert result.filter(pl.col("Day") <= cut)["Impressions"].sum() > 0


def test_action_level_rows_are_divided_over_the_treatments(counts):
    by_action = counts.group_by("Day", "Channel", "Direction", "Issue", "Group", "Name").agg(
        pl.col("Impressions").sum(), pl.col("Positives").sum()
    )
    world = sample_world(seed=11, days=56, end=END, plan=SamplePlan.from_frame(by_action))
    result = (
        interaction_counts(world)
        .collect()
        .group_by("Day", "Channel", "Direction", "Issue", "Group", "Name")
        .agg(pl.col("Impressions").sum(), pl.col("Positives").sum())
    )
    order = ["Day", "Channel", "Direction", "Issue", "Group", "Name"]
    assert_frame_equal(result.sort(order), by_action.sort(order))


def test_positives_and_performance_are_optional_and_performance_is_taken(counts, planned):
    plan = SamplePlan.from_frame(counts.drop("Positives").with_columns(Performance=pl.lit(61.5)))
    world = sample_world(seed=5, days=56, end=END, plan=plan)
    result = interaction_counts(world).collect().sort(KEY)
    assert result["Impressions"].equals(counts["Impressions"])
    assert not result["Positives"].equals(counts["Positives"])
    snapshots = model_snapshots(world).collect().filter(pl.col("pyTreatment").is_not_null())
    primary = {t.configuration for t in world.spec.treatments}
    last = snapshots.filter(
        pl.col("pyConfigurationName").is_in(list(primary))
        & (pl.col("pySnapshotTime") == pl.col("pySnapshotTime").max())
    )
    assert (last["pyPerformance"] * (100 if last["pyPerformance"].max() <= 1 else 1)).round(1).mode().to_list() == [
        61.5
    ]


def test_a_propensity_of_the_plan_is_carried_by_the_outcome_counts(counts, planned):
    given = counts.with_columns(Propensity=pl.lit(0.25)).filter(pl.col("Impressions") > 0)
    world = sample_world(seed=99, days=56, end=END, plan=SamplePlan.from_frame(given))
    shown = outcome_counts(world).collect().filter(pl.col("pyOutcome").is_in(["Impression", "Pending"]))
    average = shown["pyPropensity"].sum() / shown["record_count"].sum()
    assert average == pytest.approx(0.25)
    assert (shown["pyPropensity"] / shown["record_count"]).is_between(0.2499, 0.2501).all()
    # The counts stay those of the plan, and a plan without the column gives other propensities.
    assert_frame_equal(interaction_counts(world).collect().sort(KEY), interaction_counts(planned).collect().sort(KEY))
    free = outcome_counts(planned).collect().filter(pl.col("pyOutcome").is_in(["Impression", "Pending"]))
    assert free["pyPropensity"].sum() / free["record_count"].sum() < 0.2


def test_rows_that_add_up_average_their_propensity_by_impressions(counts):
    first = counts.filter(pl.col("Impressions") > 0).head(1)
    low = first.with_columns(Impressions=pl.lit(300), Positives=pl.lit(3), Propensity=pl.lit(0.1))
    high = low.with_columns(Treatment=pl.lit(None, pl.Utf8), Impressions=pl.lit(100), Propensity=pl.lit(0.5))
    rest = counts.join(first, on=KEY, how="anti").with_columns(Propensity=pl.lit(None, pl.Float64))
    plan = SamplePlan.from_frame(pl.concat([rest, low, high], how="diagonal_relaxed"))
    resolved = resolved_plan(sample_world(seed=99, days=56, end=END, plan=plan))
    day = (first["Day"][0] - (END - timedelta(days=55))).days
    treatment = first["TreatmentID"][0]
    key = (first["Channel"][0], first["Direction"][0])
    extra = resolved.treatments_shown(key, day)[first["ActionID"][0]][treatment] - 300
    assert extra > 0
    assert resolved.propensity(treatment, day) == pytest.approx((300 * 0.1 + extra * 0.5) / (300 + extra))
    assert resolved.propensity("no such treatment", day) is None


def test_the_window_follows_the_plan(counts):
    month = counts.filter(pl.col("Day") >= date(2026, 11, 3)).filter(pl.col("Day") <= date(2026, 11, 25))
    world = sample_world(seed=5, plan=SamplePlan.from_frame(month))
    assert world.calendar.end == END
    assert world.days == 56
    long = sample_world(seed=5, days=70, end=END, plan=SamplePlan.from_frame(month))
    assert long.days == 70
    with pytest.raises(ValueError, match="does not contain the plan"):
        sample_world(seed=5, days=56, end=date(2026, 11, 22), plan=SamplePlan.from_frame(month))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda f: f.drop("Impressions"), "lacks the column"),
        (lambda f: f.with_columns(Impressions=-pl.col("Impressions") - 1), "plan row"),
        (lambda f: f.with_columns(Positives=pl.col("Impressions") + 1), "plan row"),
        (lambda f: pl.concat([f, f.head(1)]), "plan row"),
        (lambda f: f.with_columns(Performance=pl.lit(101.0)), "plan row"),
        (lambda f: f.head(0), "at least one row"),
        (lambda f: f.with_columns(Impressions=pl.lit("many")), "wrong type"),
        (lambda f: f.with_columns(Propensity=pl.lit(1.5)), "Propensity outside 0 to 1"),
    ],
)
def test_a_plan_that_is_wrong_in_itself_is_refused(counts, change, message):
    with pytest.raises(ValueError, match=message):
        SamplePlan.from_frame(change(counts.head(50)))


@pytest.mark.parametrize(
    "change",
    [
        lambda f: f.with_columns(Name=pl.lit("No such action")),
        lambda f: f.with_columns(Channel=pl.lit("Carrier pigeon")),
        lambda f: f.with_columns(Treatment=pl.col("Treatment") + " no such treatment"),
        lambda f: f.with_columns(Configuration=pl.lit("No such configuration")),
    ],
)
def test_a_plan_that_does_not_fit_the_world_is_refused_with_examples(counts, change):
    plan = SamplePlan.from_frame(change(counts.head(50)))
    with pytest.raises(ValueError, match="does not fit the specification and window.*for example"):
        interaction_counts(sample_world(seed=5, days=56, end=END, plan=plan))


def test_a_row_on_a_day_before_the_action_starts_is_refused(counts):
    late = counts.filter(pl.col("Name") == "DeviceInsurance").head(1).with_columns(Day=pl.lit(END - timedelta(days=30)))
    plan = SamplePlan.from_frame(late)
    with pytest.raises(ValueError, match="a day on which the model of that action does not run"):
        interaction_counts(sample_world(seed=5, days=56, end=END, plan=plan))


def test_rows_for_a_multi_channel_configuration_are_per_action(counts):
    rows = counts.head(20).with_columns(Configuration=pl.lit("OmniAdaptiveModel"))
    with pytest.raises(ValueError, match="a treatment on a multi-channel configuration"):
        interaction_counts(sample_world(seed=5, days=56, end=END, plan=SamplePlan.from_frame(rows)))
    row = rows.head(1).drop("Treatment")
    world = sample_world(seed=5, days=56, end=END, plan=SamplePlan.from_frame(row))
    given = resolved_plan(world)
    counts_given = given.counts if given else {}
    assert [days for key, days in counts_given.items() if key[0] == "OmniAdaptiveModel"] == [
        {world.dates.index(row["Day"][0]): (row["Impressions"][0], row["Positives"][0], None)}
    ]


def test_an_action_row_and_a_treatment_row_on_the_same_day_add_up(counts):
    one = counts.filter(pl.col("Impressions") > 0).head(1)
    action_row = one.drop("Treatment", "Positives").with_columns(Treatment=pl.lit(None, pl.String))
    world = sample_world(
        seed=5,
        days=56,
        end=END,
        plan=SamplePlan.from_frame(
            pl.concat([one.drop("Positives"), action_row.select(one.drop("Positives").columns)])
        ),
    )
    there = (
        interaction_counts(world)
        .collect()
        .filter(
            (pl.col("Day") == one["Day"][0])
            & (pl.col("ActionID") == one["ActionID"][0])
            & (pl.col("Channel") == one["Channel"][0])
        )
    )
    assert there["Impressions"].sum() == 2 * one["Impressions"][0]


def test_a_split_stays_under_its_caps():
    assert _split(3, [1.0, 1.0], [1, 5]) == [1, 2]
    assert _split(0, [1.0, 1.0]) == [0, 0]


def test_demo_data_takes_a_frame_and_a_file(counts, tmp_path):
    from_frame = demo_data(plan=counts, seed=21, end=END)
    assert_frame_equal(from_frame.interaction_counts.collect().sort(KEY), counts)
    file = tmp_path / "plan.parquet"
    counts.write_parquet(file)
    from_file = demo_data(plan=file, seed=22, end=END)
    assert_frame_equal(from_file.interaction_counts.collect().sort(KEY), counts)
    assert from_frame.datamart.model_data.select(pl.len()).collect().item() > 0
    with pytest.raises(ValueError, match="fixed settings"):
        demo_data(source="snapshot", plan=counts)


# The sampled interactions follow the proportions of the plan.

LATE = date(2026, 11, 16)


def _exposures(world, n=20000):
    from pdstools.sample_data._ih import simulate_decisions

    rows = [
        (world.dates[d.day], d.channel.name, d.channel.direction, e.offer.candidate.action.name, e.offer.treatment.name)
        for d in simulate_decisions(world, n)
        for e in d.exposures
    ]
    return pl.DataFrame(rows, schema=["Day", "Channel", "Direction", "Name", "Treatment"], orient="row")


@pytest.fixture(scope="module")
def late(counts):
    return counts.filter(pl.col("Day") >= LATE)


@pytest.fixture(scope="module")
def free_exposures():
    return _exposures(sample_world(seed=8, days=56, end=END))


def _share(frame, condition):
    return frame.filter(condition).height / frame.height


def test_interactions_shift_to_the_days_the_plan_makes_busy(late, free_exposures):
    plan = SamplePlan.from_frame(late.with_columns(pl.col("Impressions") * 10, pl.col("Positives") * 10))
    planned = _exposures(sample_world(seed=8, days=56, end=END, plan=plan))
    assert 0.2 < _share(free_exposures, pl.col("Day") >= LATE) < 0.3
    assert _share(planned, pl.col("Day") >= LATE) > 0.7


def test_interactions_show_an_action_in_proportion_to_the_plan(late, free_exposures):
    web = late.filter(pl.col("Channel") == "Web").group_by("Name").agg(pl.col("Impressions").sum()).sort("Impressions")
    name = web["Name"][5]
    boosted = late.with_columns(
        Impressions=pl.when(pl.col("Name") == name).then(pl.col("Impressions") * 20).otherwise(pl.col("Impressions")),
        Positives=pl.lit(None, pl.Int64),
    )
    planned = _exposures(sample_world(seed=8, days=56, end=END, plan=SamplePlan.from_frame(boosted)))
    on_web = (pl.col("Channel") == "Web") & (pl.col("Day") >= LATE)
    before = _share(free_exposures.filter(on_web), pl.col("Name") == name)
    after = _share(planned.filter(on_web), pl.col("Name") == name)
    assert after > 5 * max(before, 0.0005)
    early = (pl.col("Channel") == "Web") & (pl.col("Day") < LATE)
    assert _share(planned.filter(early), pl.col("Name") == name) < 5 * max(before, 0.0005)


def test_interactions_do_not_show_what_the_plan_leaves_out(late, free_exposures):
    busiest = free_exposures.filter(pl.col("Day") >= LATE).group_by("Channel", "Name").len().sort("len")
    channel, name, _ = busiest.row(-1)
    without = late.filter((pl.col("Channel") != channel) | (pl.col("Name") != name))
    planned = _exposures(sample_world(seed=8, days=56, end=END, plan=SamplePlan.from_frame(without)))
    there = (pl.col("Channel") == channel) & (pl.col("Name") == name)
    assert planned.filter(there & (pl.col("Day") >= LATE)).height == 0
    assert planned.filter(there & (pl.col("Day") < LATE)).height > 0


def test_interactions_take_the_treatments_of_the_plan(late):
    per_action = late.group_by("Channel", "Direction", "Name").agg(pl.col("Treatment").n_unique().alias("n"))
    several = per_action.filter(pl.col("n") > 1)
    assert several.height > 0
    first = late.group_by("Channel", "Direction", "Name").agg(pl.col("Treatment").min().alias("Kept"))
    one_each = late.join(first, on=["Channel", "Direction", "Name"]).filter(pl.col("Treatment") == pl.col("Kept"))
    planned = _exposures(sample_world(seed=8, days=56, end=END, plan=SamplePlan.from_frame(one_each.drop("Kept"))))
    shown = planned.filter(pl.col("Day") >= LATE).join(first, on=["Channel", "Direction", "Name"])
    assert shown.height > 1000
    assert shown.filter(pl.col("Treatment") != pl.col("Kept")).height == 0
