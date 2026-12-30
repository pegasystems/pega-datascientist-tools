"""Planted outcomes of the Impact Analyzer experiments."""

from dataclasses import replace
from datetime import date

import polars as pl
import pytest
from pdstools.sample_data import DEFAULT_SPEC, DEMO_EXPERIMENTS, ExperimentLift, SampleSpec
from pdstools.sample_data._ih import interaction_history, simulate_decisions
from pdstools.sample_data._outcomes import POSITIVE_OUTCOME
from pdstools.sample_data._world import sample_world

INTERACTIONS = 30_000
END = date(2026, 11, 8)
TEST_GROUP = {"ModelControl_1": "ModelControl_2"}


def _world(experiments=()):
    return sample_world(seed=7, days=56, end=END, spec=replace(DEFAULT_SPEC, experiments=experiments))


def _expected(world):
    """Impressions, expected accepts and expected value per control group and channel."""
    totals: dict[tuple[str, str], list[float]] = {}
    for decision in simulate_decisions(world, INTERACTIONS):
        total = totals.setdefault((decision.group, decision.channel.name), [0.0, 0.0, 0.0])
        for exposure in decision.exposures:
            total[0] += 1
            total[1] += exposure.accept
            total[2] += exposure.accept * exposure.offer.candidate.value
    return totals


def _lifts(totals, group, channel):
    test, control = totals[(TEST_GROUP.get(group, "NBA"), channel)], totals[(group, channel)]
    engagement = (test[1] / test[0]) / (control[1] / control[0]) - 1
    value = (test[2] / test[0]) / (control[2] / control[0]) - 1
    return engagement, value


@pytest.fixture(scope="module")
def planted():
    return _expected(_world(DEMO_EXPERIMENTS))


@pytest.mark.parametrize("channel", ["Web", "Mobile"])
@pytest.mark.parametrize("lift", DEMO_EXPERIMENTS, ids=lambda lift: lift.control_group)
def test_the_expected_lifts_of_a_channel_are_the_planted_ones(planted, lift, channel):
    group = "ModelControl_1" if lift.control_group == "ModelControl" else lift.control_group
    engagement, value = _lifts(planted, group, channel)
    assert engagement == pytest.approx(lift.engagement_lift, abs=0.005)
    assert value == pytest.approx(lift.value_lift, abs=0.005)


def test_without_planted_lifts_the_lift_comes_out_of_the_simulation():
    engagement, _ = _lifts(_expected(_world()), "NBAPrioritization", "Web")
    assert engagement != pytest.approx(1.7, abs=0.05)


def test_a_lift_for_one_channel_wins_over_the_general_one():
    experiments = (
        ExperimentLift("LeverPriority", -0.15, -0.2),
        ExperimentLift("LeverPriority", 0.4, 0.3, channel="Web"),
    )
    totals = _expected(_world(experiments))
    assert _lifts(totals, "LeverPriority", "Web") == pytest.approx((0.4, 0.3), abs=0.005)
    assert _lifts(totals, "LeverPriority", "Mobile") == pytest.approx((-0.15, -0.2), abs=0.005)


def test_planting_changes_only_the_responses_of_the_steered_control_groups():
    experiments = (ExperimentLift("LeverPriority", -0.15, -0.2),)
    plain = interaction_history(_world(), INTERACTIONS).collect()
    steered = interaction_history(_world(experiments), INTERACTIONS).collect()
    other = pl.col("MktValue") != "NBAHealth_LeverPriority"
    assert steered.filter(other).equals(plain.filter(other))
    shown = pl.col("pyOutcome").is_in(["Impression", "Pending"])
    keys = ["pxInteractionID", "pyName", "pyTreatment"]
    assert steered.filter(~other & shown).select(keys).equals(plain.filter(~other & shown).select(keys))
    assert not steered.filter(~other).equals(plain.filter(~other))


@pytest.mark.parametrize(
    ("lift", "message"),
    [
        (ExperimentLift("Unknown", 0.1, 0.1), "is not an experiment"),
        (ExperimentLift("LeverPriority", -1.0, 0.1), "engagement lift"),
        (ExperimentLift("LeverPriority", 0.1, float("nan")), "value lift"),
        (ExperimentLift("LeverPriority", 0.1, 0.1, channel="Fax"), "unknown channel"),
        (ExperimentLift("LeverPriority", 0.1, 0.1, direction="Inbound"), "direction without a channel"),
    ],
)
def test_a_wrong_lift_is_refused(lift, message):
    with pytest.raises(ValueError, match=message):
        SampleSpec(experiments=(lift,))


def test_two_lifts_for_the_same_experiment_and_channel_are_refused():
    lift = ExperimentLift("LeverPriority", 0.1, 0.1)
    with pytest.raises(ValueError, match="two lifts"):
        SampleSpec(experiments=(lift, lift))


def test_a_planted_arm_gets_its_expected_number_of_positive_outcomes():
    """The small arms of a planted experiment are evened out, so the lift shows in a small sample."""
    positives = set(POSITIVE_OUTCOME.values())
    expected: dict[tuple[str, str], float] = {}
    realised: dict[tuple[str, str], int] = {}
    for decision in simulate_decisions(_world(DEMO_EXPERIMENTS), INTERACTIONS):
        key = (decision.group, decision.channel.name)
        for exposure in decision.exposures:
            expected[key] = expected.get(key, 0.0) + exposure.accept
            realised[key] = realised.get(key, 0) + any(event[1] in positives for event in exposure.events)
    small_arms = [key for key in expected if key[0] != "NBA"]
    assert {group for group, _ in small_arms} == {
        "NBAPrioritization",
        "PropensityPriority",
        "LeverPriority",
        "EngagementPolicy",
        "ModelControl_1",
        "ModelControl_2",
    }
    for key in small_arms:
        assert realised[key] == pytest.approx(expected[key], abs=2.0), key
    # The large test arm stays a plain draw.
    nba = [key for key in expected if key[0] == "NBA"]
    assert max(abs(realised[key] - expected[key]) for key in nba) > 2.0
