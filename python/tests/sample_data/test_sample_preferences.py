"""Planted preferences of subjects for offers."""

from dataclasses import replace
from math import exp

import polars as pl
import pytest
from pdstools import demo_data
from pdstools.sample_data import UPLUS_BANK_PREFERENCES, Preference, SampleSpec, uplus_bank_spec
from pdstools.sample_data._preferences import describe
from pdstools.sample_data._random import entity_rng
from pdstools.sample_data._subjects import predictor_value, subject_attributes, subject_predictors

INTERACTIONS = 30_000
STUDENTS = Preference("Customer.IsStudent", 1.0, equals=True, group="CreditCards", phrase="for students")
LOANS = Preference("Customer.NumLoanAccount", -0.8, above=3, group="Loans")


@pytest.fixture(scope="module")
def plain() -> pl.DataFrame:
    return demo_data(interactions=INTERACTIONS).training_set().collect()


@pytest.fixture(scope="module")
def planted() -> pl.DataFrame:
    spec = replace(SampleSpec(), preferences=(STUDENTS, LOANS))
    return demo_data(interactions=INTERACTIONS, spec=spec).training_set().collect()


def _ratio(rows: pl.DataFrame, group: str, matches: pl.Expr) -> float:
    """Mean true accept chance of matching subjects over that of the others, for one group of offers."""
    means = (
        rows.filter(pl.col("Group") == group)
        .filter(matches.is_not_null())
        .group_by(matches.alias("matches"))
        .agg(pl.col("Propensity").mean())
        .sort("matches")["Propensity"]
    )
    return means[1] / means[0]


def test_matching_subjects_accept_matching_offers_more_often(planted):
    ratio = _ratio(planted, "CreditCards", pl.col("Customer.IsStudent") == "true")
    # Below the planted factor, because offers a subject likes less are shown only when the rest is in their favour.
    assert 1.6 < ratio < exp(STUDENTS.effect) * 1.05


def test_negative_preference_lowers_the_accept_chance(planted):
    ratio = _ratio(planted, "Loans", pl.col("Customer.NumLoanAccount") >= LOANS.above)
    assert exp(LOANS.effect) * 0.95 < ratio < 0.75


def test_without_preferences_subjects_respond_alike(plain):
    assert _ratio(plain, "CreditCards", pl.col("Customer.IsStudent") == "true") == pytest.approx(1.0, abs=0.08)
    assert _ratio(plain, "Loans", pl.col("Customer.NumLoanAccount") >= LOANS.above) == pytest.approx(1.0, abs=0.08)


def test_offers_outside_the_preferences_keep_their_chance(planted):
    ratio = _ratio(planted, "Savings", pl.col("Customer.IsStudent") == "true")
    assert ratio == pytest.approx(1.0, abs=0.08)


def test_overall_accept_rate_stays(plain, planted):
    assert planted["Propensity"].mean() == pytest.approx(plain["Propensity"].mean(), rel=0.05)


def test_outcomes_follow_the_planted_pattern(planted):
    cards = planted.filter(pl.col("Group") == "CreditCards", pl.col("Customer.IsStudent").is_not_null())
    rates = cards.group_by("Customer.IsStudent").agg(pl.col("Accepted").mean()).sort("Customer.IsStudent")
    assert rates["Customer.IsStudent"].to_list() == ["false", "true"]
    assert rates["Accepted"][1] > 1.4 * rates["Accepted"][0]


def test_training_set_is_the_interaction_history(planted):
    spec = replace(SampleSpec(), preferences=(STUDENTS, LOANS))
    history = demo_data(interactions=INTERACTIONS, spec=spec).ih.data.collect()
    accepted = history.filter(pl.col("Outcome").is_in(["Clicked", "Accepted"]))
    assert planted["InteractionID"].n_unique() == history["InteractionID"].n_unique()
    assert planted["Accepted"].sum() == accepted.height


def test_subject_has_the_same_attributes_in_every_row(planted):
    per_subject = planted.group_by("SubjectID").agg(pl.col("Customer.AnnualIncome").n_unique(), pl.len())
    assert per_subject["len"].max() > 1
    assert per_subject["Customer.AnnualIncome"].max() == 1


def test_fast_draw_gives_the_values_of_the_plain_draw():
    world = demo_data(interactions=100).world
    rng = entity_rng(world.seed, "explanations", "subject", "CUST-0000042")
    expected = {p.id: predictor_value(p, rng) for p in subject_predictors(world.spec)}
    assert subject_attributes(world, "CUST-0000042") == expected
    assert expected["Customer.CLV"] == "High"
    assert expected["Customer.MKTCLVValue"] == 55340.0


def test_descriptions_carry_the_phrase_of_a_matching_preference():
    spec = replace(SampleSpec(), preferences=(STUDENTS, LOANS))
    world = demo_data(interactions=100, spec=spec).world
    card = next(a for a in spec.actions if a.group == "CreditCards")
    saving = next(a for a in spec.actions if a.group == "Savings")
    assert describe(world, card, "Web").endswith("in Sales, for students.")
    assert "students" not in describe(world, saving, "Web")
    assert describe(world, saving, "Web").endswith("an offer from Savings in Sales.")


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        (Preference("Customer.Unknown", 1.0, equals=True), "needs a subject predictor"),
        (Preference("Customer.Age", 1.0, above=30), "needs a predictor with values"),
        (Preference("Customer.IsStudent", 1.0), "needs below or above, or equals"),
        (Preference("Customer.IsStudent", 1.0, above=1), "does not fit its data type"),
        (Preference("Customer.AnnualIncome", float("nan"), above=1), "needs a finite effect"),
    ],
)
def test_invalid_preference_is_refused(rule, message):
    with pytest.raises(ValueError, match=message):
        replace(SampleSpec(), preferences=(rule,))


def test_uplus_bank_preferences_are_planted_on_request():
    assert uplus_bank_spec().preferences == ()
    spec = uplus_bank_spec(preferences=True)
    assert spec.preferences == UPLUS_BANK_PREFERENCES
    rows = demo_data(interactions=INTERACTIONS, spec=spec).training_set().collect()
    student_offers = rows.filter(pl.col("Name").str.contains("Student"), pl.col("Customer.IsStudent").is_not_null())
    means = student_offers.group_by("Customer.IsStudent").agg(pl.col("Propensity").mean()).sort("Customer.IsStudent")
    assert means["Propensity"][1] > 1.8 * means["Propensity"][0]
    assert student_offers["ActionDescription"].str.contains("for students").all()
