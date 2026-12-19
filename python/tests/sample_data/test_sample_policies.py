"""Planted engagement policies on subject attributes."""

from dataclasses import replace

import polars as pl
import pytest
from pdstools.sample_data import PolicyRule, SampleSpec
from pdstools.sample_data._decisions import decision_funnel
from pdstools.sample_data._ih import simulate_decisions
from pdstools.sample_data._policies import Policies
from pdstools.sample_data._world import sample_world

INTERACTIONS = 20_000
DECISIONS = 2_000
LOANS = PolicyRule("Customer.MKTCLVValue", "eligibility", below=1000, group="Loans")
CARDS = PolicyRule("Customer.MKTCLVValue", "suitability", above=10000, group="CreditCards")


@pytest.fixture(scope="module")
def world():
    return sample_world(end="canonical", spec=replace(SampleSpec(), policies=(LOANS, CARDS)))


@pytest.fixture(scope="module")
def funnel(world) -> pl.DataFrame:
    return decision_funnel(world, INTERACTIONS, DECISIONS).collect()


def _blocked(world, funnel: pl.DataFrame, group: str, kind: int) -> pl.DataFrame:
    """Funnel rows of one group, with whether the planted rule blocks the subject."""
    policies = Policies(world)
    action = next(a for a in world.spec.actions if a.group == group)
    subjects = funnel["Primary_pySubjectID"].unique().to_list()
    blocked = [s for s in subjects if policies.passes(int(s[5:]), action)[kind] is False]
    return funnel.filter(pl.col("pyGroup") == group).with_columns(blocked=pl.col("Primary_pySubjectID").is_in(blocked))


def test_a_world_without_rules_is_unchanged():
    plain = decision_funnel(sample_world(end="canonical"), INTERACTIONS, DECISIONS).collect()
    again = decision_funnel(sample_world(end="canonical", spec=SampleSpec()), INTERACTIONS, DECISIONS).collect()
    assert plain.equals(again)


def test_the_rule_decides_who_leaves_at_its_stage(world, funnel):
    rows = _blocked(world, funnel, "Loans", 0)
    at_stage = rows.filter(pl.col("Stage_pyName") == "IssueGroupEligibility")
    assert at_stage.height > 100
    assert at_stage["blocked"].all()


def test_a_blocked_subject_never_passes_an_eligibility_rule(world, funnel):
    rows = _blocked(world, funnel, "Loans", 0)
    order = rows.filter(pl.col("Stage_pyName") == "IssueGroupEligibility")["Stage_pyOrder"][0]
    later = rows.filter(pl.col("Stage_pyOrder") > order)
    assert later.height > 100
    assert not later["blocked"].any()


def test_a_blocked_offer_is_shown_only_where_the_policies_are_relaxed(world):
    policies = Policies(world)
    seen = shown = 0
    for decision in simulate_decisions(world, INTERACTIONS):
        subject = int(decision.subject_id[5:])
        exposed = {id(e.offer) for e in decision.exposures}
        for offer in decision.offers:
            if policies.passes(subject, offer.candidate.action)[2] is False:
                seen += 1
                assert not offer.suitable
                if id(offer) in exposed:
                    shown += 1
                    # The engagement policy control group tests only eligibility, and
                    # a decision without any passing offer falls back to what it has.
                    assert decision.group == "EngagementPolicy" or not any(o.passes for o in decision.offers)
    assert seen > 100
    assert shown < seen / 20


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        (PolicyRule("Customer.Unknown", below=1), "needs a subject predictor"),
        (PolicyRule("Customer.MKTCLVValue", below=1, equals="x"), "not both"),
        (PolicyRule("Customer.MKTCLVValue", equals="x"), "does not fit its data type"),
        (PolicyRule("Customer.MKTCLVValue", below=1, group="NoSuchGroup"), "covers no action"),
    ],
)
def test_invalid_rule_is_refused(rule, message):
    with pytest.raises(ValueError, match=message):
        replace(SampleSpec(), policies=(rule,))
