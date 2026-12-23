"""One world behind every view: an interaction, a customer and an action can be followed across them."""

from datetime import date

import polars as pl
import pytest
from pdstools.sample_data._actuals import outcome_counts
from pdstools.sample_data._decisions import decision_funnel
from pdstools.sample_data._explanations import explanation_rows
from pdstools.sample_data._ih import interaction_history
from pdstools.sample_data._valuefinder import value_finder
from pdstools.sample_data._world import sample_world

INTERACTIONS = 20_000
DECISIONS = 1_000
EXPLAINED = 400


@pytest.fixture(scope="module")
def world():
    return sample_world(seed=7, days=56, end=date(2026, 11, 8))


@pytest.fixture(scope="module")
def history(world):
    return interaction_history(world, INTERACTIONS).collect()


@pytest.fixture(scope="module")
def funnel(world):
    return decision_funnel(world, INTERACTIONS, DECISIONS).collect()


@pytest.fixture(scope="module")
def explained(world):
    return explanation_rows(world, INTERACTIONS, None, EXPLAINED).collect()


def _pairs(frame, interaction, subject):
    return frame.select(interaction=pl.col(interaction), subject=pl.col(subject)).unique()


def test_every_funnel_interaction_is_in_the_history_with_the_same_customer(history, funnel):
    known = _pairs(history, "pxInteractionID", "pySubjectID")
    followed = _pairs(funnel, "pxInteractionID", "Primary_pySubjectID")
    assert followed.height == DECISIONS
    assert followed.join(known, on=["interaction", "subject"], how="anti").height == 0


def test_the_funnel_ends_in_the_actions_that_the_history_shows(history, funnel):
    keys = ["pxInteractionID", "pyIssue", "pyGroup", "pyName"]
    shown = history.select(keys).unique()
    considered = funnel.select(keys).unique()
    in_funnel = shown.join(funnel.select("pxInteractionID").unique(), on="pxInteractionID", how="semi")
    assert in_funnel.height >= DECISIONS
    assert in_funnel.join(considered, on=keys, how="anti").height == 0


def test_every_explained_offer_is_in_the_history_with_the_same_customer(history, explained):
    known = _pairs(history, "pxInteractionID", "pySubjectID")
    followed = _pairs(explained, "pyInteractionID", "pySubjectID")
    assert followed.height == EXPLAINED
    assert followed.join(known, on=["interaction", "subject"], how="anti").height == 0


def test_value_finder_has_the_customers_of_the_history(world, history):
    customers = value_finder(world, INTERACTIONS).select(subject="CustomerID").unique().collect()
    known = history.select(subject="pySubjectID").unique()
    assert customers.height == known.height
    assert customers.join(known, on="subject", how="anti").height == 0


def test_every_view_names_only_actions_and_channels_of_the_specification(world, history, funnel):
    spec = world.spec
    known = {(m.channel, m.direction, a.issue, a.group, a.name) for a in spec.actions for m in a.channels}
    views = {
        "history": history.select("pyChannel", "pyDirection", "pyIssue", "pyGroup", "pyName"),
        "funnel": funnel.select(
            "Primary_ContainerPayload_Channel", "Primary_ContainerPayload_Direction", "pyIssue", "pyGroup", "pyName"
        ),
        "outcome counts": outcome_counts(world)
        .select("pyChannel", "pyDirection", "pyIssue", "pyGroup", "pyName")
        .collect(),
    }
    for name, frame in views.items():
        named = set(frame.unique().iter_rows())
        assert named, name
        assert named <= known, name
