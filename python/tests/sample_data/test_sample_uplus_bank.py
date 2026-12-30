"""The U+ Bank specification: a worked example of a caller's catalog that gives every view."""

import warnings
from collections import Counter

import polars as pl
import pytest
from pdstools.sample_data import demo_data, uplus_bank_spec
from pdstools.sample_data._decisions import decision_funnel
from pdstools.sample_data._world import sample_world

INTERACTIONS = 20_000
DROPPED = "Acquire/CheckingAccount/PetInsuranceReminder"


@pytest.fixture(scope="module")
def spec():
    return uplus_bank_spec()


@pytest.fixture(scope="module")
def demo(spec):
    return demo_data(spec=spec, end="canonical", interactions=INTERACTIONS, decisions=1_000)


def test_catalog_is_pinned(spec):
    assert [(c.name, c.direction) for c in spec.channels] == [
        ("Web", "Inbound"),
        ("Mobile", "Inbound"),
        ("Retail", "Inbound"),
        ("Push", "Outbound"),
    ]
    assert (len(spec.actions), len(spec.treatments)) == (153, 605)
    assert Counter(t.channel for t in spec.treatments) == {"Web": 154, "Mobile": 151, "Push": 151, "Retail": 149}
    assert len({a.issue for a in spec.actions}) == 8
    assert len({(a.issue, a.group) for a in spec.actions}) == 28
    assert [c.name for c in spec.configurations] == [
        "Web_Click_Through_Rate_GB",
        "Mobile_Click_Through_Rate_GB",
        "Retail_Click_Through_Rate_GB",
        "Push_Click_Through_Rate_GB",
    ]
    assert {c.technique for c in spec.configurations} == {"GradientBoost"}
    assert (spec.application, spec.application_version, spec.subject_type) == (
        "UBank",
        "01.01.01",
        "UPlus-UBank-Data-Customer",
    )
    assert [(s.name, s.channel, s.action_id) for s in spec.stories] == [
        ("channel_outage", "Push", None),
        ("action_drop", "Web", DROPPED),
    ]
    assert spec.cases == ()
    assert uplus_bank_spec() is spec


def test_every_view_is_generated_without_warnings(demo):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        models = demo.datamart.model_data.collect()
        binning = demo.datamart.predictor_data.collect()
        prediction = demo.prediction.predictions.collect()
        ih = demo.ih.data.collect()
        funnel = demo.decision_analyzer.decision_data.collect()
        overall = demo.explanations.overall.collect()
    assert models["ModelID"].n_unique() == 605
    assert set(models["Channel"]) == {"Web", "Mobile", "Retail", "Push"}
    assert binning.height > 0
    assert prediction.height > 0
    assert set(ih["Channel"]) == {"Web", "Mobile", "Retail", "Push"}
    assert funnel["Interaction ID"].n_unique() == 1_000
    assert set(funnel["Application"]) == {"UBank"}
    assert set(funnel["Subject Type"]) == {"UPlus-UBank-Data-Customer"}
    assert demo.explanations.model_name == "Web_Click_Through_Rate_GB"
    assert overall.height > 0
    actions = {(a.issue, a.group, a.name) for a in demo.world.spec.actions}
    assert set(ih.select("Issue", "Group", "Name").unique().iter_rows()) <= actions
    assert set(funnel.select("Issue", "Group", "Action").unique().iter_rows()) == actions


def test_channel_outage_shows_in_the_counts(demo):
    counts = demo.interaction_counts.collect()
    first = counts["Day"].min()
    daily = (
        counts.filter(pl.col("Channel") == "Push")
        .with_columns(day=(pl.col("Day") - first).dt.total_days())
        .group_by("day")
        .agg(pl.col("Impressions").sum())
    )
    during = daily.filter(pl.col("day").is_between(126, 132))["Impressions"].mean()
    usual = daily.filter(pl.col("day").is_between(98, 125))["Impressions"].mean()
    assert during < 0.2 * usual


def test_action_drop_shows_as_suppression(spec):
    funnel = decision_funnel(sample_world(end="canonical", spec=spec), INTERACTIONS, 4_000).collect()
    first = funnel["pxDecisionTime"].min()
    rows = funnel.filter(
        (pl.col("pyName") == "PetInsuranceReminder") & (pl.col("Primary_ContainerPayload_Channel") == "Web")
    ).with_columns(late=(pl.col("pxDecisionTime") - first).dt.total_days() >= 154)
    share = dict(
        rows.group_by("late").agg((pl.col("Stage_pyName") == "ContactPoliciesActionSuppressions").mean()).iter_rows()
    )
    assert share[True] > 0.5
    assert share[False] < 0.2
