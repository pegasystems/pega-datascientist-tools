"""The Decision Analyzer view: the funnel of the Interaction History decisions."""

import hashlib
import warnings
from dataclasses import replace
from datetime import date

import polars as pl
import pytest
from custom_catalog import SERVES, custom_specification
from pdstools.decision_analyzer.DecisionAnalyzer import DecisionAnalyzer
from pdstools.decision_analyzer.stage_grouping import NBAD_PIPELINE
from pdstools.sample_data import demo_data
from pdstools.sample_data._decisions import STAGES, decision_funnel
from pdstools.sample_data._ih import interaction_history
from pdstools.sample_data._world import sample_world
from pdstools.sample_data.schema import Story
from polars.testing import assert_frame_equal

INTERACTIONS = 5_000
DECISIONS = 500
BILL = "A:Care/Support/BillExplainer"

SCORES = ["pyModelPropensity", "FinalPropensity", "Value", "ContextWeight", "Weight", "Priority"]
FINAL_STAGES = ["ContactPoliciesActionLimits", "TreatmentPlacements", "ContactPoliciesChannelLimits", "Output"]


@pytest.fixture(scope="module")
def world():
    return sample_world(seed=7, days=56, end=date(2026, 11, 8), scale=0.5)


@pytest.fixture(scope="module")
def funnel(world):
    return decision_funnel(world, INTERACTIONS, DECISIONS).collect()


@pytest.fixture(scope="module")
def custom_world(custom_spec):
    return sample_world(end="canonical", spec=custom_spec)


@pytest.fixture(scope="module")
def custom_funnel(custom_world):
    return decision_funnel(custom_world, INTERACTIONS, DECISIONS).collect()


def _stage_counts(frame):
    return dict(frame.group_by("Stage_pyName").len().iter_rows())


def test_built_in_funnel_is_pinned(funnel):
    assert funnel.height == 44127
    assert funnel["pxInteractionID"].n_unique() == DECISIONS
    assert funnel["Primary_pySubjectID"].n_unique() == 428
    assert _stage_counts(funnel) == {
        "ActionAvailability": 7009,
        "AllActionsApplicability": 8213,
        "AllActionsEligibility": 9218,
        "AllActionsSuitability": 3642,
        "AllIssuesGroupsEligibility": 3337,
        "AllIssuesGroupsSuitability": 1892,
        "ContactPoliciesActionLimits": 693,
        "ContactPoliciesActionSuppressions": 6824,
        "ContactPoliciesChannelLimits": 697,
        "IssueGroupApplicability": 474,
        "IssueGroupEligibility": 166,
        "IssueGroupSuitability": 272,
        "Output": 566,
        "TreatmentPlacements": 1124,
    }
    assert float(funnel["Priority"].sum()) == pytest.approx(5851.765873, abs=1e-5)
    assert float(funnel["pyModelPropensity"].sum()) == pytest.approx(49.147485, abs=1e-5)
    identifiers = "\n".join(sorted(funnel["pxInteractionID"].unique()))
    assert hashlib.sha256(identifiers.encode()).hexdigest()[:16] == "03b6fd8dee4096ee"


def test_custom_funnel_is_pinned(custom_funnel):
    assert custom_funnel.height == 2980
    assert _stage_counts(custom_funnel) == {
        "AllActionsApplicability": 141,
        "AllActionsEligibility": 181,
        "AllActionsSuitability": 47,
        "AllIssuesGroupsEligibility": 87,
        "AllIssuesGroupsSuitability": 59,
        "ContactPoliciesActionLimits": 299,
        "ContactPoliciesActionSuppressions": 118,
        "ContactPoliciesChannelLimits": 346,
        "IssueGroupApplicability": 245,
        "IssueGroupEligibility": 121,
        "IssueGroupSuitability": 147,
        "Output": 559,
        "TreatmentPlacements": 630,
    }
    assert float(custom_funnel["Priority"].sum()) == pytest.approx(3118.819469, abs=1e-5)


def test_funnel_is_deterministic(world, funnel):
    assert_frame_equal(decision_funnel(world, INTERACTIONS, DECISIONS).collect(), funnel)


@pytest.mark.parametrize("name", ["funnel", "custom_funnel"])
def test_stages_are_those_of_the_strategy_framework(name, request):
    frame = request.getfixturevalue(name)
    stages = frame.select("Stage_pyName", "Stage_pyStageGroup", "Stage_pyOrder").unique()
    for stage, group, order in stages.iter_rows():
        assert STAGES[stage] == (group, order)
        assert group in NBAD_PIPELINE
    by_order = stages.sort("Stage_pyOrder")["Stage_pyStageGroup"].to_list()
    pipeline = list(NBAD_PIPELINE)
    assert [pipeline.index(g) for g in by_order] == sorted(pipeline.index(g) for g in by_order)
    assert set(frame["pxRecordType"].unique()) == {"FILTERED_OUT", "OUTPUT"}
    output = frame["pxRecordType"] == "OUTPUT"
    assert (frame.filter(output)["Stage_pyName"] == "Output").all()
    assert (frame.filter(output)["pxComponentType"] == "Result").all()
    assert (frame.filter(~output)["Stage_pyName"] != "Output").all()


@pytest.mark.parametrize(("name", "world_name"), [("funnel", "world"), ("custom_funnel", "custom_world")])
def test_output_rows_are_the_interaction_history_exposures(name, world_name, request):
    frame = request.getfixturevalue(name)
    ih = interaction_history(request.getfixturevalue(world_name), INTERACTIONS).collect()
    impression = ih.filter(pl.col("pyOutcome").is_in(["Impression", "Pending"]))
    keys = {
        "pxInteractionID": "pxInteractionID",
        "pySubjectID": "Primary_pySubjectID",
        "pyChannel": "Primary_ContainerPayload_Channel",
        "pyDirection": "Primary_ContainerPayload_Direction",
        "pyIssue": "pyIssue",
        "pyGroup": "pyGroup",
        "pyName": "pyName",
        "pyTreatment": "pyTreatment",
        "pyPropensity": "pyModelPropensity",
    }
    expected = (
        impression.filter(pl.col("pxInteractionID").is_in(frame["pxInteractionID"].unique().implode()))
        .select(pl.col(source).alias(target) for source, target in keys.items())
        .sort(pl.all())
    )
    shown = frame.filter(pl.col("pxRecordType") == "OUTPUT").select(keys.values()).sort(pl.all())
    assert shown.height > DECISIONS
    assert_frame_equal(shown, expected)


@pytest.mark.parametrize("name", ["funnel", "custom_funnel"])
def test_decisions_are_spread_over_the_window_and_complete(name, request):
    frame = request.getfixturevalue(name)
    days = frame["pxDecisionTime"].dt.date().n_unique()
    assert days >= 50
    per_decision = frame.group_by("pxInteractionID").agg(
        actions=pl.col("pyName").n_unique(),
        channels=pl.col("Primary_ContainerPayload_Channel").n_unique(),
        times=pl.col("pxDecisionTime").n_unique(),
        shown=(pl.col("pxRecordType") == "OUTPUT").sum(),
    )
    assert (per_decision["channels"] == 1).all()
    assert (per_decision["times"] == 1).all()
    assert (per_decision["shown"] >= 1).all()
    # Every action of the channel has its row, whatever became of it.
    catalog = frame.group_by("Primary_ContainerPayload_Channel", "Primary_ContainerPayload_Direction").agg(
        catalog=pl.struct("pyIssue", "pyGroup", "pyName").n_unique()
    )
    sizes = (
        frame.group_by("pxInteractionID", "Primary_ContainerPayload_Channel", "Primary_ContainerPayload_Direction")
        .agg(actions=pl.struct("pyIssue", "pyGroup", "pyName").n_unique())
        .join(catalog, on=["Primary_ContainerPayload_Channel", "Primary_ContainerPayload_Direction"])
    )
    assert (sizes["actions"] == sizes["catalog"]).all()


@pytest.mark.parametrize("name", ["funnel", "custom_funnel"])
def test_scores_and_treatments_start_where_the_framework_sets_them(name, request):
    frame = request.getfixturevalue(name)
    final = pl.col("Stage_pyName").is_in(FINAL_STAGES)
    early = frame.filter(~final)
    late = frame.filter(final)
    assert early.select(pl.col([*SCORES, "pyTreatment"]).is_null().all()).row(0) == (True,) * 7
    assert late.select(pl.col([*SCORES, "pyTreatment"]).is_not_null().all()).row(0) == (True,) * 7
    assert late.select(pl.col("pyModelPropensity", "FinalPropensity").is_between(0, 1).all()).row(0) == (True, True)
    assert (late["Priority"] > 0).all()


@pytest.mark.parametrize("name", ["funnel", "custom_funnel"])
def test_ranking_by_priority_gives_the_offers_shown(name, request):
    frame = request.getfixturevalue(name)
    ranked = frame.filter(pl.col("Priority").is_not_null()).with_columns(
        rank=pl.col("Priority").rank("ordinal", descending=True).over("pxInteractionID")
    )
    assert (ranked.filter(pl.col("rank") == 1)["pxRecordType"] == "OUTPUT").all()
    # A treatment of an action shown never outranks the treatment shown.
    siblings = ranked.filter(pl.col("Stage_pyName") == "ContactPoliciesActionLimits").join(
        ranked.filter(pl.col("pxRecordType") == "OUTPUT").select("pxInteractionID", "pyName", shown="Priority"),
        on=["pxInteractionID", "pyName"],
    )
    assert siblings.height > 0
    assert (siblings["Priority"] < siblings["shown"]).all()


def test_policy_components_follow_the_framework_names(custom_funnel):
    names = custom_funnel.select(
        "Stage_pyName", "pyIssue", "pyGroup", "pxComponentName", "pxComponentType", "pxStrategyName"
    ).unique()
    group_level = names.filter(pl.col("Stage_pyName") == "AllActionsEligibility").row(0, named=True)
    scope = f"{group_level['pyIssue']}_{group_level['pyGroup']}"
    assert group_level["pxComponentName"] == f"NBA_{scope}_E_All"
    assert group_level["pxStrategyName"] == f"NBA_{scope}_AllActions"
    assert group_level["pxComponentType"] == "Proposition Filter"
    top_level = names.filter(pl.col("Stage_pyName") == "AllIssuesGroupsSuitability")
    assert set(top_level["pxComponentName"]) == {"NBA_AllIssues_AllGroups_S_Customer"}
    action_level = names.filter(pl.col("Stage_pyName") == "IssueGroupApplicability").row(0, named=True)
    scope = f"{action_level['pyIssue']}_{action_level['pyGroup']}"
    assert action_level["pxComponentName"] == f"NBA_{scope}_A_Customer"
    assert action_level["pxStrategyName"] == f"NBA_{scope}_Customer"


def test_actions_outside_their_lifetime_stop_at_availability(world, funnel):
    unavailable = funnel.filter(pl.col("Stage_pyName") == "ActionAvailability")
    assert unavailable.height > 0
    always = {(a.issue, a.group, a.name) for a in world.spec.actions if a.start_day == 0 and a.stop_day is None}
    assert not always & set(unavailable.select("pyIssue", "pyGroup", "pyName").iter_rows())
    # An action that is unavailable on a day is not shown in that channel on that day.
    keys = ["day", "pyChannel", "pyDirection", "pyIssue", "pyGroup", "pyName"]
    shown = (
        interaction_history(world, INTERACTIONS)
        .filter(pl.col("pyOutcome").is_in(["Impression", "Pending"]))
        .with_columns(day=pl.col("pxOutcomeTime").dt.date())
        .select(keys)
        .unique()
        .collect()
    )
    blocked = unavailable.select(
        day=pl.col("pxDecisionTime").dt.date(),
        pyChannel="Primary_ContainerPayload_Channel",
        pyDirection="Primary_ContainerPayload_Direction",
        pyIssue="pyIssue",
        pyGroup="pyGroup",
        pyName="pyName",
    ).unique()
    assert blocked.join(shown, on=keys, how="inner").height == 0


def test_custom_catalog_without_lifetimes_has_no_availability_rows(custom_funnel):
    assert "ActionAvailability" not in set(custom_funnel["Stage_pyName"])


def test_action_story_shows_as_suppression(custom_spec):
    story = Story(
        "bill_drop", "Portal", "GradientBoost", 140, 42, 0, 1, False, "Shown less.", SERVES,
        action_id=BILL, volume_multiplier=0.2,
    )  # fmt: skip
    told = decision_funnel(sample_world(end="canonical", spec=replace(custom_spec, stories=(story,))), 20_000, 2_000)
    plain = decision_funnel(sample_world(end="canonical", spec=custom_spec), 20_000, 2_000)

    def suppressed(frame, during):
        first = frame.select(pl.col("pxDecisionTime").min()).collect().item()
        day = (pl.col("pxDecisionTime") - first).dt.total_days()
        rows = frame.filter(
            (pl.col("pyName") == "BillExplainer")
            & (pl.col("Primary_ContainerPayload_Channel") == "Portal")
            & (day.is_between(140, 181) == during)
        ).collect()
        return (rows["Stage_pyName"] == "ContactPoliciesActionSuppressions").mean(), rows.height

    during, decisions = suppressed(told, True)
    before, _ = suppressed(told, False)
    control, _ = suppressed(plain, True)
    assert decisions > 100
    assert during > 0.45
    assert before < 0.15
    assert control < 0.15


def test_specification_names_the_application(custom_funnel):
    constant = custom_funnel.select("pyApplication", "pyApplicationVersion", "Primary_pySubjectType").unique()
    assert constant.rows() == [("CDHSample", "01.01.01", "CDHSample-Data-Customer")]
    spec = custom_specification(
        application="Invented", application_version="02.01.01", subject_type="Invented-Data-Member"
    )
    named = decision_funnel(sample_world(end="canonical", spec=spec), 1_000, 20).collect()
    constant = named.select("pyApplication", "pyApplicationVersion", "Primary_pySubjectType").unique()
    assert constant.rows() == [("Invented", "02.01.01", "Invented-Data-Member")]
    # The names are labels only: nothing else in the view depends on them.
    labels = ["pyApplication", "pyApplicationVersion", "Primary_pySubjectType"]
    plain = decision_funnel(sample_world(end="canonical", spec=custom_specification()), 1_000, 20).collect()
    assert_frame_equal(named.drop(labels), plain.drop(labels))


@pytest.mark.parametrize("field", ["application", "application_version", "subject_type"])
@pytest.mark.parametrize("value", ["", "  ", None, 3])
def test_specification_rejects_empty_application_names(field, value):
    with pytest.raises(ValueError, match=field.replace("_", " ")):
        custom_specification(**{field: value})


@pytest.mark.parametrize(("n", "decisions"), [(0, 10), (100, 0), (100, -1)])
def test_funnel_rejects_non_positive_sizes(custom_world, n, decisions):
    with pytest.raises(ValueError, match="positive"):
        decision_funnel(custom_world, n, decisions)


def test_fewer_interactions_than_decisions_gives_every_decision(custom_world):
    frame = decision_funnel(custom_world, 50, 500).collect()
    assert frame["pxInteractionID"].n_unique() == 50


def test_decision_analyzer_reads_the_view_without_warnings(funnel):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        analyzer = DecisionAnalyzer(funnel.lazy())
        overview = analyzer.get_overview_stats()
    assert analyzer.extract_type == "decision_analyzer"
    assert analyzer.validation_error is None
    assert (overview["Decisions"], overview["Channels"]) == (DECISIONS, 4)


def test_from_mock_data_is_the_view_of_the_demo_bundle():
    arguments = {"days": 56, "seed": 7, "end": "canonical"}
    analyzer = DecisionAnalyzer.from_mock_data(n=2_000, decisions=100, **arguments)
    demo = demo_data(interactions=2_000, decisions=100, **arguments)
    mine = analyzer.decision_data.collect()
    assert mine["Interaction ID"].n_unique() == 100
    assert_frame_equal(mine, demo.decision_analyzer.decision_data.collect())
    shown = demo.ih.data.filter(pl.col("InteractionID").is_in(mine["Interaction ID"].unique().implode()))
    assert shown.select(pl.col("InteractionID").n_unique()).collect().item() == 100


def test_snapshot_source_has_no_decision_analyzer_view():
    with pytest.raises(ValueError, match="Decision Analyzer"):
        _ = demo_data(source="snapshot").decision_analyzer
