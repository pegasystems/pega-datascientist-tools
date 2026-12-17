"""The U+ Bank specification: a worked example of a caller's catalog that gives every view."""

import dataclasses
import json
import warnings
from collections import Counter

import polars as pl
import pytest
from pdstools.sample_data import ContactPolicy, EngagementPolicy, demo_data, uplus_bank_spec
from pdstools.sample_data._decisions import decision_funnel
from pdstools.sample_data._ih import interaction_history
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


def test_another_catalog_file_of_the_same_layout(tmp_path):
    catalog = {
        "application": "Invented",
        "application_version": "02.01.01",
        "subject_type": "Invented-Data-Member",
        "channels": [{"name": "Kiosk", "direction": "Inbound"}, {"name": "Kiosk", "direction": "Outbound"}],
        "actions": [
            {
                "issue": "Grow",
                "group": "Plans",
                "name": f"Plan{i}",
                "treatments": {"Kiosk/Inbound": [f"Plan{i}_A", f"Plan{i}_B"], "Kiosk/Outbound": [f"Plan{i}_C"]},
            }
            for i in range(6)
        ],
    }
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog))
    spec = uplus_bank_spec(path)
    assert (len(spec.actions), len(spec.treatments)) == (6, 18)
    assert [c.name for c in spec.configurations] == [
        "Kiosk_Inbound_Click_Through_Rate_GB",
        "Kiosk_Outbound_Click_Through_Rate_GB",
    ]
    assert spec.application == "Invented"
    demo = demo_data(spec=spec, days=56, end="canonical", interactions=1_000, decisions=50)
    assert demo.decision_analyzer.decision_data.select(pl.col("Interaction ID").n_unique()).collect().item() == 50
    assert demo.explanations.overall.select(pl.len()).collect().item() > 0


def test_subjects_of_the_catalog_are_the_subjects_of_every_view(tmp_path):
    subjects = [f"SUB-{i:03d}" for i in range(40)]
    catalog = {
        "application": "Invented",
        "application_version": "02.01.01",
        "subject_type": "Invented-Data-Member",
        "channels": [{"name": "Kiosk", "direction": "Inbound"}],
        "actions": [
            {"issue": "Grow", "group": "Plans", "name": f"Plan{i}", "treatments": {"Kiosk/Inbound": [f"Plan{i}_A"]}}
            for i in range(6)
        ],
        "subjects": subjects,
    }
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog))
    spec = uplus_bank_spec(path)
    assert spec.subject_ids == tuple(subjects)
    demo = demo_data(spec=spec, days=56, end="canonical", interactions=2_000, decisions=200)
    history = set(demo.ih.data.select("SubjectID").unique().collect().to_series())
    assert history == set(subjects)
    funnel = set(demo.decision_analyzer.decision_data.select("Subject ID").unique().collect().to_series())
    assert funnel <= set(subjects)
    explained = set(demo.explanation_rows().select("pySubjectID").unique().collect().to_series())
    assert explained <= set(subjects)


def test_without_subjects_the_customers_are_invented():
    demo = demo_data(spec=uplus_bank_spec(), days=56, end="canonical", interactions=300, decisions=10)
    assert demo.ih.data.select(pl.col("SubjectID").str.starts_with("CUST-").all()).collect().item()


@pytest.mark.parametrize("subjects", [("A", "A"), ("A", " ")])
def test_subject_identifiers_are_checked(subjects):
    with pytest.raises(ValueError, match="[Ss]ubject"):
        dataclasses.replace(uplus_bank_spec(), subject_ids=subjects)


def test_predictors_of_the_catalog_are_the_predictors_of_the_models(tmp_path):
    catalog = {
        "application": "Invented",
        "application_version": "02.01.01",
        "subject_type": "Invented-Data-Member",
        "channels": [{"name": "Kiosk", "direction": "Inbound"}],
        "actions": [
            {"issue": "Grow", "group": "Plans", "name": f"Plan{i}", "treatments": {"Kiosk/Inbound": [f"Plan{i}_A"]}}
            for i in range(6)
        ],
        "predictors": [
            {"name": "Member.Age", "type": "numeric", "range": [18, 88]},
            {"name": "Member.Score", "type": "numeric"},
            {"name": "Member.Plan", "type": "symbolic", "values": ["prepaid", "postpaid"]},
            {"name": "Member.HasApp", "type": "symbolic", "values": [True, False]},
            {"name": "Member.Segment", "type": "symbolic"},
        ],
    }
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog))
    spec = uplus_bank_spec(path)
    own = {"Member.Age", "Member.Score", "Member.Plan", "Member.HasApp", "Member.Segment"}
    families = {p.id: p.family for p in spec.predictors}
    assert own <= set(families)
    assert {family for name, family in families.items() if name not in own} == {"ih", "param"}
    assert set(spec.configurations[0].predictor_ids) == set(families)
    age = next(p for p in spec.predictors if p.id == "Member.Age")
    assert age.distribution.edges == (18, 32, 46, 60, 74, 88)

    demo = demo_data(spec=spec, days=56, end="canonical", interactions=1_000, decisions=50)
    binning = demo.datamart.predictor_data.select("PredictorName").unique().collect().to_series()
    assert own & set(binning)
    assert not any(name.startswith(("Customer.", "Account.")) for name in binning)
    active = (
        demo.datamart.predictor_data.filter(pl.col("EntryType").cast(pl.Utf8) == "Active")
        .select(pl.col("PredictorName").cast(pl.Utf8))
        .unique()
        .collect()
        .to_series()
    )
    assert own & set(active)
    explained = demo.explanation_rows().select("predictor_name").unique().collect().to_series()
    assert own & set(explained)
    explained = set(demo.explanations.overall.select("predictor_name").unique().collect().to_series())
    assert own & explained
    plans = (
        demo.explanation_rows()
        .filter(pl.col("predictor_name") == "Member.Plan")
        .select("symbolic_value")
        .unique()
        .collect()
        .to_series()
    )
    assert set(plans) - {None, ""} <= {"prepaid", "postpaid"}


def test_predictor_of_the_catalog_needs_a_known_type(tmp_path):
    catalog = {
        "application": "Invented",
        "application_version": "02.01.01",
        "subject_type": "Invented-Data-Member",
        "channels": [{"name": "Kiosk", "direction": "Inbound"}],
        "actions": [{"issue": "Grow", "group": "Plans", "name": "Plan", "treatments": {"Kiosk/Inbound": ["Plan_A"]}}],
        "predictors": [{"name": "Member.Age", "type": "integer"}],
    }
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog))
    with pytest.raises(ValueError, match="numeric or symbolic"):
        uplus_bank_spec(path)


def _policy_catalog(tmp_path, **extra):
    catalog = {
        "application": "Invented",
        "application_version": "02.01.01",
        "subject_type": "Invented-Data-Member",
        "channels": [{"name": "Kiosk", "direction": "Inbound"}],
        "actions": [
            {"issue": "Grow", "group": group, "name": f"{group}{i}", "treatments": {"Kiosk/Inbound": [f"{group}{i}_A"]}}
            for group in ("Plans", "Devices")
            for i in range(4)
        ],
        **extra,
    }
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog))
    return path


def test_offers_drop_only_on_the_criteria_of_the_catalog(tmp_path):
    path = _policy_catalog(
        tmp_path,
        action_context="Member",
        engagement_policies=[
            {"issue": "Grow", "group": "Plans", "criteria": ["Eligibility", "Suitability"]},
            {"issue": "Grow", "group": "Devices", "action": "Devices0", "criteria": ["Eligibility"]},
            {"criteria": ["Applicability"]},
        ],
    )
    world = sample_world(end="canonical", spec=uplus_bank_spec(path))
    funnel = decision_funnel(world, 20_000, 2_000).collect()
    assert funnel["ActionContext"].unique().to_list() == ["Member"]
    policies = funnel.filter(pl.col("Stage_pyStageGroup") == "EngagementPolicies")
    stages = {group: set(rows["Stage_pyName"]) for (group,), rows in policies.group_by("pyGroup", maintain_order=True)}
    assert stages["Plans"] == {"AllActionsEligibility", "AllActionsSuitability", "AllIssuesGroupsApplicability"}
    assert stages["Devices"] == {"IssueGroupEligibility", "AllIssuesGroupsApplicability"}
    own = policies.filter(pl.col("Stage_pyName") == "IssueGroupEligibility")
    assert set(own["pyName"]) == {"Devices0"}
    components = set(policies["pxComponentName"])
    assert "NBA_Grow_Devices_E_Member" in components
    assert "NBA_Grow_Plans_E_All" in components
    assert "NBA_AllIssues_AllGroups_A_Member" in components
    assert not any(name.endswith("_Customer") for name in components)


def test_without_engagement_policies_no_offer_drops_on_one(tmp_path):
    path = _policy_catalog(tmp_path, engagement_policies=[])
    world = sample_world(end="canonical", spec=uplus_bank_spec(path))
    funnel = decision_funnel(world, 20_000, 2_000).collect()
    assert funnel.filter(pl.col("Stage_pyStageGroup") == "EngagementPolicies").is_empty()
    assert set(funnel["ActionContext"]) == {"Customer"}


def test_engagement_policies_are_checked(tmp_path):
    spec = uplus_bank_spec(_policy_catalog(tmp_path))
    assert spec.engagement_policies is None
    for policy in (
        EngagementPolicy(("Relevance",), "Grow", "Plans"),
        EngagementPolicy(("Eligibility",), "Grow"),
        EngagementPolicy(("Eligibility",), "Grow", "Unknown"),
        EngagementPolicy(("Eligibility",), "Grow", "Plans", "Unknown"),
    ):
        with pytest.raises(ValueError, match="engagement policy"):
            dataclasses.replace(spec, engagement_policies=(policy,))
    with pytest.raises(ValueError, match="unique"):
        dataclasses.replace(spec, engagement_policies=(EngagementPolicy(()), EngagementPolicy(())))


_SUPPRESSED = pl.col("Stage_pyName") == "ContactPoliciesActionSuppressions"


def test_only_a_covered_action_is_held_back_by_the_contact_policies(tmp_path):
    path = _policy_catalog(
        tmp_path,
        engagement_policies=[{"criteria": ["Eligibility"]}],
        contact_policies=[
            {"channel": "Kiosk", "issue": "Grow", "group": "Plans", "action": "Plans1"},
            {"issue": "Grow", "group": "Devices"},
        ],
    )
    spec = uplus_bank_spec(path)
    held_back = decision_funnel(sample_world(end="canonical", spec=spec), 20_000, 2_000).filter(_SUPPRESSED).collect()
    assert set(held_back["pyName"]) == {"Plans1", "Devices0", "Devices1", "Devices2", "Devices3"}
    story = next(s for s in spec.stories if s.action_id is not None)
    assert spec.suppressible(next(a for a in spec.actions if a.id == story.action_id), story.channel)


def test_without_contact_policies_no_action_is_held_back(tmp_path):
    path = _policy_catalog(
        tmp_path,
        engagement_policies=[
            {"issue": "Grow", "group": "Plans", "criteria": ["Eligibility"]},
            *(
                {"issue": "Grow", "group": "Devices", "action": f"Devices{i}", "criteria": ["Suitability"]}
                for i in range(4)
            ),
        ],
        contact_policies=[],
    )
    spec = uplus_bank_spec(path)
    assert all(s.action_id is None for s in spec.stories)
    funnel = decision_funnel(sample_world(end="canonical", spec=spec), 20_000, 2_000).collect()
    assert funnel.filter(_SUPPRESSED).is_empty()
    devices = funnel.filter((pl.col("pyGroup") == "Devices") & (pl.col("Stage_pyStageGroup") == "EngagementPolicies"))
    assert set(devices["Stage_pyName"]) == {"IssueGroupSuitability"}


def test_contact_policies_are_checked(tmp_path):
    spec = uplus_bank_spec(_policy_catalog(tmp_path))
    assert spec.contact_policies is None
    for policy in (
        ContactPolicy("Unknown"),
        ContactPolicy(None, "Grow"),
        ContactPolicy(None, "Grow", "Unknown"),
        ContactPolicy(None, "Grow", "Plans", "Unknown"),
    ):
        with pytest.raises(ValueError, match="contact policy"):
            dataclasses.replace(spec, contact_policies=(policy,))
    with pytest.raises(ValueError, match="unique"):
        dataclasses.replace(spec, contact_policies=(ContactPolicy(), ContactPolicy()))
    with pytest.raises(ValueError, match="needs a contact policy"):
        dataclasses.replace(spec, contact_policies=())
    with pytest.raises(ValueError, match="nothing says why"):
        dataclasses.replace(spec, contact_policies=(), engagement_policies=(), stories=())
    unknown = tuple(dataclasses.replace(s, action_id="Unknown") for s in spec.stories if s.action_id is not None)
    assert unknown
    with pytest.raises(ValueError, match="needs an action of its channel"):
        dataclasses.replace(spec, contact_policies=(ContactPolicy(),), stories=unknown)


def test_a_decision_without_a_passing_action_has_no_offer(tmp_path):
    catalog = json.loads(_policy_catalog(tmp_path).read_text())
    catalog["channels"].append({"name": "Desk", "direction": "Inbound"})
    catalog["actions"][0]["treatments"]["Desk/Inbound"] = ["Plans0_Desk"]
    catalog["engagement_policies"] = [{"issue": "Grow", "group": "Plans", "criteria": ["Applicability"]}]
    path = tmp_path / "desk.json"
    path.write_text(json.dumps(catalog))
    spec = uplus_bank_spec(path)
    world = sample_world(end="canonical", spec=spec)
    funnel = decision_funnel(world, 2_000, 2_000).collect()
    desk = funnel.filter(pl.col("Primary_ContainerPayload_Channel") == "Desk")
    assert set(desk["Stage_pyName"]) == {"Output", "AllActionsApplicability"}
    dropped = desk.filter(pl.col("Stage_pyName") != "Output")["pxInteractionID"].unique()
    shown = funnel.filter(pl.col("Stage_pyName") == "Output")["pxInteractionID"].unique()
    assert 0.05 < len(dropped) / desk["pxInteractionID"].n_unique() < 0.3
    assert set(dropped).isdisjoint(shown)
    history = interaction_history(world, 2_000).collect()
    assert set(history["pxInteractionID"]) == set(shown)

    lenient = dataclasses.replace(spec, engagement_policies=None, contact_policies=None)
    funnel = decision_funnel(sample_world(end="canonical", spec=lenient), 2_000, 2_000).collect()
    with_offer = funnel.filter(pl.col("Stage_pyName") == "Output")["pxInteractionID"].n_unique()
    assert with_offer == funnel["pxInteractionID"].n_unique() == 2_000


def test_a_contact_policy_holds_back_the_only_action_of_a_channel(tmp_path):
    catalog = json.loads(_policy_catalog(tmp_path).read_text())
    catalog["channels"].append({"name": "Desk", "direction": "Inbound"})
    catalog["actions"][0]["treatments"]["Desk/Inbound"] = ["Plans0_Desk"]
    catalog["engagement_policies"] = [{"criteria": ["Eligibility"]}]
    path = tmp_path / "desk.json"
    path.write_text(json.dumps(catalog))
    spec = uplus_bank_spec(path)
    held_back = "ContactPoliciesActionSuppressions"

    def desk_stages(spec):
        world = sample_world(end="canonical", spec=spec)
        funnel = decision_funnel(world, 2_000, 2_000).collect()
        shown = funnel.filter(pl.col("Stage_pyName") == "Output")["pxInteractionID"].unique()
        assert set(interaction_history(world, 2_000).collect()["pxInteractionID"]) == set(shown)
        return funnel.filter(pl.col("Primary_ContainerPayload_Channel") == "Desk")["Stage_pyName"]

    assert held_back not in set(desk_stages(spec))
    covered = dataclasses.replace(spec, contact_policies=(ContactPolicy("Desk"),), stories=())
    stages = desk_stages(covered)
    assert set(stages) == {"Output", "AllIssuesGroupsEligibility", held_back}
    assert 0.03 < (stages == held_back).mean() < 0.25
