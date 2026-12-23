"""Shapes of real applications: no treatments, shared treatments, own labels, several models per channel."""

import json

import polars as pl
import pytest
from pdstools.sample_data import DEFAULT_SPEC, demo_data
from pdstools.sample_data._adm import adm_models
from pdstools.sample_data._configuration_file import content, parse

END = "canonical"
KEYS = ["pyIssue", "pyGroup", "pyName"]


def _action(name, channels, **values):
    return {"issue": "Grow", "group": "Plans", "name": name, **values, "channels": channels}


def _route(channel, direction, configuration, *treatments, **values):
    route = {"channel": channel, "direction": direction, "configuration": configuration, **values}
    return {**route, "treatments": list(treatments)} if treatments else route


APPLICATION = {
    "application": "Invented",
    "application_version": "02.01.01",
    "subject_type": "Invented-Data-Member",
    "channels": [
        {
            "name": "Kiosk",
            "direction": "Inbound",
            "baseline_probability": 0.05,
            "daily_responses": 4000,
            "outcome_labels": {"positive": ["Accept"], "negative": ["Reject"]},
        },
        {"name": "Agent", "direction": "Inbound", "baseline_probability": 0.1, "daily_responses": 3000},
        {"name": "Mail", "direction": "Outbound", "baseline_probability": 0.03, "daily_responses": 9000},
    ],
    "configurations": [
        {"name": "Kiosk_Accept", "technique": "NaiveBayes", "predictor_ids": ["Member.Tenure"]},
        {
            "name": "Kiosk_Accept_GB",
            "technique": "GradientBoost",
            "predictor_ids": ["Member.Tenure"],
            "start_day": 30,
            "prehistory": False,
        },
        {
            "name": "Agent_Conversion",
            "technique": "GradientBoost",
            "predictor_ids": ["Member.Tenure"],
            "context_keys": ["pyIssue", "pyGroup", "pyName", "OfferCode"],
            "outcome_labels": {"positive": ["Conversion"], "negative": ["NoResponse", "Impression"]},
        },
        {
            "name": "Mail_Accept",
            "technique": "GradientBoost",
            "predictor_ids": ["Member.Tenure"],
            "context_keys": ["Issue", "Group", "Name"],
        },
    ],
    "predictor_groups": [{"name": "membership"}],
    "predictors": [
        {
            "id": "Member.Tenure",
            "family": "membership",
            "data_type": "numeric",
            "latent_effect_size": 0.3,
            "distribution": {"kind": "binned_numeric", "weights": [0.5, 0.3, 0.2], "edges": [0, 12, 36, 120]},
        }
    ],
    "treatments": [
        {"name": "Hero", "description": "Big picture.", "placement": "Hero", "attributes": {"tone": "warm"}}
    ],
    "actions": [
        _action(
            "FamilyPlan",
            [
                _route("Kiosk", "Inbound", "Kiosk_Accept", "Hero", challenger_configuration="Kiosk_Accept_GB"),
                _route("Agent", "Inbound", "Agent_Conversion"),
                _route("Mail", "Outbound", "Mail_Accept", "Hero", {"name": "Letter"}),
            ],
            value=250.0,
            weight=2.0,
            subject_type="Invented-Data-Account",
        ),
        _action(
            "SoloPlan",
            [
                _route("Kiosk", "Inbound", "Kiosk_Accept", {"name": "Hero", "placement": None, "description": ""}),
                _route("Agent", "Inbound", "Agent_Conversion"),
                _route("Mail", "Outbound", "Mail_Accept", {"name": "Letter"}),
            ],
        ),
        {"issue": "Grow", "group": "Plans", "name": "OldPlan", "active": False},
        _action("Paused", [_route("Kiosk", "Inbound", "Kiosk_Accept", {"name": "Tile"})], active=False),
    ],
}


OPENS = {"open_event": True, "outcome_labels": {"positive": ["Opened"]}}


@pytest.fixture(scope="module")
def spec():
    return parse(APPLICATION)


@pytest.fixture(scope="module")
def demo(spec):
    return demo_data(spec=spec, days=56, end=END, interactions=4_000, decisions=300)


@pytest.fixture(scope="module")
def ih(demo):
    return demo.ih.data.collect()


def _outcomes(frame, channel):
    return set(frame.filter(pl.col("Channel").str.starts_with(channel))["Outcome"].unique())


def _changed(path, value):
    data = json.loads(json.dumps(APPLICATION))
    target = data
    for step in path[:-1]:
        target = target[step]
    target[path[-1]] = value
    return data


def test_a_shared_treatment_is_described_once_and_can_be_overridden(spec):
    family, mail, _, solo = spec.treatments[:4]
    assert (family.name, family.description, family.placement) == ("Hero", "Big picture.", "Hero")
    assert family.attributes == mail.attributes == (("tone", "warm"),)
    assert (solo.name, solo.description, solo.placement) == ("Hero", "", None)
    assert solo.attributes == family.attributes
    assert len({t.id for t in spec.treatments}) == len(spec.treatments)


def test_the_written_file_has_the_shared_treatment_once(spec):
    written = content(spec)
    written.pop("format")
    assert written == APPLICATION
    assert parse(content(spec)) == spec


@pytest.mark.parametrize("suffix", [".json", ".yaml"])
def test_round_trip_through_a_file(spec, suffix, tmp_path):
    spec.save(tmp_path / f"world{suffix}")
    assert repr(type(spec).load(tmp_path / f"world{suffix}")) == repr(spec)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (
            ("treatments", 0, "attributes"),
            "warm",
            r'treatments\[0\]\.attributes: expected a group of fields, got "warm"',
        ),
        (("treatments", 0, "attributes"), {1: "warm"}, r"attributes: expected names that are text, got 1"),
        (("treatments", 0, "volume_share"), 0.5, r"treatments\[0\]: unknown field volume_share"),
        (("treatments",), [{"name": "Hero"}, {"name": "Hero"}], r"treatments\[1\]: there is already a treatment Hero"),
        (("treatments",), [{"name": "Hero"}, {"name": "Unused"}], r"treatments: no action uses Unused"),
        (("treatments",), [], r"treatments\[0\]: there is no treatment Hero in the list treatments of the file"),
        (("actions", 0, "channels", 1, "treatments"), "Hero", r"channels\[1\]\.treatments: expected a list"),
        (("actions", 0, "value"), -1, "non-negative finite value"),
        (("treatments",), {"name": "Hero"}, "treatments: expected a list"),
        (("treatments", 0), {"description": "Big picture."}, r"treatments\[0\]: missing field name"),
        (("channels", 0, "prehistory_days"), [90], "prehistory_days: expected a list of 2 values"),
        (("actions", 0, "subject_type"), " ", "empty subject type"),
        (("channels", 2), {**APPLICATION["channels"][2], **OPENS}, "already records Opened"),
        (("channels", 0, "outcome_labels"), {"positive": ["A"], "negative": ["Conversion"]}, "as a negative outcome"),
        (("channels", 0, "outcome_labels"), {"positive": []}, "needs a positive outcome label"),
        (("channels", 0, "outcome_labels"), {"positive": ["Impression"]}, "it is the exposure itself"),
        (("channels", 0, "outcome_labels"), {"positive": ["A"], "negative": ["A"]}, "duplicate|Duplicate|unique"),
    ],
)
def test_a_wrong_file_names_the_place(path, value, message):
    data = _changed(path, value)
    with pytest.raises(ValueError, match=message):
        parse(data)


def test_a_channel_where_no_active_action_is_offered_is_refused():
    data = json.loads(json.dumps(APPLICATION))
    for action in data["actions"][:2]:
        del action["channels"][1]
    with pytest.raises(ValueError, match="No active action is offered in Agent/Inbound"):
        parse(data)


def test_models_follow_the_context_of_their_configuration(spec):
    models = {}
    for model in adm_models(spec):
        models.setdefault(model.context.configuration, []).append(model)
    assert {name: len(found) for name, found in models.items()} == {
        "Kiosk_Accept": 2,
        "Kiosk_Accept_GB": 1,
        "Agent_Conversion": 2,
        "Mail_Accept": 2,
    }
    assert {m.treatment for name in ("Agent_Conversion", "Mail_Accept") for m in models[name]} == {None}
    assert {m.name for found in models.values() for m in found} == {"FamilyPlan", "SoloPlan"}


def test_inactive_actions_are_in_no_view(demo, ih):
    offered = {"FamilyPlan", "SoloPlan"}
    assert set(ih["Name"].unique()) == offered
    assert set(demo.interaction_counts.collect()["Name"].unique()) == offered
    assert set(demo.outcome_counts.collect()["pyName"].unique()) == offered
    assert set(demo.models["Name"].unique()) == offered


def test_outcomes_have_the_labels_of_the_application(demo, ih):
    assert _outcomes(ih, "Kiosk") == {"Impression", "Accept", "Reject", "Conversion"}
    assert _outcomes(ih, "Agent") == {"Impression", "Conversion"}
    assert _outcomes(ih, "Mail") == {"Pending", "Accepted", "Conversion"}
    kiosk = ih.filter(pl.col("Channel").str.starts_with("Kiosk"))
    counts = dict(kiosk.group_by("Outcome").len().iter_rows())
    assert counts["Accept"] + counts["Reject"] == counts["Impression"]
    counted = demo.outcome_counts.collect()
    assert set(counted.filter(pl.col("pyChannel") == "Kiosk")["pyOutcome"].unique()) == _outcomes(ih, "Kiosk")
    assert set(counted.filter(pl.col("pyChannel") == "Agent")["pyOutcome"].unique()) == {"Impression", "Conversion"}


def test_an_action_without_treatments_has_an_empty_treatment(demo, ih):
    agent = ih.filter(pl.col("Channel").str.starts_with("Agent"))
    assert agent.height > 100
    assert agent["Treatment"].null_count() == agent.height
    counts = demo.interaction_counts.collect().filter(pl.col("Channel") == "Agent")
    assert counts.height == 2 * 56
    assert counts["Treatment"].null_count() == counts.height
    assert counts["Impressions"].sum() == pytest.approx(56 * 3000, rel=0.35)


def test_every_view_works_for_the_application(demo):
    assert demo.datamart.model_data.collect().height > 0
    assert demo.prediction.predictions.collect().height > 0
    assert demo.value_finder.df.collect().height > 0
    assert demo.subject_profiles.collect().height > 0
    assert demo.score_distribution.collect().height > 0
    for name in ("Kiosk_Accept_GB", "Agent_Conversion", "Mail_Accept"):
        rows = demo.explanation_rows(name).collect()
        assert rows.height > 0
        assert set(rows["pySubjectType"].unique()) <= {"Invented-Data-Account", "Invented-Data-Member"}
    decisions = demo.decision_analyzer.decision_data.collect()
    assert decisions.height > 0


def test_value_and_placement_reach_the_decisions(demo):
    from pdstools.sample_data._decisions import decision_funnel

    rows = decision_funnel(demo.world, 4_000, 300).collect()
    family = rows.filter(pl.col("pyName") == "FamilyPlan")
    assert set(family["Value"].drop_nulls().unique()) == {250.0}
    plain = parse(_changed(("actions", 0, "weight"), 1.0))
    unweighted = demo_data(spec=plain, days=56, end=END, interactions=4_000, decisions=300).world
    levers = {
        w: decision_funnel(world, 4_000, 300).filter(pl.col("pyName") == "FamilyPlan").collect()["Weight"].max()
        for w, world in ((2.0, demo.world), (1.0, unweighted))
    }
    assert levers[2.0] == pytest.approx(2 * levers[1.0])
    assert set(family["Primary_pySubjectType"].unique()) == {"Invented-Data-Account"}
    assert set(rows.filter(pl.col("pyName") == "SoloPlan")["Primary_pySubjectType"].unique()) == {
        "Invented-Data-Member"
    }
    assert set(family.filter(pl.col("pyTreatment") == "Hero")["PlacementType"].unique()) == {"Hero"}
    assert set(family.filter(pl.col("pyTreatment") == "Letter")["PlacementType"].unique()) == {None}


def test_a_challenger_of_one_action_takes_nothing_from_the_others(spec):
    alone = json.loads(json.dumps(APPLICATION))
    del alone["actions"][0]["channels"][0]["challenger_configuration"]
    last = {}
    for name, given in (("with", spec), ("without", parse(alone))):
        data = demo_data(spec=given, days=56, end=END, interactions=500, decisions=20).datamart.model_data
        rows = data.filter(pl.col("Channel") == "Kiosk", pl.col("Name").is_not_null()).collect()
        newest = rows.filter(pl.col("SnapshotTime") == pl.col("SnapshotTime").max())
        last[name] = {(c, n): r for c, n, r in newest.select("Configuration", "Name", "ResponseCount").iter_rows()}
    assert last["with"]["Kiosk_Accept", "SoloPlan"] == pytest.approx(
        last["without"]["Kiosk_Accept", "SoloPlan"], rel=0.02
    )
    shared = last["with"]["Kiosk_Accept", "FamilyPlan"] + last["with"]["Kiosk_Accept_GB", "FamilyPlan"]
    assert shared == pytest.approx(last["without"]["Kiosk_Accept", "FamilyPlan"], rel=0.02)


def test_a_plan_gives_the_counts_of_an_action_without_treatments(spec):
    world = demo_data(spec=spec, days=56, end=END, interactions=500, decisions=20).world
    day = world.dates[40]
    plan = pl.DataFrame(
        [
            (day, "Agent_Conversion", "Grow", "Plans", "FamilyPlan", None, "Agent", "Inbound", 700, 70),
            (day, "Mail_Accept", "Grow", "Plans", "FamilyPlan", "Hero", "Mail", "Outbound", 500, 20),
        ],
        schema=[
            "Day",
            "Configuration",
            "Issue",
            "Group",
            "Name",
            "Treatment",
            "Channel",
            "Direction",
            "Impressions",
            "Positives",
        ],
        orient="row",
    )
    planned = demo_data(spec=spec, days=56, end=END, interactions=500, decisions=20, plan=plan)
    counts = planned.interaction_counts.collect().filter(pl.col("Day") == day, pl.col("Name") == "FamilyPlan")
    agent = counts.filter(pl.col("Channel") == "Agent")
    assert agent.select("Impressions", "Positives").rows() == [(700, 70)]
    hero = counts.filter(pl.col("Channel") == "Mail", pl.col("Treatment") == "Hero")
    assert hero.select("Impressions", "Positives").rows() == [(500, 20)]
    assert planned.outcome_counts.collect().height > 0
    assert planned.datamart.model_data.collect().height > 0


def test_a_plan_with_an_inactive_action_is_refused(spec):
    day = demo_data(spec=spec, days=56, end=END).world.dates[40]
    row = {"Day": day, "Configuration": "Kiosk_Accept", "Issue": "Grow", "Group": "Plans", "Name": "Paused"}
    row |= {"Treatment": "Tile", "Channel": "Kiosk", "Direction": "Inbound", "Impressions": 70, "Positives": 7}
    demo = demo_data(spec=spec, days=56, end=END, plan=pl.DataFrame([row]))
    with pytest.raises(ValueError, match="not active"):
        demo.interaction_counts.collect()


def test_the_built_in_catalog_uses_none_of_this():
    assert all(
        a.active and a.value is None and a.weight == 1.0 and a.subject_type is None for a in DEFAULT_SPEC.actions
    )
    assert all(m.treatment_ids for a in DEFAULT_SPEC.actions for m in a.channels)


def test_models_are_listed_when_many_actions_without_treatments_come_first():
    first = [_action(f"Plain{i:03}", [_route("Kiosk", "Inbound", "Kiosk_Accept")]) for i in range(120)]
    models = demo_data(spec=parse({**APPLICATION, "actions": first + APPLICATION["actions"]}), days=56, end=END).models
    assert models["TreatmentID"][:120].null_count() == 120
    assert "Hero" in models["Treatment"].to_list()
