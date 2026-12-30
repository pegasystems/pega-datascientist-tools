"""A specification survives a round trip through a file, and a wrong file says where it is wrong."""

import builtins
import json
from dataclasses import replace
from pathlib import Path
from textwrap import dedent

import pytest
from custom_catalog import custom_specification, dual_direction_specification
from pdstools.sample_data import DEFAULT_SPEC, DEMO_EXPERIMENTS, SampleSpec, demo_data, uplus_bank_spec
from pdstools.sample_data._configuration_file import content, parse
from pdstools.utils.namespaces import MissingDependenciesException

SMALL = {
    "application": "Invented",
    "application_version": "02.01.01",
    "subject_type": "Invented-Data-Member",
    "channels": [
        {"name": "Kiosk", "direction": "Inbound", "baseline_probability": 0.05, "daily_responses": 4000},
        {"name": "Kiosk", "direction": "Outbound", "baseline_probability": 0.02, "daily_responses": 9000},
    ],
    "configurations": [{"name": "Kiosk_Accept", "technique": "GradientBoost", "predictor_ids": ["Member.Tenure"]}],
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
    "actions": [
        {
            "issue": "Grow",
            "group": "Plans",
            "name": "FamilyPlan",
            "rate_multiplier": 1.2,
            "description": "One plan for the household.",
            "channels": [
                {
                    "channel": "Kiosk",
                    "direction": "Inbound",
                    "configuration": "Kiosk_Accept",
                    "treatments": [
                        {
                            "name": "Hero",
                            "description": "Everybody on one plan.",
                            "attributes": {"tone": "warm", "keywords": ["family", "saving"], "priority": 2},
                        },
                        {"name": "Tile", "rate_multiplier": 0.9},
                    ],
                },
                {
                    "channel": "Kiosk",
                    "direction": "Outbound",
                    "configuration": "Kiosk_Accept",
                    "treatments": [{"name": "Hero"}],
                },
            ],
        }
    ],
}


def changed(path, value):
    """Return a copy of the small configuration with one value replaced."""
    data = json.loads(json.dumps(SMALL))
    target = data
    for step in path[:-1]:
        target = target[step]
    target[path[-1]] = value
    return data


@pytest.mark.parametrize("suffix", [".json", ".yaml", ".yml"])
@pytest.mark.parametrize(
    "spec",
    [
        DEFAULT_SPEC,
        uplus_bank_spec(),
        custom_specification(subject_ids=("m/1", "m/2"), experiments=DEMO_EXPERIMENTS),
        dual_direction_specification(),
        parse(SMALL),
    ],
    ids=["built-in", "uplus-bank", "custom", "two-directions", "small"],
)
def test_round_trip(spec, suffix, tmp_path):
    path = tmp_path / f"world{suffix}"
    spec.save(path)
    loaded = SampleSpec.load(path)
    assert loaded == spec
    # Also the same number types: 1 and 1.0 are equal, but can draw other values.
    assert repr(loaded) == repr(spec)
    assert hash(loaded) == hash(spec)


def test_what_a_small_file_leaves_out_is_filled_in():
    spec = parse(SMALL)
    action = spec.actions[0]
    hero, tile, outbound = spec.treatments
    assert action.id == "Grow/Plans/FamilyPlan"
    assert (action.start_day, action.stop_day, action.rationale) == (0, None, "")
    assert hero.id == "Grow/Plans/FamilyPlan/Kiosk/Inbound/Hero"
    assert outbound.id == "Grow/Plans/FamilyPlan/Kiosk/Outbound/Hero"
    assert (hero.volume_share, tile.volume_share, outbound.volume_share) == (0.5, 0.5, 1.0)
    assert hero.baseline_probability == pytest.approx(0.06)
    assert tile.baseline_probability == pytest.approx(0.054)
    assert outbound.baseline_probability == pytest.approx(0.024)
    assert spec.predictors[0].correlation_family == "Member.Tenure"
    assert spec.configurations[0].context_keys[-1] == "Treatment"


def test_nothing_comes_from_the_built_in_catalog():
    spec = parse(SMALL)
    assert (spec.stories, spec.cases, spec.experiments, spec.subject_ids) == ((), (), (), ())
    assert not {p.id for p in spec.predictors} & {p.id for p in DEFAULT_SPEC.predictors}


def test_treatment_attributes_are_immutable_and_ordered():
    hero = parse(SMALL).treatments[0]
    assert hero.attributes == (("keywords", ("family", "saving")), ("priority", 2), ("tone", "warm"))
    assert replace(hero, attributes={"tone": "warm", "priority": 2, "keywords": ["family", "saving"]}) == hero
    with pytest.raises(ValueError, match="two values for the same attribute"):
        replace(hero, attributes=(("tone", "warm"), ("tone", "cool")))


def test_descriptions_and_attributes_do_not_change_the_data():
    plain = json.loads(json.dumps(SMALL))
    plain["actions"][0].pop("description")
    hero = plain["actions"][0]["channels"][0]["treatments"][0]
    hero.pop("description")
    hero.pop("attributes")
    views = [
        demo_data(spec=parse(data), days=56, end="canonical", interactions=500, decisions=50) for data in (SMALL, plain)
    ]
    described, bare = (view.ih.data.collect() for view in views)
    assert described.equals(bare)
    profiles = views[0].subject_profiles.collect()
    assert profiles.columns == ["pySubjectID", "pySubjectType", "Member.Tenure"]


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("chanels",), [], r"configuration: unknown field chanels\. The fields are actions, "),
        (("channels", 0, "daily_responses"), "many", r'channels\[0\]\.daily_responses: expected .*, got "many"'),
        (("channels", 1, "direction"), "Sideways", r"channels\[1\]\.direction: expected one of Inbound, Outbound"),
        (("channels", 0, "baseline_probability"), True, r"baseline_probability: expected a number, got true"),
        (("configurations", 0, "predictor_ids"), "Member.Tenure", r"predictor_ids: expected a list"),
        (
            ("configurations", 0, "exclusive_to"),
            ["Kiosk"],
            r"exclusive_to\[0\]: expected a group of fields, got \"Kiosk\"",
        ),
        (("predictors", 0), {"id": "x"}, r"predictors\[0\]: missing field family, data_type\."),
        (("application_version",), 1.01, r"application_version: expected text, got 1\.01"),
        (("actions",), [], r"configuration\.actions: expected a list with at least one item"),
        (("actions", 0, "name"), None, r"actions\[0\]\.name: expected text, got null"),
        (("actions", 0, "channels"), [], r"actions\[0\]\.channels: expected a list with at least one item"),
        (("actions", 0, "channels", 0, "channel"), "Portal", r"channels\[0\]: there is no channel Portal \(Inbound\)"),
        (("actions", 0, "channels", 0, "treatments", 1), {}, r"treatments\[1\]: missing field name\."),
        (("actions", 0, "channels", 0, "treatments", 1), 7, r"treatments\[1\]: expected a group of fields"),
        (
            ("actions", 0, "channels", 0, "treatments", 0, "attributes", "tone"),
            {"a": 1},
            r"attributes\.tone: expected .*, got a group of fields",
        ),
        (
            ("actions", 0, "channels", 0, "treatments", 0, "action_id"),
            "other",
            r"treatments\[0\]: unknown field action_id",
        ),
        (("format",), 2, r"format: this version of pdstools reads format 1, got 2"),
        (("stories",), [{"name": "x"}], r"stories\[0\]: missing field channel, technique, start_day, duration_days"),
    ],
)
def test_a_wrong_file_names_the_place(path, value, message):
    with pytest.raises(ValueError, match=message):
        parse(changed(path, value))


@pytest.mark.parametrize("name", ["application", "channels", "configurations", "predictors", "predictor_groups"])
def test_a_missing_part_is_an_error(name):
    with pytest.raises(ValueError, match=rf"configuration: missing field {name}\."):
        parse({key: value for key, value in SMALL.items() if key != name})


@pytest.mark.parametrize("name", ["channel", "direction", "configuration"])
def test_a_channel_of_an_action_needs_its_route(name):
    data = json.loads(json.dumps(SMALL))
    del data["actions"][0]["channels"][0][name]
    with pytest.raises(ValueError, match=rf"actions\[0\]\.channels\[0\]: missing field {name}\."):
        parse(data)


def test_a_file_without_fields_is_an_error():
    with pytest.raises(ValueError, match="configuration: expected a group of fields, got a list"):
        parse([])


def test_an_inconsistent_file_is_refused_like_an_inconsistent_specification():
    with pytest.raises(ValueError, match="unknown or excluded predictor: Member.Age"):
        parse(changed(("configurations", 0, "predictor_ids"), ["Member.Age"]))


def test_the_written_file_has_no_derived_values():
    written = content(parse(SMALL))
    assert written.pop("format") == 1
    assert written == SMALL


def test_yaml_without_the_package_says_what_to_install(monkeypatch, tmp_path):
    original = builtins.__import__

    def without_yaml(name, *args, **kwargs):
        if name == "yaml":
            raise ImportError(name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_yaml)
    with pytest.raises(MissingDependenciesException, match="pyyaml"):
        DEFAULT_SPEC.save(tmp_path / "world.yaml")


def test_documented_file_gives_data(tmp_path):
    page = (Path(__file__).parents[2] / "docs" / "source" / "sample_data.rst").read_text(encoding="utf-8")
    block = page.split(".. code-block:: yaml\n\n", 1)[1].split("\n\n.. code-block", 1)[0]
    path = tmp_path / "world.yaml"
    path.write_text(dedent(block), encoding="utf-8")
    spec = SampleSpec.load(path)
    assert [t.name for t in spec.treatments] == ["Hero", "FamilyPlan_Tile"]
    demo = demo_data(spec=spec, days=56, end="canonical", interactions=500, decisions=50)
    assert demo.ih.data.collect().height > 0
    assert demo.datamart.model_data.collect()["ModelID"].n_unique() == 3
