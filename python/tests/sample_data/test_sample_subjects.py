"""The subjects of the sample world: one population and one set of attributes for every view."""

import dataclasses

import polars as pl
import pytest
from pdstools.sample_data import demo_data
from pdstools.sample_data._subjects import subject_profiles
from pdstools.sample_data._world import sample_world
from polars.testing import assert_frame_equal

INTERACTIONS = 3_000
NAMED = tuple(f"member/{i:03d}" for i in range(40))


@pytest.fixture(scope="module", params=["invented", "named"])
def demo(request, custom_spec):
    if request.param == "named":
        custom_spec = dataclasses.replace(custom_spec, subject_ids=NAMED)
    return demo_data(spec=custom_spec, end="canonical", interactions=INTERACTIONS, decisions=200)


@pytest.fixture(scope="module")
def profiles(demo):
    return demo.subject_profiles.collect()


def test_one_row_per_subject_with_every_subject_predictor(demo, profiles):
    spec = demo.world.spec
    expected = NAMED if spec.subject_ids else tuple(f"CUST-{i:07d}" for i in range(INTERACTIONS // 3))
    assert tuple(profiles["pySubjectID"]) == expected
    assert profiles["pySubjectType"].unique().to_list() == [spec.subject_type]
    families = {g.name for g in spec.predictor_groups if g.level == "subject"}
    assert families <= {"customer", "account", "external_model"}
    predictors = [p for p in spec.predictors if p.family in families]
    assert profiles.columns[2:] == [p.id for p in predictors]
    for predictor in predictors:
        assert profiles.schema[predictor.id] == (pl.Utf8 if predictor.data_type == "symbolic" else pl.Float64)


def test_every_view_joins_to_the_profiles(demo, profiles):
    known = set(profiles["pySubjectID"])
    history = set(demo.ih.data.select("SubjectID").unique().collect().to_series())
    assert history <= known
    if demo.world.spec.subject_ids:
        assert history == known
    funnel = demo.decision_analyzer.decision_data.select("Subject ID").unique().collect().to_series()
    assert set(funnel) <= history
    assert set(demo.value_finder.df.select("SubjectID").unique().collect().to_series()) <= history


def test_explanations_have_the_values_of_the_profile(demo, profiles):
    explained = demo.explanation_rows().collect()
    checked = 0
    for name in profiles.columns[2:]:
        column = "symbolic_value" if profiles.schema[name] == pl.Utf8 else "numeric_value"
        seen = explained.filter(pl.col("predictor_name") == name).select("pySubjectID", value=column)
        joined = seen.join(profiles.select("pySubjectID", expected=name), on="pySubjectID", how="left")
        assert joined["value"].equals(joined["expected"], check_names=False)
        checked += joined["expected"].is_not_null().sum()
    assert checked > 0


def test_attributes_do_not_depend_on_the_other_subjects(custom_spec):
    some = sample_world(end="canonical", spec=dataclasses.replace(custom_spec, subject_ids=NAMED[5:9]))
    every = sample_world(end="canonical", spec=dataclasses.replace(custom_spec, subject_ids=NAMED))
    assert_frame_equal(subject_profiles(some, 10), subject_profiles(every, 10).slice(5, 4))


@pytest.mark.parametrize("subjects", [("A", "A"), ("A", " "), ("A", 1)])
def test_subject_identifiers_are_checked(custom_spec, subjects):
    with pytest.raises(ValueError, match="[Ss]ubject"):
        dataclasses.replace(custom_spec, subject_ids=subjects)


def test_profiles_are_written_as_parquet(demo, profiles, tmp_path):
    files = demo.write_parquet(tmp_path, explained=20)
    assert_frame_equal(pl.read_parquet(files["subject_profiles"]), profiles)


def test_snapshot_source_has_no_subject_profiles():
    with pytest.raises(ValueError, match="generated"):
        _ = demo_data(source="snapshot").subject_profiles
