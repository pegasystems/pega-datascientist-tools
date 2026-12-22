"""The subjects of the sample world: one population and one set of attributes for every view."""

import dataclasses

import polars as pl
import pytest
from pdstools.sample_data import demo_data
from pdstools.sample_data._random import entity_rng
from pdstools.sample_data._subjects import predictor_value, subject_predictors, subject_profiles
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


@pytest.fixture(scope="module")
def bank():
    return sample_world(end="canonical")


@pytest.fixture(scope="module")
def bank_profiles(bank):
    return subject_profiles(bank, 9_000).collect()


def test_every_field_of_the_built_in_specification_has_values(bank, bank_profiles):
    share = {p.id: p.missing_probability or 0.0 for p in bank.spec.predictors}
    share["Customer.RelationshipStartDate"] = share["Customer.RelationshipLengthDays"]
    share["Account.AccountOpenDate"] = share["Account.RelationshipLengthDays"]
    for name in bank_profiles.columns[2:]:
        assert bank_profiles[name].null_count() / bank_profiles.height == pytest.approx(share[name], abs=0.04), name


def test_fields_that_are_no_model_input_do_not_change_the_model_inputs(bank, bank_profiles):
    inputs = [p for p in bank.spec.predictors if p.baseline_eligible]
    without = sample_world(end="canonical", spec=dataclasses.replace(bank.spec, predictors=tuple(inputs)))
    expected = subject_profiles(without, 9_000).collect()
    assert len(expected.columns) < len(bank_profiles.columns)
    assert_frame_equal(bank_profiles.select(expected.columns), expected)


def test_values_are_those_of_a_single_draw(bank, bank_profiles):
    inputs = [p for p in subject_predictors(bank.spec) if p.baseline_eligible]
    for row in bank_profiles.head(50).iter_rows(named=True):
        rng = entity_rng(bank.seed, "explanations", "subject", row["pySubjectID"])
        assert {p.id: row[p.id] for p in inputs} == {p.id: predictor_value(p, rng) for p in inputs}


def test_identifiers_and_dates_agree_with_the_other_fields(bank, bank_profiles):
    end = bank.dates[-1]
    dates = bank_profiles.with_columns(
        pl.col("^.*(Date)$").str.to_date("%Y%m%d"),
        updated=pl.col("Customer.CreditScoreUpdatedTime").str.slice(0, 8).str.to_date("%Y%m%d"),
    )
    assert (dates["Customer.CustomerID"] == dates["pySubjectID"]).all()
    assert dates["Account.AccountID"].n_unique() == dates.height
    birthday = pl.col("Customer.BirthDate")
    age = end.year - birthday.dt.year() - (pl.lit(end) < birthday.dt.replace(year=end.year)).cast(int)
    assert dates.select((age == pl.col("Customer.Age")).all()).item()
    for start, length in (
        ("Customer.RelationshipStartDate", "Customer.RelationshipLengthDays"),
        ("Account.AccountOpenDate", "Account.RelationshipLengthDays"),
    ):
        assert dates.select(((pl.lit(end) - pl.col(start)).dt.total_days() == pl.col(length)).all()).item()
        assert dates[start].is_null().equals(dates[length].is_null(), check_names=False)
    assert dates.select((birthday <= pl.col("Customer.RelationshipStartDate")).all()).item()
    assert dates.select((pl.col("Account.DueDate") > end).all() & (pl.col("Account.MaturityDate") > end).all()).item()
    old = (pl.lit(end) - pl.col("updated")).dt.total_days() > 90
    assert dates.select((old == (pl.col("Customer.IsCreditScoreStale") == "true")).all()).item()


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
