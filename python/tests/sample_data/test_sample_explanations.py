"""The explanations view: predictor contributions of offers a Gradient Boost configuration scored."""

import json
import warnings
from dataclasses import replace
from datetime import date, datetime
from math import log

import polars as pl
import pytest
from pdstools.decision_analyzer.DecisionAnalyzer import DecisionAnalyzer
from pdstools.explanations.Explanations import Explanations
from pdstools.explanations.Schema import AGGREGATE_SCHEMA
from pdstools.sample_data import demo_data
from pdstools.sample_data._adm import adm_models, model_snapshots
from pdstools.sample_data._binning import feature_importances, predictor_binning
from pdstools.sample_data._decisions import decision_funnel
from pdstools.sample_data._explanations import (
    WHOLE_MODEL,
    explanation_aggregates,
    explanation_rows,
    explanations,
    gradient_boost_configurations,
)
from pdstools.sample_data._ih import interaction_history
from pdstools.sample_data._world import sample_world
from polars.testing import assert_frame_equal

INTERACTIONS = 5_000
EXPLAINED = 300
WEB = "Web_Click_Through_Rate_GB"
PORTAL = "Portal_Engagement"
CONTEXT = ["pyChannel", "pyDirection", "pyIssue", "pyGroup", "pyName", "pyTreatment"]


@pytest.fixture(scope="module")
def world():
    return sample_world(seed=7, days=56, end=date(2026, 11, 8), scale=0.5)


@pytest.fixture(scope="module")
def rows(world):
    return explanation_rows(world, INTERACTIONS, WEB, EXPLAINED).collect()


@pytest.fixture(scope="module")
def custom_world(custom_spec):
    return sample_world(end="canonical", spec=custom_spec)


@pytest.fixture(scope="module")
def custom_rows(custom_world):
    return explanation_rows(custom_world, INTERACTIONS, None, EXPLAINED).collect()


def _pins(frame):
    overall, contextual = (f.collect() for f in explanation_aggregates(frame.lazy()))
    return (
        frame.height,
        frame["pyInteractionID"].n_unique(),
        frame["context_partition"].n_unique(),
        frame["predictor_name"].n_unique(),
        overall.height,
        contextual.height,
        frame["numeric_value"].null_count(),
        frame["symbolic_value"].null_count(),
    )


def test_built_in_explanations_are_pinned(world, rows):
    assert gradient_boost_configurations(world.spec) == (
        WEB,
        "Web_Loans_Click_Through_Rate_GB",
        "Mobile_Click_Through_Rate_GB",
    )
    assert _pins(rows) == (42600, 300, 100, 142, 1166, 28856, 15537, 29971)
    assert float(rows["shap_coeff"].sum()) == pytest.approx(-1.240821, abs=1e-5)
    assert float(rows["shap_coeff"].abs().sum()) == pytest.approx(15.187556, abs=1e-5)


def test_custom_explanations_are_pinned(custom_world, custom_rows):
    assert gradient_boost_configurations(custom_world.spec) == (PORTAL,)
    assert _pins(custom_rows) == (4200, 300, 9, 14, 73, 481, 2737, 1521)
    assert float(custom_rows["shap_coeff"].sum()) == pytest.approx(-2.043783, abs=1e-5)
    assert float(custom_rows["shap_coeff"].abs().sum()) == pytest.approx(11.784798, abs=1e-5)


def test_explanations_are_deterministic(world, rows):
    assert_frame_equal(explanation_rows(world, INTERACTIONS, WEB, EXPLAINED).collect(), rows)


@pytest.mark.parametrize(
    ("name", "world_name", "configuration"), [("rows", "world", WEB), ("custom_rows", "custom_world", PORTAL)]
)
def test_explained_offers_are_interaction_history_exposures(name, world_name, configuration, request):
    frame, sample = request.getfixturevalue(name), request.getfixturevalue(world_name)
    offers = frame.select("pyInteractionID", "pySubjectID", "createdatetime", *CONTEXT, "score").unique()
    assert offers.height == EXPLAINED
    shown = (
        interaction_history(sample, INTERACTIONS)
        .filter(pl.col("pyOutcome").is_in(["Impression", "Pending"]))
        .select(
            pyInteractionID="pxInteractionID",
            pySubjectID="pySubjectID",
            createdatetime="pxOutcomeTime",
            pyChannel="pyChannel",
            pyDirection="pyDirection",
            pyIssue="pyIssue",
            pyGroup="pyGroup",
            pyName="pyName",
            pyTreatment="pyTreatment",
            score="pyPropensity",
        )
        .collect()
    )
    keys = [c for c in offers.columns if c not in ("pyGroup", "pyName")]
    assert offers.join(shown, on=keys, how="inner").height == EXPLAINED
    assert set(frame["rule_name"]) == {configuration}
    assert set(frame["pyApplication"]) == {sample.spec.application}
    assert set(frame["pySubjectType"]) == {sample.spec.subject_type}
    days = offers["createdatetime"].dt.date()
    assert min(sample.dates) <= days.min() <= days.max() <= max(sample.dates)
    assert days.n_unique() >= 40


@pytest.mark.parametrize(
    ("name", "world_name", "configuration"), [("rows", "world", WEB), ("custom_rows", "custom_world", PORTAL)]
)
def test_contexts_are_models_of_the_configuration(name, world_name, configuration, request):
    frame, sample = request.getfixturevalue(name), request.getfixturevalue(world_name)
    models = (
        model_snapshots(sample)
        .filter(pl.col("pyConfigurationName") == configuration)
        .select(
            pyChannel="pyChannel",
            pyDirection="pyDirection",
            pyIssue="pyIssue",
            pyGroup="pyGroup",
            pyName="pyName",
            pyTreatment="pyTreatment",
        )
        .unique()
        .collect()
    )
    contexts = frame.select(*CONTEXT, "context_partition").unique()
    assert contexts.join(models, on=CONTEXT, how="anti", nulls_equal=True).height == 0
    for *values, partition in contexts.iter_rows():
        decoded = json.loads(partition)["partition"]
        assert list(decoded) == sorted(decoded)
        assert decoded == {k: v for k, v in zip(CONTEXT, values, strict=True) if v and v.strip()}
        assert ": " not in partition


@pytest.mark.parametrize(
    ("name", "world_name", "configuration"), [("rows", "world", WEB), ("custom_rows", "custom_world", PORTAL)]
)
def test_every_offer_has_a_row_per_model_input(name, world_name, configuration, request):
    frame, sample = request.getfixturevalue(name), request.getfixturevalue(world_name)
    chosen = next(c for c in sample.spec.configurations if c.name == configuration)
    predictors = {p.id: p for p in sample.spec.predictors}
    inputs = [*chosen.predictor_ids, *(f"py{key}" for key in chosen.context_keys)]
    per_offer = frame.group_by("pyInteractionID", "context_partition").agg(pl.col("predictor_name"))
    assert all(names == inputs for names in per_offer["predictor_name"].to_list())
    types = dict(frame.select("predictor_name", "predictor_type").unique().iter_rows())
    assert len(types) == len(inputs)
    for name_, kind in types.items():
        expected = "NUMERIC" if name_ in predictors and predictors[name_].data_type == "numeric" else "SYMBOLIC"
        assert kind == expected
    numeric = frame.filter(pl.col("predictor_type") == "NUMERIC")
    assert numeric["symbolic_value"].null_count() == numeric.height
    assert frame.filter(pl.col("predictor_type") == "SYMBOLIC")["numeric_value"].null_count() == (
        frame.height - numeric.height
    )
    # A context key is an input that never contributes; its value is the context.
    keys = frame.filter(pl.col("predictor_name").is_in(CONTEXT))
    assert (keys["shap_coeff"] == 0).all()
    for column in keys["predictor_name"].unique():
        part = keys.filter(pl.col("predictor_name") == column)
        assert part.select((pl.col("symbolic_value").eq_missing(pl.col(column))).all()).item()


@pytest.mark.parametrize(
    ("name", "world_name", "configuration"), [("rows", "world", WEB), ("custom_rows", "custom_world", PORTAL)]
)
def test_contributions_follow_the_binning_importance(name, world_name, configuration, request):
    frame, sample = request.getfixturevalue(name), request.getfixturevalue(world_name)
    identifiers = {
        (m.context.channel, m.context.direction, m.issue, m.group, m.name, m.treatment): m.model_id
        for m in adm_models(sample.spec)
        if m.context.configuration == configuration
    }
    importance = feature_importances(sample)
    binning = predictor_binning(sample).filter(pl.col("pyEntryType") == "Active").collect()
    expected: dict[str, float] = {}
    for *context, predictor_names in (
        frame.filter(pl.col("shap_coeff") != 0)
        .group_by("pyInteractionID", *CONTEXT)
        .agg(pl.col("predictor_name"))
        .drop("pyInteractionID")
        .iter_rows()
    ):
        model = identifiers[tuple(context)]
        # Only the predictors that are active in the binning of the model contribute.
        assert set(predictor_names) <= set(importance[model])
        for predictor, value in importance[model].items():
            expected[predictor] = expected.get(predictor, 0.0) + value
    active = set(binning.filter(pl.col("pyModelID").is_in(list(identifiers.values())))["pyPredictorName"])
    assert set(expected) <= active

    observed = dict(frame.group_by("predictor_name").agg(pl.col("shap_coeff").abs().sum()).iter_rows())
    shares = pl.DataFrame(
        {
            "expected": [expected[p] / sum(expected.values()) for p in expected],
            "observed": [observed[p] / sum(observed.values()) for p in expected],
        }
    )
    assert shares.select(pl.corr("expected", "observed")).item() > 0.95
    assert all(value == 0 for predictor, value in observed.items() if predictor not in expected)


@pytest.mark.parametrize(("name", "world_name"), [("rows", "world"), ("custom_rows", "custom_world")])
def test_contributions_add_up_to_the_distance_from_the_usual_score(name, world_name, request):
    frame, sample = request.getfixturevalue(name), request.getfixturevalue(world_name)
    rates = {
        (m.context.channel, m.context.direction, m.issue, m.group, m.name, m.treatment): m.rate
        for m in adm_models(sample.spec)
        if m.context.configuration == frame["rule_name"][0]
    }
    totals = frame.group_by("pyInteractionID", *CONTEXT, "score").agg(
        total=pl.col("shap_coeff").sum(), active=(pl.col("shap_coeff") != 0).sum()
    )
    assert totals.select(pl.col("score").is_between(0, 1, closed="none").all()).item()
    checked = 0
    for _, *context, score, total, active in totals.iter_rows():
        if active:
            rate = rates[tuple(context)]
            assert total == pytest.approx((log(score / (1 - score)) - log(rate / (1 - rate))) / 50, abs=1e-9)
            checked += 1
    assert checked > 0.9 * EXPLAINED
    # They explain a distance on the log-odds scale, not the propensity itself.
    assert (totals["total"] - totals["score"]).abs().max() > 0.01


def _of_subject(world, frame):
    """Rows of the predictors that describe the subject, not the interaction."""
    names = [p.id for p in world.spec.predictors if p.family in ("customer", "account", "external_model")]
    return frame.filter(pl.col("predictor_name").is_in(names))


def test_a_subject_keeps_its_attributes(world, rows):
    customer = _of_subject(world, rows)
    assert customer["predictor_name"].n_unique() > 10
    per_subject = customer.group_by("pySubjectID", "predictor_name").agg(
        offers=pl.col("pyInteractionID").n_unique(),
        values=pl.struct("symbolic_value", "numeric_value").n_unique(),
    )
    assert per_subject["offers"].max() > 1
    assert (per_subject["values"] == 1).all()
    history = rows.join(customer.select("predictor_name").unique(), on="predictor_name", how="anti")
    varied = history.group_by("pySubjectID", "predictor_name").agg(
        values=pl.struct("symbolic_value", "numeric_value").n_unique()
    )
    assert varied["values"].max() > 1


def test_a_subject_has_the_same_attributes_in_every_configuration(world, rows):
    other = explanation_rows(world, INTERACTIONS, "Mobile_Click_Through_Rate_GB", EXPLAINED).collect()
    keys = ["pySubjectID", "predictor_name"]
    values = ["symbolic_value", "numeric_value"]

    def attributes(frame):
        return _of_subject(world, frame).select(*keys, *values).unique()

    both = attributes(rows).join(attributes(other), on=keys, how="inner", suffix="_other")
    assert both.height > 100
    for column in values:
        assert both.select(pl.col(column).eq_missing(pl.col(f"{column}_other")).all()).item()


@pytest.mark.parametrize("name", ["rows", "custom_rows"])
def test_aggregates_follow_the_product_rules(name, request):
    frame = request.getfixturevalue(name)
    overall, contextual = (f.collect() for f in explanation_aggregates(frame.lazy()))
    for aggregate in (overall, contextual):
        assert dict(aggregate.schema) == AGGREGATE_SCHEMA
        assert int(aggregate["frequency"].sum()) == frame.height
        assert aggregate.select(pl.struct("context_partition", "predictor_name", "bin_order").is_unique().all()).item()
        assert aggregate.select(
            (pl.col("contribution_min") <= pl.col("contribution")).all()
            & (pl.col("contribution") <= pl.col("contribution_max")).all()
            & (pl.col("contribution").abs() <= pl.col("contribution_abs") + 1e-12).all()
        ).item()
        numeric = aggregate.filter(pl.col("predictor_type") == "NUMERIC")
        assert numeric.filter(pl.col("bin_contents") == "MISSING")["bin_order"].unique().to_list() in ([0], [])
        intervals = numeric.filter(pl.col("bin_contents") != "MISSING")
        assert intervals["bin_order"].is_between(1, 10).all()
        assert intervals["bin_contents"].str.contains(r"^\[-?\d+\.\d{3}:-?\d+\.\d{3}\]$").all()
        # Neighbouring intervals meet halfway between their values.
        bounds = (
            intervals.with_columns(
                pl.col("bin_contents").str.extract_groups(r"^\[(.+):(.+)\]$").struct.rename_fields(["lower", "upper"])
            )
            .unnest("bin_contents")
            .sort("context_partition", "predictor_name", "bin_order")
            .with_columns(next_lower=pl.col("lower").shift(-1).over("context_partition", "predictor_name"))
            .filter(pl.col("next_lower").is_not_null())
        )
        assert (bounds["upper"] == bounds["next_lower"]).all()
        symbolic = aggregate.filter(pl.col("predictor_type") == "SYMBOLIC").sort(
            "context_partition", "predictor_name", "bin_order"
        )
        assert symbolic["bin_order"].min() == 1
        falling = symbolic.with_columns(
            previous=pl.col("frequency").shift(1).over("context_partition", "predictor_name")
        ).filter(pl.col("previous").is_not_null())
        assert (falling["frequency"] <= falling["previous"]).all()
    assert set(overall["context_partition"]) == {WHOLE_MODEL}
    assert set(contextual["context_partition"]) == set(frame["context_partition"])


def test_aggregates_match_a_direct_computation(custom_rows):
    overall, _ = explanation_aggregates(custom_rows.lazy())
    tier = custom_rows.filter(pl.col("predictor_name") == "Subscriber.Tier")
    direct = (
        tier.group_by(bin_contents=pl.col("symbolic_value").fill_null("MISSING"))
        .agg(
            contribution=pl.col("shap_coeff").mean(),
            contribution_abs=pl.col("shap_coeff").abs().mean(),
            frequency=pl.len().cast(pl.Int64()),
        )
        .sort("bin_contents")
    )
    mine = (
        overall.filter(pl.col("predictor_name") == "Subscriber.Tier")
        .select("bin_contents", "contribution", "contribution_abs", "frequency")
        .sort("bin_contents")
        .collect()
    )
    assert_frame_equal(mine, direct)
    tenure = custom_rows.filter(pl.col("predictor_name") == "Subscriber.TenureMonths")["numeric_value"]
    bins = overall.filter(pl.col("predictor_name") == "Subscriber.TenureMonths").collect()
    assert bins.filter(pl.col("bin_order") == 0)["frequency"].to_list() == [tenure.null_count()]
    first = bins.filter(pl.col("bin_order") == 1)["bin_contents"].item()
    assert first.startswith(f"[{tenure.min():.3f}:")
    assert bins.sort("bin_order")["bin_contents"][-1].endswith(f":{tenure.max():.3f}]")


def test_a_predictor_shows_one_pattern_over_the_configuration(rows):
    overall, _ = explanation_aggregates(rows.lazy())
    top = (
        overall.filter((pl.col("predictor_type") == "NUMERIC") & (pl.col("bin_order") > 0))
        .group_by("predictor_name")
        .agg(
            size=(pl.col("contribution_abs") * pl.col("frequency")).sum(),
            bins=pl.len(),
            trend=pl.corr("bin_order", "contribution", method="spearman"),
        )
        .filter(pl.col("bins") >= 8)
        .sort("size", descending=True)
        .head(5)
        .collect()
    )
    assert top.height == 5
    assert (top["trend"].abs() > 0.8).all()


def test_explanations_class_reads_the_view_without_warnings(world, rows):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        explained = explanations(world, INTERACTIONS, WEB, EXPLAINED)
        contributions = explained.aggregates.predictor_contributions()
    assert explained.model_name == WEB
    assert (explained.from_date, explained.to_date) == (datetime(2026, 9, 14), datetime(2026, 11, 8))
    assert explained.overall.select((pl.col("contribution") != 0).all()).collect().item()
    assert not set(explained.overall.select("predictor_name").collect()["predictor_name"]) & set(CONTEXT)
    assert contributions.height > 0
    partitions = set(explained.contextual.select("context_partition").unique().collect()["context_partition"])
    assert partitions <= set(rows["context_partition"])


def test_from_mock_data_is_the_view_of_the_demo_bundle():
    arguments = {"days": 56, "seed": 7, "end": "canonical"}
    mine = Explanations.from_mock_data(n=2_000, explained=100, **arguments)
    demo = demo_data(interactions=2_000, **arguments)
    assert mine.model_name == WEB
    assert_frame_equal(mine.overall.collect(), demo.explanations_of(explained=100).overall.collect())
    assert_frame_equal(mine.contextual.collect(), demo.explanations_of(WEB, 100).contextual.collect())
    assert demo.explanations.model_name == WEB
    offers = demo.explanation_rows(explained=100).select("pyInteractionID").unique().collect()
    shown = demo.ih.data.select("InteractionID").unique().collect()
    assert offers.join(shown, left_on="pyInteractionID", right_on="InteractionID", how="inner").height == offers.height


def test_parquet_export_round_trips(tmp_path):
    demo = demo_data(days=56, seed=7, end="canonical", interactions=2_000, decisions=50)
    files = demo.write_parquet(tmp_path, explained=100)
    configurations = gradient_boost_configurations(demo.world.spec)
    assert set(files) == {"decision_analyzer", "score_distribution", "outcome_counts", "subject_profiles"} | {
        f"explanations/{c}/{view}" for c in configurations for view in ("contributions", "overall", "contextual")
    }
    assert all(path.is_file() for path in files.values())
    funnel = decision_funnel(demo.world, demo.interactions, demo.decisions).collect()
    assert_frame_equal(pl.read_parquet(files["decision_analyzer"]), funnel)
    analyzer = DecisionAnalyzer.from_decision_analyzer(files["decision_analyzer"])
    # DecisionAnalyzer does not promise a row order.
    assert_frame_equal(
        analyzer.decision_data.collect(),
        demo.decision_analyzer.decision_data.collect(),
        check_row_order=False,
    )
    for configuration in configurations:
        read = Explanations.from_aggregates(base_path=tmp_path / "explanations" / configuration)
        direct = demo.explanations_of(configuration, 100)
        assert_frame_equal(read.overall.collect(), direct.overall.collect())
        assert_frame_equal(read.contextual.collect(), direct.contextual.collect())
        rows = pl.read_parquet(files[f"explanations/{configuration}/contributions"])
        assert_frame_equal(rows, demo.explanation_rows(configuration, 100).collect())


def test_unknown_or_missing_gradient_boost_configuration_is_an_error(world, custom_spec):
    with pytest.raises(ValueError, match="not a Gradient Boost configuration; choose from Web_Click"):
        explanation_rows(world, INTERACTIONS, "Email_Click_Through_Rate")
    naive = tuple(replace(c, technique="NaiveBayes") for c in custom_spec.configurations)
    with pytest.raises(ValueError, match="no Gradient Boost configuration"):
        explanation_rows(sample_world(end="canonical", spec=replace(custom_spec, configurations=naive)), 100)


@pytest.mark.parametrize("explained", [0, -1, 2.5, True])
def test_explained_must_be_a_positive_integer(custom_world, explained):
    with pytest.raises(ValueError, match="positive integer"):
        explanation_rows(custom_world, 100, None, explained)


def test_fewer_scored_offers_than_asked_explains_them_all(custom_world):
    frame = explanation_rows(custom_world, 200, None, 5_000).collect()
    offers = frame.select("pyInteractionID", "context_partition").unique().height
    assert 0 < offers < 400
    assert frame.height == offers * 14


def test_snapshot_source_has_no_explanations_view():
    snapshot = demo_data(source="snapshot")
    with pytest.raises(ValueError, match="explanations"):
        _ = snapshot.explanations
    with pytest.raises(ValueError, match="Parquet"):
        snapshot.write_parquet()
    with pytest.raises(ValueError, match="score distribution"):
        _ = snapshot.score_distribution
