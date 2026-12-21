"""The Value Finder view: the best action each customer keeps at every stage."""

import warnings
from datetime import date
from itertools import pairwise

import polars as pl
import pytest
from pdstools.sample_data import demo_data
from pdstools.sample_data._ih import interaction_history
from pdstools.sample_data._valuefinder import STAGES, value_finder
from pdstools.sample_data._world import sample_world
from pdstools.valuefinder.ValueFinder import ValueFinder
from polars.testing import assert_frame_equal

INTERACTIONS = 5_000
PINNED = {"Applicability": 1589, "Arbitration": 1589, "Eligibility": 1590, "Suitability": 1589}
CUSTOM_PINNED = {"Applicability": 1572, "Arbitration": 1561, "Eligibility": 1580, "Suitability": 1561}
PROPENSITY = 226.523449


@pytest.fixture(scope="module")
def world():
    return sample_world(seed=7, days=56, end=date(2026, 11, 8), scale=0.5)


@pytest.fixture(scope="module")
def rows(world):
    return value_finder(world, INTERACTIONS).collect()


@pytest.fixture(scope="module")
def custom_world(custom_spec):
    return sample_world(end="canonical", spec=custom_spec)


@pytest.fixture(scope="module")
def custom_rows(custom_world):
    return value_finder(custom_world, INTERACTIONS).collect()


def _per_stage(frame):
    return dict(frame.group_by("pyStage").len().iter_rows())


def test_views_are_pinned(rows, custom_rows):
    assert _per_stage(rows) == PINNED
    assert _per_stage(custom_rows) == CUSTOM_PINNED
    assert float(rows["pyModelPropensity"].sum()) == pytest.approx(PROPENSITY, abs=1e-5)


def test_view_is_deterministic(world, rows):
    assert_frame_equal(value_finder(world, INTERACTIONS).collect(), rows)


@pytest.mark.parametrize(("name", "world_name"), [("rows", "world"), ("custom_rows", "custom_world")])
def test_customers_are_those_of_the_interaction_history(name, world_name, request):
    frame, sample = request.getfixturevalue(name), request.getfixturevalue(world_name)
    ih = interaction_history(sample, INTERACTIONS).collect()
    assert set(frame["pySubjectID"]) == set(ih["pySubjectID"])
    assert (frame["CustomerID"] == frame["pySubjectID"]).all()
    assert set(frame["pySubjectType"]) == {sample.spec.subject_type}
    per_customer = frame.group_by("pySubjectID").agg(
        interactions=pl.col("pxInteractionID").n_unique(),
        times=pl.col("DecisionTime").n_unique(),
        stages=pl.col("pyStage").n_unique(),
        rows=pl.len(),
    )
    assert (per_customer["interactions"] == 1).all()
    assert (per_customer["times"] == 1).all()
    assert (per_customer["stages"] == per_customer["rows"]).all()
    # Each customer is taken at its last interaction in the window.
    last = ih.group_by("pySubjectID").agg(last=pl.col("pxInteractionID").max())
    joined = frame.select("pySubjectID", "pxInteractionID").unique().join(last, on="pySubjectID")
    assert (joined["pxInteractionID"] == joined["last"]).all()
    # The offer after arbitration is the first one shown in that interaction.
    shown = (
        ih.filter(pl.col("pyOutcome").is_in(["Impression", "Pending"]))
        .sort("pxOutcomeTime")
        .group_by("pxInteractionID", maintain_order=True)
        .first()
        .select("pxInteractionID", "pyName", "pyTreatment", pyModelPropensity="pyPropensity")
    )
    arbitration = frame.filter(pl.col("pyStage") == "Arbitration")
    keys = ["pxInteractionID", "pyName", "pyTreatment", "pyModelPropensity"]
    assert arbitration.join(shown, on=keys, how="inner").height == arbitration.height > 0


@pytest.mark.parametrize("name", ["rows", "custom_rows"])
def test_customers_only_drop_out_along_the_stages(name, request):
    frame = request.getfixturevalue(name)
    assert set(frame["pyStage"]) == set(STAGES)
    reached = {stage: set(frame.filter(pl.col("pyStage") == stage)["pySubjectID"]) for stage in STAGES}
    for earlier, later in pairwise(STAGES):
        assert reached[later] <= reached[earlier]
    # The best action left can only get worse when more policies apply.
    wide = frame.pivot(on="pyStage", index="pySubjectID", values="pxPriority")
    for earlier, later in pairwise(STAGES[:3]):
        both = wide.filter(pl.col(earlier).is_not_null() & pl.col(later).is_not_null())
        assert (both[later] <= both[earlier]).all()
    assert frame.select(pl.col("pyModelPropensity", "FinalPropensity").is_between(0, 1).all()).row(0) == (True, True)
    assert (frame["pxRank"] == 1).all()
    assert (frame["ModelPositives"] >= 0).all()


def test_custom_catalog_has_customers_without_actions(custom_rows):
    counts = _per_stage(custom_rows)
    assert counts["Eligibility"] > counts["Suitability"] >= counts["Arbitration"]


def test_value_finder_class_reads_the_view_without_warnings(rows):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        finder = ValueFinder(rows.lazy())
        counts = finder.aggregates.get_counts_per_stage().collect()
    assert finder.n_customers == rows["pySubjectID"].n_unique()
    assert 0 < finder.threshold < 1
    assert set(counts["Stage"]) == set(STAGES)
    assert (counts["RelevantActions"] > counts["IrrelevantActions"]).all()


def test_from_mock_data_is_the_view_of_the_demo_bundle():
    arguments = {"days": 56, "seed": 7, "end": "canonical"}
    mine = ValueFinder.from_mock_data(n=2_000, **arguments)
    demo = demo_data(interactions=2_000, **arguments)
    assert_frame_equal(mine.df.collect(), demo.value_finder.df.collect())
    assert mine.n_customers == demo.ih.data.select(pl.col("SubjectID").n_unique()).collect().item()


def test_snapshot_source_has_no_value_finder_view():
    with pytest.raises(ValueError, match="Value Finder"):
        _ = demo_data(source="snapshot").value_finder
