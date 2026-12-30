"""Pin the built-in world on a second seed, window and scale.

The versioned snapshot test covers seed 42 on the default window. These
integer totals were captured before the specification became configurable,
so a change to the generator that moves the built-in data fails here.
"""

import hashlib
from datetime import date

import polars as pl
import pytest
from pdstools.sample_data._adm import model_snapshots
from pdstools.sample_data._binning import predictor_binning
from pdstools.sample_data._ih import interaction_history
from pdstools.sample_data._impact import impact_analyzer_data
from pdstools.sample_data._prediction import prediction_snapshots
from pdstools.sample_data._world import sample_world


@pytest.fixture(scope="module")
def world():
    return sample_world(seed=7, days=56, end=date(2026, 11, 8), scale=0.5)


def test_model_snapshots_are_pinned(world):
    models = model_snapshots(world).collect()
    last = models.filter(pl.col("pySnapshotTime") == pl.col("pySnapshotTime").max())
    assert models.height == 40705
    assert int(last["pyPositives"].sum()) == 1742341
    assert int(last["pyNegatives"].sum()) == 74864129
    assert int(models["pyActivePredictors"].sum()) == 1125443
    identifiers = "\n".join(sorted(models["pyModelID"].unique()))
    assert hashlib.sha256(identifiers.encode()).hexdigest()[:16] == "ccd603a296d416f7"


def test_predictor_binning_is_pinned(world):
    binning = predictor_binning(world).collect()
    assert binning.height == 235161
    assert int(binning["pyBinPositives"].sum()) == 234627536
    assert int(binning["pyBinNegatives"].sum()) == 10008690058


def test_prediction_snapshots_are_pinned(world):
    prediction = prediction_snapshots(world).collect()
    assert prediction.height == 1064
    assert int(prediction["pyPositives"].sum()) == 424752
    assert int(prediction["pyNegatives"].sum()) == 19165334


def test_interaction_history_and_impact_are_pinned(world):
    interactions = interaction_history(world, 5_000)
    ih = interactions.collect()
    assert ih.height == 6351
    assert ih["pySubjectID"].n_unique() == 1590
    assert dict(ih.group_by("pyOutcome").len().iter_rows()) == {
        "Accepted": 40,
        "Clicked": 134,
        "Conversion": 49,
        "Impression": 4247,
        "Opened": 242,
        "Pending": 1639,
    }
    impact = impact_analyzer_data(interactions, world.spec).collect()
    assert impact.height == 4107
    assert int(impact["Impressions"].sum()) == 5886
    assert int(impact["Accepts"].sum()) == 174
