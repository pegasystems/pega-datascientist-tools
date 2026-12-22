"""Subjects of the sample world: who the decisions are made for, and their attributes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from ._binning import _decimals, _symbols
from ._random import entity_rng

if TYPE_CHECKING:
    from random import Random

    from ._spec import SampleSpec
    from ._world import SampleWorld
    from .schema import Predictor

_SUBJECTS_PER_INTERACTION = 1 / 3


def subject_population(spec: SampleSpec, n: int) -> tuple[str, ...]:
    """Identifiers of the subjects that ``n`` decisions are drawn for.

    Those of the specification, or else one invented subject for every
    three decisions.
    """
    return spec.subject_ids or tuple(f"CUST-{i:07d}" for i in range(max(1, round(n * _SUBJECTS_PER_INTERACTION))))


def subject_predictors(spec: SampleSpec) -> tuple[Predictor, ...]:
    """The predictors that describe the subject, not the single interaction."""
    families = {g.name for g in spec.predictor_groups if g.level == "subject"}
    return tuple(p for p in spec.predictors if p.family in families)


def predictor_value(predictor: Predictor, rng: Random) -> str | float | None:
    """One value of a predictor; ``None`` when it is missing."""
    distribution = predictor.distribution
    missing = predictor.missing_probability or 0.0
    if distribution is None or missing >= 1.0 or rng.random() < missing:
        return None
    if predictor.data_type == "symbolic":
        return rng.choices(_symbols(predictor), distribution.weights)[0]
    i = rng.choices(range(len(distribution.weights)), distribution.weights)[0]
    return round(rng.uniform(distribution.edges[i], distribution.edges[i + 1]), _decimals(predictor))


def subject_attributes(world: SampleWorld, subject_id: str) -> dict[str, str | float | None]:
    """The attributes of one subject.

    Drawn for every subject predictor of the specification from the
    subject's own random stream, so a subject has the same attributes in
    every view and whichever configuration is explained.
    """
    rng = entity_rng(world.seed, "explanations", "subject", subject_id)
    return {p.id: predictor_value(p, rng) for p in subject_predictors(world.spec)}


def subject_profiles(world: SampleWorld, n: int) -> pl.LazyFrame:
    """The profile of every subject that ``n`` decisions are drawn for.

    The attributes are those the explanations view has for the same subject.
    A subject for whom no decision was drawn has a profile too, as a
    customer table also holds customers without interactions.

    Parameters
    ----------
    world : SampleWorld
        Shared latent state.
    n : int
        Number of decisions simulated, as for the Interaction History view.

    Returns
    -------
    pl.LazyFrame
        One row per subject, in the order of the population:
        ``pySubjectID``, ``pySubjectType`` and one column per predictor
        that describes the subject. A
        predictor without a distribution has no values.
    """
    predictors = subject_predictors(world.spec)
    schema = {
        "pySubjectID": pl.Utf8(),
        "pySubjectType": pl.Utf8(),
        **{p.id: pl.Utf8() if p.data_type == "symbolic" else pl.Float64() for p in predictors},
    }
    rows = [
        (subject_id, world.spec.subject_type, *subject_attributes(world, subject_id).values())
        for subject_id in subject_population(world.spec, n)
    ]
    return pl.LazyFrame(rows, schema=schema, orient="row")
