"""Attributes of the simulated subjects, the same in every view."""

from __future__ import annotations

from bisect import bisect
from functools import cache
from itertools import accumulate, pairwise
from typing import TYPE_CHECKING

from ._binning import _decimals, _symbols
from ._random import entity_rng

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from random import Random

    from ._spec import SampleSpec
    from ._world import SampleWorld
    from .schema import Predictor

SUBJECT_FAMILIES = ("customer", "account", "external_model")
"""Predictor families that describe the subject, not one offer."""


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


def subject_predictors(spec: SampleSpec) -> tuple[Predictor, ...]:
    """The predictors that describe a subject, in the order their values are drawn."""
    return tuple(p for p in spec.predictors if p.family in SUBJECT_FAMILIES)


def subject_drawer(predictors: Sequence[Predictor]) -> Callable[[Random], list[str | float | None]]:
    """A function that draws one value per predictor, as :func:`predictor_value` does, but faster."""
    steps: list[tuple[float, list, list[float], int] | None] = []
    for predictor in predictors:
        distribution = predictor.distribution
        missing = predictor.missing_probability or 0.0
        if distribution is None or missing >= 1.0:
            steps.append(None)
        elif predictor.data_type == "symbolic":
            steps.append((missing, _symbols(predictor), list(accumulate(distribution.weights)), -1))
        else:
            steps.append(
                (
                    missing,
                    list(pairwise(distribution.edges)),
                    list(accumulate(distribution.weights)),
                    _decimals(predictor),
                )
            )

    def draw(rng: Random) -> list[str | float | None]:
        values: list[str | float | None] = []
        for step in steps:
            if step is None or rng.random() < step[0]:
                values.append(None)
                continue
            _, population, cumulative, decimals = step
            # What ``rng.choices(population, weights)`` draws, without its overhead.
            chosen = population[bisect(cumulative, rng.random() * (cumulative[-1] + 0.0), 0, len(population) - 1)]
            values.append(chosen if decimals < 0 else round(rng.uniform(*chosen), decimals))
        return values

    return draw


@cache
def _drawer(spec: SampleSpec) -> tuple[tuple[str, ...], Callable[[Random], list[str | float | None]]]:
    predictors = subject_predictors(spec)
    return tuple(p.id for p in predictors), subject_drawer(predictors)


def subject_attributes(world: SampleWorld, subject_id: str) -> dict[str, str | float | None]:
    """The attributes of one subject.

    Drawn for every subject predictor of the specification from the
    subject's own random stream, so a subject has the same attributes in
    every view and whichever configuration is explained.
    """
    names, draw = _drawer(world.spec)
    return dict(zip(names, draw(entity_rng(world.seed, "explanations", "subject", subject_id)), strict=True))
