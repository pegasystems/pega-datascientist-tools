"""Subjects of the sample world: who the decisions are made for, and their attributes."""

from __future__ import annotations

from bisect import bisect
from datetime import timedelta
from functools import cache
from itertools import accumulate, pairwise
from typing import TYPE_CHECKING

import polars as pl

from ._binning import _decimals, _symbols
from ._random import entity_rng

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from datetime import date
    from random import Random

    from ._spec import SampleSpec
    from ._world import SampleWorld
    from .schema import Predictor

    Value = str | float | None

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


def _drawer(predictors: Sequence[Predictor]) -> Callable[[Random], list[Value]]:
    """A function that draws one value per predictor, as :func:`predictor_value` does, but faster."""
    steps: list[tuple[float, list, list[float], int] | None] = []
    for predictor in predictors:
        distribution = predictor.distribution
        missing = predictor.missing_probability or 0.0
        if distribution is None or missing >= 1.0:
            steps.append(None)
            continue
        symbolic = predictor.data_type == "symbolic"
        population = _symbols(predictor) if symbolic else list(pairwise(distribution.edges))
        steps.append(
            (missing, population, list(accumulate(distribution.weights)), -1 if symbolic else _decimals(predictor))
        )

    def draw(rng: Random) -> list[Value]:
        values: list[Value] = []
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


def _day(value: date) -> str:
    return f"{value:%Y%m%d}"


def _days_before(end: date, days: Value) -> str | None:
    return None if days is None else _day(end - timedelta(days=int(days)))


def _birth_date(end: date, age: Value, rng: Random) -> str | None:
    if age is None:
        return None
    # The 28th at most: that day exists in every month of every year.
    birthday = end.replace(year=end.year - int(age), day=min(end.day, 28))
    return _day(birthday - timedelta(days=rng.randrange(360)))


def _score_time(end: date, stale: Value, rng: Random) -> str:
    age = rng.randrange(91, 366) if stale == "true" else rng.randrange(91)
    return f"{_day(end - timedelta(days=age))}T{rng.randrange(24):02d}{rng.randrange(60):02d}00.000 GMT"


_DERIVED: dict[str, Callable[[str, dict[str, Value], date, Random], Value]] = {
    "Customer.CustomerID": lambda subject_id, values, end, rng: subject_id,
    "Customer.BirthDate": lambda subject_id, values, end, rng: _birth_date(end, values.get("Customer.Age"), rng),
    "Customer.RelationshipStartDate": lambda subject_id, values, end, rng: _days_before(
        end, values.get("Customer.RelationshipLengthDays")
    ),
    "Customer.CreditScoreUpdatedTime": lambda subject_id, values, end, rng: _score_time(
        end, values.get("Customer.IsCreditScoreStale"), rng
    ),
    "Account.AccountID": lambda subject_id, values, end, rng: f"ACC-{subject_id}",
    "Account.AccountOpenDate": lambda subject_id, values, end, rng: _days_before(
        end, values.get("Account.RelationshipLengthDays")
    ),
    "Account.DueDate": lambda subject_id, values, end, rng: _day(end + timedelta(days=rng.randrange(1, 31))),
    "Account.MaturityDate": lambda subject_id, values, end, rng: _day(end + timedelta(days=rng.randrange(31, 3651))),
}
"""Identifiers and dates that follow from the subject, its other attributes and the last day of the window."""


@cache
def _attribute_source(world: SampleWorld) -> Callable[[str], dict[str, Value]]:
    subject = subject_predictors(world.spec)
    inputs = [p for p in subject if p.baseline_eligible]
    others = [p for p in subject if not p.baseline_eligible]
    derived = [p.id for p in subject if p.distribution is None and p.id in _DERIVED]
    draw_inputs, draw_others = _drawer(inputs), _drawer(others)
    order = [p.id for p in subject]
    drawn = [p.id for p in (*inputs, *others)]
    end = world.dates[-1]

    def attributes(subject_id: str) -> dict[str, Value]:
        # A stream of its own: a field that is not a model input never changes the model inputs.
        rng = entity_rng(world.seed, "subject profile", subject_id)
        values = dict(
            zip(
                drawn,
                (*draw_inputs(entity_rng(world.seed, "explanations", "subject", subject_id)), *draw_others(rng)),
                strict=True,
            )
        )
        for name in derived:
            values[name] = _DERIVED[name](subject_id, values, end, rng)
        return {name: values[name] for name in order}

    return attributes


def subject_attributes(world: SampleWorld, subject_id: str) -> dict[str, Value]:
    """The attributes of one subject.

    Drawn for every subject predictor of the specification from the
    subject's own random streams, so a subject has the same attributes in
    every view and whichever configuration is explained. Identifiers and
    dates without a distribution follow from the other attributes.
    """
    return _attribute_source(world)(subject_id)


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
        that describes the subject, also those that are no model input.
        Dates are ``YYYYMMDD`` text.
    """
    predictors = subject_predictors(world.spec)
    schema = {
        "pySubjectID": pl.Utf8(),
        "pySubjectType": pl.Utf8(),
        **{p.id: pl.Utf8() if p.data_type == "symbolic" else pl.Float64() for p in predictors},
    }
    attributes = _attribute_source(world)
    rows = [
        (subject_id, world.spec.subject_type, *attributes(subject_id).values())
        for subject_id in subject_population(world.spec, n)
    ]
    return pl.LazyFrame(rows, schema=schema, orient="row")
