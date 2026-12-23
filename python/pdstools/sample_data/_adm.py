"""ADM datamart view of the shared sample world."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from math import exp, pi, sin
from typing import TYPE_CHECKING, Protocol
from uuid import NAMESPACE_URL, uuid5

import polars as pl

from ._calendar import DEFAULT_DAYS
from ._random import entity_rng
from ._world import OMNI, SampleWorld, binomial
from .schema import ModelCase, SeededCases

if TYPE_CHECKING:
    from ._spec import SampleSpec
    from .schema import Channel, ModelContext

APPLIES_TO_CLASS = "Data-Decision-Request-Customer"
"""Class the sample's ADM models apply to."""

_ID_NAMESPACE = uuid5(NAMESPACE_URL, "https://github.com/pegasystems/pega-datascientist-tools/sample-data/adm")
_SNAPSHOT_TIME = "T220349.000 GMT"

_LEARNING_POSITIVES = {"NaiveBayes": 150.0, "GradientBoost": 120.0}
_PLATEAU_SD = 4.5
_PLATEAU_RANGE = (53.0, 82.0)
_LOW_SIGNAL_PLATEAU = 54.0
_LOW_SIGNAL_PLATEAU_SD = 1.5
_ACTIVE_SHARE = {"NaiveBayes": (0.20, 0.03, 0.45), "GradientBoost": (0.40, 0.20, 0.80)}
_NAMING_KINDS = ("hidden_name", "hidden_group", "empty_group")
_QUALITY_KINDS = ("stuck", "weak", "overfit")
_SEEDED_MIN_EXPECTED_POSITIVES = 250
_DEFAULT_REPORT_ACTIVE = 30
_NOVELTY_BOOST = 3.0
_NOVELTY_DAYS = 14.0

ZERO_WIDTH_SPACE = "\u200b"
NO_BREAK_SPACE = "\u00a0"

_SCHEMA = {
    "pyModelID": pl.Utf8,
    "pyAppliesToClass": pl.Utf8,
    "pyConfigurationName": pl.Utf8,
    "pyModelTechnique": pl.Utf8,
    "pyIssue": pl.Utf8,
    "pyGroup": pl.Utf8,
    "pyName": pl.Utf8,
    "pyChannel": pl.Utf8,
    "pyDirection": pl.Utf8,
    "pyTreatment": pl.Utf8,
    "pySnapshotTime": pl.Utf8,
    "pyPositives": pl.Float64,
    "pyNegatives": pl.Float64,
    "pyResponseCount": pl.Float64,
    "pyPerformance": pl.Float64,
    "pyActivePredictors": pl.Int64,
    "pyTotalPredictors": pl.Int64,
}


@dataclass(frozen=True)
class AdmModel:
    """One action-level ADM model of the sample world."""

    model_id: str
    """Stable identifier derived from the model context, independent of the seed."""
    context: ModelContext
    """Configuration, action, channel and treatment this model learns for."""
    technique: str
    """``NaiveBayes`` or ``GradientBoost``."""
    issue: str
    group: str
    name: str
    treatment: str | None
    total_predictors: int
    weight: float
    """Relative share of its traffic pool."""
    rate: float
    """Mature weekday success probability."""
    launched: bool = False
    """Whether the action launched during the window, so ADM explores it more at first."""
    naming_case: str | None = None
    """Deliberate naming defect: ``hidden_name``, ``hidden_group`` or ``empty_group``."""


def model_id(
    configuration: str,
    action_id: str,
    channel: str,
    treatment_id: str | None,
    direction: str | None = None,
) -> str:
    """Return the seed-independent ModelID of one model context.

    The direction is part of the identity only where it is passed: for a
    channel name that the specification has in both directions.
    """
    identity = f"{configuration}|{action_id}|{channel}|{treatment_id or ''}"
    return str(uuid5(_ID_NAMESPACE, identity if direction is None else f"{identity}|{direction}"))


def summary_model_id(configuration: str) -> str:
    """Return the ModelID of an AGB configuration's summary model."""
    return str(uuid5(_ID_NAMESPACE, f"{configuration}|summary"))


@cache
def adm_models(spec: SampleSpec) -> tuple[AdmModel, ...]:
    """Enumerate the action-level ADM models of a specification.

    Includes the deliberate naming defects reviewed by the Health Check:
    two treatments of one Web action carry a zero-width space in their
    action name, one Mobile action's models carry a trailing non-breaking
    space in their group, and three models have an empty group.
    """
    actions = {a.id: a for a in spec.actions}
    treatments = {t.id: t for t in spec.treatments}
    configurations = {c.name: c for c in spec.configurations}
    memberships = {(a.id, m.channel, m.direction): m for a in spec.actions for m in a.channels}
    names = [c.name for c in spec.channels]
    both_directions = {name for name in names if names.count(name) > 1}
    naming = [c for c in spec.cases if isinstance(c, ModelCase) and c.kind in _NAMING_KINDS]

    models = []
    for context in spec.model_contexts:
        action = actions[context.action_id]
        membership = memberships[(context.action_id, context.channel, context.direction)]
        configuration = configurations[context.configuration]
        if context.treatment_id is None:
            treatment = None
            weight = membership.volume_weight
            rate = membership.baseline_probability
        else:
            treatment = treatments[context.treatment_id]
            weight = membership.volume_weight * treatment.volume_share
            rate = treatment.baseline_probability
        name, group = action.name, action.group
        case = next(
            (c.kind for kind in _NAMING_KINDS for c in naming if c.kind == kind and c.applies_to(context)), None
        )
        if case == "hidden_name":
            name += ZERO_WIDTH_SPACE
        elif case == "hidden_group":
            group += NO_BREAK_SPACE
        elif case == "empty_group":
            group = ""
        models.append(
            AdmModel(
                model_id(
                    context.configuration,
                    context.action_id,
                    context.channel,
                    context.treatment_id,
                    context.direction if context.channel in both_directions else None,
                ),
                context,
                configuration.technique,
                action.issue,
                group,
                name,
                None if treatment is None else treatment.name,
                len(configuration.predictor_ids),
                weight,
                rate,
                action.start_day > 0,
                case,
            )
        )
    return tuple(models)


def default_report_model(spec: SampleSpec) -> AdmModel:
    """Return the model used by the default Model Report.

    It is the model of the specification's ``showcase`` case: in the
    built-in catalog the busiest Mobile Naive Bayes model that exists for
    the whole window, so it is mature with about thirty active predictors.

    Raises
    ------
    ValueError
        If the specification has no ``showcase`` case.
    """
    models = _showcase_models(spec)
    if not models:
        raise ValueError("The specification has no showcase case to take the default report model from.")
    return models[0]


def _showcase_models(spec: SampleSpec) -> tuple[AdmModel, ...]:
    return _case_models(spec, ("showcase",))


def _case_models(spec: SampleSpec, kinds: tuple[str, ...]) -> tuple[AdmModel, ...]:
    cases = [c for c in spec.cases if isinstance(c, ModelCase) and c.kind in kinds]
    return tuple(m for m in adm_models(spec) if any(c.applies_to(m.context) for c in cases))


def _runs_to_end(stop_day: int | None) -> bool:
    return stop_day is None or stop_day >= DEFAULT_DAYS


def _window_bounds(world: SampleWorld, context: ModelContext) -> tuple[int, int]:
    start = world.window_day(context.start_day) if context.start_day > 0 else 0
    stop_day = context.stop_day
    if stop_day is None or _runs_to_end(stop_day):
        return start, world.days
    return start, world.window_day(stop_day)


def _pool(world: SampleWorld, model: AdmModel, day: int) -> tuple[str, float]:
    """Traffic pool of a model on one day and the pool's share of channel volume.

    Multi-channel models learn from the same responses as the channel models,
    so they form a separate pool per channel rather than competing for traffic.
    """
    name, direction = model.context.channel, model.context.direction
    channel = f"{name}/{direction}"
    if model.context.role == "multi_channel":
        return f"{channel}|{OMNI}|{model.context.configuration}", 1.0
    if model.context.role == "challenger":
        return f"{channel}|challenger", 0.5
    return f"{channel}|primary", 0.5 if _is_challenged(world, model, day) else 1.0


def _is_challenged(world: SampleWorld, model: AdmModel, day: int) -> bool:
    start = world.action_challenger_day(model.context.action_id, model.context.channel, model.context.direction)
    return start is not None and day >= start


def _add_to_pools(world: SampleWorld, model: AdmModel, start: int, day: int, totals: dict[str, float]) -> None:
    """Add the weight of a model on one day to the totals its traffic share is measured against.

    Challengers split the traffic of all actions in the channel, so an
    action that has no challenger running counts in their total as well.
    """
    pool, _ = _pool(world, model, day)
    weight = _weight(model, start, day)
    totals[pool] = totals.get(pool, 0.0) + weight
    first = world.challenger_day(model.context.channel, model.context.direction)
    if model.context.role == "primary" and first is not None and day >= first and not _is_challenged(world, model, day):
        challengers = f"{model.context.channel}/{model.context.direction}|challenger"
        totals[challengers] = totals.get(challengers, 0.0) + weight


class _Weighted(Protocol):
    @property
    def weight(self) -> float: ...

    @property
    def launched(self) -> bool: ...


def _weight(model: _Weighted, start: int, day: int) -> float:
    if not model.launched:
        return model.weight
    return model.weight * (1 + _NOVELTY_BOOST * exp(-(day - start) / _NOVELTY_DAYS))


def _has_prehistory(world: SampleWorld, model: AdmModel) -> bool:
    channel = world.channel(model.context.channel, model.context.direction)
    return model.context.prehistory and (channel is None or channel.initial_probability is None)


@cache
def seeded_cases(world: SampleWorld) -> dict[str, str]:
    """Map ModelIDs of the seeded quality cases to ``stuck``, ``weak`` or ``overfit``.

    Cases are drawn from models with prehistory in valid channels that run
    for the whole window, so their counts make them mature.
    """
    models = adm_models(world.spec)
    cases: dict[str, str] = {
        m.model_id: case.kind
        for case in world.spec.cases
        if isinstance(case, ModelCase) and case.kind in _QUALITY_KINDS
        for m in models
        if case.applies_to(m.context)
    }
    seeded = [c for c in world.spec.cases if isinstance(c, SeededCases)]
    if not seeded:
        return cases
    reserved = {*cases, *(m.model_id for m in _showcase_models(world.spec))}
    initial_totals: dict[str, float] = {}
    for model in models:
        start, stop = _window_bounds(world, model.context)
        if start == 0 and stop > 0:
            _add_to_pools(world, model, start, 0, initial_totals)

    eligible = sorted(
        (
            m
            for m in models
            if _has_prehistory(world, m)
            and _runs_to_end(m.context.stop_day)
            and m.naming_case is None
            and m.model_id not in reserved
            and (
                world._daily_volume(m.context.channel, m.context.direction)[0]
                / world.scale
                * (world.days + _channel(world, m).prehistory_days[0])
                * m.weight
                / initial_totals[_pool(world, m, 0)[0]]
                * m.rate
                >= _SEEDED_MIN_EXPECTED_POSITIVES
            )
        ),
        key=lambda m: (m.weight, m.model_id),
    )
    rng = entity_rng(world.seed, "adm", "seeded-cases")
    for counts in seeded:
        candidates = [m for m in eligible if m.context.channel in counts.channels and m.model_id not in cases]
        quiet = candidates[: len(candidates) // 4]
        if counts.overfit > len(quiet) or counts.stuck + counts.weak > len(candidates) - counts.overfit:
            raise ValueError(
                f"The specification seeds {counts.stuck + counts.weak + counts.overfit} quality cases, "
                f"but only {len(candidates)} mature models are eligible."
            )
        overfit = rng.sample(quiet, counts.overfit)
        rest = [m for m in candidates if m not in overfit]
        chosen = rng.sample(rest, counts.stuck + counts.weak)
        cases.update({m.model_id: "overfit" for m in overfit})
        cases.update({m.model_id: "stuck" for m in chosen[: counts.stuck]})
        cases.update({m.model_id: "weak" for m in chosen[counts.stuck :]})
    return cases


def _channel(world: SampleWorld, model: AdmModel) -> Channel:
    channel = world.channel(model.context.channel, model.context.direction)
    if channel is None:
        raise ValueError(f"Model {model.model_id} has no specification channel.")
    return channel


def _pool_totals(world: SampleWorld, models: tuple[AdmModel, ...]) -> list[dict[str, float]]:
    totals: list[dict[str, float]] = [{} for _ in range(world.days)]
    for model in models:
        start, stop = _window_bounds(world, model.context)
        for day in range(start, stop):
            _add_to_pools(world, model, start, day, totals[day])
    return totals


def model_snapshots(world: SampleWorld) -> pl.LazyFrame:
    """Sample daily ADM model snapshots in the ``PR_DATA_DM_ADMMART_MDL_FACT`` shape.

    Every model has one row per day from its start. Counts and AUC are
    cumulative: models that existed before the window start with history,
    Mobile models learn from zero, and stopped actions keep their last
    state. Each AGB configuration also emits a daily summary row with empty
    context keys, which pdstools drops on load.

    On a day that the plan of the world covers for a channel and
    configuration, the responses of a model are those of the plan, and its
    positives and performance too when the plan gives them. A given
    performance holds until the plan gives the next one.

    Parameters
    ----------
    world : SampleWorld
        Shared latent state.

    Returns
    -------
    pl.LazyFrame
        Raw model rows, ready for :class:`pdstools.ADMDatamart`.
    """
    from ._plan import resolved_plan

    plan = resolved_plan(world)
    models = adm_models(world.spec)
    cases = seeded_cases(world)
    report_models = {m.model_id for m in _showcase_models(world.spec)}
    totals = _pool_totals(world, models)
    timestamps = [f"{when:%Y%m%d}{_SNAPSHOT_TIME}" for when in world.dates]
    volumes = {(c.name, c.direction): world._daily_volume(c.name, c.direction)[0] for c in world.spec.channels}
    rows: dict[str, list] = {name: [] for name in _SCHEMA}
    summaries: dict[tuple[str, int], list[float]] = {}
    plateaus = {c.name: c.performance_plateau for c in world.spec.configurations}

    for model in models:
        context = model.context
        channel = _channel(world, model)
        rng = entity_rng(world.seed, "adm", model.model_id)
        case = cases.get(model.model_id)
        start, stop = _window_bounds(world, context)
        if start >= world.days:
            continue
        days = world.channel_days(context.channel, context.direction)
        feedback = world.feedback(context.channel, model.technique, context.direction)
        baseline = world.baseline(context.channel, context.direction)
        volume = volumes[(context.channel, context.direction)]
        effects = world.action_effects(context.action_id, context.channel, context.direction)
        low, high = _PLATEAU_RANGE
        low_signal = model.issue in channel.low_signal_issues
        mean = _LOW_SIGNAL_PLATEAU if low_signal else plateaus[context.configuration]
        deviation = _LOW_SIGNAL_PLATEAU_SD if low_signal else _PLATEAU_SD
        plateau = min(high, max(low, rng.gauss(mean, deviation)))
        median, floor_, ceiling = _ACTIVE_SHARE[model.technique]
        share = min(ceiling, max(floor_, median * exp(rng.gauss(0.0, 0.55))))
        active = round(model.total_predictors * share)
        if model.model_id in report_models:
            active = _DEFAULT_REPORT_ACTIVE
        fixed_auc = {
            "stuck": 50.0,
            "weak": rng.uniform(50.6, 51.8),
            "overfit": rng.uniform(86.0, 92.0),
        }.get(case or "")
        if case == "stuck":
            active = 0
        tau = _LEARNING_POSITIVES[model.technique]
        phase = rng.uniform(0, 2 * pi)

        plan_key = (context.configuration, context.action_id, context.channel, context.direction, context.treatment_id)
        given_auc = None
        positives = negatives = 0
        if _has_prehistory(world, model):
            pool, pool_share = _pool(world, model, start)
            expected = volume * pool_share * model.weight / totals[start][pool]
            history = round(expected * rng.uniform(*channel.prehistory_days))
            positives = round(history * model.rate)
            negatives = history - positives

        for day in range(start, world.days):
            if day < stop:
                pool, pool_share = _pool(world, model, day)
                trials = round(days[day].volume * pool_share)
                share_of_pool = _weight(model, start, day) / totals[day][pool]
                rate = model.rate * days[day].ctr / baseline
                if effects is not None:
                    share_of_pool = min(1.0, share_of_pool * effects[day][0])
                    rate *= effects[day][1]
                responses = binomial(trials, share_of_pool, rng.gauss(0.0, 1.0))
                new_positives = binomial(responses, min(1.0, rate), rng.gauss(0.0, 1.0))
                given = None if plan is None else plan.of(plan_key, day)
                if given is not None:
                    responses = given[0]
                    new_positives = (
                        binomial(responses, min(1.0, rate), rng.gauss(0.0, 1.0)) if given[1] is None else given[1]
                    )
                    given_auc = given[2] if given[2] is not None else given_auc
                withheld, burst = feedback[day]
                positives += new_positives
                if given is not None:
                    negatives += responses - new_positives
                else:
                    negatives += 0 if withheld else round((responses - new_positives) * burst)
            learning = 1 - exp(-positives / tau)
            if given_auc is not None:
                auc = given_auc
            elif fixed_auc is not None:
                auc = fixed_auc
            else:
                offset = 0.0 if channel.initial_probability is not None else 0.5 * (days[day].auc - days[0].auc)
                auc = 50 + (plateau - 50) * learning + learning * (0.4 * sin(2 * pi * day / 61 + phase) + offset)
            values = (
                model.model_id,
                APPLIES_TO_CLASS,
                context.configuration,
                model.technique,
                model.issue,
                model.group,
                model.name,
                context.channel,
                context.direction,
                model.treatment,
                timestamps[day],
                float(positives),
                float(negatives),
                float(positives + negatives),
                round(min(100.0, max(50.0, auc)), 4),
                round(active * learning),
                model.total_predictors,
            )
            for column, value in zip(_SCHEMA, values, strict=True):
                rows[column].append(value)
            if model.technique == "GradientBoost":
                summary = summaries.setdefault((context.configuration, day), [0.0, 0.0, 0.0])
                summary[0] += positives
                summary[1] += negatives
                summary[2] += auc * (positives + negatives)

    totals_by_configuration = {c.name: len(c.predictor_ids) for c in world.spec.configurations}
    for (configuration, day), (sum_positives, sum_negatives, weighted_auc) in sorted(summaries.items()):
        summary_responses = sum_positives + sum_negatives
        summary_auc = weighted_auc / summary_responses if summary_responses else 50.0
        summary_values = (
            summary_model_id(configuration),
            APPLIES_TO_CLASS,
            configuration,
            "GradientBoost",
            None,
            None,
            None,
            None,
            None,
            None,
            timestamps[day],
            sum_positives,
            sum_negatives,
            summary_responses,
            round(min(100.0, max(50.0, summary_auc)), 4),
            totals_by_configuration[configuration],
            totals_by_configuration[configuration],
        )
        for column, value in zip(_SCHEMA, summary_values, strict=True):
            rows[column].append(value)

    return pl.LazyFrame(rows, schema=_SCHEMA)
