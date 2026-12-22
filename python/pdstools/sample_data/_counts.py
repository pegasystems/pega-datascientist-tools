"""Aggregate Interaction History view of the shared sample world.

:mod:`._ih` samples one row per outcome of a sampled decision, which suits
the Interaction History analyses but is far below the channel volumes of the
world. This view draws the daily impressions and positive responses of every
treatment directly from the world, at full volume and without simulating a
subject.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from ._adm import _runs_to_end, _weight, adm_models
from ._plan import resolved_plan
from ._random import entity_rng
from ._world import binomial

if TYPE_CHECKING:
    from ._world import SampleWorld

_SCHEMA = {
    "Day": pl.Date,
    "ActionID": pl.Utf8,
    "TreatmentID": pl.Utf8,
    "Channel": pl.Utf8,
    "Direction": pl.Utf8,
    "Issue": pl.Utf8,
    "Group": pl.Utf8,
    "Name": pl.Utf8,
    "Treatment": pl.Utf8,
    "Impressions": pl.Int64,
    "Positives": pl.Int64,
}


def interaction_counts(world: SampleWorld) -> pl.LazyFrame:
    """Sample daily impressions and positive responses per treatment.

    A treatment gets its share of the channel's volume of the day among the
    treatments active that day, with the same novelty boost for launched
    actions as the model snapshots, and responds at its own probability
    scaled by the channel's rate of the day. Timed stories on the channel or
    on the action apply. On a day that the plan of the world covers for a
    channel, the impressions are those of the plan, and the positives too
    when the plan gives them. Each treatment has its own random stream, so a
    story changes the rows it is about and no other.

    Parameters
    ----------
    world : SampleWorld
        Shared latent state.

    Returns
    -------
    pl.LazyFrame
        One row per treatment and day of its lifetime, keyed by the action
        and treatment identifiers of the specification.
    """
    return counts_with_rate(world).select(list(_SCHEMA))


def counts_with_rate(world: SampleWorld) -> pl.LazyFrame:
    """The rows of :func:`interaction_counts` with ``Rate``: the response probability of the treatment that day."""
    spec = world.spec
    actions = {a.id: a for a in spec.actions}
    configurations = {t.id: t.configuration for t in spec.treatments}
    models = [
        m for m in adm_models(spec) if configurations.get(m.context.treatment_id or "") == m.context.configuration
    ]
    bounds = {}
    for model in models:
        action = actions[model.context.action_id]
        start = world.window_day(action.start_day) if action.start_day > 0 else 0
        stop = world.days if _runs_to_end(action.stop_day) else world.window_day(action.stop_day or 0)
        bounds[model.model_id] = (start, stop)
    totals: list[dict[tuple[str, str], float]] = [{} for _ in range(world.days)]
    for model in models:
        key = (model.context.channel, model.context.direction)
        start, stop = bounds[model.model_id]
        for day in range(start, stop):
            totals[day][key] = totals[day].get(key, 0.0) + _weight(model, start, day)

    plan = resolved_plan(world)
    schema = {**_SCHEMA, "Rate": pl.Float64}
    rows: dict[str, list] = {name: [] for name in schema}
    for model in models:
        context = model.context
        plan_key = (context.configuration, context.action_id, context.channel, context.direction, context.treatment_id)
        key = (context.channel, context.direction)
        days = world.channel_days(*key)
        baseline = world.baseline(*key)
        effects = world.action_effects(context.action_id, *key)
        rng = entity_rng(world.seed, "counts", str(context.treatment_id))
        start, stop = bounds[model.model_id]
        for day in range(start, stop):
            share = _weight(model, start, day) / totals[day][key]
            rate = model.rate * days[day].ctr / baseline
            if effects is not None:
                share = min(1.0, share * effects[day][0])
                rate *= effects[day][1]
            impressions = binomial(round(days[day].volume), share, rng.gauss(0.0, 1.0))
            positives = binomial(impressions, min(1.0, rate), rng.gauss(0.0, 1.0))
            given = None if plan is None else plan.of(plan_key, day)
            if given is not None:
                # The plan gives the count; the draws above keep the random stream of the other days.
                impressions = given[0]
                positives = binomial(impressions, min(1.0, rate), rng.gauss(0.0, 1.0)) if given[1] is None else given[1]
            values = (
                days[day].date,
                context.action_id,
                context.treatment_id,
                context.channel,
                context.direction,
                actions[context.action_id].issue,
                actions[context.action_id].group,
                actions[context.action_id].name,
                model.treatment,
                impressions,
                positives,
                min(1.0, rate),
            )
            for column, value in zip(schema, values, strict=True):
                rows[column].append(value)
    return pl.LazyFrame(rows, schema=schema)
