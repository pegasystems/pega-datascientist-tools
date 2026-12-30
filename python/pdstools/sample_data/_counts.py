"""Aggregate Interaction History view of the shared sample world.

:mod:`._ih` samples one row per outcome of a sampled decision, which suits
the Interaction History analyses but is far below the channel volumes of the
world. This view draws the daily impressions and positive responses of every
treatment directly from the world, at full volume and without simulating a
subject.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl

from ._adm import _runs_to_end, _weight
from ._plan import resolved_plan, stream_id
from ._random import entity_rng
from ._world import binomial

if TYPE_CHECKING:
    from ._world import SampleWorld
    from .schema import Action, ActionChannel, Treatment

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
        and treatment identifiers of the specification. An action without
        treatments in a channel has one row per day there, with an empty
        treatment.
    """
    return counts_with_rate(world).select(list(_SCHEMA))


@dataclass(frozen=True)
class _Stream:
    """What is offered in one channel: a treatment of an action, or the action itself when it has none."""

    action: Action
    membership: ActionChannel
    treatment: Treatment | None
    weight: float
    rate: float
    launched: bool
    start: int
    stop: int

    @property
    def id(self) -> str:
        return stream_id(
            self.action.id,
            self.membership.channel,
            self.membership.direction,
            None if self.treatment is None else self.treatment.id,
        )


def _streams(world: SampleWorld) -> list[_Stream]:
    treatments = {t.id: t for t in world.spec.treatments}
    streams = []
    for action in world.spec.active_actions:
        start = world.window_day(action.start_day) if action.start_day > 0 else 0
        stop = world.days if _runs_to_end(action.stop_day) else world.window_day(action.stop_day or 0)
        for member in action.channels:
            offered: list[Treatment | None] = [treatments[t] for t in member.treatment_ids]
            for treatment in offered or [None]:
                share = 1.0 if treatment is None else treatment.volume_share
                rate = (treatment or member).baseline_probability
                streams.append(
                    _Stream(
                        action, member, treatment, member.volume_weight * share, rate, action.start_day > 0, start, stop
                    )
                )
    return streams


def counts_with_rate(world: SampleWorld) -> pl.LazyFrame:
    """The rows of :func:`interaction_counts` with what the outcome counts need as well.

    ``Rate`` is the response probability of the treatment that day and
    ``Baseline`` its mature one; ``Stream`` identifies what is offered.
    """
    streams = _streams(world)
    totals: list[dict[tuple[str, str], float]] = [{} for _ in range(world.days)]
    for stream in streams:
        key = (stream.membership.channel, stream.membership.direction)
        for day in range(stream.start, stream.stop):
            totals[day][key] = totals[day].get(key, 0.0) + _weight(stream, stream.start, day)

    plan = resolved_plan(world)
    schema = {
        **_SCHEMA,
        "Rate": pl.Float64,
        "Baseline": pl.Float64,
        "Stream": pl.Utf8,
        "Configuration": pl.Utf8,
        "Placement": pl.Utf8,
    }
    rows: dict[str, list] = {name: [] for name in schema}
    for stream in streams:
        action, member, treatment = stream.action, stream.membership, stream.treatment
        treatment_id = None if treatment is None else treatment.id
        plan_key = (member.configuration, action.id, member.channel, member.direction, treatment_id)
        key = (member.channel, member.direction)
        days = world.channel_days(*key)
        baseline = world.baseline(*key)
        effects = world.action_effects(action.id, *key)
        rng = entity_rng(world.seed, "counts", stream.id)
        for day in range(stream.start, stream.stop):
            share = _weight(stream, stream.start, day) / totals[day][key]
            rate = stream.rate * days[day].ctr / baseline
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
                action.id,
                treatment_id,
                member.channel,
                member.direction,
                action.issue,
                action.group,
                action.name,
                None if treatment is None else treatment.name,
                impressions,
                positives,
                min(1.0, rate),
                stream.rate,
                stream.id,
                member.configuration,
                None if treatment is None else treatment.placement,
            )
            for column, value in zip(schema, values, strict=True):
                rows[column].append(value)
    return pl.LazyFrame(rows, schema=schema)
