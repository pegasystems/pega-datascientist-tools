"""Outcome counts view: daily counts per treatment and outcome, as CDH analytics aggregate them."""

from __future__ import annotations

from datetime import datetime, time
from math import exp
from typing import TYPE_CHECKING

import polars as pl

from ._counts import counts_with_rate
from ._ih import _CONVERSION, _CONVERSION_CONTROL_SHARE, business_value
from ._outcomes import CONVERSION_OUTCOME, IMPRESSION_OUTCOME, OPENED_OUTCOME, has_conversions, recorded_outcomes
from ._plan import resolved_plan
from ._random import entity_rng
from ._world import binomial

if TYPE_CHECKING:
    from random import Random

    from ._world import SampleWorld

_CONVERSION_RATE = (
    _CONVERSION["Conversion-Test"] * (1 - _CONVERSION_CONTROL_SHARE)
    + _CONVERSION["Conversion-Control"] * _CONVERSION_CONTROL_SHARE
)

_PROPENSITY_NOISE = 0.03
"""Day-to-day spread of the average propensity of a treatment around its response probability."""

_SCHEMA = pl.Schema(
    {
        "granularity": pl.Utf8(),
        "pyChannel": pl.Utf8(),
        "truncated_timestamp": pl.Datetime("ms"),
        "pxDecisionTime": pl.Datetime("ms"),
        "pyIssue": pl.Utf8(),
        "pyGroup": pl.Utf8(),
        "pyName": pl.Utf8(),
        "record_count": pl.Float64(),
        "pyApplication": pl.Utf8(),
        "pyTreatment": pl.Utf8(),
        "pyOutcome": pl.Utf8(),
        "pyDirection": pl.Utf8(),
        "pyTag": pl.Utf8(),
        "pyLabel": pl.Utf8(),
        "PlacementType": pl.Utf8(),
        "IsUniqueResponse": pl.Boolean(),
        "Value": pl.Float64(),
        "pyPropensity": pl.Float64(),
        "FinalPropensity": pl.Float64(),
    }
)


def outcome_counts(world: SampleWorld) -> pl.LazyFrame:
    """Sample daily outcome counts per treatment in the shape of the ``actuals`` table.

    Pega Customer Decision Hub analytics read outcomes from a table that is
    aggregated beforehand: a row counts the events of one outcome for one
    treatment, channel and day. This view gives that table for the sample
    world, at its full channel volumes. It is :func:`._counts.interaction_counts`
    with one row per outcome, in the outcome names of the Interaction
    History view:

    - the impressions of a treatment, as ``Impression`` on an inbound and
      ``Pending`` on an outbound channel;
    - its positive responses, as ``Clicked`` or ``Accepted`` or as the
      outcome labels of the channel or the configuration say, with the value
      of the action summed in ``Value``;
    - ``Opened`` on a channel where an offer is opened before it is
      accepted, which includes every positive response;
    - the negative responses, where the outcome labels name them;
    - ``Conversion``, a part of the positive responses.

    ``pyPropensity`` and ``FinalPropensity`` are the propensity summed over
    the events that a row counts, as ``Value`` is and as in the table: the
    average over a set of rows is the sum of the column over the sum of
    ``record_count``. The models of the sample world are calibrated, so the
    average over the impressions of a treatment is close to its response
    probability of the day. The customers who responded had a higher
    propensity than the average customer; how much higher follows from the
    spread of customer affinity in the channel. The sample world does not
    adjust propensities after the model, so both columns are equal.

    An outcome that did not occur on a day has no row. The placement type is
    the placement of the treatment. The segment tag, the label and the
    unique-response flag are empty: the sample world has no segments.

    Parameters
    ----------
    world : SampleWorld
        Shared latent state.

    Returns
    -------
    pl.LazyFrame
        One row per treatment, day and outcome that occurred, with
        ``granularity`` ``"day"``.
    """
    spec = world.spec
    channels = {(c.name, c.direction): c for c in spec.channels}
    configurations = {c.name: c for c in spec.configurations}
    values = {a.id: business_value(a) for a in spec.actions}
    streams: dict[str, Random] = {}
    propensity_streams: dict[str, Random] = {}
    rows: list[tuple] = []
    counts = counts_with_rate(world).collect()
    plan = resolved_plan(world)
    day_index = {when: day for day, when in enumerate(world.dates)}
    for (
        day,
        action_id,
        _,
        channel_name,
        direction,
        issue,
        group,
        name,
        treatment,
        shown,
        positive,
        rate,
        baseline,
        stream,
        configuration,
        placement,
    ) in counts.iter_rows():
        channel = channels[(channel_name, direction)]
        rng = streams.get(stream)
        if rng is None:
            rng = streams[stream] = entity_rng(world.seed, "actuals", stream)
        noise = propensity_streams.get(stream)
        if noise is None:
            # Its own stream: the propensities do not move the counts drawn below.
            noise = propensity_streams[stream] = entity_rng(world.seed, "actuals", "propensity", stream)
        shown_propensity = min(0.999, rate * exp(_PROPENSITY_NOISE * noise.gauss(0.0, 1.0)))
        planned = plan.propensity(stream, day_index[day]) if plan is not None else None
        if planned is not None:
            shown_propensity = min(0.999, planned)
        # Response probability is the rate times a lognormal affinity, so responders average exp(sigma^2) higher.
        positive_propensity = min(0.999, shown_propensity * exp(channel.affinity_sigma**2))
        positive_label, negative_label = recorded_outcomes(channel, configurations[configuration])
        outcomes: list[tuple[str, int, float | None, float]] = [
            (IMPRESSION_OUTCOME[direction], shown, None, shown_propensity),
            (positive_label, positive, positive * values[action_id], positive_propensity),
        ]
        if channel.open_event:
            # As in the Interaction History: an offer is opened, and only then accepted.
            opening = min(1.0, max(baseline, 0.08 + 4 * baseline))
            unanswered = binomial(shown - positive, (opening - baseline) / (1 - baseline), rng.gauss(0.0, 1.0))
            opened = positive + unanswered
            lift = positive * (positive_propensity - shown_propensity) / opened if opened else 0.0
            opened_propensity = shown_propensity + lift
            outcomes.append((OPENED_OUTCOME, opened, None, opened_propensity))
        if negative_label is not None and shown > positive:
            total = shown * shown_propensity - positive * positive_propensity
            outcomes.append((negative_label, shown - positive, None, max(0.0, total / (shown - positive))))
        if has_conversions(spec, (channel_name, direction)):
            converted = binomial(positive, _CONVERSION_RATE, rng.gauss(0.0, 1.0))
            outcomes.append((CONVERSION_OUTCOME, converted, None, positive_propensity))
        when = datetime.combine(day, time())
        rows.extend(
            (
                "day",
                channel_name,
                when,
                when,
                issue,
                group,
                name,
                float(count),
                spec.application,
                treatment,
                outcome,
                direction,
                None,
                None,
                placement,
                None,
                value,
                propensity * count,
                propensity * count,
            )
            for outcome, count, value, propensity in outcomes
            if count > 0
        )
    return pl.LazyFrame(rows, schema=_SCHEMA, orient="row")
