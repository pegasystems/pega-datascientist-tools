"""Outcome counts view: daily counts per treatment and outcome, as CDH analytics aggregate them."""

from __future__ import annotations

from datetime import datetime, time
from typing import TYPE_CHECKING

import polars as pl

from ._counts import interaction_counts
from ._ih import _CONVERSION, _CONVERSION_CONTROL_SHARE, IMPRESSION_OUTCOME, POSITIVE_OUTCOME, action_value
from ._random import entity_rng
from ._world import binomial

if TYPE_CHECKING:
    from random import Random

    from ._world import SampleWorld

_CONVERSION_RATE = (
    _CONVERSION["Conversion-Test"] * (1 - _CONVERSION_CONTROL_SHARE)
    + _CONVERSION["Conversion-Control"] * _CONVERSION_CONTROL_SHARE
)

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
    - its positive responses, as ``Clicked`` or ``Accepted``, with the
      value of the action summed in ``Value``;
    - ``Opened`` on a channel where an offer is opened before it is
      accepted, which includes every positive response;
    - ``Conversion``, a part of the positive responses.

    An outcome that did not occur on a day has no row. The segment tag, the
    label, the placement type and the unique-response flag are empty: the
    sample world has no segments or placements.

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
    baselines = {t.id: t.baseline_probability for t in spec.treatments}
    values = {a.id: action_value(a.id) for a in spec.actions}
    streams: dict[str, Random] = {}
    rows: list[tuple] = []
    counts = interaction_counts(world).collect()
    for (
        day,
        action_id,
        treatment_id,
        channel_name,
        direction,
        issue,
        group,
        name,
        treatment,
        shown,
        positive,
    ) in counts.iter_rows():
        channel = channels[(channel_name, direction)]
        rng = streams.get(treatment_id)
        if rng is None:
            rng = streams[treatment_id] = entity_rng(world.seed, "actuals", treatment_id)
        outcomes: list[tuple[str, int, float | None]] = [
            (IMPRESSION_OUTCOME[direction], shown, None),
            (POSITIVE_OUTCOME[direction], positive, positive * values[action_id]),
        ]
        if channel.open_event:
            # As in the Interaction History: an offer is opened, and only then accepted.
            rate = baselines[treatment_id]
            opening = min(1.0, max(rate, 0.08 + 4 * rate))
            unanswered = binomial(shown - positive, (opening - rate) / (1 - rate), rng.gauss(0.0, 1.0))
            outcomes.append(("Opened", positive + unanswered, None))
        outcomes.append(("Conversion", binomial(positive, _CONVERSION_RATE, rng.gauss(0.0, 1.0)), None))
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
                None,
                None,
                value,
            )
            for outcome, count, value in outcomes
            if count > 0
        )
    return pl.LazyFrame(rows, schema=_SCHEMA, orient="row")
