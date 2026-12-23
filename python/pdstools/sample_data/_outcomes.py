"""Outcome names written by the interaction-level views."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

from .schema import OutcomeLabels

if TYPE_CHECKING:
    from ._spec import SampleSpec
    from .schema import Channel, Configuration

POSITIVE_OUTCOME = {"Inbound": "Clicked", "Outbound": "Accepted"}
"""Positive engagement outcome per direction, for a channel without outcome labels."""
IMPRESSION_OUTCOME = {"Inbound": "Impression", "Outbound": "Pending"}
"""Outcome recorded per direction when an action is offered."""
OPENED_OUTCOME = "Opened"
"""Outcome between the exposure and the response in a channel with an open event."""
CONVERSION_OUTCOME = "Conversion"
"""Outcome that can follow a positive response."""


def recorded_outcomes(channel: Channel, configuration: Configuration) -> tuple[str, str | None]:
    """Positive and negative outcome written for the actions of a configuration in a channel.

    The negative one is ``None`` when the exposure alone is the negative response.
    """
    own = channel.outcome_labels or OutcomeLabels((POSITIVE_OUTCOME[channel.direction],))
    learned = configuration.outcome_labels or own
    positive = next((name for name in own.positive if name in learned.positive), learned.positive[0])
    if not learned.negative or not set(learned.negative).isdisjoint(IMPRESSION_OUTCOME.values()):
        return positive, None
    return positive, next((name for name in own.negative if name in learned.negative), learned.negative[0])


@cache
def positive_outcomes(spec: SampleSpec) -> dict[tuple[str, str], tuple[str, ...]]:
    """Every positive outcome written per channel and direction, in the order of the catalog."""
    configurations = {c.name: c for c in spec.configurations}
    routes: dict[tuple[str, str], dict[str, None]] = {(c.name, c.direction): {} for c in spec.channels}
    for action in spec.active_actions:
        for membership in action.channels:
            routes[(membership.channel, membership.direction)][membership.configuration] = None
    return {
        (c.name, c.direction): tuple(
            dict.fromkeys(recorded_outcomes(c, configurations[name])[0] for name in routes[(c.name, c.direction)])
        )
        for c in spec.channels
    }


def has_conversions(spec: SampleSpec, channel: tuple[str, str]) -> bool:
    """Return whether a conversion can follow a positive response: not where it is itself a positive response."""
    return CONVERSION_OUTCOME not in positive_outcomes(spec)[channel]
