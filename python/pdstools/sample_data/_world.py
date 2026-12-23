"""Shared latent ground truth from which every sample view is drawn.

The world holds expected, noise-free channel behaviour per day: volume,
model-driven success rate, model lift over random selection and model
quality. Views (predictions, ADM snapshots, interaction history) sample
observations from this state with their own independent random streams,
so they stay mutually consistent without depending on each other.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import cache
from math import exp, floor, sqrt
from statistics import NormalDist
from typing import TYPE_CHECKING

from ._calendar import DEFAULT_DAYS, MINIMUM_DAYS, EndDate, SampleCalendar, sample_calendar
from ._random import DEFAULT_SEED
from ._spec import DEFAULT_SPEC, SampleSpec

if TYPE_CHECKING:
    from ._plan import SamplePlan
    from .schema import Channel, Direction, Story

CANONICAL_WEEKS = DEFAULT_DAYS // 7
OMNI = "Omni"
"""Multi-channel pseudo channel served by the multi-channel configurations."""

_OMNI_DAILY_RESPONSES = 40_000
_OMNI_BASELINE = 0.025
_OMNI_LIFT = 0.45
_OMNI_AUC = 66.0
_NEGATIVE_BURST = 2.0


@dataclass(frozen=True)
class ChannelDay:
    """Expected, noise-free behaviour of one channel on one window day."""

    day: int
    """Zero-based index into the sample window."""
    date: date
    """Calendar date of this day."""
    volume: float
    """Expected number of responses."""
    ctr: float
    """Expected success rate when the models choose (prediction Test arm)."""
    lift: float
    """Model lift over random selection; Control rate is ``ctr / (1 + lift)``."""
    auc: float
    """Underlying model quality on Pega's 50-100 scale."""
    positive_only: bool
    """Whether negative feedback is delayed on this day."""
    negative_burst: float
    """Multiplier on negatives while delayed feedback catches up."""


def _round_half_up(value: float) -> int:
    return floor(value + 0.5)


@dataclass(frozen=True)
class SampleWorld:
    """Seeded latent state shared by all views of one synthetic world.

    Parameters
    ----------
    spec : SampleSpec
        Catalogs, channels and stories.
    seed : int
        Root seed for every view's random streams.
    calendar : SampleCalendar
        Exact window and its whole-week date shift.
    scale : float
        Multiplier on all response volumes.
    plan : SamplePlan or None
        Counts per day, channel and action that the views take as given.
    """

    spec: SampleSpec
    seed: int
    calendar: SampleCalendar
    scale: float = 1.0
    plan: SamplePlan | None = None
    _hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if isinstance(self.scale, bool) or not isinstance(self.scale, (int, float)) or not self.scale > 0:
            raise ValueError("scale must be a positive number.")
        object.__setattr__(self, "_hash", hash((self.spec, self.seed, self.calendar, self.scale, self.plan)))

    def __hash__(self) -> int:
        # Worlds key every per-process cache; rehashing the nested spec on each lookup dominates runtime.
        return self._hash

    @property
    def days(self) -> int:
        """Number of days in the window."""
        return self.calendar.days

    @property
    def dates(self) -> tuple[date, ...]:
        """Window dates, oldest first."""
        start = self.calendar.start
        return tuple(start + timedelta(days=i) for i in range(self.days))

    def window_day(self, canonical_day: int) -> int:
        """Map a canonical 26-week day to this window, preserving the weekday.

        Whole weeks are rescaled to the window's full weeks; a partial first
        week shifts everything by its length. The default window is the identity.
        """
        full_weeks, lead = divmod(self.days, 7)
        week = _round_half_up((canonical_day // 7) * full_weeks / CANONICAL_WEEKS)
        return lead + 7 * min(week, full_weeks - 1) + canonical_day % 7

    def window_span(self, canonical_days: int) -> int:
        """Rescale a duration of whole canonical weeks, keeping at least one week."""
        if canonical_days <= 0:
            return 0
        weeks = max(1, _round_half_up((canonical_days / 7) * (self.days // 7) / CANONICAL_WEEKS))
        return 7 * weeks

    def _story_phase(self, story: Story, day: int) -> tuple[str, float]:
        start = self.window_day(story.start_day)
        duration = self.window_span(story.duration_days)
        recovery = self.window_span(story.recovery_days)
        if start <= day < start + duration:
            return "event", (day - start) / duration
        if start + duration <= day < start + duration + recovery:
            return "recovery", (day - start - duration) / recovery
        return "none", 0.0

    def challenger_day(self, channel: str, direction: Direction | None = None) -> int | None:
        """Window day on which the first challenger of a channel starts; ``None`` without one."""
        return _challenger_day(self, channel, self._direction(channel, direction))

    def action_challenger_day(self, action_id: str, channel: str, direction: str) -> int | None:
        """Window day on which the challenger of one action in one channel starts; ``None`` without one."""
        return _challengers(self).get((action_id, channel, direction), (None, 0.0))[0]

    @property
    def channels(self) -> tuple[str, ...]:
        """Channel names including the multi-channel Omni stream.

        A name that exists in both directions is listed once per direction.
        """
        return (*(c.name for c in self.spec.channels), OMNI)

    def channel_days(self, channel: str, direction: Direction | None = None) -> tuple[ChannelDay, ...]:
        """Return the expected behaviour of one channel for every window day.

        Parameters
        ----------
        channel : str
            Channel name, or ``"Omni"`` for the multi-channel stream.
        direction : {"Inbound", "Outbound"} or None, default None
            Direction of the channel; only needed when the specification has
            the name in both directions.
        """
        return _channel_days(self, channel, self._direction(channel, direction))

    def feedback(
        self, channel: str, technique: str, direction: Direction | None = None
    ) -> tuple[tuple[bool, float], ...]:
        """Return per-day delayed-feedback state of one channel and model technique.

        Positive-only stories hit every model of the affected channel and
        technique, including multi-channel models, so the weekly success rate
        of that facet is exactly one.

        Returns
        -------
        tuple[tuple[bool, float], ...]
            Per window day: whether negatives are withheld, and the multiplier
            on negatives while they catch up.
        """
        return _feedback(self, channel, technique, self._direction(channel, direction))

    def action_effects(
        self, action_id: str, channel: str, direction: Direction | None = None
    ) -> tuple[tuple[float, float], ...] | None:
        """Return the per-day effect of the stories on one action in one channel.

        Returns
        -------
        tuple[tuple[float, float], ...] or None
            Per window day the multipliers on the action's volume and on its
            response probability; ``None`` when no story names the action.
        """
        return _action_effects(self, action_id, channel, self._direction(channel, direction))

    def baseline(self, channel: str, direction: Direction | None = None) -> float:
        """Mature weekday success rate of a channel, including the Omni stream."""
        return self._daily_volume(channel, direction)[1]

    def channel(self, channel: str, direction: Direction | None = None) -> Channel | None:
        """Return the specification record of a channel; ``None`` for the Omni stream.

        A channel is identified by its name and direction. The direction may
        be omitted when the specification has the name in one direction only.
        """
        if channel == OMNI:
            return None
        matches = [c for c in self.spec.channels if c.name == channel and direction in (None, c.direction)]
        if not matches:
            raise ValueError(f"Unknown channel {channel!r}; expected one of {self.channels}.")
        if len(matches) > 1:
            raise ValueError(f"Channel {channel!r} exists in both directions; pass the direction.")
        return matches[0]

    def _direction(self, channel: str, direction: Direction | None) -> Direction | None:
        spec_channel = self.channel(channel, direction)
        return None if spec_channel is None else spec_channel.direction

    def _daily_volume(self, channel: str, direction: Direction | None = None) -> tuple[float, float]:
        spec_channel = self.channel(channel, direction)
        if spec_channel is None:
            return _OMNI_DAILY_RESPONSES * self.scale, _OMNI_BASELINE
        if spec_channel.daily_responses is not None:
            daily = float(spec_channel.daily_responses)
        else:
            daily = (spec_channel.window_responses or 0) / DEFAULT_DAYS
        return daily * self.scale, spec_channel.baseline_probability

    def _learning(self, channel: Channel, day: int, baseline: float, initial: float) -> tuple[float, float, float]:
        challenger, share = _challenger_share(self, channel.name, channel.direction, day)
        nb_learning = 1 - exp(-day / 9)
        nb_lift = 0.05 + 0.37 * (1 - exp(-day / 28))
        nb_auc = 50 + 20 * nb_learning
        ctr = initial + (baseline - initial) * (1 - exp(-day / 14))
        if challenger is None:
            return ctr, nb_lift, nb_auc
        age = day - challenger
        agb_learning = 1 - exp(-age / 14)
        agb_lift = 0.05 + 0.53 * (1 - exp(-age / 21))
        agb_auc = 50 + 23 * agb_learning
        # A challenger takes half of the decisions on its action; the other actions stay with their own model.
        return ctr, (nb_lift * (2 - share) + agb_lift * share) / 2, (nb_auc * (2 - share) + agb_auc * share) / 2


@cache
def _channel_days(world: SampleWorld, channel: str, direction: Direction | None) -> tuple[ChannelDay, ...]:
    volume, baseline = world._daily_volume(channel, direction)
    spec_channel = world.channel(channel, direction)
    stories = [
        s
        for s in world.spec.stories
        if s.channel == channel and s.direction in (None, direction) and s.action_id is None
    ]
    result = []
    for day, when in enumerate(world.dates):
        weekend = when.weekday() >= 5
        if spec_channel is None:
            ctr, lift, auc = baseline, _OMNI_LIFT, _OMNI_AUC
        elif spec_channel.initial_probability is not None:
            ctr, lift, auc = world._learning(spec_channel, day, baseline, spec_channel.initial_probability)
        else:
            ctr, lift, auc = baseline, spec_channel.target_lift, spec_channel.stable_auc
        if weekend and spec_channel is not None:
            ctr *= spec_channel.weekend_rate_multiplier
        positive_only, burst, day_volume = False, 1.0, volume
        for story in stories:
            phase, progress = world._story_phase(story, day)
            if story.positive_only:
                positive_only |= phase == "event"
                burst = _NEGATIVE_BURST if phase == "recovery" else burst
                continue
            day_volume *= _recovering(story.volume_multiplier, phase, progress)
            if story.ctr_multiplier == 1:
                continue
            if phase == "event":
                ctr *= story.ctr_multiplier
                lift = -0.10 if 0.4 <= progress < 0.6 else 0.05
                auc -= 4
            elif phase == "recovery":
                ctr *= story.ctr_multiplier + (1 - story.ctr_multiplier) * progress
                lift = 0.05 + (lift - 0.05) * progress
                auc -= 4 * (1 - progress)
        result.append(ChannelDay(day, when, day_volume, ctr, lift, auc, positive_only, burst))
    return tuple(result)


def _recovering(multiplier: float, phase: str, progress: float) -> float:
    """Multiplier during the event, returning linearly to one over the recovery."""
    if phase == "event":
        return multiplier
    if phase == "recovery":
        return multiplier + (1 - multiplier) * progress
    return 1.0


@cache
def _action_effects(
    world: SampleWorld, action_id: str, channel: str, direction: Direction | None
) -> tuple[tuple[float, float], ...] | None:
    stories = [
        s
        for s in world.spec.stories
        if s.action_id == action_id and s.channel == channel and s.direction in (None, direction)
    ]
    if not stories:
        return None
    result = []
    for day in range(world.days):
        volume = rate = 1.0
        for story in stories:
            phase, progress = world._story_phase(story, day)
            volume *= _recovering(story.volume_multiplier, phase, progress)
            rate *= _recovering(story.ctr_multiplier, phase, progress)
        result.append((volume, rate))
    return tuple(result)


@cache
def _challengers(world: SampleWorld) -> dict[tuple[str, str, str], tuple[int, float]]:
    """Start day of the challenger and volume weight, per action, channel and direction with a challenger."""
    starts = {c.name: world.window_day(c.start_day) for c in world.spec.configurations}
    return {
        (a.id, m.channel, m.direction): (starts[m.challenger_configuration], m.volume_weight)
        for a in world.spec.active_actions
        for m in a.channels
        if m.challenger_configuration is not None
    }


@cache
def _challenger_day(world: SampleWorld, channel: str, direction: Direction | None) -> int | None:
    days = [day for (_, *place), (day, _) in _challengers(world).items() if place == [channel, direction]]
    return min(days, default=None)


@cache
def _challenger_share(world: SampleWorld, channel: str, direction: Direction, day: int) -> tuple[int | None, float]:
    """First day of the challengers running on this day, and the share of the volume whose action has one."""
    running = [
        start_weight
        for (_, *place), start_weight in _challengers(world).items()
        if place == [channel, direction] and start_weight[0] <= day
    ]
    if not running:
        return None, 0.0
    weights = [
        m.volume_weight
        for a in world.spec.active_actions
        for m in a.channels
        if (m.channel, m.direction) == (channel, direction)
    ]
    return min(day for day, _ in running), sum(weight for _, weight in running) / sum(weights)


@cache
def _feedback(
    world: SampleWorld, channel: str, technique: str, direction: Direction | None
) -> tuple[tuple[bool, float], ...]:
    stories = [
        s
        for s in world.spec.stories
        if s.positive_only and s.channel == channel and s.technique == technique and s.direction in (None, direction)
    ]
    result = []
    for day in range(world.days):
        phases = [world._story_phase(story, day)[0] for story in stories]
        result.append(("event" in phases, _NEGATIVE_BURST if "recovery" in phases else 1.0))
    return tuple(result)


def binomial(n: int, p: float, z: float) -> int:
    """Return the binomial count at the quantile of a standard normal draw.

    Taking the draw as an argument lets views couple related counts, such
    as the Test and Control arms of one day, by sharing part of ``z``. Uses
    exact CDF inversion for small expected counts and a rounded normal
    approximation once ``n * p * (1 - p)`` exceeds 25. Standard library only.

    Parameters
    ----------
    n : int
        Number of trials.
    p : float
        Success probability.
    z : float
        Standard normal draw selecting the quantile.

    Returns
    -------
    int
        Count between 0 and ``n``.
    """
    if n <= 0 or p <= 0:
        return 0
    if p >= 1:
        return n
    variance = n * p * (1 - p)
    if variance > 25:
        return min(n, max(0, round(n * p + z * sqrt(variance))))
    target = NormalDist().cdf(z)
    odds = p / (1 - p)
    mass = (1 - p) ** n
    cumulative, count = mass, 0
    while cumulative < target and count < n:
        mass *= (n - count) / (count + 1) * odds
        count += 1
        cumulative += mass
    return count


def sample_world(
    *,
    seed: int | None = DEFAULT_SEED,
    days: int | None = None,
    end: EndDate = None,
    scale: float = 1.0,
    spec: SampleSpec = DEFAULT_SPEC,
    plan: SamplePlan | None = None,
) -> SampleWorld:
    """Resolve arguments shared by all sample views into one world.

    Parameters
    ----------
    seed : int or None, default 42
        Root seed; ``None`` draws a fresh random seed.
    days : int or None, default None
        Window length, at least 56 days. ``None`` is 182 days, or with a
        plan the days from the plan's first day to the window end.
    end : date, "canonical" or None, default None
        Window end, resolved to a Sunday (see :func:`sample_calendar`).
        With a plan, ``None`` is the first Sunday on or after the plan's
        last day.
    scale : float, default 1.0
        Multiplier on response volumes.
    spec : SampleSpec, default DEFAULT_SPEC
        Catalog specification.
    plan : SamplePlan or None, default None
        Counts per day, channel and action that the views take as given.
        The window must contain every day of the plan; the days that the
        plan does not cover are simulated as without a plan.

    Returns
    -------
    SampleWorld
        Immutable world; its derived channel state is cached per process.
    """
    if seed is None:
        seed = random.SystemRandom().randrange(2**63)
    if plan is not None:
        if end is None:
            end = plan.last_day + timedelta(days=6 - plan.last_day.weekday())
        if days is None and end != "canonical":
            days = max(MINIMUM_DAYS, (sample_calendar(MINIMUM_DAYS, end).end - plan.first_day).days + 1)
    calendar = sample_calendar(DEFAULT_DAYS if days is None else days, end)
    if plan is not None and not calendar.start <= plan.first_day <= plan.last_day <= calendar.end:
        raise ValueError(
            f"The window {calendar.start} to {calendar.end} does not contain the plan, "
            f"which runs from {plan.first_day} to {plan.last_day}."
        )
    return SampleWorld(spec, seed, calendar, scale, plan)
