"""Interaction History view of the shared sample world.

Each interaction is one decision for one subject in one channel. The
decision draws candidate actions active that day, applies synthetic
engagement policies and arbitrates them according to the subject's Impact
Analyzer control group. Every offered action is an exposure with its own
outcomes, so Impact Analyzer counts and score calibration can be derived
from the same rows.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from functools import cache
from math import exp
from typing import TYPE_CHECKING

import polars as pl

from ._adm import _runs_to_end
from ._outcomes import (
    CONVERSION_OUTCOME,
    IMPRESSION_OUTCOME,
    OPENED_OUTCOME,
    has_conversions,
    positive_outcomes,
    recorded_outcomes,
)
from ._plan import resolved_plan
from ._random import entity_rng, entity_seed
from ._subjects import subject_population

if TYPE_CHECKING:
    import random
    from collections.abc import Iterator, Sequence

    from ._world import SampleWorld
    from .schema import Action, ActionChannel, Channel, Direction, Treatment

    ChannelKey = tuple[str, Direction]

IA_TARGET_FRACTION = 0.01
"""Configured target of each Impact Analyzer control group."""
IA_GROUPS = ("EngagementPolicy", "ModelControl", "LeverPriority", "PropensityPriority", "NBAPrioritization")
"""Active Impact Analyzer experiment types, in stock hash-range order."""
POLICY_PASS = {"eligibility": 0.95, "applicability": 0.85, "suitability": 0.9}
"""Probability that an action passes each synthetic engagement policy for a subject."""

_CANDIDATES = 8
_CHALLENGER_NOISE_FACTOR = 0.55
_CONVERSION = {"Conversion-Test": 0.3, "Conversion-Control": 0.2}
_CONVERSION_CONTROL_SHARE = 0.2
_FIRST_SECOND = 6 * 3600
_LAST_SECOND = 23 * 3600

_SCHEMA = pl.Schema(
    {
        "pxInteractionID": pl.Utf8(),
        "ExposureID": pl.Utf8(),
        "pySubjectID": pl.Utf8(),
        "pyChannel": pl.Utf8(),
        "pyDirection": pl.Utf8(),
        "pyIssue": pl.Utf8(),
        "pyGroup": pl.Utf8(),
        "pyName": pl.Utf8(),
        "pyTreatment": pl.Utf8(),
        "pyModelTechnique": pl.Utf8(),
        "ExperimentGroup": pl.Utf8(),
        "MktValue": pl.Utf8(),
        "MktType": pl.Utf8(),
        "ModelControlGroup": pl.Utf8(),
        "pxOutcomeTime": pl.Datetime("us"),
        "pyOutcome": pl.Utf8(),
        "pyPropensity": pl.Float64(),
        "ModelPropensity": pl.Float64(),
        "RandomPropensity": pl.Float64(),
        "DecisionPropensity": pl.Float64(),
        "OpenPropensity": pl.Float64(),
        "Value": pl.Float64(),
    },
)


def stable_bucket(salt: str, action_id: str, buckets: int) -> int:
    """Return a seed-independent bucket of an action, stable across processes.

    Parameters
    ----------
    salt : str
        Purpose of the bucket, such as ``"value:"``.
    action_id : str
        Clean action identifier.
    buckets : int
        Number of buckets.

    Returns
    -------
    int
        Bucket between 0 and ``buckets - 1``.
    """
    digest = hashlib.sha256((salt + action_id).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % buckets


def action_value(action_id: str) -> float:
    """Synthetic value points earned when an exposure of this action is accepted."""
    return 20.0 + 10.0 * stable_bucket("value:", action_id, 19)


def business_value(action: Action) -> float:
    """Value of a positive response to an action: its own, or else the synthetic one."""
    return action_value(action.id) if action.value is None else float(action.value)


def context_weight(action_id: str) -> float:
    """Synthetic context weight used in NBA arbitration."""
    return 0.8 + 0.1 * stable_bucket("context:", action_id, 5)


def business_lever(action_id: str) -> float:
    """Synthetic business lever used in NBA arbitration."""
    return 0.8 + 0.2 * stable_bucket("lever:", action_id, 3)


def ia_shares() -> dict[str, float]:
    """Share of subjects in each Impact Analyzer control group.

    Each active type targets one percent relative to the shared NBA group,
    so its share of all subjects is its odds over one plus the summed odds.
    ModelControl is split evenly into ``ModelControl_1`` and ``ModelControl_2``.

    Returns
    -------
    dict[str, float]
        Control group to share of subjects; shares sum to one.
    """
    odds = IA_TARGET_FRACTION / (1 - IA_TARGET_FRACTION)
    share = odds / (1 + len(IA_GROUPS) * odds)
    shares: dict[str, float] = {}
    for group in IA_GROUPS:
        if group == "ModelControl":
            shares["ModelControl_1"] = shares["ModelControl_2"] = share / 2
        else:
            shares[group] = share
    shares["NBA"] = 1 - sum(shares.values())
    return shares


def ia_group(seed: int, subject_id: str, period: str) -> str:
    """Assign a subject to an Impact Analyzer control group for one month."""
    draw = entity_seed(seed, "ih", "ia-group", subject_id, period) / 2**256
    cumulative = 0.0
    for group, share in ia_shares().items():
        cumulative += share
        if draw < cumulative:
            return group
    return "NBA"


@dataclass(frozen=True)
class _Candidate:
    action: Action
    membership: ActionChannel
    treatments: tuple[Treatment | None, ...]
    """The treatments to choose from; one ``None`` for an action offered without a treatment."""
    shares: tuple[float, ...]
    technique: str
    challenger_technique: str | None
    value: float
    context: float
    lever: float
    challenger_day: int | None
    positive: str
    negative: str | None
    converts: bool


@dataclass
class _Offer:
    candidate: _Candidate
    treatment: Treatment | None
    technique: str
    probability: float
    score: float
    random_score: float
    eligible: bool
    passes: bool
    applicable: bool
    suitable: bool
    challenged: bool

    @property
    def treatment_id(self) -> str | None:
        return None if self.treatment is None else self.treatment.id

    @property
    def treatment_name(self) -> str | None:
        return None if self.treatment is None else self.treatment.name

    @property
    def placement(self) -> str | None:
        return None if self.treatment is None else self.treatment.placement


@dataclass
class _Exposure:
    """One offer shown to the subject, with the outcomes that followed."""

    offer: _Offer
    accept: float
    """Probability of the positive outcome; the offer's own unless an experiment lift steers it."""
    open_score: float | None
    events: list[tuple[datetime, str, float | None]]


@dataclass
class Decision:
    """One simulated decision: every candidate considered and the offers shown.

    The Interaction History view writes the exposures; other views of the
    same decisions (the decision funnel, the model explanations) read the
    candidates and their scores, so they agree row by row.
    """

    index: int
    """Position in the chronological plan; the interaction identifier derives from it."""
    interaction_id: str
    """Identifier shared by every view of this decision."""
    subject_id: str
    """Subject the decision was made for."""
    when: datetime
    """Decision time."""
    day: int
    """Zero-based window day."""
    channel: Channel
    """Channel of the decision."""
    group: str
    """Impact Analyzer control group of the subject this month."""
    experiment: str
    """Conversion experiment arm."""
    offers: list[_Offer]
    """Every candidate action considered, in the order drawn."""
    exposures: list[_Exposure]
    """The offers shown, best first."""


@cache
def channel_catalog(world: SampleWorld) -> dict[ChannelKey, tuple[tuple[_Candidate, int, int], ...]]:
    treatments = {t.id: t for t in world.spec.treatments}
    configurations = {c.name: c for c in world.spec.configurations}
    channels = {(c.name, c.direction): c for c in world.spec.channels}
    catalog: dict[ChannelKey, list[tuple[_Candidate, int, int]]] = {
        (c.name, c.direction): [] for c in world.spec.channels
    }
    for action in world.spec.active_actions:
        start = world.window_day(action.start_day) if action.start_day > 0 else 0
        stop = world.days if _runs_to_end(action.stop_day) else world.window_day(action.stop_day or 0)
        for membership in action.channels:
            options = tuple(treatments[t] for t in membership.treatment_ids)
            place = (membership.channel, membership.direction)
            configuration = configurations[membership.configuration]
            challenger = configurations.get(membership.challenger_configuration or "")
            candidate = _Candidate(
                action,
                membership,
                options or (None,),
                tuple(t.volume_share for t in options) or (1.0,),
                configuration.technique,
                None if challenger is None else challenger.technique,
                business_value(action),
                context_weight(action.id),
                business_lever(action.id) * action.weight,
                world.action_challenger_day(action.id, *place),
                *recorded_outcomes(channels[place], configuration),
                has_conversions(world.spec, place),
            )
            catalog[place].append((candidate, start, stop))
    return {channel: tuple(entries) for channel, entries in catalog.items()}


def active_candidates(
    world: SampleWorld, channel: ChannelKey, day: int, memo: dict
) -> tuple[list[_Candidate], list[float]]:
    key = (channel, day)
    if key not in memo:
        active = [c for c, start, stop in channel_catalog(world)[channel] if start <= day < stop]
        weights = []
        for candidate in active:
            effects = world.action_effects(candidate.action.id, *channel)
            weights.append(candidate.membership.volume_weight * (1.0 if effects is None else effects[day][0]))
        plan = resolved_plan(world)
        given = None if plan is None else plan.treatments_shown(channel, day)
        if given is not None:
            # On a day of the plan the candidates are drawn in proportion to its impressions.
            planned = [float(sum(given.get(c.action.id, {}).values())) for c in active]
            if sum(planned) > 0:
                weights = planned
        memo[key] = (active, weights)
    return memo[key]


def _treatment_shares(world: SampleWorld, channel: ChannelKey, day: int, candidate: _Candidate) -> Sequence[float]:
    """Volume shares of the treatments of a candidate: those of the plan on a day it covers."""
    plan = resolved_plan(world)
    given = None if plan is None else plan.treatments_shown(channel, day)
    if given is not None:
        planned = [
            float(given.get(candidate.action.id, {}).get(None if t is None else t.id, 0)) for t in candidate.treatments
        ]
        if sum(planned) > 0:
            return planned
    return candidate.shares


def _day_volumes(world: SampleWorld, channel: ChannelKey) -> list[float]:
    """Volume of a channel per day: the total of the plan on the days it covers."""
    plan = resolved_plan(world)
    volumes = [d.volume for d in world.channel_days(*channel)]
    if plan is None:
        return volumes
    given = [plan.channel_total(channel, day) for day in range(world.days)]
    return [v if g is None else float(g) for v, g in zip(volumes, given, strict=True)]


def _channel_shares(world: SampleWorld) -> dict[ChannelKey, float]:
    """Share of decisions per channel: fixed shares first, the remainder by volume."""
    channels = world.spec.channels
    fixed: dict[ChannelKey, float] = {
        (c.name, c.direction): c.interaction_share for c in channels if c.interaction_share is not None
    }
    volumes: dict[ChannelKey, float] = {
        (c.name, c.direction): sum(_day_volumes(world, (c.name, c.direction))) for c in channels
    }
    others = sum(v for channel, v in volumes.items() if channel not in fixed)
    remainder = 1 - sum(fixed.values())
    return {channel: fixed[channel] if channel in fixed else remainder * v / others for channel, v in volumes.items()}


def _score_noise(auc: float, technique: str) -> float:
    noise = max(0.15, (85.0 - auc) / 25.0)
    return noise - 0.1 if technique == "GradientBoost" else noise


def _noisy(value: float, noise: float, rng: random.Random) -> float:
    return min(0.999, value * exp(noise * rng.gauss(0.0, 1.0) - noise * noise / 2))


def arbitration_pool(group: str, offers: Sequence[_Offer]) -> list[_Offer]:
    """Offers that take part in arbitration under an Impact Analyzer control group."""
    passing = [o for o in offers if o.passes]
    pool = [o for o in offers if o.eligible] if group == "EngagementPolicy" else passing
    return pool or [o for o in offers if o.eligible] or list(offers)


def _rank(group: str, offers: Sequence[_Offer]) -> list[_Offer]:
    pool = arbitration_pool(group, offers)

    return sorted(pool, key=lambda o: priority(group, o), reverse=True)


def outcome_labels(world: SampleWorld) -> dict[str, dict[str, list[str]]]:
    """Return the explicit per-``Channel/Direction`` outcome mapping of the sample.

    Outbound channels record ``Pending`` rather than ``Impression``, which the
    generic label resolver does not treat as an impression.
    """
    return {
        f"{c.name}/{c.direction}": {
            "Impressions": [IMPRESSION_OUTCOME[c.direction]],
            "Accepts": list(positive_outcomes(world.spec)[(c.name, c.direction)]),
        }
        for c in world.spec.channels
    }


def _positive_integer(n: int) -> None:
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("n must be a positive integer.")


def priority(group: str, offer: _Offer) -> float:
    """Arbitration priority of an offer under an Impact Analyzer control group."""
    c = offer.candidate
    if group in ("ModelControl_1", "NBAPrioritization"):
        return offer.random_score
    if group in ("ModelControl_2", "PropensityPriority"):
        return offer.score
    if group == "LeverPriority":
        return offer.score * c.value * c.context
    return offer.score * c.value * c.context * c.lever


def simulate_decisions(world: SampleWorld, n: int) -> Iterator[Decision]:
    """Simulate the decisions every interaction-level view is written from.

    Experiment assignments and policy draws follow the actual calendar month
    of each decision. Changing the window's end date can therefore change
    the sampled decisions, not just their timestamps.

    Parameters
    ----------
    world : SampleWorld
        Shared latent state.
    n : int
        Number of distinct decisions.

    Yields
    ------
    Decision
        Decisions in chronological order.
    """
    _positive_integer(n)
    steering = _steering(world, n) if world.spec.experiments else {}
    return _simulate(world, n, steering)


_TEST_GROUP = {"ModelControl_1": "ModelControl_2"}
_CONTROL_OF = {test: control for control, test in _TEST_GROUP.items()}
"""Test group an experiment's control group is compared with; the NBA group when not listed."""


def _wanted_lift(world: SampleWorld, group: str, channel: ChannelKey) -> tuple[float, float] | None:
    """Planted lifts of a control group in a channel: the most specific entry wins."""
    experiment = "ModelControl" if group == "ModelControl_1" else group
    best = None
    for lift in world.spec.experiments:
        if lift.control_group != experiment or lift.channel not in (None, channel[0]):
            continue
        if lift.direction not in (None, channel[1]):
            continue
        rank = (lift.channel is not None) + (lift.direction is not None)
        if best is None or rank > best[0]:
            best = (rank, (lift.engagement_lift, lift.value_lift))
    return None if best is None else best[1]


_TILT_LIMIT = 8.0
"""Largest exponent of the value tilt; beyond it the wanted value lift is out of reach."""


def _tilt(by_value: dict[float, float], mean_value: float) -> float:
    """Exponent ``t`` for which accepts weighted by ``value ** t`` have the wanted mean value."""

    def mean(t: float) -> float:
        weights = [(p * v**t, v) for v, p in by_value.items()]
        return sum(w * v for w, v in weights) / sum(w for w, _ in weights)

    low, high = -_TILT_LIMIT, _TILT_LIMIT
    if mean_value <= mean(low):
        return low
    if mean_value >= mean(high):
        return high
    for _ in range(60):
        middle = (low + high) / 2
        if mean(middle) < mean_value:
            low = middle
        else:
            high = middle
    return (low + high) / 2


@cache
def _steering(world: SampleWorld, n: int) -> dict[tuple[str, ChannelKey], tuple[float, float]]:
    """Factors that steer the responses of each control group to its planted lifts.

    A first, unsteered run of the same decisions gives the expected accept
    rate and value per impression of every group in every channel. For a
    control group with planted lifts, the response probability of an offer
    with value ``v`` becomes ``probability * a * v ** t``. The tilt ``t``
    moves accepts between cheap and valuable actions until the value of an
    average accept fits both lifts; ``a`` then sets the accept rate. A value
    lift that no tilt can reach (the offers of the group are all cheaper or
    all dearer than it needs) is approached as far as the tilt limit goes.
    """
    counts: dict[tuple[str, ChannelKey], int] = {}
    sums: dict[tuple[str, ChannelKey], dict[float, float]] = {}
    for decision in _simulate(world, n, {}):
        key: tuple[str, ChannelKey] = (decision.group, (decision.channel.name, decision.channel.direction))
        by_value = sums.setdefault(key, {})
        counts[key] = counts.get(key, 0) + len(decision.exposures)
        for exposure in decision.exposures:
            value = exposure.offer.candidate.value
            by_value[value] = by_value.get(value, 0.0) + exposure.offer.probability
    steering = {}
    for (group, channel), by_value in sums.items():
        wanted = _wanted_lift(world, group, channel)
        test_key = (_TEST_GROUP.get(group, "NBA"), channel)
        accepts = sum(by_value.values())
        test_accepts = sum(sums.get(test_key, {}).values())
        if wanted is None or test_accepts == 0 or accepts == 0:
            continue
        test_value = sum(p * v for v, p in sums[test_key].items())
        wanted_accepts = counts[(group, channel)] * test_accepts / counts[test_key] / (1 + wanted[0])
        wanted_value = counts[(group, channel)] * test_value / counts[test_key] / (1 + wanted[1])
        tilt = _tilt(by_value, wanted_value / wanted_accepts) if min(by_value) > 0 else 0.0
        steering[(group, channel)] = (wanted_accepts / sum(p * v**tilt for v, p in by_value.items()), tilt)
    return steering


_EVEN_OUT_PATIENCE = 200


def _even_out(state: list[float], accept: float, value: float) -> bool:
    """Whether this exposure gets a positive outcome, so that an arm gets its expected totals.

    ``state`` holds, for one arm in one channel: the expected positive outcomes not yet handed
    out (a fraction, then whole ones) and the expected value not yet realised, plus how long a
    whole one has waited. A positive outcome is due each time the expected number passes a
    whole one; it goes to the first exposure whose value brings the realised value closer
    to the expected value, so both the accept rate and the value per impression follow their expectation.
    """
    state[0] += accept
    if state[0] >= 1.0:
        state[0] -= 1.0
        state[1] += 1.0
    state[2] += accept * value
    if state[1] < 1.0:
        return False
    if value > 2 * state[2] and state[3] < _EVEN_OUT_PATIENCE:
        state[3] += 1.0
        return False
    state[1] -= 1.0
    state[2] -= value
    state[3] = 0.0
    return True


def _respond(
    rng: random.Random,
    offer: _Offer,
    accept: float,
    shown: datetime,
    channel: Channel,
    auc: float,
    experiment: str,
    end: datetime,
    positive: bool | None = None,
) -> tuple[float | None, list[tuple[datetime, str, float | None]]]:
    """Draw the outcomes that follow one shown offer, given its probability of the positive outcome.

    With ``positive`` given, the positive outcome is that and is not drawn.
    """
    candidate = offer.candidate
    open_probability = min(1.0, max(accept, 0.08 + 4 * accept))
    open_score = None
    if channel.open_event:
        open_score = _noisy(open_probability, _score_noise(auc, candidate.technique), rng)
    events: list[tuple[datetime, str, float | None]] = [(shown, IMPRESSION_OUTCOME[channel.direction], None)]
    positive_time = None
    if channel.open_event:
        if positive is None:
            is_opened = rng.random() < open_probability
        else:
            is_opened = positive or rng.random() < (open_probability - accept) / (1 - accept)
        if is_opened:
            opened = shown + timedelta(minutes=rng.expovariate(1 / 360))
            events.append((opened, OPENED_OUTCOME, None))
            # Drawn after the opening time, so a world without a planted lift keeps its stream.
            if rng.random() < accept / open_probability if positive is None else positive:
                positive_time = opened + timedelta(minutes=rng.expovariate(1 / 20))
    elif rng.random() < accept if positive is None else positive:
        delay = rng.expovariate(1 / channel.response_delay_minutes)
        positive_time = shown + timedelta(minutes=delay)
    if positive_time is None and candidate.negative is not None:
        delay = rng.expovariate(1 / channel.response_delay_minutes)
        events.append((shown + timedelta(minutes=delay), candidate.negative, None))
    if positive_time is not None:
        events.append((positive_time, candidate.positive, candidate.value))
        if candidate.converts and rng.random() < _CONVERSION[experiment]:
            converted = positive_time + timedelta(hours=rng.expovariate(1 / 30))
            if converted < end:
                events.append((converted, CONVERSION_OUTCOME, None))
    return open_score, events


def _simulate(
    world: SampleWorld, n: int, steering: dict[tuple[str, ChannelKey], tuple[float, float]]
) -> Iterator[Decision]:
    rng = entity_rng(world.seed, "ih", "interactions", str(n))
    channels: dict[ChannelKey, Channel] = {(c.name, c.direction): c for c in world.spec.channels}
    channel_days = {key: world.channel_days(*key) for key in channels}
    baselines = {key: world.baseline(*key) for key in channels}
    challenger_days = {key: world.challenger_day(*key) for key in channels}
    storied = {s.action_id for s in world.spec.stories if s.action_id is not None}
    shares = _channel_shares(world)
    names, weights = list(shares), list(shares.values())
    subject_ids = subject_population(world.spec, n)
    levels: dict[tuple[str, ChannelKey], list[float]] = {}
    day_volumes = {key: _day_volumes(world, key) for key in channels}
    start = datetime.combine(world.dates[0], time())

    plan = []
    for _ in range(n):
        channel = rng.choices(names, weights)[0]
        day = rng.choices(range(world.days), day_volumes[channel] if sum(day_volumes[channel]) > 0 else None)[0]
        second = rng.randrange(_FIRST_SECOND, _LAST_SECOND)
        subject = rng.randrange(len(subject_ids))
        plan.append((day, second, channel, subject))
    plan.sort()

    memo: dict = {}
    groups: dict[tuple[int, str], str] = {}
    policies: dict[tuple[int, str], tuple[random.Random, dict[str, tuple[bool, bool, bool]]]] = {}
    current_period = None
    end = datetime.combine(world.dates[-1], time()) + timedelta(days=1)

    for index, (day, second, channel, subject) in enumerate(plan):
        state = channel_days[channel][day]
        when = start + timedelta(days=day, seconds=second)
        period = f"{when:%Y-%m}"
        if period != current_period:
            # The plan is chronological, so earlier months' state is no longer needed.
            groups.clear()
            policies.clear()
            current_period = period
        subject_id = subject_ids[subject]
        group = groups.get((subject, period))
        if group is None:
            group = groups[(subject, period)] = ia_group(world.seed, subject_id, period)
        key = (subject, period)
        if key not in policies:
            policies[key] = (entity_rng(world.seed, "ih", "policy", subject_id, period), {})
        policy_rng, passed = policies[key]

        active, volume_weights = active_candidates(world, channel, day, memo)
        drawn = {c.action.id: c for c in rng.choices(active, volume_weights, k=_CANDIDATES)}
        challenger_day = challenger_days[channel]
        challenged = challenger_day is not None and day >= challenger_day and rng.choice((False, True))
        scale = state.ctr / (1 + state.lift) / baselines[channel]
        spec_channel = channels[channel]
        sigma = spec_channel.affinity_sigma
        offers = []
        for candidate in drawn.values():
            action_id = candidate.action.id
            if action_id not in passed:
                eligible = policy_rng.random() < POLICY_PASS["eligibility"]
                applicable = policy_rng.random() < POLICY_PASS["applicability"]
                suitable = policy_rng.random() < POLICY_PASS["suitability"]
                passed[action_id] = (eligible, applicable, suitable)
            eligible, applicable, suitable = passed[action_id]
            treatment = rng.choices(candidate.treatments, _treatment_shares(world, channel, day, candidate))[0]
            affinity = exp(sigma * rng.gauss(0.0, 1.0) - sigma * sigma / 2)
            effects = world.action_effects(action_id, *channel) if action_id in storied else None
            rate_effect = 1.0 if effects is None else effects[day][1]
            baseline = (treatment or candidate.membership).baseline_probability
            probability = min(0.95, baseline * scale * affinity * rate_effect)
            started = candidate.challenger_day is not None and day >= candidate.challenger_day
            by_challenger = challenged and started
            technique = (by_challenger and candidate.challenger_technique) or candidate.technique
            noise = _score_noise(state.auc, technique)
            if by_challenger:
                noise *= _CHALLENGER_NOISE_FACTOR
            offers.append(
                _Offer(
                    candidate,
                    treatment,
                    technique,
                    probability,
                    _noisy(probability, noise, rng),
                    rng.random(),
                    eligible,
                    eligible and applicable and suitable,
                    applicable,
                    suitable,
                    by_challenger,
                )
            )
        count = 1 + (rng.random() < spec_channel.second_offer_probability)
        chosen = _rank(group, offers)[:count]
        experiment = "Conversion-Control" if rng.random() < _CONVERSION_CONTROL_SHARE else "Conversion-Test"

        steer = steering.get((group, channel))
        # Arms of a planted experiment that hold about 1 percent of the customers get their
        # expected number of positive outcomes, not a drawn one, so the lift shows in a small sample.
        level_key = (group, channel)
        evened = steer is not None or (_CONTROL_OF.get(group), channel) in steering
        exposures = []
        for rank, offer in enumerate(chosen):
            shown = when + timedelta(seconds=rank)
            accept = offer.probability
            open_score, events = _respond(rng, offer, accept, shown, spec_channel, state.auc, experiment, end)
            if evened:
                # The draws above keep the stream of every other decision as it is without a planted lift.
                if steer is not None:
                    accept = min(0.95, accept * steer[0] * offer.candidate.value ** steer[1])
                if level_key not in levels:
                    offset = entity_rng(world.seed, "ih", "lift", str(n), group, *channel).random()
                    levels[level_key] = [offset, 0.0, 0.0, 0.0]
                positive = _even_out(levels[level_key], accept, offer.candidate.value)
                side = entity_rng(world.seed, "ih", "lift", str(n), str(index), str(rank))
                open_score, events = _respond(
                    side, offer, accept, shown, spec_channel, state.auc, experiment, end, positive
                )
            exposures.append(_Exposure(offer, accept, open_score, events))
        yield Decision(
            index, f"{10**17 + index}", subject_id, when, day, spec_channel, group, experiment, offers, exposures
        )


def interaction_history(world: SampleWorld, n: int) -> pl.LazyFrame:
    """Sample raw Interaction History rows in the ``pxStrategyResult`` export shape.

    Experiment assignments and policy draws follow the actual calendar month
    of each exposure. Changing the window's end date can therefore change
    the sampled decisions, not just their timestamps.

    Parameters
    ----------
    world : SampleWorld
        Shared latent state.
    n : int
        Number of distinct interactions.

    Returns
    -------
    pl.LazyFrame
        One row per outcome, sorted by interaction, outcome time and exposure.
    """
    _positive_integer(n)
    rows: dict[str, list] = {name: [] for name in _SCHEMA}
    for decision in simulate_decisions(world, n):
        group = decision.group
        mkt_type = "ModelControl" if group.startswith("ModelControl") else (None if group == "NBA" else group)
        model_control = {"ModelControl_1": "Control", "ModelControl_2": "Test"}.get(group, "NBA")
        for rank, exposure in enumerate(decision.exposures):
            offer = exposure.offer
            candidate = offer.candidate
            fixed = (
                decision.interaction_id,
                f"{decision.interaction_id}-{rank + 1}",
                decision.subject_id,
                decision.channel.name,
                decision.channel.direction,
                candidate.action.issue,
                candidate.action.group,
                candidate.action.name,
                offer.treatment_name,
                offer.technique,
                decision.experiment,
                f"NBAHealth_{group}",
                mkt_type,
                model_control,
            )
            scores = (
                offer.score,
                offer.score,
                offer.random_score if group == "ModelControl_1" else None,
                {"ModelControl_1": offer.random_score, "ModelControl_2": offer.score}.get(group),
                exposure.open_score,
            )
            for event_time, outcome, value in exposure.events:
                for column, item in zip(_SCHEMA, (*fixed, event_time, outcome, *scores, value), strict=True):
                    rows[column].append(item)

    return pl.LazyFrame(rows, schema=_SCHEMA).sort("pxInteractionID", "pxOutcomeTime", "ExposureID", "pyOutcome")
