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
from math import exp, isfinite, log, sqrt
from typing import TYPE_CHECKING

import polars as pl

from ._adm import _runs_to_end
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
POSITIVE_OUTCOME = {"Inbound": "Clicked", "Outbound": "Accepted"}
"""Positive engagement outcome per direction."""
IMPRESSION_OUTCOME = {"Inbound": "Impression", "Outbound": "Pending"}
"""Outcome recorded per direction when an action is offered."""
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


_DIAGNOSTIC_SCHEMA = pl.Schema(
    {
        **_SCHEMA,
        "Optionality": pl.Int32(),
        "PriorityDriver": pl.Utf8(),
    },
)

_DA_SCHEMA = pl.Schema(
    {
        "pxInteractionID": pl.Utf8(),
        "pxDecisionTime": pl.Datetime("us"),
        "pyIssue": pl.Utf8(),
        "pyGroup": pl.Utf8(),
        "pyName": pl.Utf8(),
        "Primary_ContainerPayload_Channel": pl.Utf8(),
        "Primary_ContainerPayload_Direction": pl.Utf8(),
        "Stage_pyName": pl.Utf8(),
        "Stage_pyStageGroup": pl.Utf8(),
        "Stage_pyOrder": pl.Int32(),
        "pxStrategyName": pl.Utf8(),
        "pxComponentName": pl.Utf8(),
        "pxComponentType": pl.Utf8(),
        "FinalPropensity": pl.Float64(),
        "Value": pl.Float64(),
        "ContextWeight": pl.Float64(),
        "Weight": pl.Float64(),
        "Priority": pl.Float64(),
    },
)

_LATENT_SIGNAL_BETA = 2.6
_CUST_SIGNAL_WEIGHT = 0.90
_ACTION_SIGNAL_WEIGHT = sqrt(1.0 - _CUST_SIGNAL_WEIGHT * _CUST_SIGNAL_WEIGHT)
_RELEVANCE_POLICY_BETA = 0.7
_TREATMENT_CORR = 0.85
_VALUE_DISPLAY_SCALE = 100.0


def _log_uniform(rng: random.Random, lo: float, hi: float) -> float:
    if lo >= hi:
        return hi
    log_lo = log(max(lo, 1e-6))
    log_hi = log(max(hi, 1e-6))
    return exp(rng.uniform(log_lo, log_hi))


def _validate_probability(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a finite number in [0.0, 1.0].")


def _validate_factor_range(bounds: tuple[float, float], name: str) -> None:
    if len(bounds) != 2:
        raise ValueError(f"{name} must be a (low, high) pair.")
    low, high = bounds
    for v in (low, high):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v) or not 0.0 < v <= 1.0:
            raise ValueError(f"{name} bounds must be finite numbers in (0.0, 1.0].")
    if low > high:
        raise ValueError(f"{name} lower bound must not exceed upper bound.")


@dataclass(frozen=True)
class IHOptions:
    """Configurable knobs for controlled Interaction History simulation.

    When passed to :func:`interaction_history`, overrides default engagement
    rule pass rates, prediction accuracy, post-arbitration survival, and
    normalized ``V`` / ``C`` / ``L`` arbitration factors.

    Parameters
    ----------
    prediction_accuracy : float, default 0.6
        Correlation between model score and true outcome in ``[-1.0, 1.0]``.
        ``0.0`` draws uniform ``U(0, 1)`` propensities (within-action AUC 0.50);
        ``+1.0`` strongly correlates with true outcomes (AUC ~0.90);
        ``-1.0`` correlates with reversed outcomes (unfolded AUC ~0.10).
    eligibility_pass : float, default 0.95
        Probability an action passes Eligibility.
    applicability_pass : float, default 0.85
        Average probability an action passes Applicability (softly biased
        toward higher-relevance actions).
    suitability_pass : float, default 0.90
        Average probability an action passes Suitability (softly biased
        toward higher-relevance actions).
    post_arbitration_survival : float, default 1.0
        Probability each ranked offer survives post-arbitration constraints
        (such as volume constraints or contact policies).
    value_coverage : float, default 1.0
        Fraction of actions assigned a non-default normalized Value ``V``.
        Unassigned actions use ``1.0``.
    context_coverage : float, default 1.0
        Fraction of decision-action pairs assigned a non-default Context
        Weight ``C``. Unassigned pairs use ``1.0``.
    lever_coverage : float, default 0.3
        Fraction of actions assigned a non-default Business Lever ``L``.
        Unassigned actions use ``1.0``.
    value_range : tuple[float, float], default (0.2, 1.0)
        Normalized ``(low, high)`` range in ``(0, 1]`` for assigned ``V``.
    context_range : tuple[float, float], default (0.5, 1.0)
        Normalized ``(low, high)`` range in ``(0, 1]`` for assigned ``C``.
    lever_range : tuple[float, float], default (0.5, 1.0)
        Normalized ``(low, high)`` range in ``(0, 1]`` for assigned ``L``.
    candidates_per_decision : int or None, default None
        Number of active actions considered per decision; ``None`` considers
        every active action in the channel.
    ia_target_fraction : float, default IA_TARGET_FRACTION
        Target fraction for each Impact Analyzer control group in ``(0, 1)``.
    include_diagnostics : bool, default False
        If ``True``, emit ``Optionality`` (surviving action count at
        arbitration, including ``"NoOffer"`` rows when 0 offers are shown)
        and ``PriorityDriver`` (``"p" | "V" | "C" | "L"``).
    """

    prediction_accuracy: float = 0.6
    eligibility_pass: float = 0.95
    applicability_pass: float = 0.85
    suitability_pass: float = 0.90
    post_arbitration_survival: float = 1.0
    value_coverage: float = 1.0
    context_coverage: float = 1.0
    lever_coverage: float = 0.3
    value_range: tuple[float, float] = (0.2, 1.0)
    context_range: tuple[float, float] = (0.5, 1.0)
    lever_range: tuple[float, float] = (0.5, 1.0)
    candidates_per_decision: int | None = None
    ia_target_fraction: float = IA_TARGET_FRACTION
    include_diagnostics: bool = False

    def __post_init__(self) -> None:
        if (
            isinstance(self.prediction_accuracy, bool)
            or not isinstance(self.prediction_accuracy, (int, float))
            or not isfinite(self.prediction_accuracy)
            or not -1.0 <= self.prediction_accuracy <= 1.0
        ):
            raise ValueError("prediction_accuracy must be a finite number in [-1.0, 1.0].")
        for name, val in (
            ("eligibility_pass", self.eligibility_pass),
            ("applicability_pass", self.applicability_pass),
            ("suitability_pass", self.suitability_pass),
            ("post_arbitration_survival", self.post_arbitration_survival),
            ("value_coverage", self.value_coverage),
            ("context_coverage", self.context_coverage),
            ("lever_coverage", self.lever_coverage),
        ):
            _validate_probability(val, name)
        _validate_factor_range(self.value_range, "value_range")
        _validate_factor_range(self.context_range, "context_range")
        _validate_factor_range(self.lever_range, "lever_range")
        if self.candidates_per_decision is not None and (
            isinstance(self.candidates_per_decision, bool)
            or not isinstance(self.candidates_per_decision, int)
            or self.candidates_per_decision < 1
        ):
            raise ValueError("candidates_per_decision must be None or a positive integer.")
        if (
            isinstance(self.ia_target_fraction, bool)
            or not isinstance(self.ia_target_fraction, (int, float))
            or not isfinite(self.ia_target_fraction)
            or not 0.0 < self.ia_target_fraction < 1.0
        ):
            raise ValueError("ia_target_fraction must be a finite number in (0.0, 1.0).")


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = exp(-x)
        return 1.0 / (1.0 + z)
    z = exp(x)
    return z / (1.0 + z)


def _logit(p: float) -> float:
    clamped = min(1.0 - 1e-9, max(1e-9, p))
    return log(clamped / (1.0 - clamped))


def _action_normalized_factor(
    salt_cov: str,
    salt_val: str,
    action_id: str,
    coverage: float,
    bounds: tuple[float, float],
) -> float:
    if coverage <= 0.0:
        return 1.0
    if coverage < 1.0 and (stable_bucket(salt_cov, action_id, 10_000) / 10_000.0) >= coverage:
        return 1.0
    low, high = bounds
    if low >= high:
        return high
    u = stable_bucket(salt_val, action_id, 10_000) / 10_000.0
    log_lo = log(max(low, 1e-6))
    log_hi = log(max(high, 1e-6))
    return exp(log_lo + (log_hi - log_lo) * u)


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


def context_weight(action_id: str) -> float:
    """Synthetic context weight used in NBA arbitration."""
    return 0.8 + 0.1 * stable_bucket("context:", action_id, 5)


def business_lever(action_id: str) -> float:
    """Synthetic business lever used in NBA arbitration."""
    return 0.8 + 0.2 * stable_bucket("lever:", action_id, 3)


def ia_shares(target_fraction: float = IA_TARGET_FRACTION) -> dict[str, float]:
    """Share of subjects in each Impact Analyzer control group.

    Each active type targets ``target_fraction`` relative to the shared NBA
    group, so its share of all subjects is its odds over one plus the summed
    odds. ModelControl is split evenly into ``ModelControl_1`` and
    ``ModelControl_2``.

    Parameters
    ----------
    target_fraction : float, default IA_TARGET_FRACTION
        Target fraction for each experiment type relative to NBA.

    Returns
    -------
    dict[str, float]
        Control group to share of subjects; shares sum to one.
    """
    odds = target_fraction / (1 - target_fraction)
    share = odds / (1 + len(IA_GROUPS) * odds)
    shares: dict[str, float] = {}
    for group in IA_GROUPS:
        if group == "ModelControl":
            shares["ModelControl_1"] = shares["ModelControl_2"] = share / 2
        else:
            shares[group] = share
    shares["NBA"] = 1 - sum(shares.values())
    return shares


def ia_group(seed: int, subject_id: str, period: str, target_fraction: float = IA_TARGET_FRACTION) -> str:
    """Assign a subject to an Impact Analyzer control group for one month."""
    draw = entity_seed(seed, "ih", "ia-group", subject_id, period) / 2**256
    cumulative = 0.0
    for group, share in ia_shares(target_fraction).items():
        cumulative += share
        if draw < cumulative:
            return group
    return "NBA"


@dataclass(frozen=True)
class _Candidate:
    action: Action
    membership: ActionChannel
    treatments: tuple[Treatment, ...]
    shares: tuple[float, ...]
    technique: str
    challenger_technique: str | None
    value: float
    context: float
    lever: float


@dataclass
class _Offer:
    candidate: _Candidate
    treatment: Treatment
    technique: str
    probability: float
    score: float
    random_score: float
    eligible: bool
    passes: bool
    applicable: bool
    suitable: bool
    challenged: bool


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
    techniques = {c.name: c.technique for c in world.spec.configurations}
    catalog: dict[ChannelKey, list[tuple[_Candidate, int, int]]] = {
        (c.name, c.direction): [] for c in world.spec.channels
    }
    for action in world.spec.actions:
        start = world.window_day(action.start_day) if action.start_day > 0 else 0
        stop = world.days if _runs_to_end(action.stop_day) else world.window_day(action.stop_day or 0)
        for membership in action.channels:
            options = tuple(treatments[t] for t in membership.treatment_ids)
            candidate = _Candidate(
                action,
                membership,
                options,
                tuple(t.volume_share for t in options),
                techniques[membership.configuration],
                techniques.get(membership.challenger_configuration or ""),
                action_value(action.id),
                context_weight(action.id),
                business_lever(action.id),
            )
            catalog[(membership.channel, membership.direction)].append((candidate, start, stop))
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
        planned = [float(given.get(candidate.action.id, {}).get(t.id, 0)) for t in candidate.treatments]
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
    unfixed_count = sum(1 for channel in volumes if channel not in fixed)
    return {
        channel: fixed[channel]
        if channel in fixed
        else (remainder * v / others if others > 0 else remainder / max(1, unfixed_count))
        for channel, v in volumes.items()
    }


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
            "Accepts": [POSITIVE_OUTCOME[c.direction]],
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
            events.append((opened, "Opened", None))
            # Drawn after the opening time, so a world without a planted lift keeps its stream.
            if rng.random() < accept / open_probability if positive is None else positive:
                positive_time = opened + timedelta(minutes=rng.expovariate(1 / 20))
    elif rng.random() < accept if positive is None else positive:
        delay = rng.expovariate(1 / channel.response_delay_minutes)
        positive_time = shown + timedelta(minutes=delay)
    if positive_time is not None:
        events.append((positive_time, POSITIVE_OUTCOME[channel.direction], candidate.value))
        if rng.random() < _CONVERSION[experiment]:
            converted = positive_time + timedelta(hours=rng.expovariate(1 / 30))
            if converted < end:
                events.append((converted, "Conversion", None))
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
            probability = min(0.95, treatment.baseline_probability * scale * affinity * rate_effect)
            technique = (challenged and candidate.challenger_technique) or candidate.technique
            noise = _score_noise(state.auc, technique)
            if challenged:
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
                    bool(challenged and candidate.challenger_technique),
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


@dataclass
class _OptionOffer:
    candidate: _Candidate
    treatment: Treatment
    technique: str
    probability: float
    score: float
    random_score: float
    eligible: bool
    passes: bool
    v_factor: float
    c_factor: float
    l_factor: float


def _option_priority(group: str | None, offer: _OptionOffer) -> float:
    if group in ("ModelControl_1", "NBAPrioritization"):
        return offer.random_score
    if group in ("ModelControl_2", "PropensityPriority"):
        return offer.score
    if group == "LeverPriority":
        return offer.score * offer.v_factor * offer.c_factor
    return offer.score * offer.v_factor * offer.c_factor * offer.l_factor


def _priority_driver(group: str | None, winner: _OptionOffer, pool: Sequence[_OptionOffer]) -> str:
    if len(pool) <= 1 or group in ("ModelControl_1", "NBAPrioritization", "ModelControl_2", "PropensityPriority"):
        return "p"
    factors: tuple[tuple[str, str], ...] = (
        (("p", "score"), ("V", "v_factor"), ("C", "c_factor"))
        if group == "LeverPriority"
        else (("p", "score"), ("V", "v_factor"), ("C", "c_factor"), ("L", "l_factor"))
    )
    inv_n = 1.0 / len(pool)
    best_label = "p"
    best_delta = float("-inf")
    for label, attr in factors:
        win_val = max(1e-12, getattr(winner, attr))
        mean_log = sum(log(max(1e-12, getattr(o, attr))) for o in pool) * inv_n
        delta = log(win_val) - mean_log
        if delta > best_delta + 1e-12:
            best_delta = delta
            best_label = label
    return best_label


def _interaction_history_with_options(
    world: SampleWorld,
    n: int,
    options: IHOptions,
    batch_index: int,
    *,
    collect_da: bool = False,
    max_da_decisions: int = 1_000,
) -> tuple[pl.LazyFrame, pl.LazyFrame | None]:
    rng = entity_rng(world.seed, "ih", "interactions-opt", str(n), str(batch_index))
    channels: dict[ChannelKey, Channel] = {(c.name, c.direction): c for c in world.spec.channels}
    baselines = {key: world.baseline(*key) for key in channels}
    shares = _channel_shares(world)
    names, weights = list(shares), list(shares.values())
    day_volumes = {key: _day_volumes(world, key) for key in channels}
    start = datetime.combine(world.dates[0], time())
    end = datetime.combine(world.dates[-1], time()) + timedelta(days=1)

    schema = _DIAGNOSTIC_SCHEMA if options.include_diagnostics else _SCHEMA
    rows: dict[str, list] = {name: [] for name in schema}
    da_rows: dict[str, list] | None = {name: [] for name in _DA_SCHEMA} if collect_da else None
    da_decision_count = 0

    # Precompute deterministic per-action V and L factors once per batch.
    v_factors: dict[str, float] = {}
    l_factors: dict[str, float] = {}
    for action in world.spec.actions:
        v_factors[action.id] = _action_normalized_factor(
            "opt-val-cov:", "opt-val:", action.id, options.value_coverage, options.value_range
        )
        l_factors[action.id] = _action_normalized_factor(
            "opt-lev-cov:", "opt-lev:", action.id, options.lever_coverage, options.lever_range
        )

    plan = []
    n_subjects = max(1, n // 3)
    for _ in range(n):
        channel = rng.choices(names, weights)[0]
        day = rng.choices(range(world.days), day_volumes[channel] if sum(day_volumes[channel]) > 0 else None)[0]
        second = rng.randrange(_FIRST_SECOND, _LAST_SECOND)
        subject = rng.randrange(n_subjects)
        plan.append((day, second, channel, subject))
    plan.sort()

    memo: dict = {}
    groups: dict[tuple[int, str], str] = {}
    current_period = None
    acc = options.prediction_accuracy
    acc_noise_std = sqrt(max(0.0, 1.0 - acc * acc))
    treat_noise_std = sqrt(1.0 - _TREATMENT_CORR * _TREATMENT_CORR)
    app_logit = _logit(options.applicability_pass) if 0.0 < options.applicability_pass < 1.0 else 0.0
    suit_logit = _logit(options.suitability_pass) if 0.0 < options.suitability_pass < 1.0 else 0.0
    base_id = 10**17 + batch_index * 10**9

    for index, (day, second, channel, subject) in enumerate(plan):
        when = start + timedelta(days=day, seconds=second)
        period = f"{when:%Y-%m}"
        if period != current_period:
            groups.clear()
            current_period = period
        subject_id = f"C{batch_index:04d}_{subject:06d}"
        group = groups.get((subject, period))
        if group is None:
            group = groups[(subject, period)] = ia_group(world.seed, subject_id, period, options.ia_target_fraction)
        spec_channel = channels[channel]
        p0_logit = _logit(baselines[channel])
        active, _ = active_candidates(world, channel, day, memo)
        if options.candidates_per_decision is None or options.candidates_per_decision >= len(active):
            selected = active
        else:
            selected = rng.sample(active, options.candidates_per_decision)

        z_cust = rng.gauss(0.0, 1.0)
        eps_cust = rng.gauss(0.0, 1.0)
        offers: list[_OptionOffer] = []
        record_da = da_rows is not None and group == "NBA" and da_decision_count < max_da_decisions
        filtered_stage: dict[str, tuple[str, int, str]] = {}
        for candidate in selected:
            action_id = candidate.action.id
            z_action = rng.gauss(0.0, 1.0)
            eligible = rng.random() < options.eligibility_pass
            if options.applicability_pass <= 0.0:
                applicable = False
            elif options.applicability_pass >= 1.0:
                applicable = True
            else:
                applicable = rng.random() < _sigmoid(app_logit + _RELEVANCE_POLICY_BETA * z_action)
            if options.suitability_pass <= 0.0:
                suitable = False
            elif options.suitability_pass >= 1.0:
                suitable = True
            else:
                suitable = rng.random() < _sigmoid(suit_logit + _RELEVANCE_POLICY_BETA * z_action)
            passes = eligible and applicable and suitable
            if record_da and not passes:
                if not eligible:
                    filtered_stage[action_id] = ("AllActionsEligibility", 700, "Eligibility")
                elif not applicable:
                    filtered_stage[action_id] = ("AllActionsApplicability", 800, "Applicability")
                else:
                    filtered_stage[action_id] = ("AllActionsSuitability", 900, "Suitability")
            v_factor = v_factors[action_id]
            l_factor = l_factors[action_id]
            c_factor = (
                _log_uniform(rng, *options.context_range)
                if options.context_coverage > 0.0 and rng.random() < options.context_coverage
                else 1.0
            )
            for treatment in candidate.treatments:
                z_spec = _TREATMENT_CORR * z_action + treat_noise_std * rng.gauss(0.0, 1.0)
                z = _CUST_SIGNAL_WEIGHT * z_cust + _ACTION_SIGNAL_WEIGHT * z_spec
                pa_logit = _logit(treatment.baseline_probability)
                probability = min(0.95, max(1e-6, _sigmoid(pa_logit + _LATENT_SIGNAL_BETA * z)))
                if acc == 0.0:
                    score = rng.random()
                else:
                    eps = _CUST_SIGNAL_WEIGHT * eps_cust + _ACTION_SIGNAL_WEIGHT * rng.gauss(0.0, 1.0)
                    z_hat = acc * z + acc_noise_std * eps
                    score = _sigmoid(p0_logit + acc * (pa_logit - p0_logit) + _LATENT_SIGNAL_BETA * z_hat)
                offers.append(
                    _OptionOffer(
                        candidate=candidate,
                        treatment=treatment,
                        technique=candidate.technique,
                        probability=probability,
                        score=score,
                        random_score=rng.random(),
                        eligible=eligible,
                        passes=passes,
                        v_factor=v_factor,
                        c_factor=c_factor,
                        l_factor=l_factor,
                    )
                )

        pool = [o for o in offers if o.eligible] if group == "EngagementPolicy" else [o for o in offers if o.passes]
        optionality = len({o.candidate.action.id for o in pool})
        count = 1 + (rng.random() < spec_channel.second_offer_probability)

        chosen: list[_OptionOffer] = []
        if pool:
            ranked = sorted(pool, key=lambda o: _option_priority(group, o), reverse=True)
            if options.post_arbitration_survival >= 1.0:
                chosen = ranked[:count]
            elif options.post_arbitration_survival > 0.0:
                for offer in ranked:
                    if rng.random() < options.post_arbitration_survival:
                        chosen.append(offer)
                        if len(chosen) >= count:
                            break

        interaction_id = f"{base_id + index}"
        if record_da and da_rows is not None:
            da_decision_count += 1
            chosen_action_ids = {o.candidate.action.id for o in chosen}
            best_offer_by_action: dict[str, tuple[float, _OptionOffer]] = {}
            for offer in pool:
                aid = offer.candidate.action.id
                prio = offer.score * offer.v_factor * offer.c_factor * offer.l_factor
                prev = best_offer_by_action.get(aid)
                if prev is None or prio > prev[0]:
                    best_offer_by_action[aid] = (prio, offer)
            for candidate in selected:
                aid = candidate.action.id
                action = candidate.action
                if aid in best_offer_by_action:
                    prio, offer = best_offer_by_action[aid]
                    if aid in chosen_action_ids:
                        stage_name, stage_group, stage_order = "Output", "Output", 10000
                        comp_name, comp_type = "Results", "Result"
                    else:
                        stage_name, stage_group, stage_order = "ArbitrationPriorityThresholds", "Arbitration", 3600
                        comp_name, comp_type = "Arbitration", "Prioritize"
                    da_tuple: tuple[object, ...] = (
                        interaction_id,
                        when,
                        action.issue,
                        action.group,
                        action.name,
                        spec_channel.name,
                        spec_channel.direction,
                        stage_name,
                        stage_group,
                        stage_order,
                        "NBAStrategyFramework",
                        comp_name,
                        comp_type,
                        offer.score,
                        offer.v_factor,
                        offer.c_factor,
                        offer.l_factor,
                        prio,
                    )
                else:
                    stage_name, stage_order, comp_name = filtered_stage.get(
                        aid, ("AllActionsEligibility", 700, "Eligibility")
                    )
                    da_tuple = (
                        interaction_id,
                        when,
                        action.issue,
                        action.group,
                        action.name,
                        spec_channel.name,
                        spec_channel.direction,
                        stage_name,
                        "EngagementPolicies",
                        stage_order,
                        "NBAStrategyFramework",
                        comp_name,
                        "Filter",
                        None,
                        None,
                        None,
                        None,
                        None,
                    )
                for column, da_cell in zip(_DA_SCHEMA, da_tuple, strict=True):
                    da_rows[column].append(da_cell)

        experiment = "Conversion-Control" if rng.random() < _CONVERSION_CONTROL_SHARE else "Conversion-Test"
        mkt_type = "ModelControl" if group.startswith("ModelControl") else (None if group == "NBA" else group)
        model_control = {"ModelControl_1": "Control", "ModelControl_2": "Test"}.get(group, "NBA")

        if not chosen:
            if options.include_diagnostics:
                row_values = (
                    interaction_id,
                    f"{interaction_id}-0",
                    subject_id,
                    spec_channel.name,
                    spec_channel.direction,
                    None,
                    None,
                    None,
                    None,
                    None,
                    experiment,
                    f"NBAHealth_{group}",
                    mkt_type,
                    model_control,
                    when,
                    "NoOffer",
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    optionality,
                    None,
                )
                for column, item in zip(schema, row_values, strict=True):
                    rows[column].append(item)
            continue

        for rank, offer in enumerate(chosen):
            shown = when + timedelta(seconds=rank)
            candidate = offer.candidate
            driver = _priority_driver(group, offer, pool) if options.include_diagnostics else None
            events: list[tuple[datetime, str, float | None]] = [
                (shown, IMPRESSION_OUTCOME[spec_channel.direction], None)
            ]
            positive_time = None
            if spec_channel.open_event:
                open_probability = min(1.0, max(offer.probability, 0.08 + 4 * offer.probability))
                if rng.random() < open_probability:
                    opened = shown + timedelta(minutes=rng.expovariate(1 / 360))
                    events.append((opened, "Opened", None))
                    if rng.random() < offer.probability / open_probability:
                        positive_time = opened + timedelta(minutes=rng.expovariate(1 / 20))
            elif rng.random() < offer.probability:
                delay = rng.expovariate(1 / spec_channel.response_delay_minutes)
                positive_time = shown + timedelta(minutes=delay)
            if positive_time is not None:
                events.append(
                    (positive_time, POSITIVE_OUTCOME[spec_channel.direction], offer.v_factor * _VALUE_DISPLAY_SCALE)
                )
                if rng.random() < _CONVERSION[experiment]:
                    converted = positive_time + timedelta(hours=rng.expovariate(1 / 30))
                    if converted < end:
                        events.append((converted, "Conversion", None))

            fixed = (
                interaction_id,
                f"{interaction_id}-{rank + 1}",
                subject_id,
                spec_channel.name,
                spec_channel.direction,
                candidate.action.issue,
                candidate.action.group,
                candidate.action.name,
                offer.treatment.name,
                offer.technique,
                experiment,
                f"NBAHealth_{group}",
                mkt_type,
                model_control,
            )
            scores = (
                offer.score,
                offer.score,
                offer.random_score if group == "ModelControl_1" else None,
                {"ModelControl_1": offer.random_score, "ModelControl_2": offer.score}.get(group),
                None,
            )
            for event_time, outcome, value in events:
                base_tuple: tuple[object, ...] = (*fixed, event_time, outcome, *scores, value)
                full_tuple: tuple[object, ...] = (
                    (*base_tuple, optionality, driver) if options.include_diagnostics else base_tuple
                )
                for column, cell in zip(schema, full_tuple, strict=True):
                    rows[column].append(cell)

    ih_lf = pl.LazyFrame(rows, schema=schema).sort("pxInteractionID", "pxOutcomeTime", "ExposureID", "pyOutcome")
    da_lf = pl.LazyFrame(da_rows, schema=_DA_SCHEMA) if da_rows is not None else None
    return ih_lf, da_lf


def interaction_history_and_decisions(
    world: SampleWorld,
    n: int,
    *,
    options: IHOptions,
    batch_index: int = 0,
    max_da_decisions: int = 1_000,
) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """Sample Interaction History rows alongside Decision Analyzer (EEV2) rows for the same batch."""
    ih_lf, da_lf = _interaction_history_with_options(
        world,
        n,
        options,
        batch_index,
        collect_da=True,
        max_da_decisions=max_da_decisions,
    )
    if da_lf is None:
        raise RuntimeError("collect_da=True must return Decision Analyzer rows.")
    return ih_lf, da_lf


def interaction_history(
    world: SampleWorld,
    n: int,
    *,
    options: IHOptions | None = None,
    batch_index: int = 0,
) -> pl.LazyFrame:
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
    options : IHOptions or None, default None
        Optional simulation overrides for prediction accuracy, engagement
        policies, post-arbitration survival, and ``V``/``C``/``L`` factors.
        When ``None`` and ``batch_index == 0``, runs the exact default
        simulation path.
    batch_index : int, default 0
        Non-negative batch counter for streaming multi-batch simulation.

    Returns
    -------
    pl.LazyFrame
        One row per outcome, sorted by interaction, outcome time and exposure.
    """
    _positive_integer(n)
    if isinstance(batch_index, bool) or not isinstance(batch_index, int) or batch_index < 0:
        raise ValueError("batch_index must be a non-negative integer.")
    if options is not None or batch_index != 0:
        ih_lf, _ = _interaction_history_with_options(world, n, options or IHOptions(), batch_index)
        return ih_lf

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
                offer.treatment.name,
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
