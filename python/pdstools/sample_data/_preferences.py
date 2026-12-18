"""Planted preferences of subjects for offers, and the view a model learns them from."""

from __future__ import annotations

import re
from math import exp, log
from typing import TYPE_CHECKING

import polars as pl

from ._random import entity_rng
from ._subjects import SUBJECT_FAMILIES, subject_attributes, subject_drawer, subject_predictors

if TYPE_CHECKING:
    from ._world import SampleWorld
    from .schema import Action, PolicyRule, Preference, Treatment

MINIMUM_REST = 0.25
"""Share of a channel's random offer-to-offer variance that always stays when preferences are planted."""
_REFERENCE_SUBJECTS = 400
"""Subjects the average effect of the preferences on an offer is measured on."""


def subject_label(subject: int) -> str:
    """Identifier of the subject with this number."""
    return f"CUST-{subject:07d}"


def _symbol(value: str | bool) -> str:
    return str(value).lower() if isinstance(value, bool) else str(value)


def subject_matches(rule: Preference | PolicyRule, value: str | float | None) -> bool:
    if value is None:
        return False
    if rule.equals is not None:
        return value == _symbol(rule.equals)
    if isinstance(value, str):
        return False
    return (rule.below is None or value < rule.below) and (rule.above is None or value >= rule.above)


def _offer_matches(rule: Preference, action: Action, channel: str, treatment: Treatment) -> bool:
    return (
        rule.issue in (None, action.issue)
        and rule.group in (None, action.group)
        and rule.action in (None, action.name)
        and (rule.action_contains is None or rule.action_contains.lower() in action.name.lower())
        and rule.channel in (None, channel)
        and (rule.treatment_contains is None or rule.treatment_contains.lower() in treatment.name.lower())
    )


class Preferences:
    """The factor the planted preferences put on the accept rate of one offer for one subject."""

    def __init__(self, world: SampleWorld, subjects: int) -> None:
        self._seed = world.seed
        self._rules = world.spec.preferences
        wanted = {rule.predictor for rule in self._rules}
        drawn = subject_predictors(world.spec)
        last = max(i for i, p in enumerate(drawn) if p.id in wanted)
        # The stream of a subject is drawn in the order of the predictors, so the
        # values up to the last one a preference reads are those of every view.
        self._draw = subject_drawer(drawn[: last + 1])
        self._read = [next(i for i, p in enumerate(drawn) if p.id == rule.predictor) for rule in self._rules]
        self._subjects: dict[int, int] = {}
        self._offers: dict[str, tuple[int, float, float]] = {}
        self._factors: dict[int, float] = {0: 1.0}
        self._reference = [self._subject_mask(i) for i in range(min(subjects, _REFERENCE_SUBJECTS))]

    def _subject_mask(self, subject: int) -> int:
        mask = self._subjects.get(subject)
        if mask is None:
            rng = entity_rng(self._seed, "explanations", "subject", subject_label(subject))
            values = self._draw(rng)
            mask = sum(1 << i for i, rule in enumerate(self._rules) if subject_matches(rule, values[self._read[i]]))
            self._subjects[subject] = mask
        return mask

    def _factor(self, mask: int) -> float:
        factor = self._factors.get(mask)
        if factor is None:
            factor = exp(sum(rule.effect for i, rule in enumerate(self._rules) if mask >> i & 1))
            self._factors[mask] = factor
        return factor

    def factor(self, subject: int, action: Action, channel: str, treatment: Treatment) -> tuple[float, float]:
        """Factor on the accept rate, and how much of the random spread it replaces.

        The average of the factor over the subjects is 1 for every offer. The
        second value is the variance of its logarithm over the subjects.
        """
        offer = self._offers.get(treatment.id)
        if offer is None:
            mask = sum(1 << i for i, rule in enumerate(self._rules) if _offer_matches(rule, action, channel, treatment))
            mean, variance = 1.0, 0.0
            if mask:
                factors = [self._factor(mask & s) for s in self._reference]
                mean = sum(factors) / len(factors)
                logs = [log(f) for f in factors]
                centre = sum(logs) / len(logs)
                variance = sum((value - centre) ** 2 for value in logs) / len(logs)
            offer = self._offers[treatment.id] = (mask, mean, variance)
        mask, mean, variance = offer
        if not mask:
            return 1.0, 0.0
        return self._factor(mask & self._subject_mask(subject)) / mean, variance


def _words(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name).replace("_", " ").strip()


def describe(world: SampleWorld, action: Action, channel: str, treatment: Treatment | None = None) -> str:
    """A plain description of an action, or of one of its treatments.

    Written from the names of the taxonomy, plus the phrases of the planted
    preferences that hold for the offer, so the text carries the same
    meaning as the outcomes.
    """
    name = _words(action.name)
    text = f"{name}: an offer from {_words(action.group)} in {_words(action.issue)}"
    if treatment is not None:
        placement = _words(treatment.name.removeprefix(action.name))
        text = (
            f"{name}, {placement}: shown in {channel}, an offer from {_words(action.group)} in {_words(action.issue)}"
        )
    phrases = []
    for rule in world.spec.preferences:
        if rule.phrase and rule.effect > 0 and rule.phrase not in phrases:
            if treatment is None:
                matches = (
                    rule.issue in (None, action.issue)
                    and rule.group in (None, action.group)
                    and rule.action in (None, action.name)
                    and (rule.action_contains is None or rule.action_contains.lower() in action.name.lower())
                    and rule.channel is None
                    and rule.treatment_contains is None
                )
            else:
                matches = _offer_matches(rule, action, channel, treatment)
            if matches:
                phrases.append(rule.phrase)
    return text + "".join(f", {phrase}" for phrase in phrases) + "."


def training_set(world: SampleWorld, n: int) -> pl.LazyFrame:
    """One row per offer shown: who saw it, what it was and whether it was accepted.

    The rows are the exposures of the same decisions the Interaction History
    view writes, with the subject's attributes beside them. A model that is
    trained on it can find the planted preferences of the specification.

    Parameters
    ----------
    world : SampleWorld
        Shared latent state.
    n : int
        Number of distinct decisions.

    Returns
    -------
    pl.LazyFrame
        ``InteractionID``, ``SubjectID``, ``OutcomeTime``, the context of
        the offer (``Issue``, ``Group``, ``Name``, ``Channel``,
        ``Direction``, ``Treatment``), ``ActionDescription`` and
        ``TreatmentDescription``, one column per subject attribute that has
        values, ``Propensity`` (the true chance of a positive outcome) and
        ``Accepted``.
    """
    from ._ih import POSITIVE_OUTCOME, simulate_decisions

    kept = [p.id for p in world.spec.predictors if p.distribution is not None and p.family in SUBJECT_FAMILIES]
    attributes: dict[str, dict[str, str | float | None]] = {}
    descriptions: dict[str, tuple[str, str]] = {}
    rows = []
    for decision in simulate_decisions(world, n):
        subject = attributes.get(decision.subject_id)
        if subject is None:
            subject = attributes[decision.subject_id] = subject_attributes(world, decision.subject_id)
        positive = POSITIVE_OUTCOME[decision.channel.direction]
        for exposure in decision.exposures:
            action, treatment = exposure.offer.candidate.action, exposure.offer.treatment
            if treatment.id not in descriptions:
                descriptions[treatment.id] = (
                    describe(world, action, decision.channel.name),
                    describe(world, action, decision.channel.name, treatment),
                )
            rows.append(
                (
                    decision.interaction_id,
                    decision.subject_id,
                    decision.when,
                    action.issue,
                    action.group,
                    action.name,
                    decision.channel.name,
                    decision.channel.direction,
                    treatment.name,
                    *descriptions[treatment.id],
                    *(subject[name] for name in kept),
                    exposure.accept,
                    any(label == positive for _, label, _ in exposure.events),
                )
            )
    names = [
        "InteractionID",
        "SubjectID",
        "OutcomeTime",
        "Issue",
        "Group",
        "Name",
        "Channel",
        "Direction",
        "Treatment",
        "ActionDescription",
        "TreatmentDescription",
        *kept,
        "Propensity",
        "Accepted",
    ]
    return pl.DataFrame(rows, schema=names, orient="row", infer_schema_length=None).lazy()
