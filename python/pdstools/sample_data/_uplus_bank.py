"""A sample specification on the catalog of the U+ Bank sample application."""

from __future__ import annotations

import json
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from ._ih import stable_bucket
from ._spec import DEFAULT_SPEC, SampleSpec
from .schema import Action, ActionChannel, Channel, Configuration, PredictorGroup, Preference, Story, Treatment

if TYPE_CHECKING:
    import os

    from .schema import Direction

_CATALOG = "sample_catalogs/uplus_bank.json"
_REPO_DATA_DIR = Path(__file__).parents[3] / "data"
_RAW_GITHUB_DATA_URL = "https://raw.githubusercontent.com/pegasystems/pega-datascientist-tools/master/data"

_SERVES = ("uplus_bank",)
_CONTEXT_KEYS = ("Issue", "Group", "Name", "Direction", "Channel", "Treatment")
_PREDICTOR_SOURCE = "Web_Click_Through_Rate_GB"
_ABSENT_PREDICTORS = "IH.Email."

# Baseline, daily responses and behaviour of the channels of the sample
# application; a channel of another catalog file gets the neutral defaults.
_CHANNELS: dict[tuple[str, str], dict] = {
    ("Web", "Inbound"): {
        "baseline_probability": 0.03,
        "daily_responses": 120_000,
        "target_lift": 0.55,
        "stable_auc": 74.0,
        "weekend_rate_multiplier": 0.92,
        "second_offer_probability": 0.3,
        "affinity_sigma": 0.9,
    },
    ("Mobile", "Inbound"): {
        "baseline_probability": 0.02,
        "daily_responses": 70_000,
        "stable_auc": 68.0,
        "second_offer_probability": 0.2,
        "affinity_sigma": 0.8,
    },
    ("Retail", "Inbound"): {
        "baseline_probability": 0.08,
        "daily_responses": 6_000,
        "target_lift": 0.25,
        "stable_auc": 60.0,
        "weekend_rate_multiplier": 0.8,
        "affinity_sigma": 0.5,
        "response_delay_minutes": 3.0,
    },
    ("Push", "Outbound"): {
        "baseline_probability": 0.015,
        "daily_responses": 90_000,
        "target_lift": 0.35,
        "stable_auc": 64.0,
    },
}
_DEFAULT_CHANNEL = {"baseline_probability": 0.03, "daily_responses": 20_000}

_RATE_STEPS = 10
_WEIGHT_STEPS = 8


def _read_catalog(source: str | os.PathLike | None) -> dict:
    if source is not None:
        return json.loads(Path(source).read_text(encoding="utf-8"))
    local = _REPO_DATA_DIR / _CATALOG
    if local.is_file():
        return json.loads(local.read_text(encoding="utf-8"))
    import requests

    response = requests.get(f"{_RAW_GITHUB_DATA_URL}/{_CATALOG}", timeout=30)
    response.raise_for_status()
    return response.json()


def _configuration_name(channel: str, direction: str, both: bool) -> str:
    return f"{channel}_{direction}_Click_Through_Rate_GB" if both else f"{channel}_Click_Through_Rate_GB"


def _stories(channels: tuple[Channel, ...], actions: list[Action]) -> tuple[Story, ...]:
    """A channel outage and an action that is shown less, on the largest outbound and inbound channel."""
    stories = []
    outbound = [c for c in channels if c.direction == "Outbound"]
    if outbound:
        channel = max(outbound, key=lambda c: c.daily_responses or 0)
        stories.append(
            Story(
                "channel_outage",
                channel.name,
                "GradientBoost",
                126,
                7,
                0,
                1,
                False,
                "A week in which the channel delivers a tenth of its usual volume.",
                _SERVES,
                direction=channel.direction,
                volume_multiplier=0.1,
            )
        )
    inbound = [c for c in channels if c.direction == "Inbound"]
    if inbound:
        channel = max(inbound, key=lambda c: c.daily_responses or 0)
        served = [
            a for a in actions if any((m.channel, m.direction) == (channel.name, channel.direction) for m in a.channels)
        ]
        action = max(served, key=lambda a: next(m.volume_weight for m in a.channels if m.channel == channel.name))
        stories.append(
            Story(
                "action_drop",
                channel.name,
                "GradientBoost",
                154,
                28,
                0,
                1,
                False,
                "One action is shown at 30% of its usual volume for the last four weeks.",
                _SERVES,
                direction=channel.direction,
                volume_multiplier=0.3,
                action_id=action.id,
            )
        )
    return tuple(stories)


UPLUS_BANK_PREFERENCES = (
    Preference("Customer.IsStudent", 1.2, equals=True, action_contains="Student", phrase="for students"),
    Preference("Customer.IsStudent", 0.4, equals=True, group="CreditCard"),
    Preference("Customer.IsStudent", -0.7, equals=True, group="HomeLoan"),
    Preference(
        "Customer.AnnualIncome",
        0.9,
        above=100_000,
        action_contains="Premium",
        phrase="for customers with a higher income",
    ),
    Preference("Customer.NetWealth", 0.7, above=250_000, action_contains="ISA", phrase="for customers who invest"),
    Preference("Customer.NetWealth", 0.4, above=250_000, group="SavingsAccount"),
    Preference("Customer.NoOfDependents", 1.0, above=1, action_contains="Junior", phrase="for parents"),
    Preference("Customer.OwnershipStatus", 0.6, equals="Owner", group="HomeLoan", phrase="for home owners"),
    Preference("Customer.NumLoanAccount", -0.7, above=3, group="PersonalLoan"),
    Preference(
        "Customer.DebtToIncomeRatio",
        0.9,
        above=0.5,
        action_contains="Debt",
        phrase="for customers who want lower repayments",
    ),
    Preference("Customer.DebtToIncomeRatio", -0.3, above=0.5, issue="Acquire"),
    Preference(
        "Customer.IsInArrears", 0.6, equals=True, group="Collections", phrase="for customers behind on payments"
    ),
    Preference("Customer.IsInArrears", -0.6, equals=True, issue="Grow"),
    Preference(
        "Customer.CreditScore", 0.5, above=740, group="CreditCard", phrase="for customers with a good credit score"
    ),
    Preference("Customer.CreditScore", -0.6, below=580, group="CreditCard"),
    Preference("Customer.RelationshipLengthDays", 0.8, below=90, issue="Onboard", phrase="for new customers"),
    Preference(
        "Customer.RelationshipLengthDays", 0.5, above=1825, issue="Retain", phrase="for long-standing customers"
    ),
    Preference("Customer.CLV", 0.5, equals="High", action_contains="Cashback", phrase="for frequent spenders"),
    Preference("Customer.NumCreditCardAccount", 0.5, below=1, issue="Acquire", action_contains="Card"),
)
"""Plausible preferences of U+ Bank customers, for ``uplus_bank_spec(preferences=True)``.

Every number is made up. They give the adaptive models, and anyone who
tests a model on the sample data, a pattern between customers and offers
that is known beforehand.
"""


def uplus_bank_spec(catalog: str | os.PathLike | None = None, *, preferences: bool = False) -> SampleSpec:
    """Sample specification on the catalog of the U+ Bank sample application.

    The channels, issues, groups, actions and treatments are those of
    U+ Bank, the sample application of Pega Customer Decision Hub; every
    number is synthetic. Each channel has one Gradient Boost configuration
    with the predictors of the built-in catalog, so the specification gives
    every view of :func:`pdstools.demo_data`, including the explanations.
    Two stories are planted: a week in which the largest outbound channel
    delivers a tenth of its volume, and one action of the largest inbound
    channel that is shown less during the last four weeks.

    The catalog is a JSON file in the ``data/sample_catalogs`` folder of
    the pdstools repository. It is read from a source checkout, and
    downloaded from the repository otherwise.

    Parameters
    ----------
    catalog : str or os.PathLike, optional
        A catalog file of the same layout to read instead: ``application``,
        ``application_version``, ``subject_type``, ``channels`` (name and
        direction) and ``actions`` (issue, group, name and the treatment
        names per ``"<channel>/<direction>"``).

    preferences : bool, default False
        Plant :data:`UPLUS_BANK_PREFERENCES`: which customers accept which
        offers more often. Without it every customer responds alike.

    Returns
    -------
    SampleSpec
        Pass it to ``demo_data(spec=...)``.

    Examples
    --------
    >>> from pdstools import demo_data
    >>> from pdstools.sample_data import uplus_bank_spec
    >>> demo = demo_data(spec=uplus_bank_spec())  # doctest: +SKIP
    >>> demo.decision_analyzer  # doctest: +SKIP
    """
    spec = _build(None if catalog is None else str(Path(catalog).resolve()))
    return replace(spec, preferences=UPLUS_BANK_PREFERENCES) if preferences else spec


@cache
def _build(source: str | None) -> SampleSpec:
    data = _read_catalog(source)
    names = [c["name"] for c in data["channels"]]
    channels = tuple(
        Channel(
            name=c["name"],
            direction=c["direction"],
            window_responses=None,
            rationale="Channel of the U+ Bank sample application.",
            serves=_SERVES,
            **_CHANNELS.get((c["name"], c["direction"]), _DEFAULT_CHANNEL),
        )
        for c in data["channels"]
    )
    by_key = {f"{c.name}/{c.direction}": c for c in channels}
    routes = {key: _configuration_name(c.name, c.direction, names.count(c.name) > 1) for key, c in by_key.items()}

    source_configuration = next(c for c in DEFAULT_SPEC.configurations if c.name == _PREDICTOR_SOURCE)
    predictor_ids = tuple(p for p in source_configuration.predictor_ids if not p.startswith(_ABSENT_PREDICTORS))
    predictors = tuple(p for p in DEFAULT_SPEC.predictors if p.id in set(predictor_ids))
    families = {p.family for p in predictors}
    configurations = tuple(
        Configuration(
            routes[key],
            "GradientBoost",
            _CONTEXT_KEYS,
            predictor_ids,
            0,
            True,
            "standard",
            f"Gradient Boost models of the {channel.name} channel.",
            _SERVES,
            performance_plateau=channel.stable_auc,
        )
        for key, channel in by_key.items()
    )

    actions: list[Action] = []
    treatments: list[Treatment] = []
    for entry in data["actions"]:
        issue, group, name = entry["issue"], entry["group"], entry["name"]
        action_id = f"{issue}/{group}/{name}"
        # Rate and volume differ per action, and stay the same when the catalog grows.
        rate = 0.6 + 0.1 * stable_bucket("uplus:rate:", action_id, _RATE_STEPS)
        weight = 1.0 + stable_bucket("uplus:weight:", action_id, _WEIGHT_STEPS)
        memberships = []
        for key, treatment_names in entry["treatments"].items():
            channel = by_key.get(key)
            if channel is None or not treatment_names:
                continue
            baseline = channel.baseline_probability * rate
            direction: Direction = channel.direction
            ids = []
            for index, treatment_name in enumerate(treatment_names):
                multiplier = 0.9 + 0.2 * index / max(1, len(treatment_names) - 1) if len(treatment_names) > 1 else 1.0
                treatment_id = f"{action_id}/{key}/{treatment_name}"
                treatments.append(
                    Treatment(
                        treatment_id,
                        action_id,
                        treatment_name,
                        channel.name,
                        direction,
                        routes[key],
                        multiplier,
                        1 / len(treatment_names),
                        baseline * multiplier,
                    )
                )
                ids.append(treatment_id)
            memberships.append(ActionChannel(channel.name, direction, routes[key], None, baseline, weight, tuple(ids)))
        if memberships:
            actions.append(
                Action(
                    action_id,
                    issue,
                    group,
                    name,
                    0,
                    None,
                    rate,
                    None,
                    tuple(memberships),
                    "Action of the U+ Bank sample application.",
                    _SERVES,
                )
            )

    return SampleSpec(
        channels=channels,
        configurations=configurations,
        actions=tuple(actions),
        treatments=tuple(treatments),
        predictors=predictors,
        predictor_groups=tuple(
            PredictorGroup(g.name, g.rationale, _SERVES) for g in DEFAULT_SPEC.predictor_groups if g.name in families
        ),
        stories=_stories(channels, actions),
        cases=(),
        application=data["application"],
        application_version=data["application_version"],
        subject_type=data["subject_type"],
    )
