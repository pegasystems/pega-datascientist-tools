"""Validated, immutable specification of a synthetic world."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, fields
from functools import cached_property
from itertools import pairwise
from math import isclose, isfinite
from typing import TYPE_CHECKING

from ._actions import ACTIONS
from ._calendar import DEFAULT_DAYS
from ._configurations import CONFIGURATIONS
from ._outcomes import CONVERSION_OUTCOME, IMPRESSION_OUTCOME, OPENED_OUTCOME, positive_outcomes, recorded_outcomes
from ._predictors import PREDICTORS
from ._stories import CASES, STORIES
from ._treatments import TREATMENTS
from .schema import (
    Action,
    ActionChannel,
    Channel,
    Configuration,
    Direction,
    ExperimentLift,
    ModelCase,
    ModelContext,
    ModelRole,
    Predictor,
    PredictorGroup,
    SeededCases,
    Story,
    Treatment,
)

if TYPE_CHECKING:
    import os


def has_treatment_models(configuration: Configuration) -> bool:
    """Return whether a configuration has a model per treatment, instead of one per action and channel."""
    return not configuration.multi_channel and any(
        k.removeprefix("py") == "Treatment" for k in configuration.context_keys
    )


CHANNELS = (
    Channel(
        "Web",
        "Inbound",
        0.03,
        150_000,
        None,
        "Established AGB channel with a separate, strictly restricted Loans route.",
        ("health_check", "specialized_models", "success_rate"),
        target_lift=0.60,
        stable_auc=76.0,
        weekend_rate_multiplier=0.92,
        low_signal_issues=("Risk",),
        prediction="PredictWebPropensity",
        second_offer_probability=0.3,
        affinity_sigma=0.9,
    ),
    Channel(
        "Mobile",
        "Inbound",
        0.02,
        60_000,
        None,
        "New NB models and a direct 50/50 AGB challenger from week 13.",
        ("learning", "champion_challenger", "model_report"),
        initial_probability=0.012,
        prediction="PredictMobilePropensity",
        second_offer_probability=0.2,
        affinity_sigma=0.8,
    ),
    Channel(
        "Email",
        "Outbound",
        0.015,
        100_000,
        None,
        "Established NB channel with a temporary feed-quality dip and recovery.",
        ("predictor_binning", "prediction_lift", "performance_trend"),
        target_lift=0.35,
        stable_auc=68.0,
        weekend_rate_multiplier=0.92,
        low_signal_issues=("Service",),
        open_event=True,
    ),
    Channel(
        "Call Center",
        "Outbound",
        0.1,
        None,
        700,
        "Deliberately tiny volume demonstrates excluded channels and configurations.",
        ("excluded_channels", "excluded_configurations", "sparse_groups"),
        target_lift=0.20,
        stable_auc=55.0,
        prehistory_days=(7.0, 28.0),
        nba_arm=False,
        interaction_share=0.01,
        affinity_sigma=0.4,
        response_delay_minutes=3.0,
    ),
)

PREDICTOR_GROUPS = (
    PredictorGroup(
        "customer",
        "General relationship attributes; excluded fields remain audit-only, never model inputs.",
        ("predictor_overview", "numeric_binning", "missing_values"),
    ),
    PredictorGroup(
        "account",
        "Synthetic primary-account scalar projections with shared financial drivers.",
        ("numeric_binning", "correlation_groups", "missing_values"),
    ),
    PredictorGroup(
        "clickstream",
        "Correlated engagement windows; only neutral own-Web activity is permitted for Loans.",
        ("engagement", "correlation_groups", "specialized_models"),
        level="interaction",
    ),
    PredictorGroup(
        "ih",
        "Channel-specific historical response summaries and recency drivers.",
        ("predictor_importance", "champion_challenger", "specialized_models"),
        level="interaction",
    ),
    PredictorGroup(
        "param",
        "Synthetic creative and placement attributes, shared across modeling techniques.",
        ("predictor_importance", "symbolic_binning", "specialized_models"),
        level="interaction",
    ),
    PredictorGroup(
        "external_model",
        "Precomputed customer churn-risk scores; excluded from the restricted Web Loans model.",
        ("predictor_importance", "numeric_binning"),
    ),
)


def _unique(values: tuple[str, ...], label: str) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"{label} identifiers must be unique.")


def _probability(value: float, label: str) -> None:
    if not isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{label} must be a finite probability between zero and one.")


EXPERIMENT_GROUPS = ("NBAPrioritization", "PropensityPriority", "LeverPriority", "EngagementPolicy", "ModelControl")
"""Impact Analyzer experiments whose outcome can be planted."""

DEMO_EXPERIMENTS = (
    ExperimentLift("NBAPrioritization", 1.7, 1.25),
    ExperimentLift("ModelControl", 1.9, 0.9),
    ExperimentLift("PropensityPriority", -0.15, 0.2),
    ExperimentLift("LeverPriority", -0.15, -0.2),
    ExperimentLift("EngagementPolicy", -0.1, -0.15),
)
"""A demonstration story for the five experiments: arbitration and models win
clearly, arbitrating on propensity alone gets more accepts but less value,
and levers and engagement policies cost a little.

Provisional: it becomes one of the scenario presets once those exist."""


@dataclass(frozen=True)
class SampleSpec:
    """The configuration of a synthetic world: its catalog and what is planted in it.

    All nested records contain tuples rather than mutable dictionaries or lists.
    Constructing a modified specification validates cross-references immediately.
    Generated samples and private source-document metadata are not stored here.

    Every field defaults to the built-in retail-banking catalog. A caller
    with their own catalog passes every field; ``stories=()`` and
    ``cases=()`` give a control world in which nothing is planted.

    A specification is also a file: :meth:`save` writes one and :meth:`load`
    reads it.
    """

    channels: tuple[Channel, ...] = CHANNELS
    """Channel baselines, volumes and demonstration rationales."""
    configurations: tuple[Configuration, ...] = CONFIGURATIONS
    """Techniques, predictor membership and lifecycle."""
    actions: tuple[Action, ...] = ACTIONS
    """Fictional taxonomy, channel memberships and lifetimes."""
    treatments: tuple[Treatment, ...] = TREATMENTS
    """Literal creative/placement baselines."""
    predictors: tuple[Predictor, ...] = PREDICTORS
    """Feature eligibility, marginal distributions and shared driver metadata."""
    predictor_groups: tuple[PredictorGroup, ...] = PREDICTOR_GROUPS
    """Rationales shared by each family of predictors."""
    stories: tuple[Story, ...] = STORIES
    """Timed underlying-rate and feedback-measurement events."""
    cases: tuple[ModelCase | SeededCases, ...] = CASES
    """Standing naming and quality defects planted on models."""
    application: str = "CDHSample"
    """Application name written to the decision-level views (``pyApplication``)."""
    application_version: str = "01.01.01"
    """Application version written next to the application name."""
    subject_type: str = "CDHSample-Data-Customer"
    """Class of the subject a decision is made for (``pySubjectType``)."""
    subject_ids: tuple[str, ...] = ()
    """Identifiers of the subjects the decisions are made for (``pySubjectID``).

    Empty by default: the subjects are then invented, one for every three
    interactions. Pass the identifiers of an existing customer table to get
    interactions that join to it.
    """
    experiments: tuple[ExperimentLift, ...] = ()
    """Planted outcomes of Impact Analyzer experiments; empty leaves every lift to the simulation."""

    @cached_property
    def _hash(self) -> int:
        return hash(tuple(getattr(self, field.name) for field in fields(self)))

    def __hash__(self) -> int:
        # As for SampleWorld: a specification keys caches, and hashing a large catalog on each lookup is slow.
        return self._hash

    def __post_init__(self) -> None:
        for label, value in (
            ("application", self.application),
            ("application version", self.application_version),
            ("subject type", self.subject_type),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"The {label} must be a non-empty string.")
        if any(not isinstance(value, str) or not value.strip() for value in self.subject_ids):
            raise ValueError("Every subject identifier must be a non-empty string.")
        _unique(self.subject_ids, "Subject")
        _unique(tuple(f"{c.name}/{c.direction}" for c in self.channels), "Channel")
        _unique(tuple(c.name for c in self.configurations), "Configuration")
        _unique(tuple(a.id for a in self.actions), "Action")
        _unique(tuple(t.id for t in self.treatments), "Treatment")
        _unique(tuple(p.id for p in self.predictors), "Predictor")
        _unique(tuple(p.name for p in self.predictor_groups), "Predictor group")
        _unique(tuple(s.name for s in self.stories), "Story")
        for channel in self.channels:
            _probability(channel.baseline_probability, channel.name)
            targets = (channel.daily_responses, channel.window_responses)
            if sum(value is not None for value in targets) != 1 or any(
                value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0)
                for value in targets
            ):
                raise ValueError(f"{channel.name} must have exactly one positive integer volume target.")
            self._validate_channel_behaviour(channel)
        if sum(c.interaction_share or 0.0 for c in self.channels) >= 1 and any(
            c.interaction_share is None for c in self.channels
        ):
            raise ValueError("Fixed interaction shares must leave room for the other channels.")
        for configuration in self.configurations:
            if not 50 <= configuration.performance_plateau <= 100:
                raise ValueError(f"{configuration.name} performance plateau must be between 50 and 100.")
        self._validate_predictors()
        self._validate_labels()
        self._validate_actions()
        self._validate_experiments()
        for story in self.stories:
            if not any(c.name == story.channel and story.direction in (None, c.direction) for c in self.channels):
                raise ValueError(f"{story.name} references an unknown channel.")
            if (
                story.start_day < 0
                or story.duration_days <= 0
                or story.recovery_days < 0
                or story.start_day + story.duration_days + story.recovery_days > DEFAULT_DAYS
            ):
                raise ValueError(f"{story.name} has an invalid canonical lifetime.")
            _probability(story.ctr_multiplier, f"{story.name} response multiplier")
            if not isfinite(story.volume_multiplier) or story.volume_multiplier < 0:
                raise ValueError(f"{story.name} must have a non-negative finite volume multiplier.")
            if story.action_id is not None and (
                story.positive_only
                or not any(
                    a.id == story.action_id and m.channel == story.channel and story.direction in (None, m.direction)
                    for a in self.active_actions
                    for m in a.channels
                )
            ):
                raise ValueError(f"{story.name} needs an active action of its channel and cannot be positive-only.")
        self._validate_cases()

    @staticmethod
    def load(path: str | os.PathLike) -> SampleSpec:
        """Read a specification from a configuration file.

        The file holds the catalog as a hierarchy: actions with their channels,
        and in each channel the treatments. Only what differs from the defaults
        has to be there. Nothing is taken from the built-in catalog, and
        without ``stories`` and ``cases`` nothing is planted.

        Parameters
        ----------
        path : str or os.PathLike
            A JSON file, or a YAML file when the name ends in ``.yaml`` or
            ``.yml`` (this needs ``pyyaml``).

        Returns
        -------
        SampleSpec
            Pass it to ``demo_data(spec=...)``.

        Raises
        ------
        ValueError
            If the file has an unknown or missing field or a value of the
            wrong type, with its place in the file; or if the specification
            is not consistent.
        """
        from ._configuration_file import read

        return read(path)

    def save(self, path: str | os.PathLike) -> None:
        """Write the specification to a configuration file.

        :meth:`load` gives an equal specification back. Values that follow
        from other values, or equal the default, are left out.

        Parameters
        ----------
        path : str or os.PathLike
            The file to write: YAML when the name ends in ``.yaml`` or
            ``.yml``, JSON otherwise.
        """
        from ._configuration_file import write

        write(self, path)

    def _validate_cases(self) -> None:
        channels = {c.name for c in self.channels}
        contexts = self.model_contexts
        for case in self.cases:
            if isinstance(case, SeededCases):
                if min(case.stuck, case.weak, case.overfit) < 0 or not set(case.channels) <= channels:
                    raise ValueError("Seeded cases need non-negative counts and known channels.")
            elif not any(case.applies_to(context) for context in contexts):
                raise ValueError(f"The {case.kind} case on {case.action_id} matches no model of the specification.")

    def _validate_experiments(self) -> None:
        seen = set()
        for lift in self.experiments:
            if lift.control_group not in EXPERIMENT_GROUPS:
                raise ValueError(
                    f"{lift.control_group} is not an experiment; use one of {', '.join(EXPERIMENT_GROUPS)}."
                )
            for label, value in (("engagement", lift.engagement_lift), ("value", lift.value_lift)):
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= -1:
                    raise ValueError(f"The {label} lift of {lift.control_group} must be a number above -1.")
            if lift.channel is None and lift.direction is not None:
                raise ValueError(f"The lift of {lift.control_group} names a direction without a channel.")
            if lift.channel is not None and not any(
                c.name == lift.channel and lift.direction in (None, c.direction) for c in self.channels
            ):
                raise ValueError(f"The lift of {lift.control_group} references an unknown channel.")
            key = (lift.control_group, lift.channel, lift.direction)
            if key in seen:
                raise ValueError(f"{lift.control_group} has two lifts for the same channel.")
            seen.add(key)

    @staticmethod
    def _validate_channel_behaviour(channel: Channel) -> None:
        for value, label in (
            (channel.weekend_rate_multiplier, "weekend rate multiplier"),
            (channel.second_offer_probability, "second offer probability"),
        ):
            _probability(value, f"{channel.name} {label}")
        for optional, label in (
            (channel.initial_probability, "initial probability"),
            (channel.interaction_share, "interaction share"),
        ):
            if optional is not None:
                _probability(optional, f"{channel.name} {label}")
        low, high = channel.prehistory_days
        if (
            not isfinite(channel.target_lift)
            or channel.target_lift <= -1
            or not 50 <= channel.stable_auc <= 100
            or not isfinite(channel.affinity_sigma)
            or channel.affinity_sigma < 0
            or not isfinite(channel.response_delay_minutes)
            or channel.response_delay_minutes <= 0
            or not 0 <= low <= high
            or not isfinite(high)
        ):
            raise ValueError(f"{channel.name} has an invalid lift, performance, affinity, delay or prehistory range.")

    def _validate_predictors(self) -> None:
        predictors = {p.id: p for p in self.predictors}
        families = {p.name for p in self.predictor_groups}
        for predictor in self.predictors:
            if predictor.family not in families:
                raise ValueError(f"{predictor.id} has no predictor group: {predictor.family}.")
            if predictor.baseline_eligible:
                if predictor.distribution is None or predictor.missing_probability is None:
                    raise ValueError(f"{predictor.id} needs a distribution and missing probability.")
                _probability(predictor.missing_probability, f"{predictor.id} missingness")
            elif not predictor.exclusion_reason:
                raise ValueError(f"{predictor.id} needs an exclusion reason.")
            if predictor.latent_effect_size is not None and not isfinite(predictor.latent_effect_size):
                raise ValueError(f"{predictor.id} must have a finite latent effect.")
            self._validate_distribution(predictor)
        for configuration in self.configurations:
            _unique(configuration.predictor_ids, f"{configuration.name} predictor")
            if not 0 <= configuration.start_day < DEFAULT_DAYS:
                raise ValueError(f"{configuration.name} has an invalid introduction day.")
            for predictor_id in configuration.predictor_ids:
                if predictor_id not in predictors or not predictors[predictor_id].baseline_eligible:
                    raise ValueError(f"{configuration.name} uses an unknown or excluded predictor: {predictor_id}.")

    @staticmethod
    def _validate_distribution(predictor: Predictor) -> None:
        distribution = predictor.distribution
        if distribution is None:
            return
        weights = distribution.weights
        if not weights or any(not isfinite(w) or w < 0 for w in weights) or not isclose(sum(weights), 1):
            raise ValueError(f"{predictor.id} distribution weights must be finite, non-negative and sum to one.")
        if distribution.kind == "binned_numeric":
            edges = distribution.edges
            if (
                predictor.data_type != "numeric"
                or distribution.values
                or len(edges) != len(weights) + 1
                or any(not isfinite(edge) for edge in edges)
                or any(left >= right for left, right in pairwise(edges))
            ):
                raise ValueError(f"{predictor.id} needs increasing numeric edges matching its weights.")
        elif distribution.kind == "categorical":
            if (
                predictor.data_type != "symbolic"
                or distribution.edges
                or len(distribution.values) != len(weights)
                or len(set(distribution.values)) != len(distribution.values)
            ):
                raise ValueError(f"{predictor.id} needs unique categorical values matching its weights.")
        else:
            raise ValueError(f"{predictor.id} has an unknown distribution kind.")

    def _validate_labels(self) -> None:
        owners: tuple[Channel | Configuration, ...] = (*self.channels, *self.configurations)
        for owner in owners:
            labels = owner.outcome_labels
            if labels is None:
                continue
            every = (*labels.positive, *labels.negative)
            if not labels.positive or any(not isinstance(name, str) or not name.strip() for name in every):
                raise ValueError(f"{owner.name} needs a positive outcome label, and no label can be empty.")
            _unique(every, f"{owner.name} outcome label")
            if exposed := set(labels.positive).intersection(IMPRESSION_OUTCOME.values()):
                raise ValueError(f"{owner.name} uses {min(exposed)} as a positive outcome; it is the exposure itself.")

    def _validate_recorded_outcomes(self) -> None:
        """Check that an outcome never means two things within one channel."""
        configurations = {c.name: c for c in self.configurations}
        channels = {(c.name, c.direction): c for c in self.channels}
        written = positive_outcomes(self)
        for place, name in sorted(
            {((m.channel, m.direction), m.configuration) for a in self.active_actions for m in a.channels}
        ):
            channel = channels[place]
            positive, negative = recorded_outcomes(channel, configurations[name])
            if positive == OPENED_OUTCOME and channel.open_event:
                raise ValueError(f"{channel.name} already records {OPENED_OUTCOME}, so {name} cannot learn from it.")
            if negative in (*written[place], OPENED_OUTCOME, CONVERSION_OUTCOME):
                raise ValueError(
                    f"{name} uses {negative} as a negative outcome; it is a positive one in {channel.name}."
                )

    @staticmethod
    def _validate_action(action: Action) -> None:
        stop = action.stop_day if action.stop_day is not None else DEFAULT_DAYS
        if not 0 <= action.start_day < stop <= DEFAULT_DAYS:
            raise ValueError(f"{action.id} has an invalid lifetime.")
        if not isfinite(action.rate_multiplier) or action.rate_multiplier <= 0:
            raise ValueError(f"{action.id} must have a positive finite rate multiplier.")
        for amount, label in ((action.value, "value"), (action.weight, "weight")):
            if amount is not None and (isinstance(amount, bool) or not isfinite(amount) or amount < 0):
                raise ValueError(f"{action.id} must have a non-negative finite {label}.")
        if action.subject_type is not None and not action.subject_type.strip():
            raise ValueError(f"{action.id} has an empty subject type.")
        _unique(tuple(f"{c.channel}/{c.direction}" for c in action.channels), f"{action.id} channel")
        if action.active and not action.channels:
            raise ValueError(f"{action.id} needs at least one channel.")

    def _validate_actions(self) -> None:
        channels = {(c.name, c.direction): c for c in self.channels}
        configurations = {c.name: c for c in self.configurations}
        treatments = {t.id: t for t in self.treatments}
        exclusive = [c for c in self.configurations if c.exclusive_to]
        claimed: list[str] = []
        for action in self.actions:
            self._validate_action(action)
            for membership in action.channels:
                channel = channels.get((membership.channel, membership.direction))
                if channel is None:
                    raise ValueError(f"{action.id} has an unknown channel or mismatched direction.")
                if membership.configuration not in configurations:
                    raise ValueError(f"{action.id} routes to an unknown configuration.")
                place = (membership.channel, membership.direction, action.issue, action.group)
                reserving = {c.name for c in exclusive if any(scope.matches(*place) for scope in c.exclusive_to)}
                if membership.configuration not in reserving and (
                    reserving or configurations[membership.configuration].exclusive_to
                ):
                    raise ValueError(f"{action.id} violates the exclusive routing of a configuration.")
                if configurations[membership.configuration].multi_channel:
                    raise ValueError(f"{action.id} routes to a multi-channel configuration.")
                if membership.challenger_configuration is not None and (
                    membership.challenger_configuration not in configurations
                    or membership.challenger_configuration == membership.configuration
                    or configurations[membership.challenger_configuration].multi_channel
                ):
                    raise ValueError(f"{action.id} has an invalid challenger route.")
                if not isfinite(membership.volume_weight) or membership.volume_weight <= 0:
                    raise ValueError(f"{action.id} must have a positive finite volume weight.")
                expected = channel.baseline_probability * action.rate_multiplier
                if not isclose(membership.baseline_probability, expected, abs_tol=1e-12):
                    raise ValueError(f"{action.id} baseline does not match the channel and action multiplier.")
                if any(t not in treatments for t in membership.treatment_ids):
                    raise ValueError(f"{action.id} references an unknown treatment.")
                if not membership.treatment_ids:
                    _probability(membership.baseline_probability, f"{action.id}/{membership.channel}")
                    continue
                shares = []
                for treatment_id in membership.treatment_ids:
                    treatment = treatments[treatment_id]
                    if (
                        treatment.action_id != action.id
                        or treatment.channel != membership.channel
                        or treatment.direction != membership.direction
                        or treatment.configuration != membership.configuration
                    ):
                        raise ValueError(f"{treatment_id} does not match its owning action/channel.")
                    _probability(treatment.baseline_probability, treatment_id)
                    _probability(treatment.volume_share, f"{treatment_id} volume share")
                    if not isclose(
                        treatment.baseline_probability,
                        membership.baseline_probability * treatment.rate_multiplier,
                        abs_tol=1e-12,
                    ):
                        raise ValueError(f"{treatment_id} baseline does not match its multipliers.")
                    shares.append(treatment.volume_share)
                    claimed.append(treatment_id)
                if not isclose(sum(shares), 1):
                    raise ValueError(f"{action.id}/{membership.channel} treatment volume shares must sum to one.")
        if set(claimed) != set(treatments) or len(claimed) != len(treatments):
            raise ValueError("Every treatment must be owned by exactly one action/channel.")
        used = {(m.channel, m.direction) for a in self.active_actions for m in a.channels}
        if idle := [f"{name}/{direction}" for name, direction in channels if (name, direction) not in used]:
            raise ValueError(f"No active action is offered in {', '.join(idle)}.")
        self._validate_recorded_outcomes()

    @cached_property
    def active_actions(self) -> tuple[Action, ...]:
        """The actions that are offered, in catalog order."""
        return tuple(a for a in self.actions if a.active)

    @property
    def model_contexts(self) -> tuple[ModelContext, ...]:
        """Enumerate primary, challenger and derived multi-channel action-level models."""
        configurations = {c.name: c for c in self.configurations}
        multi_channel = [c.name for c in self.configurations if c.multi_channel]
        contexts = []
        for action in self.active_actions:
            for membership in action.channels:
                names: list[tuple[str, ModelRole]] = [(membership.configuration, "primary")]
                if membership.challenger_configuration is not None:
                    names.append((membership.challenger_configuration, "challenger"))
                names.extend((name, "multi_channel") for name in multi_channel)
                for name, role in names:
                    configuration = configurations[name]
                    on_treatment = has_treatment_models(configuration) and membership.treatment_ids
                    for treatment_id in membership.treatment_ids if on_treatment else (None,):
                        contexts.append(
                            ModelContext(
                                name,
                                action.id,
                                membership.channel,
                                membership.direction,
                                treatment_id,
                                max(action.start_day, configuration.start_day),
                                action.stop_day,
                                configuration.prehistory and action.start_day == 0,
                                role,
                            ),
                        )
        return tuple(contexts)

    @property
    def manifest(self) -> dict[str, int | dict[str, int]]:
        """Return a fresh catalog manifest, excluding AGB summary model rows."""
        return {
            "issues": len({a.issue for a in self.actions}),
            "groups": len({(a.issue, a.group) for a in self.actions}),
            "actions": len(self.actions),
            "treatments": len(self.treatments),
            "predictors": len(self.predictors),
            "configurations": len(self.configurations),
            "stories": len(self.stories),
            "model_contexts": len(self.model_contexts),
            "contexts_by_configuration": dict(sorted(Counter(c.configuration for c in self.model_contexts).items())),
        }

    def describe(self) -> str:
        """Render the catalog's counts and rationale tables as Markdown."""
        lines = [
            "# Synthetic sample specification",
            "",
            "## Catalog counts",
            "",
            "| Entity | Count |",
            "| --- | ---: |",
        ]
        lines.extend(f"| {name} | {value} |" for name, value in self.manifest.items() if isinstance(value, int))
        for title, records in (
            ("Channels", self.channels),
            ("Configurations", self.configurations),
            ("Predictor groups", self.predictor_groups),
            ("Stories", self.stories),
        ):
            lines.extend(("", f"## {title}", "", "| Name | Rationale | Serves |", "| --- | --- | --- |"))
            lines.extend(f"| {r.name} | {r.rationale} | {', '.join(r.serves)} |" for r in records)
        return "\n".join(lines) + "\n"


DEFAULT_SPEC = SampleSpec()
"""The built-in retail-banking catalog with its stories and cases."""


def simple_spec(
    n_actions: int = 24,
    treatments_per_action: int = 2,
    *,
    channel: str = "Web",
    direction: Direction = "Inbound",
    baseline_probability: float = 0.05,
    daily_responses: int = 50_000,
) -> SampleSpec:
    """Build a validated, story-free flat catalog with spread action base rates.

    Actions are spread linearly across ``0.5x`` to ``1.8x`` of
    ``baseline_probability`` (capped below ``0.95`` so probabilities remain
    valid for high baselines). Useful for controlled simulations and unit
    tests that need a clean catalog without planted demo stories.

    Parameters
    ----------
    n_actions : int, default 24
        Number of actions in the catalog (at least 1).
    treatments_per_action : int, default 2
        Number of treatments per action (at least 1).
    channel : str, default "Web"
        Channel name.
    direction : {"Inbound", "Outbound"}, default "Inbound"
        Interaction direction.
    baseline_probability : float, default 0.05
        Mature channel baseline positive-response probability in ``(0, 1)``.
    daily_responses : int, default 50_000
        Daily opportunity target for the channel.

    Returns
    -------
    SampleSpec
        Validated specification with no planted stories, cases, or lifts.
    """
    if isinstance(n_actions, bool) or not isinstance(n_actions, int) or n_actions < 1:
        raise ValueError("n_actions must be a positive integer.")
    if (
        isinstance(treatments_per_action, bool)
        or not isinstance(treatments_per_action, int)
        or treatments_per_action < 1
    ):
        raise ValueError("treatments_per_action must be a positive integer.")
    if not isfinite(baseline_probability) or not 0 < baseline_probability < 1:
        raise ValueError("baseline_probability must be strictly between 0 and 1.")
    if isinstance(daily_responses, bool) or not isinstance(daily_responses, int) or daily_responses < 1:
        raise ValueError("daily_responses must be a positive integer.")
    if not isinstance(channel, str) or not channel.strip():
        raise ValueError("channel must be a non-empty string.")

    config_name = f"{channel}_Simple_GB"
    spec_channel = Channel(
        name=channel,
        direction=direction,
        baseline_probability=baseline_probability,
        daily_responses=daily_responses,
        window_responses=None,
        rationale="Flat synthetic channel for controlled simulations.",
        serves=("simulation",),
        target_lift=0.5,
        stable_auc=70.0,
    )
    configuration = Configuration(
        name=config_name,
        technique="GradientBoost",
        context_keys=("Issue", "Group", "Name", "Channel", "Direction", "Treatment"),
        predictor_ids=(),
        start_day=0,
        prehistory=False,
        role="standard",
        rationale="Default gradient-boost configuration for flat catalog.",
        serves=("simulation",),
        performance_plateau=70.0,
    )

    max_mult = min(1.8, 0.95 / baseline_probability)
    min_mult = min(0.5, max_mult)

    actions: list[Action] = []
    treatments: list[Treatment] = []
    base_share = 1.0 / treatments_per_action

    for i in range(n_actions):
        action_id = f"Action{i + 1:02d}"
        mult = 1.0 if n_actions == 1 else min_mult + (max_mult - min_mult) * i / (n_actions - 1)
        action_baseline = baseline_probability * mult
        treatment_ids: list[str] = []
        for j in range(treatments_per_action):
            t_id = f"{action_id}_T{j + 1}"
            share = 1.0 - base_share * (treatments_per_action - 1) if j == treatments_per_action - 1 else base_share
            treatments.append(
                Treatment(
                    id=t_id,
                    action_id=action_id,
                    name=f"Treatment{j + 1}",
                    channel=channel,
                    direction=direction,
                    configuration=config_name,
                    rate_multiplier=1.0,
                    volume_share=share,
                    baseline_probability=action_baseline,
                )
            )
            treatment_ids.append(t_id)
        actions.append(
            Action(
                id=action_id,
                issue="Offers",
                group="General",
                name=action_id,
                start_day=0,
                stop_day=None,
                rate_multiplier=mult,
                model_category=None,
                channels=(
                    ActionChannel(
                        channel=channel,
                        direction=direction,
                        configuration=config_name,
                        challenger_configuration=None,
                        baseline_probability=action_baseline,
                        volume_weight=1.0,
                        treatment_ids=tuple(treatment_ids),
                    ),
                ),
                rationale="Flat catalog action.",
                serves=("simulation",),
            )
        )

    return SampleSpec(
        channels=(spec_channel,),
        configurations=(configuration,),
        actions=tuple(actions),
        treatments=tuple(treatments),
        predictors=(),
        predictor_groups=(),
        stories=(),
        cases=(),
        experiments=(),
    )
