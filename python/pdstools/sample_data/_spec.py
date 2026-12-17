"""Validated, immutable specification of the synthetic retail-banking catalog."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from math import isclose, isfinite

from ._actions import ACTIONS
from ._calendar import DEFAULT_DAYS
from ._configurations import CONFIGURATIONS
from ._predictors import PREDICTORS
from ._stories import CASES, STORIES
from ._treatments import TREATMENTS
from .schema import (
    Action,
    Channel,
    Configuration,
    ContactPolicy,
    EngagementPolicy,
    ModelCase,
    ModelContext,
    Predictor,
    PredictorGroup,
    SeededCases,
    Story,
    Treatment,
)

CRITERIA = ("Eligibility", "Applicability", "Suitability")
"""Criteria of an engagement policy, in the order the product evaluates them."""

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
    ),
    PredictorGroup(
        "ih",
        "Channel-specific historical response summaries and recency drivers.",
        ("predictor_importance", "champion_challenger", "specialized_models"),
    ),
    PredictorGroup(
        "param",
        "Synthetic creative and placement attributes, shared across modeling techniques.",
        ("predictor_importance", "symbolic_binning", "specialized_models"),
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


def covered(policies: tuple[ContactPolicy, ...], action: Action, channel: str) -> bool:
    """Whether one of the contact policies covers the action on the channel."""
    return any(
        policy.channel in (None, channel)
        and (policy.issue is None or (policy.issue, policy.group) == (action.issue, action.group))
        and policy.action in (None, action.name)
        for policy in policies
    )


@dataclass(frozen=True)
class SampleSpec:
    """Keep the approved catalog and its policy constraints together.

    All nested records contain tuples rather than mutable dictionaries or lists.
    Constructing a modified specification validates cross-references immediately.
    Generated samples and private source-document metadata are not stored here.

    Every field defaults to the built-in retail-banking catalog. A caller
    with their own catalog passes every field; ``stories=()`` and
    ``cases=()`` give a control world in which nothing is planted.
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
    action_context: str = "Customer"
    """Name of the context the actions are offered in (``ActionContext``)."""
    engagement_policies: tuple[EngagementPolicy, ...] | None = None
    """Engagement policies of the application.

    ``None`` by default: every action, every group and the top level then
    have all three criteria. When given, an offer drops on a criterion only where a policy
    has it, so that the decision funnel names no policy the application
    does not have, and a decision in which no action passes its policies
    has no offer: it is in the decision funnel and not in the Interaction
    History.
    """

    contact_policies: tuple[ContactPolicy, ...] | None = None
    """Contact policies of the application.

    ``None`` by default: the contact policies can then hold back every
    action on every channel. When given, only an action that a policy
    covers is held back, on the channel of that policy. A subject for whom
    every action of a decision is held back then has no offer in that
    decision, also on a channel with one action.
    """

    def suppressible(self, action: Action, channel: str) -> bool:
        """Whether a contact policy can hold the action back on the channel."""
        return self.contact_policies is None or covered(self.contact_policies, action, channel)

    def policy_criteria(
        self, issue: str | None = None, group: str | None = None, action: str | None = None
    ) -> frozenset[str]:
        """Criteria of the engagement policy of an action, of a group, or of all groups without arguments."""
        if self.engagement_policies is None:
            return frozenset(CRITERIA)
        return frozenset(
            criterion
            for policy in self.engagement_policies
            if (policy.issue, policy.group, policy.action) == (issue, group, action)
            for criterion in policy.criteria
        )

    def _check_held_back(self) -> None:
        """Every action needs a policy that can hold it back, where the contact policies are named."""
        by_id = {a.id: a for a in self.actions}
        for story in self.stories:
            if story.action_id is not None and not self.suppressible(by_id[story.action_id], story.channel):
                raise ValueError(
                    f"The story {story.name} holds the action {story.action_id} back on {story.channel}, "
                    "which needs a contact policy on that action and channel."
                )
        for action in self.actions:
            if (
                self.policy_criteria(action.issue, action.group, action.name)
                or self.policy_criteria(action.issue, action.group)
                or self.policy_criteria()
            ):
                continue
            for channel in dict.fromkeys(m.channel for m in action.channels):
                if not self.suppressible(action, channel):
                    raise ValueError(
                        f"The action {action.name} has no engagement policy and no contact policy on {channel}: "
                        "nothing says why it is not offered."
                    )

    def __post_init__(self) -> None:
        for label, value in (
            ("application", self.application),
            ("application version", self.application_version),
            ("subject type", self.subject_type),
            ("action context", self.action_context),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"The {label} must be a non-empty string.")
        if any(not isinstance(value, str) or not value.strip() for value in self.subject_ids):
            raise ValueError("Every subject identifier must be a non-empty string.")
        _unique(self.subject_ids, "Subject")
        groups = {(a.issue, a.group) for a in self.actions}
        names = {(a.issue, a.group, a.name) for a in self.actions}
        for policy in self.engagement_policies or ():
            if any(criterion not in CRITERIA for criterion in policy.criteria):
                raise ValueError(f"An engagement policy has the criteria {', '.join(CRITERIA)} only.")
            if (policy.issue is None) != (policy.group is None):
                raise ValueError("An engagement policy names an issue and a group, or neither.")
            if policy.issue is not None and (policy.issue, policy.group) not in groups:
                raise ValueError(f"The engagement policy of {policy.issue}/{policy.group} has no actions.")
            if policy.action is not None and (policy.issue, policy.group, policy.action) not in names:
                raise ValueError(f"The engagement policy of the action {policy.action} has no such action.")
        _unique(tuple(f"{p.issue}/{p.group}/{p.action}" for p in self.engagement_policies or ()), "Engagement policy")
        channel_names = {c.name for c in self.channels}
        for contact in self.contact_policies or ():
            if contact.channel is not None and contact.channel not in channel_names:
                raise ValueError(f"The contact policy on the channel {contact.channel} has no such channel.")
            if (contact.issue is None) != (contact.group is None):
                raise ValueError("A contact policy names an issue and a group, or neither.")
            if contact.issue is not None and (contact.issue, contact.group) not in groups:
                raise ValueError(f"The contact policy of {contact.issue}/{contact.group} has no actions.")
            if contact.action is not None and (contact.issue, contact.group, contact.action) not in names:
                raise ValueError(f"The contact policy of the action {contact.action} has no such action.")
        _unique(
            tuple(f"{p.channel}/{p.issue}/{p.group}/{p.action}" for p in self.contact_policies or ()),
            "Contact policy",
        )
        _unique(tuple(f"{c.name}/{c.direction}" for c in self.channels), "Channel")
        _unique(tuple(c.name for c in self.configurations), "Configuration")
        _unique(tuple(a.id for a in self.actions), "Action")
        _unique(tuple(t.id for t in self.treatments), "Treatment")
        _unique(tuple(p.id for p in self.predictors), "Predictor")
        _unique(tuple(p.name for p in self.predictor_groups), "Predictor group")
        _unique(tuple(s.name for s in self.stories), "Story")
        for records in (self.channels, self.configurations, self.actions, self.predictor_groups, self.stories):
            for record in records:
                if not record.rationale.strip() or not record.serves or any(not tag.strip() for tag in record.serves):
                    raise ValueError(f"{record.name} must have a rationale and non-empty serves tags.")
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
        self._validate_actions()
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
                    for a in self.actions
                    for m in a.channels
                )
            ):
                raise ValueError(f"{story.name} needs an action of its channel and cannot be positive-only.")
        if self.contact_policies is not None:
            self._check_held_back()
        self._validate_cases()

    def _validate_cases(self) -> None:
        channels = {c.name for c in self.channels}
        contexts = self.model_contexts
        for case in self.cases:
            if isinstance(case, SeededCases):
                if min(case.stuck, case.weak, case.overfit) < 0 or not set(case.channels) <= channels:
                    raise ValueError("Seeded cases need non-negative counts and known channels.")
            elif not any(case.applies_to(context) for context in contexts):
                raise ValueError(f"The {case.kind} case on {case.action_id} matches no model of the specification.")

    def challenger(self, channel: str, direction: str) -> Configuration | None:
        """Return the challenger configuration of a channel, if it has one."""
        names = {
            m.challenger_configuration
            for a in self.actions
            for m in a.channels
            if (m.channel, m.direction) == (channel, direction)
        }
        name = next(iter(names - {None}), None)
        return next((c for c in self.configurations if c.name == name), None)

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
                raise ValueError(f"{predictor.id} has no predictor-group rationale.")
            if predictor.baseline_eligible:
                if predictor.distribution is None or predictor.missing_probability is None:
                    raise ValueError(f"{predictor.id} needs a distribution and missing probability.")
                _probability(predictor.missing_probability, f"{predictor.id} missingness")
            elif not predictor.exclusion_reason:
                raise ValueError(f"{predictor.id} needs an exclusion reason.")
            if predictor.loan_allowed and not predictor.baseline_eligible:
                raise ValueError(f"{predictor.id} cannot be allowed for Loans but excluded from the baseline.")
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
                if configuration.role == "single-group specialization" and not predictors[predictor_id].loan_allowed:
                    raise ValueError(f"{configuration.name} violates the Loans allowlist: {predictor_id}.")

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

    def _validate_actions(self) -> None:
        channels = {(c.name, c.direction): c for c in self.channels}
        configurations = {c.name: c for c in self.configurations}
        treatments = {t.id: t for t in self.treatments}
        exclusive = {c.exclusive_to: c.name for c in self.configurations if c.exclusive_to is not None}
        challengers: dict[tuple[str, str], set[str | None]] = {}
        claimed: list[str] = []
        for action in self.actions:
            stop = action.stop_day if action.stop_day is not None else DEFAULT_DAYS
            if not 0 <= action.start_day < stop <= DEFAULT_DAYS:
                raise ValueError(f"{action.id} has an invalid lifetime.")
            if not isfinite(action.rate_multiplier) or action.rate_multiplier <= 0:
                raise ValueError(f"{action.id} must have a positive finite rate multiplier.")
            _unique(tuple(f"{c.channel}/{c.direction}" for c in action.channels), f"{action.id} channel")
            if not action.channels:
                raise ValueError(f"{action.id} needs at least one channel.")
            for membership in action.channels:
                channel = channels.get((membership.channel, membership.direction))
                if channel is None:
                    raise ValueError(f"{action.id} has an unknown channel or mismatched direction.")
                if membership.configuration not in configurations:
                    raise ValueError(f"{action.id} routes to an unknown configuration.")
                scope = (membership.channel, membership.direction, action.issue, action.group)
                reserved = exclusive.get(scope)
                if membership.configuration != (reserved or membership.configuration) or (
                    configurations[membership.configuration].exclusive_to not in (None, scope)
                ):
                    raise ValueError(f"{action.id} violates the exclusive routing of a configuration.")
                if configurations[membership.configuration].multi_channel:
                    raise ValueError(f"{action.id} routes to a multi-channel configuration.")
                challengers.setdefault((membership.channel, membership.direction), set()).add(
                    membership.challenger_configuration
                )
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
                if not membership.treatment_ids or any(t not in treatments for t in membership.treatment_ids):
                    raise ValueError(f"{action.id} references an empty or unknown treatment set.")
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
        if any(len(names) > 1 for names in challengers.values()):
            raise ValueError("Every action of a channel must share the channel's challenger route.")

    @property
    def model_contexts(self) -> tuple[ModelContext, ...]:
        """Enumerate primary, challenger and derived multi-channel action-level models."""
        configurations = {c.name: c for c in self.configurations}
        multi_channel = [c.name for c in self.configurations if c.multi_channel]
        contexts = []
        for action in self.actions:
            for membership in action.channels:
                names = [membership.configuration]
                if membership.challenger_configuration is not None:
                    names.append(membership.challenger_configuration)
                names.extend(multi_channel)
                for name in names:
                    configuration = configurations[name]
                    treatment_ids = (None,) if configuration.multi_channel else membership.treatment_ids
                    for treatment_id in treatment_ids:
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
