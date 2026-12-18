"""Immutable records for the synthetic sample specification, not sample rows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Direction = Literal["Inbound", "Outbound"]
Technique = Literal["NaiveBayes", "GradientBoost"]
Family = Literal["customer", "account", "clickstream", "ih", "param", "external_model"]


@dataclass(frozen=True)
class Channel:
    """Define one channel's volume, baseline and demonstration purpose.

    A channel is identified by its name and direction, so the same name can
    exist once inbound and once outbound.
    """

    name: str
    """Display name."""
    direction: Direction
    """Interaction direction."""
    baseline_probability: float
    """Mature positive-response probability."""
    daily_responses: int | None
    """Daily opportunity target, absent for a window-total target."""
    window_responses: int | None
    """Total opportunity target for the canonical window, if applicable."""
    rationale: str
    """Reason this channel is in the demo."""
    serves: tuple[str, ...]
    """Report sections or demonstrations exercised."""
    target_lift: float = 0.4
    """Mature model lift over random selection."""
    stable_auc: float = 65.0
    """Mature channel-level model quality on Pega's 50-100 scale."""
    weekend_rate_multiplier: float = 1.0
    """Multiplier on the response probability on Saturdays and Sundays."""
    initial_probability: float | None = None
    """First-day response probability of a channel whose models start
    without history and learn during the window; ``None`` for an
    established channel."""
    low_signal_issues: tuple[str, ...] = ()
    """Issues whose models settle at a weaker performance on this channel."""
    prehistory_days: tuple[float, float] = (90.0, 270.0)
    """Range of days of usual volume a model saw before the window."""
    prediction: str | None = None
    """Prediction Studio prediction name; ``None`` derives the standard
    ``Predict<Direction><Name>Propensity``."""
    nba_arm: bool = True
    """Whether the prediction reports an NBA arm next to Test and Control."""
    interaction_share: float | None = None
    """Fixed share of sampled Interaction History decisions; ``None`` shares
    what the fixed channels leave by volume."""
    second_offer_probability: float = 0.0
    """Probability that a decision shows a second action."""
    affinity_sigma: float = 0.6
    """Spread of a subject's affinity for an action, on the log scale."""
    open_event: bool = False
    """Whether an exposure is opened before it can be accepted."""
    response_delay_minutes: float = 0.7
    """Mean delay between an exposure and its positive response."""


@dataclass(frozen=True)
class ActionChannel:
    """Bind an action to a channel and exactly one primary configuration."""

    channel: str
    """Channel name."""
    direction: Direction
    """Direction for this membership."""
    configuration: str
    """Primary configuration, never an unsafe fallback."""
    challenger_configuration: str | None
    """Optional challenger, shared by every action of the channel."""
    baseline_probability: float
    """Mature action-level response probability."""
    volume_weight: float
    """Relative weight normalized across active actions."""
    treatment_ids: tuple[str, ...]
    """Explicit treatments for this action/channel."""


@dataclass(frozen=True)
class Action:
    """Define a fictional action's taxonomy and canonical lifetime."""

    id: str
    """Stable taxonomy identifier."""
    issue: str
    """Business issue."""
    group: str
    """Business group."""
    name: str
    """Clean action name before export-only naming stories."""
    start_day: int
    """Inclusive canonical launch day."""
    stop_day: int | None
    """Exclusive canonical stop day; None means no stop."""
    rate_multiplier: float
    """Multiplier on each channel's mature baseline."""
    model_category: str | None
    """Native model-category proposal for the specialized route."""
    channels: tuple[ActionChannel, ...]
    """Explicit channel memberships."""
    rationale: str
    """Reason for this catalog row."""
    serves: tuple[str, ...]
    """Demonstrations exercised by this action."""


@dataclass(frozen=True)
class Treatment:
    """Define one action/channel creative and its baseline probability."""

    id: str
    """Stable treatment identifier."""
    action_id: str
    """Owning action identifier."""
    name: str
    """Exported treatment name."""
    channel: str
    """Channel name."""
    direction: Direction
    """Interaction direction."""
    configuration: str
    """Primary configuration."""
    rate_multiplier: float
    """Multiplier on the action/channel response probability."""
    volume_share: float
    """Share within the action/channel; sibling shares total one."""
    baseline_probability: float
    """Literal mature response probability."""


@dataclass(frozen=True)
class Distribution:
    """Describe synthetic numeric bins or categorical values."""

    kind: Literal["binned_numeric", "categorical"]
    """Distribution vocabulary, not an instruction to sample independently."""
    weights: tuple[float, ...]
    """Bin or category probabilities."""
    edges: tuple[float, ...] = ()
    """Numeric interval boundaries."""
    values: tuple[str | bool, ...] = ()
    """Symbolic category values."""


@dataclass(frozen=True)
class Predictor:
    """Define a feature's synthetic distribution and model-input policy."""

    id: str
    """Python/export-facing predictor name."""
    family: Family
    """Predictor family with shared rationale and latent drivers."""
    data_type: Literal["numeric", "symbolic"]
    """Predictor data type."""
    baseline_eligible: bool
    """Whether general configurations may use this field."""
    exclusion_reason: str | None
    """Why the field is excluded from the general baseline."""
    loan_allowed: bool
    """Membership in the stricter neutral Web Loans allowlist."""
    distribution: Distribution | None
    """Synthetic marginal shape; correlations are modeled separately."""
    missing_probability: float | None
    """Probability of a missing value."""
    signal_role: str
    """Shared latent driver role."""
    correlation_family: str
    """Driver family shared by related windows or financial attributes."""
    latent_effect_size: float | None
    """Log-odds effect per standardized driver, not observed importance."""


@dataclass(frozen=True)
class PredictorGroup:
    """Explain a predictor family's contribution to the demo."""

    name: Family
    """Family identifier."""
    rationale: str
    """Why this family is configured."""
    serves: tuple[str, ...]
    """Demonstrations exercised."""


@dataclass(frozen=True)
class Configuration:
    """Define model technique, configured inputs and lifecycle."""

    name: str
    """Configuration name."""
    technique: Technique
    """Adaptive modeling technique."""
    context_keys: tuple[str, ...]
    """Context dimensions of a model."""
    predictor_ids: tuple[str, ...]
    """Complete configured feature set."""
    start_day: int
    """Inclusive canonical introduction day."""
    prehistory: bool
    """Whether day-zero actions may have pre-window feedback."""
    role: str
    """Standard, specialized or champion/challenger purpose."""
    rationale: str
    """Why this configuration exists."""
    serves: tuple[str, ...]
    """Report sections or demonstrations exercised."""
    performance_plateau: float = 62.0
    """Mean AUC at which mature models of this configuration settle."""
    multi_channel: bool = False
    """Whether this configuration has one model per action and channel,
    without a treatment, next to the channel's own configuration."""
    exclusive_to: tuple[str, Direction, str, str] | None = None
    """Channel, direction, issue and group whose actions must route to
    this configuration and no other; ``None`` for a general configuration."""


@dataclass(frozen=True)
class ModelContext:
    """Identify an action-level model before export-only perturbations."""

    configuration: str
    """Configuration name."""
    action_id: str
    """Clean action identifier."""
    channel: str
    """Channel of the opportunity stream."""
    direction: Direction
    """Direction of the opportunity stream."""
    treatment_id: str | None
    """Treatment identifier; absent for Omni contexts."""
    start_day: int
    """Later of the action and configuration launch."""
    stop_day: int | None
    """Action stop day; snapshots continue with frozen counts."""
    prehistory: bool
    """Whether this particular context has pre-window feedback."""


CaseKind = Literal["stuck", "weak", "overfit", "showcase", "hidden_name", "hidden_group", "empty_group"]


@dataclass(frozen=True)
class ModelCase:
    """Plant a standing defect on the models of one action in one channel.

    ``stuck``, ``weak`` and ``overfit`` fix the model performance at chance,
    just above chance or implausibly high. ``hidden_name``, ``hidden_group``
    and ``empty_group`` are export-only naming defects. ``showcase`` marks
    the healthy model used by the default Model Report.
    """

    kind: CaseKind
    """Defect to plant."""
    action_id: str
    """Action whose models are affected."""
    channel: str
    """Channel name."""
    direction: Direction
    """Interaction direction."""
    treatment_ids: tuple[str, ...] | None = None
    """Treatments whose models are affected; ``None`` means every model of
    the action in the channel, including multi-channel models."""
    configuration: str | None = None
    """Restrict the case to one configuration; ``None`` means all."""

    def applies_to(self, context: ModelContext) -> bool:
        """Return whether a model context is one this case plants its defect on."""
        return (
            context.action_id == self.action_id
            and context.channel == self.channel
            and context.direction == self.direction
            and (self.treatment_ids is None or context.treatment_id in self.treatment_ids)
            and (self.configuration is None or context.configuration == self.configuration)
        )


@dataclass(frozen=True)
class SeededCases:
    """Draw mature models per seed for the model quality defects."""

    stuck: int
    """Number of models without active predictors at chance performance."""
    weak: int
    """Number of models just above chance."""
    overfit: int
    """Number of low-volume models with an implausibly high performance."""
    channels: tuple[str, ...]
    """Names of the channels whose mature models are eligible."""


@dataclass(frozen=True)
class Story:
    """Define one timed effect on the canonical opportunity stream.

    A channel story changes the response probability (with the lift and
    performance dip of a feed-quality problem), withholds negative feedback,
    or changes the volume. With ``action_id`` it changes the volume and the
    response probability of that one action instead.
    """

    name: str
    """Stable story identifier."""
    channel: str
    """Affected channel."""
    technique: Technique
    """Affected model technique."""
    start_day: int
    """Inclusive canonical start day."""
    duration_days: int
    """Duration of the event before recovery."""
    recovery_days: int
    """Duration of recovery or delayed negative-feedback catch-up."""
    ctr_multiplier: float
    """Multiplier on underlying response probability during the event."""
    positive_only: bool
    """Whether negative outcomes are delayed while positives continue."""
    rationale: str
    """Why the story is included."""
    serves: tuple[str, ...]
    """Report sections or demonstrations exercised."""
    direction: Direction | None = None
    """Direction of the affected channel; ``None`` affects the channel name
    in every direction it exists."""
    volume_multiplier: float = 1.0
    """Multiplier on the opportunity volume during the event: an outage
    below one, a surge above. It returns to one over the recovery."""
    action_id: str | None = None
    """Restrict the story to one action in the channel: its volume and
    response probability change while every other action stays as it is.
    ``None`` affects the whole channel."""


@dataclass(frozen=True)
class ExperimentLift:
    """Plant the outcome of one Impact Analyzer experiment.

    Without it the lift of an experiment comes out of the simulation: the
    control group ranks the same offers by its own rule. With it the
    responses of the control group are steered so that, on average, the
    test group beats the control group by the lifts given here. The
    interactions stay ordinary rows, so every view of them still agrees.
    """

    control_group: str
    """Experiment to steer: ``NBAPrioritization``, ``PropensityPriority``,
    ``LeverPriority``, ``EngagementPolicy`` or ``ModelControl``."""
    engagement_lift: float
    """Wanted lift in accept rate of the test group over the control group
    (``0.25`` is 25% better, ``-0.1`` is 10% worse)."""
    value_lift: float
    """Wanted lift in value per impression of the test group over the control group."""
    channel: str | None = None
    """Channel the lifts hold for; ``None`` is every channel without its own entry."""
    direction: Direction | None = None
    """Direction of that channel; ``None`` is every direction of the channel."""


@dataclass(frozen=True)
class Preference:
    """Plant a preference of some subjects for some offers.

    Without preferences the chance that an offer is accepted does not depend
    on who the subject is. A preference says: subjects with this attribute
    accept offers of this part of the taxonomy more (or less) often. All
    preferences that match one subject and one offer add up. The average
    accept rate of an action stays about where it is, so a model, not a
    report on totals, is what finds the pattern.
    """

    predictor: str
    """Subject attribute the preference reads: the identifier of a customer,
    account or external-model predictor of the specification."""
    effect: float
    """Natural logarithm of the factor on the accept rate for matching subjects
    and offers (``0.7`` about doubles it, ``-0.7`` about halves it)."""
    below: float | None = None
    """Matches subjects whose numeric value is below this."""
    above: float | None = None
    """Matches subjects whose numeric value is at least this."""
    equals: str | bool | None = None
    """Matches subjects whose symbolic value equals this."""
    issue: str | None = None
    """Issue of the offers the preference holds for; ``None`` is every issue."""
    group: str | None = None
    """Group of those offers; ``None`` is every group."""
    action: str | None = None
    """Name of the action; ``None`` is every action."""
    action_contains: str | None = None
    """Text the action name contains, case ignored; ``None`` is every action."""
    channel: str | None = None
    """Channel of those offers; ``None`` is every channel."""
    treatment_contains: str | None = None
    """Text the treatment name contains, case ignored; ``None`` is every treatment."""
    phrase: str | None = None
    """Words that the generated descriptions of matching offers carry, such as
    ``"for students"``; ``None`` adds nothing."""


@dataclass(frozen=True)
class PolicyRule:
    """Plant an engagement policy that reads a subject attribute.

    Without policy rules every engagement policy passes or blocks an action
    for a subject by chance. A policy rule says: subjects with this attribute
    do not get the actions of this part of the taxonomy. For those actions
    the rule decides the policy; chance no longer does. Rules on the same
    policy add up: one that matches is enough to block.
    """

    predictor: str
    """Subject attribute the rule reads: the identifier of a customer, account
    or external-model predictor of the specification."""
    policy: Literal["eligibility", "applicability", "suitability"] = "eligibility"
    """Engagement policy that blocks the action."""
    below: float | None = None
    """Blocks subjects whose numeric value is below this."""
    above: float | None = None
    """Blocks subjects whose numeric value is at least this."""
    equals: str | bool | None = None
    """Blocks subjects whose symbolic value equals this."""
    issue: str | None = None
    """Issue of the actions the rule holds for; ``None`` is every issue."""
    group: str | None = None
    """Group of those actions; ``None`` is every group."""
    action: str | None = None
    """Name of the action; ``None`` is every action."""
