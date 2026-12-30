"""Immutable records for the synthetic sample specification, not sample rows."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

Direction = Literal["Inbound", "Outbound"]
Technique = Literal["NaiveBayes", "GradientBoost"]
AttributeValue = str | int | float | bool | tuple[str, ...]
ModelRole = Literal["primary", "challenger", "multi_channel"]


@dataclass(frozen=True)
class Scope:
    """Select a part of the catalog; a field that is ``None`` matches everything."""

    channel: str | None = None
    """Channel name."""
    direction: Direction | None = None
    """Direction of the channel."""
    issue: str | None = None
    """Business issue of the action."""
    group: str | None = None
    """Business group of the action."""

    def matches(self, channel: str, direction: str, issue: str, group: str) -> bool:
        """Return whether an action of this issue and group in this channel is selected."""
        return (
            self.channel in (None, channel)
            and self.direction in (None, direction)
            and self.issue in (None, issue)
            and self.group in (None, group)
        )


@dataclass(frozen=True)
class OutcomeLabels:
    """Name the outcomes that count as a positive and as a negative response."""

    positive: tuple[str, ...]
    """Outcomes of a positive response. The first one is written to the data."""
    negative: tuple[str, ...] = ()
    """Outcomes of a negative response. The first one is written for every
    exposure without a positive response. Empty, or with the outcome of the
    exposure itself (``Impression`` or ``Pending``) among them, no separate
    row is written: the exposure alone is then the negative response."""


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
    rationale: str = ""
    """Reason this channel is in the demo."""
    serves: tuple[str, ...] = ()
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
    outcome_labels: OutcomeLabels | None = None
    """Outcomes recorded in this channel; ``None`` records ``Clicked``
    inbound and ``Accepted`` outbound, without a separate negative row."""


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
    """Optional challenger; each action of a channel can have its own, or none."""
    baseline_probability: float
    """Mature action-level response probability."""
    volume_weight: float
    """Relative weight normalized across active actions."""
    treatment_ids: tuple[str, ...] = ()
    """Explicit treatments for this action/channel. Empty when the action
    is offered without a treatment: its models are then on action level."""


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
    rationale: str = ""
    """Reason for this catalog row."""
    serves: tuple[str, ...] = ()
    """Demonstrations exercised by this action."""
    description: str | None = None
    """What the action offers, in plain text."""
    value: float | None = None
    """Business value of a positive response, used to rank the offers and to
    measure value; ``None`` derives a fixed value from the identifier."""
    weight: float = 1.0
    """Multiplier on the action's generated business lever in the ranking."""
    subject_type: str | None = None
    """Class of the subject this action is offered to, for example an
    account; ``None`` uses the subject type of the specification."""
    active: bool = True
    """Whether the action is offered. An inactive action stays in the
    catalog but gives no models and no interactions."""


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
    description: str | None = None
    """The text of the offer, as a customer reads it."""
    attributes: Mapping[str, AttributeValue] | tuple[tuple[str, AttributeValue], ...] = ()
    """What the treatment is about, for example its theme and tone: one value
    or several strings per attribute. Pass a mapping; it is stored as pairs
    ordered by name, so that the record stays immutable. Attributes describe
    the treatment and are not predictors."""
    placement: str | None = None
    """Place on the page or in the message, for example ``Hero`` or ``Tile``
    (``PlacementType``)."""

    def __post_init__(self) -> None:
        pairs = self.attributes.items() if isinstance(self.attributes, Mapping) else self.attributes
        frozen = {name: tuple(value) if isinstance(value, list) else value for name, value in pairs}
        if len(frozen) != len(self.attributes):
            raise ValueError(f"{self.id} has two values for the same attribute.")
        object.__setattr__(self, "attributes", tuple(sorted(frozen.items(), key=lambda pair: pair[0])))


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
    family: str
    """Name of the :class:`PredictorGroup` the predictor belongs to."""
    data_type: Literal["numeric", "symbolic"]
    """Predictor data type."""
    baseline_eligible: bool
    """Whether general configurations may use this field."""
    exclusion_reason: str | None
    """Why the field is excluded from the general baseline."""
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

    name: str
    """Family identifier. The families ``customer``, ``clickstream``, ``ih``,
    ``param`` and ``external_model`` have their own weight in the generated
    predictor importance; every other name is neutral."""
    rationale: str = ""
    """Why this family is configured."""
    serves: tuple[str, ...] = ()
    """Demonstrations exercised."""
    level: Literal["subject", "interaction"] = "subject"
    """What the predictors describe: the subject, with one value per subject
    in every view, or the single interaction."""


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
    rationale: str = ""
    """Why this configuration exists."""
    serves: tuple[str, ...] = ()
    """Report sections or demonstrations exercised."""
    performance_plateau: float = 62.0
    """Mean AUC at which mature models of this configuration settle."""
    multi_channel: bool = False
    """Whether this configuration has one model per action and channel,
    without a treatment, next to the channel's own configuration."""
    exclusive_to: tuple[Scope, ...] = ()
    """Parts of the catalog reserved for this configuration: it takes no
    other actions, and the actions there take no configuration that has not
    reserved them too. Empty for a general configuration."""
    outcome_labels: OutcomeLabels | None = None
    """Outcomes this configuration learns from; ``None`` uses those of the
    channel. An action records the first positive outcome of its channel that
    its configuration learns from, or else the configuration's own first."""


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
    """Treatment identifier; absent for a model on action level."""
    start_day: int
    """Later of the action and configuration launch."""
    stop_day: int | None
    """Action stop day; snapshots continue with frozen counts."""
    prehistory: bool
    """Whether this particular context has pre-window feedback."""
    role: ModelRole = "primary"
    """Whether the model is the action's own, its challenger, or one of a
    configuration that runs next to every channel."""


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
    rationale: str = ""
    """Why the story is included."""
    serves: tuple[str, ...] = ()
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
