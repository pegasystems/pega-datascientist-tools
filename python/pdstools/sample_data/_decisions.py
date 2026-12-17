"""Decision Analyzer view of the shared sample world.

The Interaction History view records what a decision showed. This view
records the same decisions in the Explainability Extract v2 shape: one row
for every action of the channel at the stage where it left the decision
funnel, and ``OUTPUT`` rows for the offers shown. The ``OUTPUT`` rows of a
decision are exactly its exposures in the Interaction History, so the two
views can be joined on ``pxInteractionID``.
"""

from __future__ import annotations

from bisect import bisect
from itertools import accumulate
from typing import TYPE_CHECKING

import polars as pl

from ._adm import APPLIES_TO_CLASS
from ._ih import arbitration_pool, channel_catalog, priority, simulate_decisions, stable_bucket, strict_policies
from ._random import entity_rng
from ._spec import CRITERIA

if TYPE_CHECKING:
    from ._ih import Decision, _Candidate, _Offer
    from ._spec import SampleSpec
    from ._world import SampleWorld
    from .schema import Action, Direction

DEFAULT_DECISIONS = 5_000
"""Number of decisions the funnel is written for by default."""
ACTION_CONTEXT = "Customer"
"""Engagement context a sample decision is made in, unless the specification names another."""

_OUTPUT = "Output"
_AVAILABILITY = "ActionAvailability"
_SUPPRESSION = "ContactPoliciesActionSuppressions"
_ACTION_LIMITS = "ContactPoliciesActionLimits"
_LOSER_STAGE = {"Inbound": "TreatmentPlacements", "Outbound": "ContactPoliciesChannelLimits"}
_POLICIES = ("Eligibility", "Applicability", "Suitability")

STAGES: dict[str, tuple[str, int]] = {
    _AVAILABILITY: ("AvailableActions", 1),
    **{f"AllActions{p}": ("EngagementPolicies", 700 + 100 * i) for i, p in enumerate(_POLICIES)},
    **{f"AllIssuesGroups{p}": ("EngagementPolicies", 1100 + 100 * i) for i, p in enumerate(_POLICIES)},
    **{f"IssueGroup{p}": ("EngagementPolicies", 1500 + 100 * i) for i, p in enumerate(_POLICIES)},
    _SUPPRESSION: ("JourneysContactPolicies", 2200),
    _ACTION_LIMITS: ("FinalActionsProcessing", 4600),
    "TreatmentPlacements": ("FinalActionsProcessing", 4900),
    "ContactPoliciesChannelLimits": ("FinalActionsProcessing", 5500),
    _OUTPUT: (_OUTPUT, 10000),
}
"""Stage group and order of every stage the view writes, as the Next-Best-Action
strategy framework numbers them."""

_FIXED_COMPONENTS = {
    _AVAILABILITY: ("Is Active", "Filter", "FilterForRelevantChannels"),
    _SUPPRESSION: ("Constraints", "External Substrategy", "NBAStrategyFramework"),
    _ACTION_LIMITS: ("Actions Within Limits", "Data Join", "ApplyFinalActionLimits"),
    "TreatmentPlacements": ("Select Treatments", "Data Join", "TreatmentPlacements"),
    "ContactPoliciesChannelLimits": ("Apply Contact Policy", "Filter", "ContactPolicyLimits"),
    _OUTPUT: ("Results", "Result", "FinalActionLimitsAndBundling"),
}
# Where an active action that is no candidate for the subject leaves the funnel,
# with the share of each reason before the action's own leaning is applied.
_BACKGROUND = (
    ("AllIssuesGroupsEligibility", 0.10),
    ("AllIssuesGroupsSuitability", 0.05),
    ("AllActionsEligibility", 0.30),
    ("AllActionsApplicability", 0.25),
    ("AllActionsSuitability", 0.10),
    (_SUPPRESSION, 0.20),
)
# The same for the criteria of the action's own engagement policy, where the
# specification names the policies.
_OWN_BACKGROUND = (
    ("IssueGroupEligibility", 0.30),
    ("IssueGroupApplicability", 0.25),
    ("IssueGroupSuitability", 0.10),
)
_LEANING = 3.0
_SIBLING_SCORE = (0.4, 0.98)

_SCHEMA = pl.Schema(
    {
        "pxInteractionID": pl.Utf8(),
        "pxDecisionTime": pl.Datetime("us"),
        "pxRecordType": pl.Utf8(),
        "pxConfigurationName": pl.Utf8(),
        "pxGOSClass": pl.Utf8(),
        "pxGOSName": pl.Utf8(),
        "pxGOSRevision": pl.Utf8(),
        "pxStrategyClass": pl.Utf8(),
        "pxStrategyName": pl.Utf8(),
        "pxComponentName": pl.Utf8(),
        "pxComponentType": pl.Utf8(),
        "Stage_pyStageGroup": pl.Utf8(),
        "Stage_pyName": pl.Utf8(),
        "Stage_pyOrder": pl.Int32(),
        "Primary_pySubjectID": pl.Utf8(),
        "Primary_pySubjectType": pl.Utf8(),
        "Primary_ContainerPayload_ContainerName": pl.Utf8(),
        "Primary_ContainerPayload_Channel": pl.Utf8(),
        "Primary_ContainerPayload_Direction": pl.Utf8(),
        "pyApplication": pl.Utf8(),
        "pyApplicationVersion": pl.Utf8(),
        "ActionContext": pl.Utf8(),
        "pyIssue": pl.Utf8(),
        "pyGroup": pl.Utf8(),
        "pyName": pl.Utf8(),
        "pyTreatment": pl.Utf8(),
        "PlacementType": pl.Utf8(),
        "pyModelPropensity": pl.Float64(),
        "FinalPropensity": pl.Float64(),
        "Value": pl.Float64(),
        "ContextWeight": pl.Float64(),
        "Weight": pl.Float64(),
        "Priority": pl.Float64(),
    },
)
_ROW = (
    "pxInteractionID",
    "pyIssue",
    "pyGroup",
    "pyName",
    "pyTreatment",
    "Stage_pyName",
    "pxComponentName",
    "pxComponentType",
    "pxStrategyName",
    "pyModelPropensity",
    "FinalPropensity",
    "Value",
    "ContextWeight",
    "Weight",
    "Priority",
)
_DECISION = (
    "pxInteractionID",
    "pxDecisionTime",
    "Primary_pySubjectID",
    "Primary_ContainerPayload_Channel",
    "Primary_ContainerPayload_Direction",
)


def _component(stage: str, issue: str, group: str, context: str = ACTION_CONTEXT) -> tuple[str, str, str]:
    """Component name, component type and strategy name that filter at a stage."""
    if stage in _FIXED_COMPONENTS:
        return _FIXED_COMPONENTS[stage]
    letter = next(p for p in _POLICIES if stage.endswith(p))[0]
    if stage.startswith("AllIssuesGroups"):
        scope, suffix, strategy = "AllIssues_AllGroups", context, context
    elif stage.startswith("AllActions"):
        scope, suffix, strategy = f"{issue}_{group}", "All", "AllActions"
    else:
        scope, suffix, strategy = f"{issue}_{group}", context, context
    return f"NBA_{scope}_{letter}_{suffix}", "Proposition Filter", f"NBA_{scope}_{strategy}"


def _background_stages(spec: SampleSpec, action: Action, channel: str) -> tuple[tuple[str, ...], tuple[float, ...]]:
    """Reasons an action is no candidate on a channel, leaning towards one reason per action.

    Only the criteria that a policy of the action has are a reason, and the
    contact policies only where one covers the action on the channel.
    """
    leaning = stable_bucket("funnel:", action.id, len(_BACKGROUND))
    own, shared = spec.policy_criteria(action.issue, action.group), spec.policy_criteria()
    weights = {
        stage: weight * (_LEANING if i == leaning else 1.0)
        for i, (stage, weight) in enumerate(_BACKGROUND)
        if (stage == _SUPPRESSION and spec.suppressible(action, channel))
        or stage.removeprefix("AllActions") in own
        or stage.removeprefix("AllIssuesGroups") in shared
    }
    if spec.engagement_policies is not None:
        named = spec.policy_criteria(action.issue, action.group, action.name)
        weights |= {stage: weight for stage, weight in _OWN_BACKGROUND if stage.removeprefix("IssueGroup") in named}
    total = sum(weights.values())
    return tuple(weights), tuple(accumulate(w / total for w in weights.values()))


def _policy_stage(spec: SampleSpec, offer: _Offer) -> str:
    """Stage of the first criterion the offer fails, at the level that has it."""
    failed = (not offer.eligible, not offer.applicable, True)
    criterion = next(name for name, fails in zip(CRITERIA, failed, strict=True) if fails)
    action = offer.candidate.action
    if criterion in spec.policy_criteria(action.issue, action.group, action.name):
        return f"IssueGroup{criterion}"
    shared = criterion in spec.policy_criteria(action.issue, action.group)
    return f"AllActions{criterion}" if shared else f"AllIssuesGroups{criterion}"


class _Funnel:
    """Rows of the decision funnel, written decision by decision."""

    def __init__(self, world: SampleWorld) -> None:
        self.world = world
        self.rows: list[tuple] = []
        self.decisions: list[tuple] = []
        self._components: dict[tuple[str, str, str], tuple[str, str, str]] = {}
        self._background = {
            (a.id, channel): _background_stages(world.spec, a, channel)
            for a in world.spec.actions
            for channel in dict.fromkeys(m.channel for m in a.channels)
        }
        self._strict = strict_policies(world)
        self._storied = {s.action_id for s in world.spec.stories if s.action_id is not None}

    def _add(
        self,
        decision: Decision,
        candidate: _Candidate,
        stage: str,
        treatment: str | None = None,
        scores: tuple[float | None, ...] = (None,) * 6,
    ) -> None:
        action = candidate.action
        key = (stage, action.issue, action.group)
        component = self._components.get(key)
        if component is None:
            component = self._components[key] = _component(*key, self.world.spec.action_context)
        self.rows.append(
            (decision.interaction_id, action.issue, action.group, action.name, treatment, stage, *component, *scores)
        )

    def _scores(self, decision: Decision, offer: _Offer, factor: float = 1.0) -> tuple[float | None, ...]:
        candidate = offer.candidate
        final = offer.random_score if decision.group == "ModelControl_1" else offer.score
        return (
            offer.score * factor,
            final * factor,
            candidate.value,
            candidate.context,
            candidate.lever,
            priority(decision.group, offer) * factor,
        )

    def add(self, decision: Decision) -> None:
        """Write the funnel of one decision."""
        channel = decision.channel
        key: tuple[str, Direction] = (channel.name, channel.direction)
        self.decisions.append(
            (decision.interaction_id, decision.when, decision.subject_id, channel.name, channel.direction)
        )
        rng = entity_rng(self.world.seed, "decisions", decision.interaction_id)
        offers = {o.candidate.action.id: o for o in decision.offers}
        shown = {id(e.offer) for e in decision.exposures}
        pool = {id(o) for o in arbitration_pool(decision.group, decision.offers, self._strict)}
        for candidate, start, stop in channel_catalog(self.world)[key]:
            action_id = candidate.action.id
            offer = offers.get(action_id)
            if not start <= decision.day < stop:
                self._add(decision, candidate, _AVAILABILITY)
            elif offer is None:
                self._add(decision, candidate, self._background_stage(action_id, key, decision.day, rng.random()))
            elif id(offer) in shown:
                self._add(decision, candidate, _OUTPUT, offer.treatment.name, self._scores(decision, offer))
                for treatment in candidate.treatments:
                    if treatment is not offer.treatment:
                        scores = self._scores(decision, offer, rng.uniform(*_SIBLING_SCORE))
                        self._add(decision, candidate, _ACTION_LIMITS, treatment.name, scores)
            elif offer.held_back and offer.passes:
                self._add(decision, candidate, _SUPPRESSION)
            elif id(offer) in pool:
                stage = _LOSER_STAGE[channel.direction]
                self._add(decision, candidate, stage, offer.treatment.name, self._scores(decision, offer))
            else:
                self._add(decision, candidate, _policy_stage(self.world.spec, offer))

    def _background_stage(self, action_id: str, key: tuple[str, Direction], day: int, draw: float) -> str:
        if action_id in self._storied:
            effects = self.world.action_effects(action_id, *key)
            held_back = 0.0 if effects is None else 1.0 - effects[day][0]
            if draw < held_back:
                return _SUPPRESSION
            # The draw is uniform on what is left, so the other reasons keep their shares.
            draw = (draw - max(held_back, 0.0)) / (1.0 - max(held_back, 0.0))
        stages, cumulative = self._background[action_id, key[0]]
        return stages[min(bisect(cumulative, draw), len(stages) - 1)]

    def frame(self) -> pl.LazyFrame:
        """Return the rows written so far with the constant and stage columns added."""
        spec = self.world.spec
        columns = list(zip(*self.rows, strict=True)) if self.rows else [() for _ in _ROW]
        rows = pl.DataFrame(
            dict(zip(_ROW, columns, strict=True)),
            schema={name: _SCHEMA[name] for name in _ROW},
        )
        decision_columns = list(zip(*self.decisions, strict=True)) if self.decisions else [() for _ in _DECISION]
        decisions = pl.DataFrame(
            dict(zip(_DECISION, decision_columns, strict=True)),
            schema={name: _SCHEMA[name] for name in _DECISION},
        )
        stages = pl.DataFrame(
            [(name, group, order) for name, (group, order) in STAGES.items()],
            schema={
                "Stage_pyName": pl.Utf8(),
                "Stage_pyStageGroup": pl.Utf8(),
                "Stage_pyOrder": pl.Int32(),
            },
            orient="row",
        )
        return (
            rows.lazy()
            .join(decisions.lazy(), on="pxInteractionID", how="left")
            .join(stages.lazy(), on="Stage_pyName", how="left")
            .with_columns(
                pxRecordType=pl.when(pl.col("Stage_pyName") == _OUTPUT)
                .then(pl.lit("OUTPUT"))
                .otherwise(pl.lit("FILTERED_OUT")),
                pxConfigurationName=pl.lit("ExplainabilityExtract"),
                pxGOSClass=pl.lit(APPLIES_TO_CLASS),
                pxGOSName=pl.lit("GOS_NBA_TopLevel"),
                pxGOSRevision=pl.lit("1"),
                pxStrategyClass=pl.lit(APPLIES_TO_CLASS),
                Primary_pySubjectType=pl.lit(spec.subject_type),
                Primary_ContainerPayload_ContainerName=pl.lit("NextBestAction"),
                pyApplication=pl.lit(spec.application),
                pyApplicationVersion=pl.lit(spec.application_version),
                ActionContext=pl.lit(spec.action_context),
                PlacementType=pl.lit(None, dtype=pl.Utf8()),
            )
            .select(_SCHEMA.names())
            .sort("pxInteractionID", "Stage_pyOrder", "pyIssue", "pyGroup", "pyName", "pyTreatment")
        )


def decision_funnel(world: SampleWorld, n: int, decisions: int = DEFAULT_DECISIONS) -> pl.LazyFrame:
    """Sample decision funnel rows in the Explainability Extract v2 shape.

    The decisions are those of :func:`._ih.interaction_history` for the same
    ``n``: the same interaction identifiers, subjects and times. A decision
    has one row for every action of its channel, at the stage where the
    action left the funnel:

    - an action that is not launched yet or is retired, at action availability;
    - an action that is no candidate for the subject, at an engagement policy
      of its group or of all groups, or at the contact policies;
    - a candidate that fails its own eligibility, applicability or
      suitability, at that policy;
    - a candidate that passes and loses on priority, at the final limits;
    - the offers shown, as ``OUTPUT`` rows, together with the other
      treatments of their action at the action limits.

    Propensities are filled from the propensity stages on, and the value,
    weights and priority from arbitration on, as the strategy framework
    sets them. The priority follows the arbitration of the subject's Impact
    Analyzer control group, so ranking a decision by priority gives the
    offers shown. With a specification that names its engagement policies,
    a decision in which no action passes them has no ``OUTPUT`` row. A story that lowers the volume of an action shows as that
    action being held back by the contact policies during the event.

    Parameters
    ----------
    world : SampleWorld
        Shared latent state.
    n : int
        Number of decisions simulated, as for the Interaction History view.
    decisions : int, default 5000
        Number of those decisions to write, evenly spread over the window.
        A funnel has a row per action of the channel, so it is far larger
        than the Interaction History of the same decisions.

    Returns
    -------
    pl.LazyFrame
        One row per action (and treatment, from the treatment stages on) of
        each decision, sorted by interaction and stage order.
    """
    if isinstance(decisions, bool) or not isinstance(decisions, int) or decisions <= 0:
        raise ValueError("decisions must be a positive integer.")
    funnel = _Funnel(world)
    step = max(1, n // decisions) if isinstance(n, int) and n > 0 else 1
    for decision in simulate_decisions(world, n):
        if decision.index % step == 0 and decision.index // step < decisions:
            funnel.add(decision)
    return funnel.frame()
