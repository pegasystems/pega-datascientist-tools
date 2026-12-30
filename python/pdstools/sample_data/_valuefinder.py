"""Value Finder view: the best action each customer keeps at every engagement stage."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from ._adm import adm_models
from ._binning import _last_totals
from ._ih import priority, simulate_decisions

if TYPE_CHECKING:
    from ._ih import Decision, _Offer
    from ._world import SampleWorld

STAGES = ("Eligibility", "Applicability", "Suitability", "Arbitration")
"""Stages of the Value Finder, in the order a customer passes them."""

_SCHEMA = pl.Schema(
    {
        "pySubjectID": pl.Utf8(),
        "CustomerID": pl.Utf8(),
        "pySubjectType": pl.Utf8(),
        "pxInteractionID": pl.Utf8(),
        "DecisionTime": pl.Datetime("us"),
        "pyStage": pl.Utf8(),
        "pyChannel": pl.Utf8(),
        "pyDirection": pl.Utf8(),
        "pyIssue": pl.Utf8(),
        "pyGroup": pl.Utf8(),
        "pyName": pl.Utf8(),
        "pyTreatment": pl.Utf8(),
        "pyModelPropensity": pl.Float64(),
        "pyPropensity": pl.Float64(),
        "FinalPropensity": pl.Float64(),
        "Value": pl.Float64(),
        "pxPriority": pl.Float64(),
        "pxRank": pl.Int64(),
        "ModelPositives": pl.Int64(),
    }
)


def _passes(offer: _Offer, stage: str) -> bool:
    if stage == "Eligibility":
        return offer.eligible
    if stage == "Applicability":
        return offer.eligible and offer.applicable
    return offer.passes


def value_finder(world: SampleWorld, n: int) -> pl.LazyFrame:
    """Sample Value Finder rows for the customers of the Interaction History.

    The Value Finder asks, per customer, which action is left after each
    engagement policy and after arbitration, and how likely the customer is
    to accept it. Each customer of :func:`._ih.interaction_history` for the
    same ``n`` is taken at its last decision in the window. It has a row per
    stage it reaches:

    - ``Eligibility``, ``Applicability`` and ``Suitability``: the best
      action, by priority, of those that pass the policies up to that one;
    - ``Arbitration``: the first offer shown, the same one the Interaction
      History has for that interaction.

    A customer for whom no action is left has no row from that stage on.
    The priority follows the arbitration of the customer's Impact Analyzer
    control group, as in the decision funnel.

    Parameters
    ----------
    world : SampleWorld
        Shared latent state.
    n : int
        Number of decisions simulated, as for the Interaction History view.

    Returns
    -------
    pl.LazyFrame
        One row per customer and stage reached, for
        :class:`pdstools.valuefinder.ValueFinder`.
    """
    last: dict[str, Decision] = {}
    for decision in simulate_decisions(world, n):
        last[decision.subject_id] = decision

    positives = {model_id: totals.positives for model_id, totals in _last_totals(world).items()}
    models = {
        (
            m.context.configuration,
            m.context.action_id,
            m.context.channel,
            m.context.direction,
            m.context.treatment_id,
        ): (m.model_id)
        for m in adm_models(world.spec)
    }
    subject_type = world.spec.subject_type
    rows: list[tuple] = []
    for subject_id in sorted(last):
        decision = last[subject_id]
        channel = decision.channel

        def row(stage: str, offer: _Offer, decision: Decision = decision, channel=channel) -> tuple:
            action = offer.candidate.action
            membership = offer.candidate.membership
            configuration = (offer.challenged and membership.challenger_configuration) or membership.configuration
            key = (configuration, action.id, channel.name, channel.direction)
            # An action-level model scores every treatment of the action.
            model = models.get((*key, offer.treatment_id)) or models.get((*key, None))
            return (
                decision.subject_id,
                decision.subject_id,
                action.subject_type or subject_type,
                decision.interaction_id,
                decision.when,
                stage,
                channel.name,
                channel.direction,
                action.issue,
                action.group,
                action.name,
                offer.treatment_name,
                offer.score,
                offer.score,
                offer.random_score if decision.group == "ModelControl_1" else offer.score,
                offer.candidate.value,
                priority(decision.group, offer),
                1,
                positives.get(model or "", 0),
            )

        for stage in STAGES[:-1]:
            left = [o for o in decision.offers if _passes(o, stage)]
            if not left:
                break
            rows.append(row(stage, max(left, key=lambda o: priority(decision.group, o))))
        else:
            if decision.exposures:
                rows.append(row("Arbitration", decision.exposures[0].offer))
    return pl.LazyFrame(rows, schema=_SCHEMA, orient="row")
