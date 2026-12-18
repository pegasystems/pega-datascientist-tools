"""Planted engagement policies: rules on subject attributes that block actions."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._preferences import subject_label, subject_matches
from ._random import entity_rng
from ._subjects import subject_drawer, subject_predictors

if TYPE_CHECKING:
    from ._world import SampleWorld
    from .schema import Action

POLICY_KINDS = ("eligibility", "applicability", "suitability")


class Policies:
    """What the planted policy rules decide for one subject and one action."""

    def __init__(self, world: SampleWorld) -> None:
        self._seed = world.seed
        self._rules = world.spec.policies
        wanted = {rule.predictor for rule in self._rules}
        drawn = subject_predictors(world.spec)
        last = max(i for i, p in enumerate(drawn) if p.id in wanted)
        # The stream of a subject is drawn in the order of the predictors, so the
        # values up to the last one a rule reads are those of every view.
        self._draw = subject_drawer(drawn[: last + 1])
        self._read = [next(i for i, p in enumerate(drawn) if p.id == rule.predictor) for rule in self._rules]
        self._subjects: dict[int, int] = {}
        self._actions: dict[str, tuple[int, int, int]] = {}

    def _subject_mask(self, subject: int) -> int:
        mask = self._subjects.get(subject)
        if mask is None:
            values = self._draw(entity_rng(self._seed, "explanations", "subject", subject_label(subject)))
            mask = sum(1 << i for i, rule in enumerate(self._rules) if subject_matches(rule, values[self._read[i]]))
            self._subjects[subject] = mask
        return mask

    def _action_masks(self, action: Action) -> tuple[int, int, int]:
        masks = self._actions.get(action.id)
        if masks is None:
            covers = [
                rule.issue in (None, action.issue)
                and rule.group in (None, action.group)
                and rule.action in (None, action.name)
                for rule in self._rules
            ]
            eligibility, applicability, suitability = (
                sum(1 << i for i, rule in enumerate(self._rules) if covers[i] and rule.policy == kind)
                for kind in POLICY_KINDS
            )
            masks = self._actions[action.id] = (eligibility, applicability, suitability)
        return masks

    def passes(self, subject: int, action: Action) -> tuple[bool | None, bool | None, bool | None]:
        """Per policy: ``None`` when no rule covers the action, else whether the subject passes."""
        blocked = self._subject_mask(subject)
        eligibility, applicability, suitability = (
            None if not mask else not mask & blocked for mask in self._action_masks(action)
        )
        return eligibility, applicability, suitability
