"""Given counts per action, channel and day that the sample world takes as they are.

Without a plan, the volume of an action on a day follows from the volume of
its channel and the weight of the action. A plan turns that around: it gives
the counts, and the world simulates only what the plan does not hold.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from functools import cache
from math import floor
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from ._world import SampleWorld

    ChannelKey = tuple[str, str]
    ModelKey = tuple[str, str, str, str, str | None]
    DayCounts = dict[int, tuple[int, int | None, float | None]]

_REQUIRED = {
    "Day": pl.Date,
    "Channel": pl.Utf8,
    "Direction": pl.Utf8,
    "Issue": pl.Utf8,
    "Group": pl.Utf8,
    "Name": pl.Utf8,
    "Impressions": pl.Int64,
}
_OPTIONAL = {
    "Treatment": pl.Utf8,
    "Configuration": pl.Utf8,
    "Positives": pl.Int64,
    "Performance": pl.Float64,
    "Propensity": pl.Float64,
}
_COLUMNS = (
    "Day",
    "Channel",
    "Direction",
    "Issue",
    "Group",
    "Name",
    "Treatment",
    "Configuration",
    "Impressions",
    "Positives",
    "Performance",
    "Propensity",
)
_KEY = _COLUMNS[:8]
_SHOWN = 5

_PlanRow = tuple[date, str, str, str, str, str, str | None, str | None, int, int | None, float | None, float | None]


@dataclass(frozen=True)
class SamplePlan:
    """Counts per day, channel and action that a sample world takes as given.

    Build one with :meth:`from_frame`. The outcome counts, the response
    counts of the models and the totals of the predictions then equal the
    plan on the days it covers; everything the plan does not hold is
    simulated as without a plan.
    """

    _rows: tuple[_PlanRow, ...]
    _hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self._rows:
            raise ValueError("A plan needs at least one row.")
        object.__setattr__(self, "_hash", hash(self._rows))

    def __hash__(self) -> int:
        return self._hash

    def __repr__(self) -> str:
        return f"SamplePlan({len(self._rows)} rows, {self.first_day} to {self.last_day})"

    @property
    def first_day(self) -> date:
        """Earliest day of the plan."""
        return min(row[0] for row in self._rows)

    @property
    def last_day(self) -> date:
        """Latest day of the plan."""
        return max(row[0] for row in self._rows)

    @classmethod
    def from_frame(cls, frame: pl.DataFrame | pl.LazyFrame | str | os.PathLike) -> SamplePlan:
        """Read a plan from a frame or from a parquet or CSV file.

        Parameters
        ----------
        frame : pl.DataFrame, pl.LazyFrame, str or os.PathLike
            Required columns: ``Day`` (date), ``Channel``, ``Direction``,
            ``Issue``, ``Group``, ``Name`` and ``Impressions``. Optional:

            - ``Treatment``: without it, the count of the action is divided
              over its treatments in the channel by their volume shares;
            - ``Configuration``: the model configuration the row counts
              for; without it, the configuration of the channel's
              treatments;
            - ``Positives``: without it, drawn at the rate of the treatment;
            - ``Performance``: AUC of the model on that day, 50 to 100;
              without it, simulated;
            - ``Propensity``: average propensity of the impressions of the
              row, 0 to 1, for a row in the configuration of the
              treatment; the outcome counts then carry it for the
              impressions of that treatment and day. Without it,
              simulated.

            The plan covers every channel it names from its first to its
            last day: a day without rows for that channel is a day
            without volume. Days before and after the plan, and channels
            that the plan does not name, are simulated.

        Returns
        -------
        SamplePlan
            Validated, hashable plan.

        Examples
        --------
        >>> from pdstools.sample_data import SamplePlan, demo_data
        >>> counts = demo_data(days=56).interaction_counts
        >>> plan = SamplePlan.from_frame(counts)
        >>> demo = demo_data(plan=plan, seed=7)
        """
        if isinstance(frame, (str, os.PathLike)):
            path = os.fspath(frame)
            frame = pl.scan_parquet(path) if path.endswith(".parquet") else pl.scan_csv(path, try_parse_dates=True)
        data = frame.lazy().collect()
        missing = [name for name in _REQUIRED if name not in data.columns]
        if missing:
            raise ValueError(f"The plan lacks the column(s) {missing}.")
        types = _REQUIRED | _OPTIONAL
        try:
            data = data.select(
                (pl.col(name).cast(types[name]) if name in data.columns else pl.lit(None, types[name]).alias(name))
                for name in _COLUMNS
            )
        except pl.exceptions.PolarsError as exc:
            raise ValueError(f"A plan column has values of the wrong type: {exc}") from exc
        checks = {
            "an empty required value": pl.any_horizontal(pl.col(name).is_null() for name in _REQUIRED),
            "a direction other than Inbound or Outbound": ~pl.col("Direction").is_in(["Inbound", "Outbound"]),
            "negative Impressions": pl.col("Impressions") < 0,
            "Positives below zero or above Impressions": (pl.col("Positives") < 0)
            | (pl.col("Positives") > pl.col("Impressions")),
            "Performance outside 50 to 100": ~pl.col("Performance").is_between(50, 100),
            "Propensity outside 0 to 1": ~pl.col("Propensity").is_between(0, 1),
            "the same day, channel, action, treatment and configuration as another row": pl.struct(
                _KEY
            ).is_duplicated(),
        }
        for problem, condition in checks.items():
            bad = data.filter(condition.fill_null(False))
            if bad.height:
                raise ValueError(f"{bad.height} plan row(s) have {problem}, for example {_examples(bad.rows())}.")
        return cls(tuple(data.rows()))


def _examples(rows: list[tuple]) -> str:
    return "; ".join("/".join("" if v is None else str(v) for v in row[:8]) for row in rows[:_SHOWN])


def _split(total: int, weights: list[float], caps: list[int] | None = None) -> list[int]:
    """Divide a count over weights by largest remainder, optionally under a cap per part."""
    whole = sum(weights)
    if total <= 0 or whole <= 0:
        return [0] * len(weights)
    raw = [total * w / whole for w in weights]
    parts = [floor(r) for r in raw]
    order = sorted(range(len(raw)), key=lambda i: (parts[i] - raw[i], i))
    for i in order[: total - sum(parts)]:
        parts[i] += 1
    if caps is not None:
        over = 0
        for i, cap in enumerate(caps):
            if parts[i] > cap:
                over += parts[i] - cap
                parts[i] = cap
        for i in sorted(range(len(parts)), key=lambda i: (parts[i] - caps[i], i)):
            room = min(over, caps[i] - parts[i])
            parts[i] += room
            over -= room
    return parts


@dataclass(frozen=True)
class ResolvedPlan:
    """A plan matched to the models and the window of one world."""

    counts: dict[ModelKey, DayCounts]
    """Per model: window day to impressions, positives (if given) and performance (if given)."""
    covered: dict[tuple[ChannelKey, str], frozenset[int]]
    """Window days for which the plan has rows, per channel and configuration."""
    totals: dict[ChannelKey, dict[int, int]]
    """Impressions per channel and window day in the configuration of the channel's treatments."""
    shown: dict[ChannelKey, dict[int, dict[str, dict[str | None, int]]]]
    """Impressions per channel, day, action and treatment, for the treatments' own configuration."""
    propensities: dict[tuple[str, int], float] = field(default_factory=dict)
    """Given average propensity per treatment and window day, in the treatment's own configuration."""

    def propensity(self, treatment_id: str, day: int) -> float | None:
        """Given average propensity of a treatment's impressions on a day; ``None`` when the plan has none."""
        return self.propensities.get((treatment_id, day))

    def of(self, key: ModelKey, day: int) -> tuple[int, int | None, float | None] | None:
        """Given counts of a model on a day; ``None`` when the plan does not cover that day."""
        configuration, _, channel, direction, _ = key
        if day not in self.covered.get(((channel, direction), configuration), ()):
            return None
        return self.counts.get(key, {}).get(day, (0, None, None))

    def treatments_shown(self, channel: ChannelKey, day: int) -> dict[str, dict[str | None, int]] | None:
        """Given impressions per action and treatment; ``None`` when the plan does not cover that day."""
        return self.shown.get(channel, {}).get(day)

    def channel_total(self, channel: ChannelKey, day: int) -> int | None:
        """Given impressions of a channel on a day; ``None`` when the plan does not cover that day."""
        return self.totals.get(channel, {}).get(day)


def stream_id(action_id: str, channel: str, direction: str, treatment_id: str | None) -> str:
    """Identify what is offered: the treatment, or the action in its channel when it has none."""
    return treatment_id or f"{action_id}/{channel}/{direction}"


@cache
def resolved_plan(world: SampleWorld) -> ResolvedPlan | None:
    """Match the plan of a world to its models; ``None`` for a world without a plan.

    Raises
    ------
    ValueError
        When a row names a channel, action, treatment or configuration that
        the specification does not have, or a day on which its model does
        not run.
    """
    plan = world.plan
    if plan is None:
        return None
    from ._adm import _window_bounds

    spec = world.spec
    channels = {(c.name, c.direction) for c in spec.channels}
    actions = {(a.issue, a.group, a.name): a for a in spec.actions}
    treatments = {t.id: t for t in spec.treatments}
    multi_channel = {c.name for c in spec.configurations if c.multi_channel}
    bounds: dict[ModelKey, tuple[int, int]] = {
        (c.configuration, c.action_id, c.channel, c.direction, c.treatment_id): _window_bounds(world, c)
        for c in spec.model_contexts
    }
    day_index = {when: day for day, when in enumerate(world.dates)}

    counts: dict[ModelKey, DayCounts] = {}
    covered: dict[tuple[ChannelKey, str], set[int]] = {}
    totals: dict[ChannelKey, dict[int, int]] = {}
    per_day: dict[ChannelKey, dict[int, dict[str, dict[str | None, int]]]] = {}
    unknown: dict[str, list[tuple]] = {}
    given: dict[tuple[str, int], list[float]] = {}

    def refuse(reason: str, row: tuple) -> None:
        unknown.setdefault(reason, []).append(row)

    for row in plan._rows:
        when, channel, direction, issue, group, name, treatment, configuration, impressions, positives, auc = row[:11]
        propensity = row[11]
        key = (channel, direction)
        day = day_index.get(when)
        action = actions.get((issue, group, name))
        if day is None:
            refuse("a day outside the window", row)
            continue
        if key not in channels:
            refuse("a channel that the specification does not have", row)
            continue
        membership = (
            None if action is None else next((m for m in action.channels if (m.channel, m.direction) == key), None)
        )
        if action is None or membership is None:
            refuse("an action that the specification does not have in that channel", row)
            continue
        own = membership.configuration
        configuration = configuration or own
        if configuration not in (own, membership.challenger_configuration, *multi_channel):
            refuse("a configuration that has no model for that action and channel", row)
            continue
        if not action.active:
            refuse("an action that is not active", row)
            continue
        if configuration in multi_channel:
            if treatment is not None:
                refuse("a treatment on a multi-channel configuration, whose models are per action", row)
                continue
            parts: list[tuple[str | None, int, int | None]] = [(None, impressions, positives)]
        elif treatment is not None:
            match = next((t for t in membership.treatment_ids if treatments[t].name == treatment), None)
            if match is None:
                refuse("a treatment that the action does not have in that channel", row)
                continue
            parts = [(match, impressions, positives)]
        elif not membership.treatment_ids:
            parts = [(None, impressions, positives)]
        else:
            options = [treatments[t] for t in membership.treatment_ids]
            shown = _split(impressions, [t.volume_share for t in options])
            if positives is None:
                accepted: list[int | None] = [None] * len(options)
            else:
                weights = [n * t.baseline_probability for n, t in zip(shown, options, strict=True)]
                accepted = list(_split(positives, weights if sum(weights) > 0 else [float(n) for n in shown], shown))
            parts = [(t.id, n, p) for t, n, p in zip(options, shown, accepted, strict=True)]
        model_parts = parts
        if (configuration, action.id, channel, direction, parts[0][0]) not in bounds:
            # The models of this configuration are per action: they learn from every treatment.
            accepted_total = None if positives is None else sum(p or 0 for _, _, p in parts)
            model_parts = [(None, impressions, accepted_total)]
        outside = False
        for treatment_id, _, _ in model_parts:
            start, stop = bounds[(configuration, action.id, channel, direction, treatment_id)]
            outside |= not start <= day < stop
        if outside:
            refuse("a day on which the model of that action does not run", row)
            continue
        covered.setdefault((key, configuration), set()).add(day)
        if configuration == own:
            channel_days = totals.setdefault(key, {})
            channel_days[day] = channel_days.get(day, 0) + impressions
            per_treatment = per_day.setdefault(key, {}).setdefault(day, {}).setdefault(action.id, {})
            for treatment_id, shown_count, _ in parts:
                per_treatment[treatment_id] = per_treatment.get(treatment_id, 0) + shown_count
                if propensity is not None and shown_count:
                    # Rows that add up for a treatment average by their impressions.
                    stream = stream_id(action.id, channel, direction, treatment_id)
                    weighted = given.setdefault((stream, day), [0.0, 0])
                    weighted[0] += propensity * shown_count
                    weighted[1] += shown_count
        if model_parts is not parts and configuration == own:
            # The counts per treatment are kept as well, for the views that are not about models.
            model_parts = [*model_parts, *parts]
        for treatment_id, shown_count, accepted_count in model_parts:
            days = counts.setdefault((configuration, action.id, channel, direction, treatment_id), {})
            earlier = days.get(day)
            if earlier is not None:
                # A row for the action and a row for one of its treatments on the same day add up.
                shown_count += earlier[0]
                if accepted_count is not None or earlier[1] is not None:
                    accepted_count = (accepted_count or 0) + (earlier[1] or 0)
                auc = earlier[2] if auc is None else auc
            days[day] = (shown_count, accepted_count, auc)

    if unknown:
        messages = [
            f"{len(rows)} plan row(s) name {reason}, for example {_examples(rows)}" for reason, rows in unknown.items()
        ]
        raise ValueError("The plan does not fit the specification and window: " + ". ".join(messages) + ".")
    # A channel that the plan names is covered from the plan's first to its last day:
    # a day without rows in between is a quiet day, not a gap to fill.
    span = frozenset(range(day_index[plan.first_day], day_index[plan.last_day] + 1))
    for channel_key, channel_days in totals.items():
        for day in span:
            channel_days.setdefault(day, 0)
            per_day.setdefault(channel_key, {}).setdefault(day, {})
    propensities = {key: total / shown for key, (total, shown) in given.items()}
    return ResolvedPlan(counts, dict.fromkeys(covered, span), totals, per_day, propensities)
