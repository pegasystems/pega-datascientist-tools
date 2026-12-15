"""Score distribution view: how the propensities of each prediction are spread."""

from __future__ import annotations

from datetime import date, timedelta
from itertools import accumulate, pairwise
from math import erfc, inf, log, sqrt
from statistics import NormalDist
from typing import TYPE_CHECKING

import polars as pl

from ._prediction import PREDICTION_CLASS, prediction_snapshots, predictions
from ._random import entity_rng
from ._world import OMNI, SampleWorld, binomial

if TYPE_CHECKING:
    from random import Random

BUCKETS = tuple(f"{(2 * i + 1) / 20:.2f}" for i in range(10))
"""Labels of the ten propensity buckets: the middle of each tenth."""
MISSING = "missing"

_NORMAL = NormalDist()
_EDGES = tuple(log(q / (1 - q)) for q in (i / 10 for i in range(1, 10)))
_MIN_SPREAD = 0.05
_HOUR = {"Daily": 12, "Weekly": 16, "Monthly": 17}

_SCHEMA = {
    "pySnapShotTime": pl.Utf8,
    "pysnapshotday": pl.Utf8,
    "pySnapshotType": pl.Utf8,
    "pyIdentifier": pl.Utf8,
    "pyModelType": pl.Utf8,
    "pyPurpose": pl.Utf8,
    "pyClassName": pl.Utf8,
    "pyFieldName": pl.Utf8,
    "pyFieldUsage": pl.Utf8,
    "pydistributiontype": pl.Utf8,
    "pyLabel": pl.Utf8,
    "pyCount": pl.Float64,
    "pyRelativeCount": pl.Float64,
}


def bucket_shares(rate: float, auc: float) -> tuple[float, ...]:
    """Share of propensities in each tenth for a success rate and a model quality.

    Propensities are spread around the success rate on the log-odds scale.
    The spread follows from the model quality: the AUC of a score with a
    normal spread ``s`` on that scale is the normal distribution function
    of ``s / sqrt(2)``, so a better model spreads its propensities wider.

    Parameters
    ----------
    rate : float
        Success rate the propensities average to.
    auc : float
        Model quality on Pega's 50-100 scale.

    Returns
    -------
    tuple[float, ...]
        Ten shares, from the lowest tenth to the highest, adding up to one.
    """
    quality = min(max(auc / 100, 0.5), 0.999)
    spread = max(_MIN_SPREAD, sqrt(2) * _NORMAL.inv_cdf(quality))
    rate = min(max(rate, 1e-6), 1 - 1e-6)
    centre = log(rate / (1 - rate)) - spread * spread / 2
    # Each share is taken from the tail it is nearest to: a difference of two
    # values close to one would leave only rounding noise in the highest tenths.
    points = [-inf, *((edge - centre) / spread for edge in _EDGES), inf]
    return tuple(
        _below(-lower) - _below(-upper) if lower > 0 else _below(upper) - _below(lower)
        for lower, upper in pairwise(points)
    )


def _below(x: float) -> float:
    """Standard normal distribution function, accurate in the lower tail."""
    return 0.5 * erfc(-x / sqrt(2))


def _spread(total: int, shares: tuple[float, ...], rng: Random) -> list[int]:
    """Divide a count over the buckets, each with its binomial spread.

    Every bucket but the last takes one draw, whatever its share, so the
    number of draws does not depend on rounding in the shares.
    """
    remaining = list(accumulate(reversed(shares)))[::-1]
    counts, left = [], total
    for share, share_left in zip(shares[:-1], remaining[:-1], strict=True):
        z = rng.gauss(0.0, 1.0)
        count = binomial(left, min(1.0, share / share_left), z) if share_left > 0 else 0
        counts.append(count)
        left -= count
    return [*counts, left]


def _periods(dates: tuple[date, ...]) -> list[tuple[str, date, list[int]]]:
    """Snapshot type, snapshot day and the window days each snapshot counts."""
    periods: list[tuple[str, date, list[int]]] = [("Daily", when, [day]) for day, when in enumerate(dates)]
    weeks: dict[date, list[int]] = {}
    months: dict[date, list[int]] = {}
    for day, when in enumerate(dates):
        weeks.setdefault(when + timedelta(days=6 - when.weekday()), []).append(day)
        months.setdefault(when.replace(day=1), []).append(day)
    periods.extend(("Weekly", sunday, days) for sunday, days in weeks.items())
    periods.extend(("Monthly", first, days) for first, days in months.items())
    return periods


def score_distributions(world: SampleWorld) -> pl.LazyFrame:
    """Sample score distributions of the predictions in the ``Data-DM-Distribution`` shape.

    For every prediction of :func:`._prediction.prediction_snapshots` and
    every day, week (ending on its Sunday) and calendar month of the
    window, two outputs are counted:

    - ``PROPENSITY``: the responses per tenth of the propensity, labelled
      by the middle of the tenth. The propensities centre on the success
      rate of the channel and spread with its model quality, so a story
      that lowers the rate or the quality of a channel shows here too.
    - ``modelControlGroup``: the responses of the ``Control`` group, which
      is the Control arm of the prediction on that day, and of ``Test``,
      which is every other response.

    As in the product export, ``pyCount`` is the number of responses in
    the snapshot and ``pyRelativeCount`` the number with the label; each
    output also has a ``missing`` label, which is empty.

    Parameters
    ----------
    world : SampleWorld
        Shared latent state.

    Returns
    -------
    pl.LazyFrame
        One row per prediction, snapshot, output and label.
    """
    daily = prediction_snapshots(world).collect()
    totals = {
        (model_id, when[:8]): count
        for model_id, when, count in daily.filter(pl.col("pySnapshotType") == "Daily")
        .select("pyModelId", "pySnapShotTime", "pyCount")
        .iter_rows()
    }
    controls = {
        (model_id, when[:8]): count
        for model_id, when, count in daily.filter(pl.col("pyDataUsage") == "Control")
        .select("pyModelId", "pySnapShotTime", "pyCount")
        .iter_rows()
    }
    periods = _periods(world.dates)
    rows: list[tuple] = []
    for channel, name in predictions(world.spec):
        model_id = f"{PREDICTION_CLASS}!{name.upper()}"
        rng = entity_rng(world.seed, "distribution", name)
        states = world.channel_days(OMNI) if channel is None else world.channel_days(channel.name, channel.direction)
        buckets, control, total = [], [], []
        for state in states:
            key = (model_id, f"{state.date:%Y%m%d}")
            count = int(totals.get(key, 0))
            total.append(count)
            control.append(int(controls.get(key, 0)))
            buckets.append(_spread(count, bucket_shares(state.ctr, state.auc), rng))
        for kind, when, days in periods:
            responses = float(sum(total[day] for day in days))
            in_control = float(sum(control[day] for day in days))
            identity = (
                f"{when:%Y%m%d}T{_HOUR[kind]:02d}0000.000 GMT",
                f"{when:%Y%m%d}",
                kind,
                model_id,
                "PREDICTION",
                name.upper(),
                PREDICTION_CLASS,
            )
            propensity = [float(sum(buckets[day][i] for day in days)) for i in range(len(BUCKETS))]
            for label, labelled in (*zip(BUCKETS, propensity, strict=True), (MISSING, 0.0)):
                rows.append((*identity, "PROPENSITY", "OUTPUT", "NUMERIC", label, responses, labelled))
            for label, labelled in (("Control", in_control), ("Test", responses - in_control), (MISSING, 0.0)):
                rows.append((*identity, "modelControlGroup", "OUTPUT", "SYMBOLIC", label, responses, labelled))
    return pl.LazyFrame(rows, schema=_SCHEMA, orient="row")
