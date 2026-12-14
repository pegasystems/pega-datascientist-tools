"""Explanations view: predictor contributions of sampled Gradient Boost decisions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, time
from math import log
from typing import TYPE_CHECKING

import polars as pl

from ._adm import APPLIES_TO_CLASS, AdmModel, adm_models
from ._binning import _cdf, _decimals, _symbols, feature_importances
from ._ih import simulate_decisions
from ._random import entity_rng

if TYPE_CHECKING:
    from random import Random

    from ..explanations.Explanations import Explanations
    from ._spec import SampleSpec
    from ._world import SampleWorld
    from .schema import Configuration, Predictor

DEFAULT_EXPLAINED = 2_000
"""Number of scored offers explained by default."""
WHOLE_MODEL = "whole_model"
"""Context of the aggregates over every context of a configuration."""
MISSING = "MISSING"

_TREES = 50
_AMPLITUDE = 0.05
_NOISE = 0.25
_MISSING_EFFECT_SD = 0.6
_MODEL_VARIATION = 0.3
_SUBJECT_FAMILIES = ("customer", "account", "external_model")
_DECILES = 10
_SCORE_RANGE = (1e-6, 1 - 1e-6)

_CONTEXT_VALUE = {
    "Channel": lambda model: model.context.channel,
    "Direction": lambda model: model.context.direction,
    "Issue": lambda model: model.issue,
    "Group": lambda model: model.group,
    "Name": lambda model: model.name,
    "Treatment": lambda model: model.treatment,
}

_AGGREGATE_SCHEMA = pl.Schema(
    {
        "context_partition": pl.Utf8(),
        "predictor_name": pl.Utf8(),
        "predictor_type": pl.Utf8(),
        "bin_contents": pl.Utf8(),
        "bin_order": pl.Int64(),
        "contribution": pl.Float64(),
        "contribution_abs": pl.Float64(),
        "contribution_min": pl.Float64(),
        "contribution_max": pl.Float64(),
        "frequency": pl.Int64(),
    }
)
_STATISTICS = (
    pl.col("shap_coeff").mean().alias("contribution"),
    pl.col("shap_coeff").abs().mean().alias("contribution_abs"),
    pl.col("shap_coeff").min().alias("contribution_min"),
    pl.col("shap_coeff").max().alias("contribution_max"),
    pl.len().cast(pl.Int64()).alias("frequency"),
)


@dataclass(frozen=True)
class _Effect:
    """How one active predictor of one model moves the score."""

    share: float
    """Share of the model's feature importance."""
    direction: float
    """Sign of a numeric predictor's effect along its values."""
    symbols: dict[str, float]
    """Effect of each value of a symbolic predictor."""
    missing: float
    """Effect of a missing value."""


@dataclass(frozen=True)
class _Scored:
    """One offer shown, as the model that scored it saw it."""

    interaction_id: str
    subject_id: str
    when: datetime
    score: float
    model: AdmModel


def gradient_boost_configurations(spec: SampleSpec) -> tuple[str, ...]:
    """Names of the Gradient Boost configurations that score offers, in specification order."""
    scoring = {
        name
        for action in spec.actions
        for membership in action.channels
        for name in (membership.configuration, membership.challenger_configuration)
        if name is not None
    }
    return tuple(c.name for c in spec.configurations if c.technique == "GradientBoost" and c.name in scoring)


def _configuration(spec: SampleSpec, name: str | None) -> Configuration:
    available = gradient_boost_configurations(spec)
    if not available:
        raise ValueError("The specification has no Gradient Boost configuration that scores offers to explain.")
    if name is None:
        name = available[0]
    elif name not in available:
        raise ValueError(f"{name!r} is not a Gradient Boost configuration; choose from {', '.join(available)}.")
    return next(c for c in spec.configurations if c.name == name)


def _scored(world: SampleWorld, n: int, configuration: str) -> list[_Scored]:
    """Every offer shown that the configuration scored, in chronological order."""
    models = {
        (m.context.action_id, m.context.channel, m.context.direction, m.context.treatment_id): m
        for m in adm_models(world.spec)
        if m.context.configuration == configuration
    }
    scored = []
    for decision in simulate_decisions(world, n):
        channel = decision.channel
        for exposure in decision.exposures:
            offer = exposure.offer
            membership = offer.candidate.membership
            name = membership.challenger_configuration if offer.challenged else membership.configuration
            if name != configuration:
                continue
            model = models.get((offer.candidate.action.id, channel.name, channel.direction, offer.treatment.id))
            if model is not None:
                scored.append(
                    _Scored(decision.interaction_id, decision.subject_id, exposure.events[0][0], offer.score, model)
                )
    return scored


def _shape(world: SampleWorld, configuration: str, predictor: Predictor) -> tuple[float, list[float], float]:
    """Direction, value effects and missing effect a predictor has in every model of a configuration."""
    rng = entity_rng(world.seed, "explanations", configuration, predictor.id)
    direction = rng.choice((-1.0, 1.0))
    missing = rng.gauss(0.0, _MISSING_EFFECT_SD)
    symbolic = predictor.data_type == "symbolic" and predictor.distribution is not None
    return direction, [rng.gauss(0.0, 1.0) for _ in _symbols(predictor)] if symbolic else [], missing


def _effects(world: SampleWorld, model: AdmModel, predictors: dict[str, Predictor]) -> dict[str, _Effect]:
    """Effects of the active predictors of one model, scaled to its feature importance.

    A predictor works the same way in every model of a configuration, so
    its pattern shows in the aggregates over the whole configuration; a
    model differs in how much it uses the predictor and, a little, in the
    effect of each symbolic value.
    """
    rng = entity_rng(world.seed, "explanations", model.model_id)
    effects = {}
    for name, importance in feature_importances(world).get(model.model_id, {}).items():
        predictor = predictors[name]
        direction, shared, missing = _shape(world, model.context.configuration, predictor)
        symbols: dict[str, float] = {}
        if shared and predictor.distribution is not None:
            weights = predictor.distribution.weights
            raw = [e + rng.gauss(0.0, _MODEL_VARIATION) for e in shared]
            mean = sum(w * e for w, e in zip(weights, raw, strict=True)) / sum(weights)
            centred = [e - mean for e in raw]
            size = sum(w * abs(e) for w, e in zip(weights, centred, strict=True)) / sum(weights)
            symbols = dict(zip(_symbols(predictor), (e / size if size else 0.0 for e in centred), strict=True))
        effects[name] = _Effect(importance / 100, direction, symbols, missing + rng.gauss(0.0, _MODEL_VARIATION))
    return effects


def _value(predictor: Predictor, rng: Random) -> str | float | None:
    """One value of a predictor; ``None`` when it is missing."""
    distribution = predictor.distribution
    missing = predictor.missing_probability or 0.0
    if distribution is None or missing >= 1.0 or rng.random() < missing:
        return None
    if predictor.data_type == "symbolic":
        return rng.choices(_symbols(predictor), distribution.weights)[0]
    i = rng.choices(range(len(distribution.weights)), distribution.weights)[0]
    return round(rng.uniform(distribution.edges[i], distribution.edges[i + 1]), _decimals(predictor))


def _unit_effect(effect: _Effect, predictor: Predictor, value: str | float | None) -> float:
    """Effect of a value with a mean size of about one over the predictor's values."""
    if value is None:
        return effect.missing
    if isinstance(value, str):
        return effect.symbols.get(value, 0.0)
    return effect.direction * (4 * _cdf(predictor, value) - 2)


def _logit(probability: float) -> float:
    probability = min(max(probability, _SCORE_RANGE[0]), _SCORE_RANGE[1])
    return log(probability / (1 - probability))


def _partition(context: dict[str, str | None]) -> str:
    """The context as the product writes it: keys sorted, blanks left out."""
    kept = {key: value for key, value in sorted(context.items()) if value is not None and value.strip()}
    return json.dumps({"partition": kept}, separators=(",", ":"), ensure_ascii=False)


def explanation_rows(
    world: SampleWorld,
    n: int,
    configuration: str | None = None,
    explained: int = DEFAULT_EXPLAINED,
) -> pl.LazyFrame:
    """Sample predictor contributions (SHAP values) of one Gradient Boost configuration.

    The offers explained are a part of the offers the configuration scored
    in :func:`._ih.interaction_history` for the same ``n``: the same
    interaction, subject, context and propensity. An offer has one row per
    configured predictor and per context key of the configuration, as the
    product writes them for a sample of its decisions. Every row carries
    the channel, direction, issue, group, action and treatment of the model
    that scored the offer, named as in the datamart view:

    - only the predictors that are active in the model of the context
      contribute; the others, and the context keys, have a contribution of
      zero;
    - the mean size of a predictor's contribution follows the feature
      importance of the same model in the predictor binning view;
    - the contributions of an offer add up to the distance of its score
      from the model's usual score, on the log-odds scale and averaged over
      the trees, so they do not add up to the propensity itself;
    - a subject keeps its customer attributes over its offers, while the
      interaction-level predictors change with every offer.

    Parameters
    ----------
    world : SampleWorld
        Shared latent state.
    n : int
        Number of decisions simulated, as for the Interaction History view.
    configuration : str, optional
        Gradient Boost configuration to explain. Defaults to the first one
        of the specification that scores offers.
    explained : int, default 2000
        Number of scored offers to explain, evenly spread over the window.

    Returns
    -------
    pl.LazyFrame
        One row per explained offer and model input, with the value seen
        (``symbolic_value`` or ``numeric_value``), its contribution
        (``shap_coeff``) and the propensity (``score``).

    Raises
    ------
    ValueError
        If the specification has no such Gradient Boost configuration.
    """
    if isinstance(explained, bool) or not isinstance(explained, int) or explained <= 0:
        raise ValueError("explained must be a positive integer.")
    spec = world.spec
    chosen = _configuration(spec, configuration)
    predictors = {p.id: p for p in spec.predictors}
    configured = [predictors[name] for name in chosen.predictor_ids]
    context_names = [f"py{key}" for key in chosen.context_keys]

    scored = _scored(world, n, chosen.name)
    if len(scored) > explained:
        scored = [scored[i * len(scored) // explained] for i in range(explained)]

    effects: dict[str, dict[str, _Effect]] = {}
    attributes: dict[str, dict[str, str | float | None]] = {}
    offers: list[tuple] = []
    rows: list[tuple] = []
    for index, offer in enumerate(scored):
        model = offer.model
        if model.model_id not in effects:
            effects[model.model_id] = _effects(world, model, predictors)
        active = effects[model.model_id]
        if offer.subject_id not in attributes:
            # Drawn for every predictor of the specification, so that a subject
            # has the same attributes whichever configuration is explained.
            rng = entity_rng(world.seed, "explanations", "subject", offer.subject_id)
            attributes[offer.subject_id] = {
                p.id: _value(p, rng) for p in spec.predictors if p.family in _SUBJECT_FAMILIES
            }
        subject = attributes[offer.subject_id]
        rng = entity_rng(world.seed, "explanations", "offer", offer.interaction_id, model.model_id)

        values = [subject[p.id] if p.family in _SUBJECT_FAMILIES else _value(p, rng) for p in configured]
        contributions = [0.0] * len(configured)
        for i, (predictor, value) in enumerate(zip(configured, values, strict=True)):
            effect = active.get(predictor.id)
            if effect is not None:
                unit = _unit_effect(effect, predictor, value) + rng.gauss(0.0, _NOISE)
                contributions[i] = _AMPLITUDE * effect.share * unit
        # What the values do not explain of the score is spread by importance.
        rest = (_logit(offer.score) - _logit(model.rate)) / _TREES - sum(contributions)
        for i, predictor in enumerate(configured):
            effect = active.get(predictor.id)
            if effect is not None:
                contributions[i] += rest * effect.share

        columns = {f"py{key}": value(model) for key, value in _CONTEXT_VALUE.items()}
        context = {name: columns[name] for name in context_names}
        offers.append(
            (
                index,
                offer.when,
                _partition(context),
                offer.interaction_id,
                offer.subject_id,
                *columns.values(),
                offer.score,
            )
        )
        for predictor, value, contribution in zip(configured, values, contributions, strict=True):
            symbolic = predictor.data_type == "symbolic"
            rows.append(
                (
                    index,
                    predictor.id,
                    "SYMBOLIC" if symbolic else "NUMERIC",
                    value if symbolic else None,
                    None if symbolic else value,
                    contribution,
                )
            )
        rows.extend((index, name, "SYMBOLIC", context[name], None, 0.0) for name in context_names)

    offer_schema = {
        "offer": pl.Int64(),
        "createdatetime": pl.Datetime("us"),
        "context_partition": pl.Utf8(),
        "pyInteractionID": pl.Utf8(),
        "pySubjectID": pl.Utf8(),
        **{f"py{key}": pl.Utf8() for key in _CONTEXT_VALUE},
        "score": pl.Float64(),
    }
    row_schema = {
        "offer": pl.Int64(),
        "predictor_name": pl.Utf8(),
        "predictor_type": pl.Utf8(),
        "symbolic_value": pl.Utf8(),
        "numeric_value": pl.Float64(),
        "shap_coeff": pl.Float64(),
    }
    return (
        pl.LazyFrame(rows, schema=row_schema, orient="row")
        .join(pl.LazyFrame(offers, schema=offer_schema, orient="row"), on="offer", how="left", maintain_order="left")
        .select(
            "createdatetime",
            pl.lit(spec.application).alias("pyApplication"),
            pl.lit(APPLIES_TO_CLASS).alias("rule_class"),
            pl.lit(chosen.name).alias("rule_name"),
            "context_partition",
            "pyInteractionID",
            "pySubjectID",
            pl.lit(spec.subject_type).alias("pySubjectType"),
            *(f"py{key}" for key in _CONTEXT_VALUE),
            "predictor_name",
            "predictor_type",
            "symbolic_value",
            "numeric_value",
            "shap_coeff",
            "score",
        )
    )


def _symbolic(rows: pl.DataFrame) -> pl.DataFrame:
    """Contributions per value of the symbolic inputs, most frequent value first."""
    keys = ["context_partition", "predictor_name"]
    value = pl.col("symbolic_value").str.strip_chars()
    return (
        rows.filter(pl.col("predictor_type") == "SYMBOLIC")
        .with_columns(bin_contents=pl.when(value.str.len_chars() > 0).then(value).otherwise(pl.lit(MISSING)))
        .group_by(*keys, "predictor_type", "bin_contents")
        .agg(*_STATISTICS)
        .sort(*keys, "frequency", "bin_contents", descending=[False, False, True, False])
        .with_columns(bin_order=pl.int_range(1, pl.len() + 1).over(keys).cast(pl.Int64()))
    )


def _numeric(rows: pl.DataFrame) -> pl.DataFrame:
    """Contributions per decile of the numeric inputs; deciles that start at the same value are one bin."""
    keys = ["context_partition", "predictor_name"]
    numeric = rows.filter(pl.col("predictor_type") == "NUMERIC")
    missing = (
        numeric.filter(pl.col("numeric_value").is_null())
        .group_by(*keys, "predictor_type")
        .agg(*_STATISTICS)
        .with_columns(bin_contents=pl.lit(MISSING), bin_order=pl.lit(0, dtype=pl.Int64()))
    )
    position = pl.int_range(pl.len()).over(keys)
    size, extra = pl.len().over(keys) // _DECILES, pl.len().over(keys) % _DECILES
    # The first deciles are one row larger when the rows do not divide evenly.
    decile = (
        pl.when(position < extra * (size + 1))
        .then(position // (size + 1))
        .otherwise(extra + (position - extra * (size + 1)) // pl.max_horizontal(size, 1))
        + 1
    )
    bins = (
        numeric.filter(pl.col("numeric_value").is_not_null())
        .sort(*keys, "numeric_value", "pyInteractionID")
        .with_columns(decile=decile)
        .with_columns(minimum=pl.col("numeric_value").min().over(*keys, "decile"))
        .with_columns(bin_order=pl.col("decile").min().over(*keys, "minimum").cast(pl.Int64()))
        .group_by(*keys, "predictor_type", "bin_order")
        .agg(*_STATISTICS, minimum=pl.col("numeric_value").min(), maximum=pl.col("numeric_value").max())
        .sort(*keys, "bin_order")
        .with_columns(
            lower=(pl.col("minimum") + pl.col("maximum").shift(1).over(keys).fill_null(pl.col("minimum"))) / 2,
            upper=(pl.col("maximum") + pl.col("minimum").shift(-1).over(keys).fill_null(pl.col("maximum"))) / 2,
        )
    )
    labels = [f"[{lower:.3f}:{upper:.3f}]" for lower, upper in bins.select("lower", "upper").iter_rows()]
    return pl.concat(
        [bins.with_columns(bin_contents=pl.Series(labels, dtype=pl.Utf8())), missing],
        how="diagonal",
    )


def _aggregate(rows: pl.DataFrame) -> pl.LazyFrame:
    parts = [part.select(list(_AGGREGATE_SCHEMA)) for part in (_symbolic(rows), _numeric(rows))]
    return (
        pl.concat(parts)
        .cast(_AGGREGATE_SCHEMA)
        .sort("context_partition", "predictor_name", "bin_order", "bin_contents")
        .lazy()
    )


def explanation_aggregates(rows: pl.LazyFrame) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """Aggregate contributions as the explanations reports read them.

    Follows the aggregation the product applies to the contributions it
    samples: per value of a symbolic input, most frequent first, and per
    decile of a numeric input, with missing values in a bin of their own.

    Parameters
    ----------
    rows : pl.LazyFrame
        Contributions from :func:`explanation_rows`.

    Returns
    -------
    tuple[pl.LazyFrame, pl.LazyFrame]
        The aggregates over the whole configuration and those per context.
    """
    columns = [
        "context_partition",
        "pyInteractionID",
        *(c for c in rows.collect_schema() if c.startswith("predictor_")),
    ]
    data = rows.select(*columns, "symbolic_value", "numeric_value", "shap_coeff").collect()
    overall = _aggregate(data.with_columns(context_partition=pl.lit(WHOLE_MODEL)))
    return overall, _aggregate(data)


def explanations(
    world: SampleWorld,
    n: int,
    configuration: str | None = None,
    explained: int = DEFAULT_EXPLAINED,
) -> Explanations:
    """Explanations of one Gradient Boost configuration, as the reports read them.

    Parameters
    ----------
    world : SampleWorld
        Shared latent state.
    n : int
        Number of decisions simulated, as for the Interaction History view.
    configuration : str, optional
        Gradient Boost configuration to explain. Defaults to the first one
        of the specification that scores offers.
    explained : int, default 2000
        Number of scored offers to explain.

    Returns
    -------
    Explanations
        The aggregates of :func:`explanation_aggregates`, without the
        inputs that never contribute, as when read from aggregate files.
    """
    from ..explanations.Explanations import Explanations
    from ..explanations.Schema import apply_schema

    name = _configuration(world.spec, configuration).name
    overall, contextual = explanation_aggregates(explanation_rows(world, n, name, explained))

    def normalised(frame: pl.LazyFrame) -> pl.LazyFrame:
        return apply_schema(frame).filter(pl.col("contribution") != 0.0).sort(by="predictor_name")

    return Explanations(
        normalised(overall),
        normalised(contextual),
        model_name=name,
        from_date=datetime.combine(world.dates[0], time()),
        to_date=datetime.combine(world.dates[-1], time()),
    )
