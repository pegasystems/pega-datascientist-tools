"""Live Impact Analyzer simulator built on :mod:`pdstools.sample_data`."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, overload

import polars as pl

from ..sample_data._ih import (
    IMPRESSION_OUTCOME,
    POSITIVE_OUTCOME,
    IHOptions,
    interaction_history_and_decisions,
)
from ..sample_data._impact import impact_analyzer_data
from ..sample_data._spec import SampleSpec, simple_spec
from ..sample_data._world import SampleWorld, sample_world
from .ImpactAnalyzer import ImpactAnalyzer
from .statistics import (
    Z_95,
    accept_rate,
    calculate_engagement_lift,
    calculate_lift,
    is_significant,
    lift_se,
    value_se,
)

if TYPE_CHECKING:
    from ..decision_analyzer import DecisionAnalyzer
    from ..utils.plot_utils import Figure

_N_PROPENSITY_BINS = 100
_MAX_DA_BATCHES = 3
_DA_DECISIONS_PER_BATCH = 500
_ROC_GRID_POINTS = 51
_ROC_FPR_GRID: tuple[float, ...] = tuple(i / (_ROC_GRID_POINTS - 1) for i in range(_ROC_GRID_POINTS))
OPTIONALITY_BUCKET_LABELS: tuple[str, ...] = ("0", "1", "2–3", "4–7", "8–15", "16+")
PRIORITY_DRIVER_LABELS: tuple[str, ...] = ("p", "V", "C", "L")

_EMPTY_IA_SCHEMA = pl.Schema(
    {
        "SnapshotTime": pl.Datetime("us"),
        "ControlGroup": pl.Utf8(),
        "Channel": pl.Utf8(),
        "Impressions": pl.Float64(),
        "Accepts": pl.Float64(),
        "ValuePerImpression": pl.Float64(),
    }
)


def _optionality_bucket(count: int) -> str:
    if count <= 0:
        return "0"
    if count == 1:
        return "1"
    if count <= 3:
        return "2–3"
    if count <= 7:
        return "4–7"
    if count <= 15:
        return "8–15"
    return "16+"


@dataclass(frozen=True)
class SimulationConfig:
    """Configuration for :class:`ImpactSimulator`.

    Parameters
    ----------
    prediction_accuracy : float, default 0.65
        Correlation between model propensity and true outcome in ``[-1.0, 1.0]``.
    n_actions : int, default 24
        Number of actions in the flat catalog.
    treatments_per_action : int, default 2
        Number of treatments per action.
    eligibility_pass : float, default 0.95
        Probability an action passes Eligibility.
    applicability_pass : float, default 0.85
        Average probability an action passes Applicability.
    suitability_pass : float, default 0.90
        Average probability an action passes Suitability.
    post_arbitration_survival : float, default 1.0
        Probability each ranked offer survives post-arbitration constraints.
    value_coverage : float, default 1.0
        Fraction of actions assigned a non-default Value ``V``.
    context_coverage : float, default 0.5
        Fraction of decision-action pairs assigned a non-default Context Weight ``C``.
    lever_coverage : float, default 0.25
        Fraction of actions assigned a non-default Business Lever ``L``.
    value_range : tuple[float, float], default (0.2, 1.0)
        Normalized ``(low, high)`` bounds for assigned ``V``.
    context_range : tuple[float, float], default (0.6, 1.0)
        Normalized ``(low, high)`` bounds for assigned ``C``.
    lever_range : tuple[float, float], default (0.7, 1.0)
        Normalized ``(low, high)`` bounds for assigned ``L``.
    baseline_probability : float, default 0.05
        Channel baseline positive-response probability.
    batch_size : int, default 2000
        Number of decisions generated per :meth:`ImpactSimulator.step`.
    ia_target_fraction : float, default 0.05
        Target fraction for each Impact Analyzer control group.
    seed : int, default 42
        Root random seed.
    """

    prediction_accuracy: float = 0.65
    n_actions: int = 24
    treatments_per_action: int = 2
    eligibility_pass: float = 0.95
    applicability_pass: float = 0.85
    suitability_pass: float = 0.90
    post_arbitration_survival: float = 1.0
    value_coverage: float = 1.0
    context_coverage: float = 0.5
    lever_coverage: float = 0.25
    value_range: tuple[float, float] = (0.2, 1.0)
    context_range: tuple[float, float] = (0.6, 1.0)
    lever_range: tuple[float, float] = (0.7, 1.0)
    baseline_probability: float = 0.05
    batch_size: int = 2_000
    ia_target_fraction: float = 0.05
    seed: int = 42

    def __post_init__(self) -> None:
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        # Validate nested spec and IHOptions invariants eagerly.
        self.to_spec()
        self.to_ih_options()

    def to_spec(self) -> SampleSpec:
        """Build the flat :class:`~pdstools.sample_data.SampleSpec` for this config."""
        return simple_spec(
            n_actions=self.n_actions,
            treatments_per_action=self.treatments_per_action,
            baseline_probability=self.baseline_probability,
        )

    def to_ih_options(self) -> IHOptions:
        """Build the :class:`~pdstools.sample_data.IHOptions` for this config."""
        return IHOptions(
            prediction_accuracy=self.prediction_accuracy,
            eligibility_pass=self.eligibility_pass,
            applicability_pass=self.applicability_pass,
            suitability_pass=self.suitability_pass,
            post_arbitration_survival=self.post_arbitration_survival,
            value_coverage=self.value_coverage,
            context_coverage=self.context_coverage,
            lever_coverage=self.lever_coverage,
            value_range=self.value_range,
            context_range=self.context_range,
            lever_range=self.lever_range,
            candidates_per_decision=None,
            ia_target_fraction=self.ia_target_fraction,
            include_diagnostics=True,
        )


SIMULATION_PRESETS: dict[str, SimulationConfig] = {
    "Healthy NBA": SimulationConfig(),
    "Empathetic NBA": SimulationConfig(
        prediction_accuracy=0.65,
        value_coverage=0.0,
        context_coverage=0.0,
        lever_coverage=0.0,
    ),
    "Inverted Labels": SimulationConfig(
        prediction_accuracy=-0.85,
    ),
    "Over-Filtered": SimulationConfig(
        eligibility_pass=0.25,
        applicability_pass=0.35,
        suitability_pass=0.40,
    ),
    "Lever-Heavy": SimulationConfig(
        lever_coverage=1.0,
        lever_range=(0.05, 1.0),
        value_coverage=1.0,
        value_range=(0.3, 1.0),
    ),
    "Post-Arb Capped": SimulationConfig(
        post_arbitration_survival=0.20,
    ),
}
"""Named scenario presets demonstrating distinct Impact Analyzer failure modes."""


@dataclass(frozen=True)
class SimulationSnapshot:
    """Point-in-time diagnostic and Impact Analyzer summary from :class:`ImpactSimulator`."""

    config: SimulationConfig
    steps: int
    total_decisions: int
    total_impressions: int
    weighted_auc: float | None
    roc_fpr: tuple[float, ...]
    roc_tpr: tuple[float, ...]
    optionality_buckets: dict[str, int]
    mean_optionality: float
    priority_drivers: dict[str, float]
    funnel_rates: dict[str, float]
    experiment_summary: pl.DataFrame
    auc_history: tuple[tuple[int, float | None], ...] = ()


def _action_auc_and_roc(pos: list[int], neg: list[int]) -> tuple[float, list[float]]:
    """Compute unfolded AUC in ``[0.0, 1.0]`` and interpolated TPR on ``_ROC_FPR_GRID``."""
    total_pos = sum(pos)
    total_neg = sum(neg)
    fpr_points = [0.0]
    tpr_points = [0.0]
    cum_pos = 0
    cum_neg = 0
    auc = 0.0
    prev_fpr = 0.0
    prev_tpr = 0.0

    # Walk from highest propensity bin to lowest without folding < 0.5.
    for b in range(len(pos) - 1, -1, -1):
        p_b = pos[b]
        n_b = neg[b]
        if p_b == 0 and n_b == 0:
            continue
        cum_pos += p_b
        cum_neg += n_b
        fpr = cum_neg / total_neg
        tpr = cum_pos / total_pos
        auc += (fpr - prev_fpr) * (tpr + prev_tpr) * 0.5
        fpr_points.append(fpr)
        tpr_points.append(tpr)
        prev_fpr = fpr
        prev_tpr = tpr

    if fpr_points[-1] < 1.0 or tpr_points[-1] < 1.0:
        auc += (1.0 - prev_fpr) * (1.0 + prev_tpr) * 0.5
        fpr_points.append(1.0)
        tpr_points.append(1.0)

    interp_tpr: list[float] = []
    idx = 0
    last = len(fpr_points) - 1
    for target in _ROC_FPR_GRID:
        while idx < last - 1 and fpr_points[idx + 1] < target:
            idx += 1
        f0, f1 = fpr_points[idx], fpr_points[idx + 1]
        t0, t1 = tpr_points[idx], tpr_points[idx + 1]
        if f1 <= f0:
            interp_tpr.append(t1)
        else:
            frac = (target - f0) / (f1 - f0)
            interp_tpr.append(t0 + frac * (t1 - t0))

    return auc, interp_tpr


def _compute_experiment_summary(ia: ImpactAnalyzer) -> pl.DataFrame:
    """Compute per-experiment engagement & value lifts with 95% CIs."""
    raw = ia.summarize_experiments().collect()
    rows: list[dict] = []
    for row in raw.iter_rows(named=True):
        exp_name = row["Experiment"]
        impr_t = int(round(row["Impressions_Test"] or 0.0))
        impr_c = int(round(row["Impressions_Control"] or 0.0))
        acc_t = int(round(row["Accepts_Test"] or 0.0))
        acc_c = int(round(row["Accepts_Control"] or 0.0))
        vpi_t = row.get("ValuePerImpression_Test")
        vpi_c = row.get("ValuePerImpression_Control")

        if impr_t > 0 and impr_c > 0 and acc_c > 0:
            eng = calculate_engagement_lift(acc_t, impr_t, acc_c, impr_c)
            eng_lift: float | None = eng.lift
            eng_ci: float | None = eng.ci_95()
            eng_sig = eng.significant
        else:
            eng_lift = None
            eng_ci = None
            eng_sig = False

        if impr_t > 0 and impr_c > 0 and vpi_t is not None and vpi_c is not None and vpi_c > 0:
            rate_t = accept_rate(acc_t, impr_t)
            rate_c = accept_rate(acc_c, impr_c)
            av_t = vpi_t / rate_t if rate_t > 0 else 0.0
            av_c = vpi_c / rate_c if rate_c > 0 else 0.0
            se_t = value_se(acc_t, impr_t, av_t)
            se_c = value_se(acc_c, impr_c, av_c)
            val_lift_f = calculate_lift(vpi_t, vpi_c)
            val_se_f = lift_se(vpi_t, vpi_c, se_t, se_c)
            val_lift: float | None = val_lift_f
            val_ci: float | None = Z_95 * val_se_f
            val_sig = is_significant(val_lift_f, val_se_f)
        else:
            val_lift = None
            val_ci = None
            val_sig = False

        rows.append(
            {
                "Experiment": exp_name,
                "Engagement_Lift": eng_lift,
                "Engagement_CI": eng_ci,
                "Engagement_Significant": eng_sig,
                "Value_Lift": val_lift,
                "Value_CI": val_ci,
                "Value_Significant": val_sig,
                "Impressions_Test": impr_t,
                "Impressions_Control": impr_c,
                "Accepts_Test": acc_t,
                "Accepts_Control": acc_c,
            }
        )

    return pl.DataFrame(
        rows,
        schema={
            "Experiment": pl.Utf8(),
            "Engagement_Lift": pl.Float64(),
            "Engagement_CI": pl.Float64(),
            "Engagement_Significant": pl.Boolean(),
            "Value_Lift": pl.Float64(),
            "Value_CI": pl.Float64(),
            "Value_Significant": pl.Boolean(),
            "Impressions_Test": pl.Int64(),
            "Impressions_Control": pl.Int64(),
            "Accepts_Test": pl.Int64(),
            "Accepts_Control": pl.Int64(),
        },
    )


class ImpactSimulator:
    """Streaming Impact Analyzer simulator backed by :mod:`pdstools.sample_data`.

    Each call to :meth:`step` generates a new batch of synthetic Interaction
    History rows via :func:`~pdstools.sample_data.interaction_history`,
    aggregates Impact Analyzer actuals via
    :func:`~pdstools.sample_data._impact.impact_analyzer_data`, and updates
    direct diagnostic accumulators (response-weighted per-action unfolded AUC,
    arbitration optionality histogram, and priority drivers).

    Parameters
    ----------
    config : SimulationConfig or None, default None
        Initial simulation parameters. Defaults to ``SimulationConfig()``.
    """

    def __init__(self, config: SimulationConfig | None = None) -> None:
        self.config: SimulationConfig = config or SimulationConfig()
        self._world: SampleWorld
        self._ih_options: IHOptions
        self._batch_index: int = 0
        self._steps: int = 0
        self._total_decisions: int = 0
        self._total_impressions: int = 0
        self._decisions_with_pre_arb: int = 0
        self._decisions_with_offer: int = 0
        self._optionality_sum: int = 0
        self._optionality_buckets: dict[str, int] = {label: 0 for label in OPTIONALITY_BUCKET_LABELS}
        self._driver_counts: dict[str, int] = {label: 0 for label in PRIORITY_DRIVER_LABELS}
        self._action_pos: dict[str, list[int]] = {}
        self._action_neg: dict[str, list[int]] = {}
        self._auc_tick: int = 0
        self._auc_history: list[tuple[int, float | None]] = []
        self._ia_data: pl.DataFrame = pl.DataFrame(schema=_EMPTY_IA_SCHEMA)
        self._da_batches: deque[pl.DataFrame] = deque(maxlen=_MAX_DA_BATCHES)
        self._da_cache: DecisionAnalyzer | None = None
        self._rebuild_world()

    def _rebuild_world(self) -> None:
        self._world = sample_world(
            seed=self.config.seed,
            end="canonical",
            spec=self.config.to_spec(),
        )
        self._ih_options = self.config.to_ih_options()

    def reset(self, *, clear_auc_history: bool = True) -> None:
        """Clear accumulated history and restart from batch 0.

        Parameters
        ----------
        clear_auc_history : bool, default True
            When ``True``, also clears the AUC timeline history. Set to
            ``False`` when resetting metrics on a config change so the
            AUC trendline stays continuous across parameter adjustments.
        """
        self._batch_index = 0
        self._steps = 0
        self._total_decisions = 0
        self._total_impressions = 0
        self._decisions_with_pre_arb = 0
        self._decisions_with_offer = 0
        self._optionality_sum = 0
        self._optionality_buckets = {label: 0 for label in OPTIONALITY_BUCKET_LABELS}
        self._driver_counts = {label: 0 for label in PRIORITY_DRIVER_LABELS}
        self._action_pos = {}
        self._action_neg = {}
        if clear_auc_history:
            self._auc_tick = 0
            self._auc_history = []
        self._ia_data = pl.DataFrame(schema=_EMPTY_IA_SCHEMA)
        self._da_batches.clear()
        self._da_cache = None

    def update_config(self, config: SimulationConfig, *, reset: bool = True) -> None:
        """Apply a new :class:`SimulationConfig`.

        Parameters
        ----------
        config : SimulationConfig
            Updated parameters.
        reset : bool, default True
            When ``True``, clears accumulated history so metrics reflect only
            the new configuration (while preserving the AUC timeline so
            config-induced shifts remain visible). When ``False``, retains
            prior history to simulate mid-stream drift.
        """
        self.config = config
        self._rebuild_world()
        if reset:
            self.reset(clear_auc_history=False)

    def step(self, n_steps: int = 1) -> SimulationSnapshot:
        """Simulate ``n_steps`` additional batches and return the updated snapshot.

        Parameters
        ----------
        n_steps : int, default 1
            Number of batches to simulate (must be positive).

        Returns
        -------
        SimulationSnapshot
            Updated cumulative diagnostics and experiment summary.
        """
        if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 1:
            raise ValueError("n_steps must be a positive integer.")

        for _ in range(n_steps):
            ih_lf, da_lf = interaction_history_and_decisions(
                self._world,
                self.config.batch_size,
                options=self._ih_options,
                batch_index=self._batch_index,
                max_da_decisions=_DA_DECISIONS_PER_BATCH,
            )
            ih_df = ih_lf.collect()
            da_df = da_lf.collect()
            self._batch_index += 1
            self._steps += 1
            self._accumulate_batch(ih_df)
            if da_df.height > 0:
                self._da_batches.append(da_df)
            self._da_cache = None

        return self.snapshot()

    def _accumulate_batch(self, ih_df: pl.DataFrame) -> None:
        # 1. Aggregate Impact Analyzer actuals via shared sample_data helper.
        batch_ia = (
            impact_analyzer_data(ih_df.lazy())
            .group_by("SnapshotTime", "ControlGroup", "Channel")
            .agg(
                pl.col("Impressions").sum().alias("Impressions"),
                pl.col("Accepts").sum().alias("Accepts"),
                (pl.col("ValuePerImpression") * pl.col("Impressions")).sum().alias("_TotalValue"),
            )
            .with_columns((pl.col("_TotalValue") / pl.col("Impressions")).alias("ValuePerImpression"))
            .drop("_TotalValue")
            .collect()
        )
        if batch_ia.height > 0:
            if self._ia_data.height == 0:
                self._ia_data = batch_ia.select(_EMPTY_IA_SCHEMA.names())
            else:
                combined = pl.concat(
                    [
                        self._ia_data.with_columns(
                            (pl.col("ValuePerImpression") * pl.col("Impressions")).alias("_TotalValue")
                        ),
                        batch_ia.with_columns(
                            (pl.col("ValuePerImpression") * pl.col("Impressions")).alias("_TotalValue")
                        ),
                    ],
                    how="vertical",
                )
                self._ia_data = (
                    combined.group_by("SnapshotTime", "ControlGroup", "Channel")
                    .agg(
                        pl.col("Impressions").sum().alias("Impressions"),
                        pl.col("Accepts").sum().alias("Accepts"),
                        pl.col("_TotalValue").sum().alias("_TotalValue"),
                    )
                    .with_columns((pl.col("_TotalValue") / pl.col("Impressions")).alias("ValuePerImpression"))
                    .drop("_TotalValue")
                    .select(_EMPTY_IA_SCHEMA.names())
                )

        # 2. Decision-level optionality & funnel counts (1 row per pxInteractionID).
        impression_expr = pl.col("pyOutcome") == pl.col("pyDirection").replace_strict(IMPRESSION_OUTCOME)
        accept_expr = pl.col("pyOutcome") == pl.col("pyDirection").replace_strict(POSITIVE_OUTCOME)

        decisions = ih_df.group_by("pxInteractionID").agg(
            pl.col("Optionality").first().alias("Optionality"),
            impression_expr.any().alias("HasOffer"),
        )
        self._total_decisions += decisions.height
        for opt, has_offer in decisions.select("Optionality", "HasOffer").iter_rows():
            opt_int = int(opt) if opt is not None else 0
            self._optionality_sum += opt_int
            self._optionality_buckets[_optionality_bucket(opt_int)] += 1
            if opt_int >= 1:
                self._decisions_with_pre_arb += 1
            if has_offer:
                self._decisions_with_offer += 1

        # 3. Exposure-level per-action propensity bins & NBA priority drivers.
        exposures = (
            ih_df.filter(pl.col("pyOutcome") != "NoOffer")
            .group_by("ExposureID")
            .agg(
                pl.col("pyName").first().alias("Action"),
                pl.col("ModelPropensity").first().alias("Score"),
                pl.col("MktValue").first().alias("MktValue"),
                pl.col("PriorityDriver").first().alias("Driver"),
                impression_expr.any().alias("Impressed"),
                accept_expr.any().alias("Accepted"),
            )
            .filter(pl.col("Impressed"))
        )
        self._total_impressions += exposures.height

        for action, score, mkt_val, driver, accepted in exposures.select(
            "Action", "Score", "MktValue", "Driver", "Accepted"
        ).iter_rows():
            if action is not None and score is not None:
                b = min(_N_PROPENSITY_BINS - 1, max(0, int(float(score) * _N_PROPENSITY_BINS)))
                if action not in self._action_pos:
                    self._action_pos[action] = [0] * _N_PROPENSITY_BINS
                    self._action_neg[action] = [0] * _N_PROPENSITY_BINS
                if accepted:
                    self._action_pos[action][b] += 1
                else:
                    self._action_neg[action][b] += 1
            if mkt_val == "NBAHealth_NBA" and driver in self._driver_counts:
                self._driver_counts[driver] += 1

        weighted_auc, _ = self._compute_weighted_auc_and_roc()
        self._auc_tick += 1
        self._auc_history.append((self._auc_tick, weighted_auc))

    def _compute_weighted_auc_and_roc(self) -> tuple[float | None, tuple[float, ...]]:
        """Compute response-weighted unfolded AUC and interpolated ROC TPR."""
        total_weight = 0.0
        weighted_auc_sum = 0.0
        weighted_tpr = [0.0] * _ROC_GRID_POINTS

        for action, pos in self._action_pos.items():
            neg = self._action_neg[action]
            n_pos = sum(pos)
            n_neg = sum(neg)
            if n_pos <= 0 or n_neg <= 0:
                continue
            weight = float(n_pos + n_neg)
            auc_a, tpr_a = _action_auc_and_roc(pos, neg)
            weighted_auc_sum += weight * auc_a
            for i in range(_ROC_GRID_POINTS):
                weighted_tpr[i] += weight * tpr_a[i]
            total_weight += weight

        if total_weight > 0.0:
            return weighted_auc_sum / total_weight, tuple(v / total_weight for v in weighted_tpr)
        return None, _ROC_FPR_GRID

    def to_impact_analyzer(self) -> ImpactAnalyzer:
        """Return an :class:`ImpactAnalyzer` backed by the accumulated actuals."""
        return ImpactAnalyzer(self._ia_data.lazy())

    def to_decision_analyzer(self) -> DecisionAnalyzer:
        """Return a :class:`~pdstools.decision_analyzer.DecisionAnalyzer` backed by recent simulated decisions."""
        if self._da_cache is not None:
            return self._da_cache
        from ..decision_analyzer import DecisionAnalyzer
        from ..sample_data._ih import _DA_SCHEMA

        if self._da_batches:
            da_df = pl.concat(list(self._da_batches), how="vertical")
        else:
            da_df = pl.DataFrame(schema=_DA_SCHEMA)
        self._da_cache = DecisionAnalyzer(
            da_df.lazy(),
            sample_size=_MAX_DA_BATCHES * _DA_DECISIONS_PER_BATCH,
        )
        return self._da_cache

    def snapshot(self) -> SimulationSnapshot:
        """Compute a point-in-time :class:`SimulationSnapshot`."""
        weighted_auc, roc_tpr = self._compute_weighted_auc_and_roc()

        total_drivers = sum(self._driver_counts.values())
        if total_drivers > 0:
            priority_drivers = {k: self._driver_counts[k] / total_drivers for k in PRIORITY_DRIVER_LABELS}
        else:
            priority_drivers = {k: 0.0 for k in PRIORITY_DRIVER_LABELS}

        mean_opt = self._optionality_sum / self._total_decisions if self._total_decisions > 0 else 0.0
        funnel_rates = {
            "eligible": self.config.eligibility_pass,
            "pre_arb": self._decisions_with_pre_arb / self._total_decisions if self._total_decisions > 0 else 0.0,
            "post_arb": self._decisions_with_offer / self._total_decisions if self._total_decisions > 0 else 0.0,
        }

        return SimulationSnapshot(
            config=self.config,
            steps=self._steps,
            total_decisions=self._total_decisions,
            total_impressions=self._total_impressions,
            weighted_auc=weighted_auc,
            roc_fpr=_ROC_FPR_GRID,
            roc_tpr=roc_tpr,
            optionality_buckets=dict(self._optionality_buckets),
            mean_optionality=mean_opt,
            priority_drivers=priority_drivers,
            funnel_rates=funnel_rates,
            experiment_summary=_compute_experiment_summary(self.to_impact_analyzer()),
            auc_history=tuple(self._auc_history),
        )


# ---------------------------------------------------------------------------
# Compact diagnostic plot helpers
# ---------------------------------------------------------------------------


@overload
def plot_weighted_roc(
    snapshot: SimulationSnapshot,
    *,
    title: str | None = ...,
    return_df: Literal[False] = ...,
) -> Figure: ...


@overload
def plot_weighted_roc(
    snapshot: SimulationSnapshot,
    *,
    title: str | None = ...,
    return_df: Literal[True],
) -> pl.DataFrame: ...


def plot_weighted_roc(
    snapshot: SimulationSnapshot,
    *,
    title: str | None = None,
    return_df: bool = False,
) -> Figure | pl.DataFrame:
    """Plot the response-weighted per-action ROC curve (unfolded AUC in ``[0, 1]``)."""
    df = pl.DataFrame({"FPR": list(snapshot.roc_fpr), "TPR": list(snapshot.roc_tpr)})
    if return_df:
        return df

    import plotly.graph_objects as go

    auc = snapshot.weighted_auc
    if auc is None:
        line_color = "#8795A1"
        auc_label = "n/a"
    elif auc < 0.48:
        line_color = "#d62728"
        auc_label = f"{auc:.3f}"
    elif auc > 0.52:
        line_color = "#1F6BFF"
        auc_label = f"{auc:.3f}"
    else:
        line_color = "#8795A1"
        auc_label = f"{auc:.3f}"

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0.0, 1.0],
            y=[0.0, 1.0],
            mode="lines",
            line=dict(color="#CBD5E1", dash="dash", width=1.5),
            name="Random (0.50)",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=list(snapshot.roc_fpr),
            y=list(snapshot.roc_tpr),
            mode="lines",
            line=dict(color=line_color, width=2.5),
            fill="tonexty",
            fillcolor="rgba(214,39,40,0.12)" if (auc is not None and auc < 0.48) else "rgba(31,107,255,0.12)",
            name=f"Weighted ROC (AUC {auc_label})",
            hovertemplate="FPR: %{x:.2f}<br>TPR: %{y:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title or f"Weighted Per-Action ROC (AUC = {auc_label})",
        template="pega",
        showlegend=False,
        height=240,
        margin=dict(l=45, r=20, t=42, b=40),
        xaxis=dict(title="FPR", range=[0, 1], automargin=True),
        yaxis=dict(title="TPR", range=[0, 1], automargin=True),
    )
    return fig


@overload
def plot_auc_timeline(
    snapshot: SimulationSnapshot,
    *,
    window: int = ...,
    title: str | None = ...,
    return_df: Literal[False] = ...,
) -> Figure: ...


@overload
def plot_auc_timeline(
    snapshot: SimulationSnapshot,
    *,
    window: int = ...,
    title: str | None = ...,
    return_df: Literal[True],
) -> pl.DataFrame: ...


def plot_auc_timeline(
    snapshot: SimulationSnapshot,
    *,
    window: int = 20,
    title: str | None = None,
    return_df: bool = False,
) -> Figure | pl.DataFrame:
    """Plot response-weighted per-action AUC over simulation updates with a sliding window.

    Parameters
    ----------
    snapshot : SimulationSnapshot
        Snapshot containing ``auc_history``.
    window : int, default 20
        Maximum number of recent updates kept in view before the x-axis slides.
    title : str, optional
        Custom chart title. Defaults to ``"AUC over Time"``.
    return_df : bool, default False
        When ``True``, return the windowed Polars DataFrame instead of a Figure.
    """
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError("window must be a positive integer.")

    visible = snapshot.auc_history[-window:]
    steps = [step for step, _ in visible]
    aucs = [auc for _, auc in visible]
    df = pl.DataFrame(
        {"Update": steps, "AUC": aucs},
        schema={"Update": pl.Int64, "AUC": pl.Float64},
    )
    if return_df:
        return df

    import plotly.graph_objects as go

    from ..utils.metric_limits import MetricLimits

    line_color = "#111827"

    if steps:
        x_end = max(window, steps[-1])
        x_start = x_end - window + 1
    else:
        x_start, x_end = 1, window

    fig = go.Figure()

    limits = MetricLimits.get_limit_for_metric("ModelPerformance") or {}
    hard_min = limits.get("minimum")
    bp_min = limits.get("best_practice_min")
    bp_max = limits.get("best_practice_max")
    hard_max = limits.get("maximum")
    if None not in (hard_min, bp_min, bp_max, hard_max):
        bands = [
            (0.0, hard_min, "rgba(214, 39, 40, 0.08)"),
            (hard_min, bp_min, "rgba(255, 165, 0, 0.12)"),
            (bp_min, bp_max, "rgba(0, 128, 0, 0.08)"),
            (bp_max, hard_max, "rgba(255, 165, 0, 0.12)"),
            (hard_max, 1.0, "rgba(214, 39, 40, 0.08)"),
        ]
        for y0, y1, fillcolor in bands:
            fig.add_hrect(
                y0=y0,
                y1=y1,
                fillcolor=fillcolor,
                line_width=0,
                layer="below",
            )

    fig.add_hline(
        y=0.5,
        line_dash="dash",
        line_color="#94A3B8",
        line_width=1.25,
    )
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=aucs,
            mode="lines+markers",
            line=dict(color=line_color, width=2.25),
            marker=dict(size=5, color=line_color),
            name="Weighted AUC",
            hovertemplate="Update %{x}<br>AUC: %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title or "AUC over Time",
        template="pega",
        showlegend=False,
        height=240,
        margin=dict(l=45, r=20, t=42, b=40),
        xaxis=dict(
            title="Timeline",
            range=[x_start - 0.5, x_end + 0.5],
            tickformat="d",
            automargin=True,
        ),
        yaxis=dict(title="AUC", range=[0, 1], automargin=True),
    )
    return fig


@overload
def plot_optionality(
    snapshot: SimulationSnapshot,
    *,
    title: str | None = ...,
    return_df: Literal[False] = ...,
) -> Figure: ...


@overload
def plot_optionality(
    snapshot: SimulationSnapshot,
    *,
    title: str | None = ...,
    return_df: Literal[True],
) -> pl.DataFrame: ...


def plot_optionality(
    snapshot: SimulationSnapshot,
    *,
    title: str | None = None,
    return_df: bool = False,
) -> Figure | pl.DataFrame:
    """Plot the arbitration optionality histogram (surviving actions per decision)."""
    total = max(1, sum(snapshot.optionality_buckets.values()))
    buckets = list(OPTIONALITY_BUCKET_LABELS)
    counts = [snapshot.optionality_buckets.get(b, 0) for b in buckets]
    shares = [c / total for c in counts]
    df = pl.DataFrame({"Bucket": buckets, "Decisions": counts, "Share": shares})
    if return_df:
        return df

    import plotly.graph_objects as go

    colors = ["#d62728" if b == "0" else ("#ff7f0e" if b == "1" else "#1F6BFF") for b in buckets]
    fig = go.Figure(
        go.Bar(
            x=buckets,
            y=shares,
            marker_color=colors,
            text=[f"{s:.0%}" if s >= 0.01 else "" for s in shares],
            textposition="outside",
            hovertemplate="Actions: %{x}<br>Share: %{y:.1%}<br>Decisions: %{customdata:,}<extra></extra>",
            customdata=counts,
        )
    )
    fig.update_layout(
        title=title or "Optionality at Arbitration",
        template="pega",
        showlegend=False,
        height=240,
        margin=dict(l=45, r=20, t=42, b=40),
        xaxis=dict(
            title="Surviving actions",
            type="category",
            categoryorder="array",
            categoryarray=buckets,
            automargin=True,
        ),
        yaxis=dict(
            title="Decisions",
            tickformat=".0%",
            range=[0, min(1.0, max(shares, default=0.1) * 1.25 + 0.05)],
            automargin=True,
        ),
    )
    return fig


@overload
def plot_priority_drivers(
    snapshot: SimulationSnapshot,
    *,
    title: str | None = ...,
    return_df: Literal[False] = ...,
) -> Figure: ...


@overload
def plot_priority_drivers(
    snapshot: SimulationSnapshot,
    *,
    title: str | None = ...,
    return_df: Literal[True],
) -> pl.DataFrame: ...


def plot_priority_drivers(
    snapshot: SimulationSnapshot,
    *,
    title: str | None = None,
    return_df: bool = False,
) -> Figure | pl.DataFrame:
    """Plot the share of NBA winning offers driven by each arbitration factor (p, V, C, L)."""
    factors = list(PRIORITY_DRIVER_LABELS)
    shares = [snapshot.priority_drivers.get(f, 0.0) for f in factors]
    df = pl.DataFrame({"Factor": factors, "Share": shares})
    if return_df:
        return df

    import plotly.graph_objects as go

    color_map = {"p": "#1F6BFF", "V": "#2ca02c", "C": "#9467bd", "L": "#ff7f0e"}
    fig = go.Figure(
        go.Bar(
            x=factors,
            y=shares,
            marker_color=[color_map[f] for f in factors],
            text=[f"{s:.0%}" for s in shares],
            textposition="outside",
            hovertemplate="Factor %{x}: %{y:.1%}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title or "Priority Drivers (NBA Wins)",
        template="pega",
        showlegend=False,
        height=240,
        margin=dict(l=45, r=20, t=42, b=40),
        xaxis=dict(title="Prioritization Factor", automargin=True),
        yaxis=dict(
            title="Share",
            tickformat=".0%",
            range=[0, min(1.0, max(shares, default=0.1) * 1.25 + 0.05)],
            automargin=True,
        ),
    )
    return fig
