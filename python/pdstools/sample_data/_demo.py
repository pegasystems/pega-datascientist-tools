"""Public demo bundle over one shared sample world."""

from __future__ import annotations

import zipfile
from datetime import date
from functools import cache, cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from ._decisions import DEFAULT_DECISIONS
from ._explanations import DEFAULT_EXPLAINED
from ._plan import SamplePlan
from ._spec import DEFAULT_SPEC, SampleSpec
from ._world import DEFAULT_DAYS, DEFAULT_SEED, EndDate, SampleWorld, sample_world

if TYPE_CHECKING:
    import os

    import polars as pl

    from ..adm.ADMDatamart import ADMDatamart
    from ..decision_analyzer.DecisionAnalyzer import DecisionAnalyzer
    from ..explanations.Explanations import Explanations
    from ..ih.IH import IH
    from ..prediction.Prediction import Prediction
    from ..valuefinder.ValueFinder import ValueFinder

DEFAULT_INTERACTIONS = 100_000

_EXPORT_NAMES = {
    "model_data": "Data-Decision-ADM-ModelSnapshot_pyModelSnapshots",
    "predictor_data": "Data-Decision-ADM-PredictorBinningSnapshot_pyADMPredictorSnapshots",
    "prediction_data": "Data-DM-Snapshot_pyGetSnapshot",
    "ih_data": "Data-pxStrategyResult_pxInteractionHistory",
    "actuals_data": "Data-pxStrategyResult_Actuals",
}
_ACTUALS_COLUMNS = (
    "pyApplication",
    "pyIssue",
    "pyGroup",
    "pyName",
    "pyTreatment",
    "pyChannel",
    "pyDirection",
    "pyOutcome",
)
_INSTANCE_KEYS = {
    "model_data": ("pyModelID", "pySnapshotTime"),
    "predictor_data": ("pyModelID", "pySnapshotTime", "pyPredictorName", "pyBinIndex"),
    "prediction_data": ("pyModelId", "pySnapShotTime", "pySnapshotType", "pyName", "pyDataUsage"),
}
_SNAPSHOT_SUFFIX = "GeneratedDemoData"
_SNAPSHOT_END = date(2026, 11, 15)
_SNAPSHOT_NAMES = {
    view: f"{prefix}_{_SNAPSHOT_END:%Y%m%d}T235959_GMT_{_SNAPSHOT_SUFFIX}.zip"
    for view, prefix in _EXPORT_NAMES.items()
    if view != "actuals_data"  # the checked-in snapshot has the four views that pdstools reads
}
_MODEL_COLUMNS = (
    "ModelID",
    "Configuration",
    "ModelTechnique",
    "ActionID",
    "Issue",
    "Group",
    "Name",
    "Channel",
    "Direction",
    "TreatmentID",
    "Treatment",
    "Case",
)
_REPO_DATA_DIR = Path(__file__).parents[3] / "data"
_RAW_GITHUB_DATA_URL = "https://raw.githubusercontent.com/pegasystems/pega-datascientist-tools/master/data"


class DemoData:
    """Datamart, prediction and Interaction History views of one sample world.

    Views are built on first access, so asking only for the prediction does
    not pay for the datamart or the Interaction History. Create instances
    with :func:`demo_data`.
    """

    def __init__(
        self,
        world: SampleWorld | None,
        interactions: int = DEFAULT_INTERACTIONS,
        *,
        source: Literal["generated", "snapshot"] = "generated",
        decisions: int = DEFAULT_DECISIONS,
    ):
        self.world = world
        """The immutable world all generated views derive from; ``None`` for snapshots."""
        self.interactions = interactions
        """Number of decisions sampled for the Interaction History view."""
        self.decisions = decisions
        """Number of those decisions written to the Decision Analyzer view."""
        self.source = source
        """Whether the views are generated or loaded from the versioned snapshot."""

    @cached_property
    def datamart(self) -> ADMDatamart:
        """ADM model snapshots and predictor binning of the world."""
        from ..adm.ADMDatamart import ADMDatamart
        from ._adm import model_snapshots
        from ._binning import predictor_binning

        if self.source == "snapshot":
            return ADMDatamart.from_ds_export(
                model_filename=_SNAPSHOT_NAMES["model_data"],
                predictor_filename=_SNAPSHOT_NAMES["predictor_data"],
                base_path=_snapshot_base_path(),
            )
        if self.world is None:
            raise RuntimeError("Generated demo data requires a sample world.")
        return ADMDatamart(
            model_df=model_snapshots(self.world),
            predictor_df=predictor_binning(self.world),
        )

    @cached_property
    def prediction(self) -> Prediction:
        """Prediction Studio snapshots of the world."""
        from ..prediction.Prediction import Prediction
        from ._prediction import prediction_snapshots

        if self.source == "snapshot":
            return Prediction.from_ds_export(
                _SNAPSHOT_NAMES["prediction_data"],
                _snapshot_base_path(),
            )
        if self.world is None:
            raise RuntimeError("Generated demo data requires a sample world.")
        return Prediction(prediction_snapshots(self.world))

    @cached_property
    def ih(self) -> IH:
        """Interaction History sampled from the world."""
        from ..ih.IH import IH
        from ._ih import interaction_history, outcome_labels

        if self.source == "snapshot":
            return IH.from_ds_export(_snapshot_file("ih_data"))
        if self.world is None:
            raise RuntimeError("Generated demo data requires a sample world.")
        ih = IH(interaction_history(self.world, self.interactions))
        ih.outcome_labels_used = outcome_labels(self.world)
        return ih

    @cached_property
    def decision_analyzer(self) -> DecisionAnalyzer:
        """Decision funnel of a part of the Interaction History decisions.

        Explainability Extract v2 data for :attr:`decisions` of the decisions
        in :attr:`ih`, evenly spread over the window: the same interaction
        identifiers, and as ``OUTPUT`` rows exactly the exposures those
        decisions have in the Interaction History.
        """
        from ..decision_analyzer.DecisionAnalyzer import DecisionAnalyzer
        from ._decisions import decision_funnel

        if self.world is None:
            raise ValueError("Only generated demo data has a Decision Analyzer view.")
        return DecisionAnalyzer(decision_funnel(self.world, self.interactions, self.decisions))

    @cached_property
    def outcome_counts(self) -> pl.LazyFrame:
        """Daily counts per treatment (or action without treatments) and outcome, in the shape of the ``actuals`` table.

        :attr:`interaction_counts` with one row per outcome, in the outcome
        names of :attr:`ih`, as Pega Customer Decision Hub analytics read
        aggregated outcomes.
        """
        from ._actuals import outcome_counts

        if self.world is None:
            raise ValueError("Only generated demo data has outcome counts.")
        return outcome_counts(self.world)

    @cached_property
    def value_finder(self) -> ValueFinder:
        """The best action each customer of :attr:`ih` keeps at every engagement stage.

        Each customer is taken at its last decision in the window; the
        ``Arbitration`` row is the offer the Interaction History has for
        that interaction.
        """
        from ..valuefinder.ValueFinder import ValueFinder
        from ._valuefinder import value_finder

        if self.world is None:
            raise ValueError("Only generated demo data has a Value Finder view.")
        return ValueFinder(value_finder(self.world, self.interactions))

    @cached_property
    def subject_profiles(self) -> pl.LazyFrame:
        """The attributes of every customer the decisions of :attr:`ih` are drawn for.

        One row per customer, keyed by ``pySubjectID``, with the values the
        customer has in :meth:`explanation_rows`. It also holds the
        customers without an interaction.
        """
        from ._subjects import subject_profiles

        if self.world is None:
            raise ValueError("Only generated demo data has subject profiles.")
        return subject_profiles(self.world, self.interactions)

    @cached_property
    def score_distribution(self) -> pl.LazyFrame:
        """Score distributions of the predictions, in the ``Data-DM-Distribution`` shape.

        Per prediction of :attr:`prediction` and per day, week and month:
        the responses per tenth of the propensity, and the responses of the
        model control group. The daily totals are those of the prediction
        snapshots, and the control group is their Control arm.
        """
        from ._distribution import score_distributions

        if self.world is None:
            raise ValueError("Only generated demo data has a score distribution view.")
        return score_distributions(self.world)

    @cached_property
    def explanations(self) -> Explanations:
        """Explanations of the first Gradient Boost configuration that scores offers.

        See :meth:`explanations_of` for another configuration or sample size.
        """
        return self.explanations_of()

    def explanations_of(self, configuration: str | None = None, explained: int = DEFAULT_EXPLAINED) -> Explanations:
        """Explanations of offers that one Gradient Boost configuration scored.

        The offers are a part of those in :attr:`ih`; the contexts are models
        of the configuration in :attr:`datamart`, and a predictor contributes
        in proportion to its feature importance in the predictor binning of
        the same model.

        Parameters
        ----------
        configuration : str, optional
            Gradient Boost configuration to explain. Defaults to the first
            one of the specification that scores offers.
        explained : int, default 2000
            Number of scored offers to explain, evenly spread over the window.
        """
        from ._explanations import explanations

        if self.world is None:
            raise ValueError("Only generated demo data has an explanations view.")
        return explanations(self.world, self.interactions, configuration, explained)

    def explanation_rows(self, configuration: str | None = None, explained: int = DEFAULT_EXPLAINED) -> pl.LazyFrame:
        """Predictor contributions (SHAP values) behind :meth:`explanations_of`.

        One row per explained offer and model input, before aggregation:
        the value seen, its contribution and the propensity of the offer.
        """
        from ._explanations import explanation_rows

        if self.world is None:
            raise ValueError("Only generated demo data has an explanations view.")
        return explanation_rows(self.world, self.interactions, configuration, explained)

    @cached_property
    def interaction_counts(self) -> pl.LazyFrame:
        """Daily impressions and positive responses per treatment, or action without treatments.

        The aggregate counterpart of :attr:`ih`: drawn from the world at its
        full channel volumes instead of from sampled decisions, with one row
        per treatment and day, keyed by the action and treatment identifiers
        of the specification.
        """
        from ._counts import interaction_counts

        if self.world is None:
            raise ValueError("Only generated demo data has aggregate interaction counts.")
        return interaction_counts(self.world)

    @cached_property
    def models(self) -> pl.DataFrame:
        """The models of the world, keyed by the identifiers of the specification.

        One row per action-level model: its ``ModelID`` in the datamart
        view, the configuration, the action and treatment identifiers as
        the specification gave them, and ``Case``, the defect planted on the
        model by the specification's cases (``None`` for a healthy model).
        """
        import polars as pl

        from ._adm import _showcase_models, adm_models, seeded_cases

        if self.world is None:
            raise ValueError("Only generated demo data knows the models of its specification.")
        cases = seeded_cases(self.world)
        showcase = {m.model_id for m in _showcase_models(self.world.spec)}
        rows = [
            (
                m.model_id,
                m.context.configuration,
                m.technique,
                m.context.action_id,
                m.issue,
                m.group,
                m.name,
                m.context.channel,
                m.context.direction,
                m.context.treatment_id,
                m.treatment,
                cases.get(m.model_id) or m.naming_case or ("showcase" if m.model_id in showcase else None),
            )
            for m in adm_models(self.world.spec)
        ]
        return pl.DataFrame(rows, schema=dict.fromkeys(_MODEL_COLUMNS, pl.Utf8), orient="row")

    def write_parquet(self, path: str | os.PathLike = ".", *, explained: int = DEFAULT_EXPLAINED) -> dict[str, Path]:
        """Write the views without a Pega dataset export as Parquet files.

        The decision funnel, the explanations, the score distribution, the
        outcome counts and the subject profiles; :meth:`write_ds_export`
        writes the other views. The files can be read back with
        :meth:`pdstools.decision_analyzer.DecisionAnalyzer.from_decision_analyzer` and, per
        configuration folder, :meth:`pdstools.explanations.Explanations.from_aggregates`.

        Parameters
        ----------
        path : str or os.PathLike, default "."
            Existing or new directory to write into.
        explained : int, keyword-only, default 2000
            Number of scored offers to explain per Gradient Boost configuration.

        Returns
        -------
        dict[str, Path]
            Written file per view: ``decision_analyzer``, ``score_distribution``, ``outcome_counts``,
            ``subject_profiles`` and, for every
            Gradient Boost configuration that scores offers,
            ``explanations/<configuration>/contributions``, ``.../overall``
            and ``.../contextual``.
        """
        if self.world is None:
            raise ValueError("Only generated demo data can be written as Parquet files.")

        from ._actuals import outcome_counts
        from ._decisions import decision_funnel
        from ._distribution import score_distributions
        from ._explanations import explanation_aggregates, explanation_rows, gradient_boost_configurations
        from ._subjects import subject_profiles

        folder = Path(path)
        folder.mkdir(parents=True, exist_ok=True)
        files = {"decision_analyzer": folder / "decision_analyzer.parquet"}
        decision_funnel(self.world, self.interactions, self.decisions).collect().write_parquet(
            files["decision_analyzer"]
        )
        files["score_distribution"] = folder / "score_distribution.parquet"
        score_distributions(self.world).collect().write_parquet(files["score_distribution"])
        files["outcome_counts"] = folder / "actuals.parquet"
        outcome_counts(self.world).collect().write_parquet(files["outcome_counts"])
        files["subject_profiles"] = folder / "subject_profiles.parquet"
        subject_profiles(self.world, self.interactions).collect().write_parquet(files["subject_profiles"])
        for configuration in gradient_boost_configurations(self.world.spec):
            target = folder / "explanations" / configuration
            target.mkdir(parents=True, exist_ok=True)
            rows = explanation_rows(self.world, self.interactions, configuration, explained).collect()
            overall, contextual = explanation_aggregates(rows.lazy())
            for view, name, frame in (
                ("contributions", "CONTRIBUTIONS.parquet", rows),
                ("overall", "OVERVIEW.parquet", overall.collect()),
                ("contextual", "BY_CONTEXT.parquet", contextual.collect()),
            ):
                files[f"explanations/{configuration}/{view}"] = target / name
                frame.write_parquet(target / name)
        return files

    def write_ds_export(
        self,
        path: str | os.PathLike = ".",
        *,
        suffix: str | None = None,
    ) -> dict[str, Path]:
        """Write the demo views as Pega dataset export zips.

        Each file is a zip holding ``data.json`` in NDJSON format with
        datamart-style field names, named like a Pega dataset export with
        the last day of the window as timestamp. The snapshot records carry
        the class and the instance key of a real export (``pxObjClass``,
        ``pxInsName``, ``pzInsKey``), built from the keys of the record, so
        the same world writes the same keys. The aggregated outcome counts
        (:meth:`outcome_counts`) are written as well, one record per
        treatment, day and outcome with the number of events in
        ``AggregateCount``, the summed value in ``Value`` and the summed
        propensities in ``pyPropensity`` and ``FinalPropensity``. The files of the
        other views can be read back
        with :meth:`pdstools.ADMDatamart.from_ds_export`,
        :meth:`pdstools.Prediction.from_ds_export`, and
        :meth:`pdstools.IH.from_ds_export`.

        Parameters
        ----------
        path : str or os.PathLike, default "."
            Existing or new directory to write into.
        suffix : str or None, keyword-only, default None
            Optional suffix appended after the timestamp in each filename.

        Returns
        -------
        dict[str, Path]
            Written file per view: ``model_data``, ``predictor_data``,
            ``prediction_data``, ``ih_data`` and ``actuals_data``.

        Examples
        --------
        >>> from pdstools import demo_data
        >>> files = demo_data().write_ds_export("exports")
        >>> ADMDatamart.from_ds_export(files["model_data"].name, files["predictor_data"].name, "exports")
        """
        if self.world is None:
            raise ValueError("Only generated demo data can be written as a Pega export.")

        import polars as pl

        from ._adm import model_snapshots
        from ._binning import predictor_binning
        from ._ih import interaction_history
        from ._prediction import prediction_snapshots

        ih_frame = interaction_history(self.world, self.interactions).with_columns(
            pxOutcomeTime=pl.col("pxOutcomeTime").dt.strftime("%Y%m%dT%H%M%S%.3f GMT"),
        )
        application = self.world.spec.application
        frames = {
            "model_data": _with_instance_key("model_data", model_snapshots(self.world), application),
            "predictor_data": _with_instance_key("predictor_data", predictor_binning(self.world), application),
            "prediction_data": _with_instance_key("prediction_data", prediction_snapshots(self.world), application),
            "ih_data": ih_frame,
            "actuals_data": _actuals_export(self.world),
        }
        stamp = f"{self.world.dates[-1]:%Y%m%d}T235959_GMT"
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        written = {}
        for view, frame in frames.items():
            file_suffix = f"_{suffix}" if suffix else ""
            file = target / f"{_EXPORT_NAMES[view]}_{stamp}{file_suffix}.zip"
            with zipfile.ZipFile(file, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("data.json", _ndjson(frame))
            written[view] = file
        return written


def _snapshot_base_path() -> Path | str:
    if all((_REPO_DATA_DIR / filename).is_file() for filename in _SNAPSHOT_NAMES.values()):
        return _REPO_DATA_DIR
    return _RAW_GITHUB_DATA_URL


def _snapshot_file(view: str) -> Path | str:
    base_path = _snapshot_base_path()
    if isinstance(base_path, Path):
        return base_path / _SNAPSHOT_NAMES[view]
    return f"{base_path}/{_SNAPSHOT_NAMES[view]}"


def _with_instance_key(view: str, frame: pl.LazyFrame, application: str) -> pl.LazyFrame:
    """Add the class and instance key that a Pega dataset export has on every record."""
    import polars as pl

    obj_class = _EXPORT_NAMES[view].split("_", 1)[0]
    # A missing key part is empty in the key of a real export.
    parts = [pl.col(column).cast(pl.Utf8).fill_null("") for column in _INSTANCE_KEYS[view]]
    if view == "model_data":
        parts.append(pl.lit(application))
    name = pl.concat_str(parts, separator="!").str.to_uppercase()
    frame = frame.with_columns(pxObjClass=pl.lit(obj_class), pxInsName=name)
    if view == "model_data":
        frame = frame.with_columns(pxApplication=pl.lit(application))
    return frame.with_columns(pzInsKey=pl.concat_str(pl.lit(obj_class.upper()), pl.col("pxInsName"), separator=" "))


def _actuals_export(world: SampleWorld) -> pl.LazyFrame:
    """Outcome counts as records of an aggregated outcome dataset export."""
    import polars as pl

    from ._actuals import outcome_counts

    return outcome_counts(world).select(
        *_ACTUALS_COLUMNS[:1],
        pl.lit(world.spec.application_version).alias("pyApplicationVersion"),
        *_ACTUALS_COLUMNS[1:],
        pl.col("pxDecisionTime").dt.strftime("%Y%m%dT%H%M%S%.3f GMT").alias("pxOutcomeTime"),
        pl.col("record_count").cast(pl.Int64).alias("AggregateCount"),
        "Value",
        "pyPropensity",
        "FinalPropensity",
    )


def _ndjson(frame: pl.LazyFrame) -> bytes:
    lines = frame.collect().write_ndjson()
    return lines.encode()


@cache
def _cached_demo(world: SampleWorld, interactions: int, decisions: int) -> DemoData:
    return DemoData(world, interactions, decisions=decisions)


@cache
def _cached_snapshot_demo() -> DemoData:
    return DemoData(None, source="snapshot")


def demo_data(
    days: int | None = None,
    *,
    seed: int | None = DEFAULT_SEED,
    end: EndDate = None,
    scale: float = 1.0,
    interactions: int = DEFAULT_INTERACTIONS,
    source: Literal["generated", "snapshot"] = "generated",
    spec: SampleSpec = DEFAULT_SPEC,
    decisions: int = DEFAULT_DECISIONS,
    plan: SamplePlan | pl.DataFrame | pl.LazyFrame | str | Path | None = None,
) -> DemoData:
    """Synthetic CDH demo data: datamart, prediction, Interaction History and decisions.

    By default, all views come from one seeded synthetic world generated on
    demand, so models, predictions and interactions tell the same story.
    ``source="snapshot"`` instead loads the fixed, versioned Pega export zips
    stored in the repository or from its GitHub raw files. Snapshot mode is
    intended for application startup and only supports the fixed snapshot settings.
    Results are cached per process: repeated calls with the same arguments
    return the same object, so treat its views as read-only.

    Parameters
    ----------
    days : int or None, default None
        Window length in days; at least 56. ``None`` is 182 days, or with a
        plan the days from the plan's first day to the window end.
    seed : int or None, default 42
        Seed for reproducible data; ``None`` draws a random seed (not cached).
    end : date, "canonical" or None, default None
        Last day of the window, resolved to the Sunday on or before it.
        ``None`` uses the most recent completed Sunday, ``"canonical"`` pins
        Sunday 2000-07-02. IH experiment assignments follow calendar months,
        so changing the end date can also change the sampled interactions.
    scale : float, default 1.0
        Multiplier on response volumes.
    interactions : int, default 100000
        Number of decisions sampled for the Interaction History view.
    source : {"generated", "snapshot"}, default "generated"
        Generate data on demand, or load the fixed versioned snapshot. Snapshot
        mode uses 182 days ending 2026-11-15, seed 42, scale 1 and 100000
        interactions; custom generation options are not supported.
    spec : SampleSpec, default DEFAULT_SPEC
        Catalog the world is generated for: channels, model configurations,
        actions, treatments, predictors, timed stories and planted cases.
        The default is the built-in retail-banking catalog. Build your own
        from the records in :mod:`pdstools.sample_data`; ``stories=()`` and
        ``cases=()`` give a control world in which nothing is planted.
    decisions : int, default 5000
        Number of the sampled decisions written to the Decision Analyzer
        view, evenly spread over the window.
    plan : SamplePlan, pl.DataFrame, pl.LazyFrame, str, Path or None, default None
        Counts per day, channel and action that the data follows instead of
        its own volumes: a :class:`SamplePlan`, or a frame or file that
        :meth:`SamplePlan.from_frame` reads. The model snapshots, the
        prediction snapshots and the aggregated outcome counts take the
        impressions of the plan as given, and its positives and model
        performance when it has them. The sampled interactions and
        decisions follow the plan in proportion, not row by row. Without ``end``, the window
        ends on the first Sunday on or after the last day of the plan.

    Returns
    -------
    DemoData
        Bundle with ``datamart``, ``prediction``, ``ih`` and
        ``decision_analyzer`` views, built lazily on first access.

    Examples
    --------
    >>> from pdstools import demo_data
    >>> demo = demo_data()
    >>> demo.datamart.plot.bubble_chart()
    >>> demo.prediction.plot.performance_trend()
    >>> app_demo = demo_data(source="snapshot")
    >>> app_demo.datamart.plot.bubble_chart()

    The same views of another catalog, here the built-in one without its
    timed stories:

    >>> from dataclasses import replace
    >>> from pdstools.sample_data import DEFAULT_SPEC
    >>> quiet = demo_data(spec=replace(DEFAULT_SPEC, stories=()))
    >>> quiet.models.head()
    """
    if source not in ("generated", "snapshot"):
        raise ValueError("source must be either 'generated' or 'snapshot'.")
    if source == "snapshot":
        if (
            days not in (None, DEFAULT_DAYS)
            or plan is not None
            or seed != DEFAULT_SEED
            or end is not None
            or scale != 1.0
            or interactions != DEFAULT_INTERACTIONS
            or spec != DEFAULT_SPEC
            or decisions != DEFAULT_DECISIONS
        ):
            raise ValueError(
                "The stored demo snapshot has fixed settings: 182 days, seed 42, "
                "end date 2026-11-15, scale 1 and 100000 interactions.",
            )
        return _cached_snapshot_demo()

    if plan is not None and not isinstance(plan, SamplePlan):
        plan = SamplePlan.from_frame(plan)
    world = sample_world(seed=seed, days=days, end=end, scale=scale, spec=spec, plan=plan)
    if seed is None:
        return DemoData(world, int(interactions), decisions=int(decisions))
    return _cached_demo(world, int(interactions), int(decisions))
