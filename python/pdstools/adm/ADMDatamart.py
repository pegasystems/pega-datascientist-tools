from __future__ import annotations

__all__ = ["ADMDatamart"]

import colorsys
import datetime
import logging
import os
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import polars as pl
import polars.selectors as cs

from .. import pega_io
from ..pega_io.File import read_dataflow_output, read_ds_export
from ..utils import cdh_utils
from ..utils.cdh_utils import _polars_capitalize
from ..utils.cdh_utils._io import _DATABRICKS_MODEL_SNAPSHOTS_COLUMNS
from ..utils.cdh_utils._metrics import _auc_ci_from_binned_rows
from . import Schema
from .Aggregates import Aggregates
from .Analysis import Analysis
from .BinAggregator import BinAggregator
from .Plots import Plots
from .Reports import Reports
from .trees import AGB

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from ..utils.types import QUERY

logger = logging.getLogger(__name__)

_STANDARD_PREDICTOR_CATEGORY_COLORS = {
    "Customer": "#001F5F",
    "IH": "#10A5AC",
    "Primary": "#63666F",
    cdh_utils.CONTEXT_KEYS_CATEGORY: "#2E7D32",
    "Param": "#F76923",
    "Account": "#661D34",
    "External Model": "#DE4342",
}

# Colors for non-standard (custom) predictor categories. Deliberately chosen
# to be perceptually distinct from the standard category colors above — which
# cluster around navy, teal, grey, orange, wine and red — so a custom category
# never renders as a shaded-out variant of a standard one (e.g. an "Asset"
# category looking like a lighter "IH" teal). Assigned in order.
_FALLBACK_PREDICTOR_CATEGORY_COLORS = [
    "#2CA02C",  # green
    "#9467BD",  # purple
    "#FFC836",  # gold
    "#E377C2",  # pink
    "#8C564B",  # brown
    "#BCBD22",  # olive
    "#5F67B9",  # periwinkle
]


def _fallback_predictor_category_color(index: int) -> str:
    """Return a distinct fallback color for the *index*-th custom category.

    The first colors come from the curated
    :data:`_FALLBACK_PREDICTOR_CATEGORY_COLORS` palette. Once that is
    exhausted, additional colors are generated on the fly using golden-angle
    hue rotation. This keeps the common case (a handful of categories) on the
    hand-picked palette while imposing no hard limit on the number of custom
    predictor categories — every category still gets its own distinct color.

    Parameters
    ----------
    index : int
        Zero-based position of the custom category among all custom
        (non-standard) categories.

    Returns
    -------
    str
        A hex color string, e.g. ``"#2CA02C"``.
    """
    palette = _FALLBACK_PREDICTOR_CATEGORY_COLORS
    if index < len(palette):
        return palette[index]

    # Golden-angle hue rotation spreads generated hues as evenly as possible,
    # so consecutively-assigned colors stay visually distinct for any count.
    golden_angle = 0.6180339887498949
    hue = (0.11 + (index - len(palette) + 1) * golden_angle) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.6, 0.8)
    return f"#{round(r * 255):02X}{round(g * 255):02X}{round(b * 255):02X}"


class ADMDatamart:
    """Monitor and analyze ADM data from the Pega Datamart.

    To initialize this class, either
    1. Initialize directly with the model_df and predictor_df polars LazyFrames
    2. Use one of the class methods: `from_ds_export`, `from_s3`, `from_dataflow_export` etc.

    This class will read in the data from different sources, properly structure them
    from further analysis, and apply correct typing and useful renaming.

    There is also a few "namespaces" that you can call from this class:

    - `.plot` contains ready-made plots to analyze the data with
    - `.aggregates` contains mostly internal data aggregations queries
    - `.agb` contains analysis utilities for Adaptive Gradient Boosting models
    - `.analysis` contains programmatic health findings and diagnostics
    - `.generate` leads to some ready-made reports, such as the Health Check
    - `.bin_aggregator` allows you to compare the bins across various models

    Parameters
    ----------
    model_df : pl.LazyFrame, optional
        The Polars LazyFrame representation of the model snapshot table.
    predictor_df : pl.LazyFrame, optional
        The Polars LazyFrame represenation of the predictor binning table.
    query : QUERY, optional
        An optional query to apply to the input data.
        For details, see :meth:`pdstools.utils.cdh_utils._apply_query`.
    extract_pyname_keys : bool, default = True
        Whether to extract extra keys from the `pyName` column.
        In older Pega versions, this contained pyTreatment among other
        (customizable) fields. By default True

    Examples
    --------
    >>> from pdstools import ADMDatamart
    >>> from glob import glob
    >>> dm = ADMDatamart(
             model_df = pl.scan_parquet('models.parquet'),
             predictor_df = pl.scan_parquet('predictors.parquet')
             query = {"Configuration":["Web_Click_Through"]}
             )
    >>> dm = ADMDatamart.from_ds_export(base_path='/my_export_folder')
    >>> dm = ADMDatamart.from_s3("pega_export", "model_snapshots.parquet")
    >>> dm = ADMDatamart.from_dataflow_export(glob("data/models*"), glob("data/preds*"))

    Note
    ----
    This class depends on two datasets:

    - `pyModelSnapshots` corresponds to the `model_data` attribute
    - `pyADMPredictorSnapshots` corresponds to the `predictor_data` attribute

    For instructions on how to download these datasets, please refer to the following
    article: https://docs.pega.com/bundle/platform/page/platform/decision-management/exporting-monitoring-database.html

    See Also
    --------
    pdstools.adm.Plots : The out of the box plots on the Datamart data
    pdstools.adm.Reports : Methods to generate the Health Check and Model Report
    pdstools.utils.cdh_utils._apply_query : How to query the ADMDatamart class and methods

    """

    model_data: pl.LazyFrame | None
    predictor_data: pl.LazyFrame | None
    combined_data: pl.LazyFrame | None
    plot: Plots
    aggregates: Aggregates
    agb: AGB
    analysis: Analysis
    """Programmatic health findings accessor."""
    generate: Reports
    bin_aggregator: BinAggregator
    first_action_dates: pl.LazyFrame | None

    def __init__(
        self,
        model_df: pl.LazyFrame | None = None,
        predictor_df: pl.LazyFrame | None = None,
        *,
        query: QUERY | None = None,
        extract_pyname_keys: bool = True,
    ) -> None:
        self.context_keys: list[str] = [
            "Channel",
            "Direction",
            "Issue",
            "Group",
            "Name",
        ]

        self.plot = Plots(datamart=self)
        self.aggregates = Aggregates(datamart=self)
        self.agb = AGB(datamart=self)
        self.analysis = Analysis(datamart=self)
        self.generate = Reports(datamart=self)
        self._agb_importance_models: pl.LazyFrame | None = None
        self._agb_summary_model_ids: list[str] = []

        logger.info("Validating ADM model data.")
        model_data_validated = self._validate_model_data(
            model_df,
            extract_pyname_keys=extract_pyname_keys,
        )

        # First occurence of actions (before filtering!) kept here so we can derive the "New Actions"
        logger.info("Preparing ADM first action dates.")
        self.first_action_dates = self._get_first_action_dates(model_data_validated)

        self.model_data = (
            cdh_utils._apply_query(model_data_validated, query) if model_data_validated is not None else None
        )

        # NOTE: model and predictor data are validated independently. When a
        # query is supplied it filters model_data only — predictor_data may
        # contain rows for ModelIDs no longer in the filtered model_data.
        # Downstream joins handle this; revisit if a stricter intersection
        # is needed.
        logger.info("Validating ADM predictor data.")
        self.predictor_data = self._validate_predictor_data(predictor_df)

        logger.info("Preparing combined ADM data.")
        self.combined_data = self.aggregates._combine_data(
            self.model_data,
            self.predictor_data,
        )
        self.bin_aggregator = BinAggregator(datamart=self)

    def _get_first_action_dates(
        self,
        df: pl.LazyFrame | None,
    ) -> pl.LazyFrame | None:
        if df is None:
            return df
        return df.group_by("Name").agg(ActionFirstSnapshotTime=pl.col("SnapshotTime").min()).sort("Name")

    def _require_model_data(self) -> pl.LazyFrame:
        """Return ``model_data`` or raise a clear error if it isn't loaded.

        Use this in any method that fundamentally needs model data — it
        eliminates ``Optional`` narrowing at every call site and gives the
        user an actionable error instead of an opaque ``AttributeError``
        on ``None``.
        """
        if self.model_data is None:
            raise ValueError(
                "This operation requires model data, but no model_df was provided when constructing this ADMDatamart.",
            )
        return self.model_data

    def _require_predictor_data(self) -> pl.LazyFrame:
        """Return ``predictor_data`` or raise a clear error if it isn't loaded.

        See :meth:`_require_model_data` for rationale.
        """
        if self.predictor_data is None:
            raise ValueError(
                "This operation requires predictor data, but no predictor_df "
                "was provided when constructing this ADMDatamart.",
            )
        return self.predictor_data

    def _require_first_action_dates(self) -> pl.LazyFrame:
        """Return ``first_action_dates`` or raise a clear error.

        ``first_action_dates`` is derived from ``model_data`` during
        construction, so it's only ``None`` when no model data was supplied.
        """
        if self.first_action_dates is None:
            raise ValueError(
                "This operation requires first action dates, which are derived "
                "from model data — but no model_df was provided when "
                "constructing this ADMDatamart.",
            )
        return self.first_action_dates

    @classmethod
    def from_ds_export(
        cls,
        model_filename: str | None = None,
        predictor_filename: str | None = None,
        base_path: os.PathLike | str = ".",
        *,
        query: QUERY | None = None,
        extract_pyname_keys: bool = True,
        infer_schema_length: int = 10000,
    ):
        """Import the ADMDatamart class from a Pega Dataset Export

        Parameters
        ----------
        model_filename : Optional[str], optional
            The full path or name (if base_path is given) to the model snapshot files,
            by default None
        predictor_filename : Optional[str], optional
            The full path or name (if base_path is given) to the predictor binning
            snapshot files, by default None
        base_path : Union[os.PathLike, str], optional
            A base path to provide so that we can automatically find the most recent
            files for both the model and predictor snapshots, if model_filename and
            predictor_filename are not given as full paths, by default "."
        query : Optional[QUERY], optional
            An optional argument to filter out selected data, by default None
        extract_pyname_keys : bool, optional
            Whether to extract additional keys from the `pyName` column, by default True
        infer_schema_length : int, optional
            Number of rows to scan when inferring the schema for CSV/JSON files.
            For large production datasets, increase this value (e.g., 200000) if columns
            are not being detected correctly. Higher values use more memory but provide
            more accurate schema detection. By default 10000

        Returns
        -------
        ADMDatamart
            The properly initialized ADMDatamart class

        Examples
        --------
        >>> from pdstools import ADMDatamart

        >>> # To automatically find the most recent files in the 'my_export_folder' dir:
        >>> dm = ADMDatamart.from_ds_export(base_path='/my_export_folder')

        >>> # To specify individual files:
        >>> dm = ADMDatamart.from_ds_export(
                model_df='/Downloads/model_snapshots.parquet',
                predictor_df = '/Downloads/predictor_snapshots.parquet'
                )

        >>> # To use a higher schema inference length for large datasets:
        >>> dm = ADMDatamart.from_ds_export(
                base_path='/my_export_folder',
                infer_schema_length=200000
                )

        Note
        ----
        By default, the dataset export in Infinity returns a zip file per table.
        You do not need to open up this zip file! You can simply point to the zip,
        and this method will be able to read in the underlying data.

        See Also
        --------
        pdstools.pega_io.File.read_ds_export : More information on file compatibility
        pdstools.utils.cdh_utils._apply_query : How to query the ADMDatamart class and methods

        """
        # "model_data"/"predictor_data" are magic keywords
        # to automatically find data files in base_path
        model_df = read_ds_export(
            model_filename or "model_data",
            base_path,
            infer_schema_length=infer_schema_length,
        )
        predictor_df = read_ds_export(
            predictor_filename or "predictor_data",
            base_path,
            infer_schema_length=infer_schema_length,
        )
        return cls(
            model_df,
            predictor_df,
            query=query,
            extract_pyname_keys=extract_pyname_keys,
        )

    @classmethod
    def from_s3(
        cls,
        bucket: str,
        model_key: str,
        predictor_key: str | None = None,
        *,
        region: str | None = None,
        boto3_client=None,
        query: QUERY | None = None,
        extract_pyname_keys: bool = True,
        infer_schema_length: int = 10000,
    ) -> "ADMDatamart":
        """Import the ADMDatamart class from objects stored in S3.

        Downloads the model snapshot (and optional predictor snapshot) from
        the given S3 bucket to a temporary directory, then delegates to
        :meth:`from_ds_export` for parsing.

        Parameters
        ----------
        bucket : str
            Name of the S3 bucket holding the export files.
        model_key : str
            S3 object key for the model snapshot file.
        predictor_key : str | None, optional
            S3 object key for the predictor binning snapshot file. If omitted,
            only the model data is loaded.
        region : str | None, optional
            AWS region name. Ignored if ``boto3_client`` is provided.
        boto3_client : optional
            Pre-configured ``boto3`` S3 client. Use this to inject custom
            credentials, endpoints, or sessions. When omitted, a default
            client is created via ``boto3.client("s3", region_name=region)``.
        query : QUERY | None, optional
            An optional argument to filter the data, by default None.
        extract_pyname_keys : bool, optional
            Whether to extract additional keys from the ``pyName`` column,
            by default True.
        infer_schema_length : int, optional
            Number of rows to scan when inferring the schema for CSV/JSON
            files. By default 10000.

        Returns
        -------
        ADMDatamart
            The properly initialized ADMDatamart class.

        Examples
        --------
        >>> from pdstools import ADMDatamart
        >>> dm = ADMDatamart.from_s3(
        ...     bucket="my-pega-exports",
        ...     model_key="datamart/model_snapshots.parquet",
        ...     predictor_key="datamart/predictor_snapshots.parquet",
        ... )

        Note
        ----
        ``boto3`` is an optional dependency; install the ``pega_io`` extra
        (or install ``boto3`` directly) before calling this method.

        See Also
        --------
        ADMDatamart.from_ds_export : Underlying parser for downloaded files.
        pdstools.pega_io.S3.S3Data : Async helper for bulk dataflow exports.

        """
        if boto3_client is None:
            try:
                import boto3
            except ImportError:
                from ..utils.namespaces import MissingDependenciesException

                raise MissingDependenciesException(
                    ["boto3"],
                    namespace="ADMDatamart.from_s3",
                    deps_group="pega_io",
                ) from None
            boto3_client = boto3.client("s3", region_name=region)

        import tempfile

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_filename = cls._download_from_s3(boto3_client, bucket, model_key, tmp_dir)
            predictor_filename = (
                cls._download_from_s3(boto3_client, bucket, predictor_key, tmp_dir)
                if predictor_key is not None
                else None
            )
            return cls.from_ds_export(
                model_filename=model_filename,
                predictor_filename=predictor_filename,
                base_path=tmp_dir,
                query=query,
                extract_pyname_keys=extract_pyname_keys,
                infer_schema_length=infer_schema_length,
            )

    @staticmethod
    def _download_from_s3(client, bucket: str, key: str, dest_dir: str) -> str:
        """Download a single S3 object into ``dest_dir`` and return its basename."""
        basename = os.path.basename(key) or key.replace("/", "_")
        local_path = os.path.join(dest_dir, basename)
        client.download_file(bucket, key, local_path)
        return basename

    @classmethod
    def from_dataflow_export(
        cls,
        model_data_files: Iterable[str] | str,
        predictor_data_files: Iterable[str] | str,
        *,
        query: QUERY | None = None,
        extract_pyname_keys: bool = True,
        cache_file_prefix: str = "",
        cache_directory: os.PathLike | str = "cache",
    ):
        """Read in data generated by a data flow, such as the Prediction Studio export.

        Dataflows are able to export data from and to various sources.
        As they are meant to be used in production, they are highly resiliant.
        For every partition and every node, a dataflow will output a small json file
        every few seconds. While this is great for production loads, it can be a bit
        more tricky to read in the data for smaller-scale and ad-hoc analyses.

        This method aims to make the ingestion of such highly partitioned data easier.
        It reads in every individual small json file that the dataflow has output,
        and caches them to a parquet file in the `cache_directory` folder.
        As such, if you re-run this method later with more data added since the last
        export, we will not read in from the (slow) dataflow files, but rather from the
        (much faster) cache.

        Parameters
        ----------
        model_data_files : Union[Iterable[str], str]
            A list of files to read in as the model snapshots
        predictor_data_files : Union[Iterable[str], str]
            A list of files to read in as the predictor snapshots
        query : Optional[QUERY], optional
            A, by default None
        extract_pyname_keys : bool, optional
            Whether to extract extra keys from the pyName column, by default True
        cache_file_prefix : str, optional
            An optional prefix for the cache files, by default ""
        cache_directory : Union[os.PathLike, str], optional
            Where to store the cached files, by default "cache"

        Returns
        -------
        ADMDatamart
            An initialized instance of the datamart class

        Examples
        --------
        >>> from pdstools import ADMDatamart
        >>> import glob
        >>> dm = ADMDatamart.from_dataflow_export(glob("data/models*"), glob("data/preds*"))

        See Also
        --------
        pdstools.utils.cdh_utils._apply_query : How to query the ADMDatamart class and methods
        glob : Makes creating lists of files much easier

        """
        model_data = read_dataflow_output(
            model_data_files,
            cache_file_prefix + "model_data",
            cache_directory=cache_directory,
        )

        predictor_data = read_dataflow_output(
            predictor_data_files,
            cache_file_prefix + "predictor_data",
            cache_directory=cache_directory,
        )
        return cls(
            model_df=model_data,
            predictor_df=predictor_data,
            query=query,
            extract_pyname_keys=extract_pyname_keys,
        )

    @classmethod
    def from_databricks_view(cls, df: pl.LazyFrame) -> "ADMDatamart":
        """Build an ADMDatamart from the Databricks model snapshots view.

        The input view is validated against the expected Databricks schema,
        then renamed and cast into the ADM model-data shape used by
        :class:`ADMDatamart`.

        Parameters
        ----------
        df : pl.LazyFrame
            The Polars LazyFrame containing the Databricks data.

        Returns
        -------
        ADMDatamart
            The initialised datamart. Use ``dm.model_data`` for the
            transformed frame.
        """

        databricks_to_pdstools = {
            "AppliesToClass": "pyAppliesToClass",
            "ModelID": "pyModelID",
            "Configuration": "pyConfigurationName",
            "Negatives": "pyNegatives",
            "Positives": "pyPositives",
            "ResponseCount": "pyResponseCount",
            "SnapshotDate": "pySnapshotTime",
            "Performance": "pyPerformance",
            "Channel": "pyChannel",
            "Direction": "pyDirection",
            "Issue": "pyIssue",
            "Group": "pyGroup",
            "Name": "pyName",
            "Treatment": "pyTreatment",
        }

        cdh_utils._validate_databricks_rename_map(
            databricks_to_pdstools,
            _DATABRICKS_MODEL_SNAPSHOTS_COLUMNS,
            "model snapshots",
            "_DATABRICKS_MODEL_SNAPSHOTS_COLUMNS",
        )

        adm_data = (
            cdh_utils._validate_databricks_model_snapshots(df)
            .rename(databricks_to_pdstools)
            .with_columns(
                pyTotalPredictors=pl.lit(None),
                pyActivePredictors=pl.lit(None),
            )
            .cast(
                {
                    "pyPerformance": pl.Float32,
                    "pyNegatives": pl.Int64,
                    "pyPositives": pl.Int64,
                    "pyResponseCount": pl.Int64,
                }
            )
        )
        return cls(model_df=adm_data, extract_pyname_keys=True)

    @classmethod
    def from_mock_data(
        cls,
        days: int = 182,
        *,
        seed: int | None = 42,
        end: datetime.date | Literal["canonical"] | None = None,
        scale: float = 1.0,
    ) -> ADMDatamart:
        """Create an ADMDatamart from the shared synthetic sample world.

        Daily model snapshots for 864 action-level models in seven model
        configurations (Web, Mobile, Email, Call Center and Omni; Naive Bayes
        and AGB), plus the predictor binning of the last snapshot. The data
        shows the stories of the demo world: Mobile models learning, a Mobile
        AGB challenger, a specialized Web model for lending offers with a
        stricter predictor set, action launches and retirements, and a few
        seeded stuck, weak and overfitting models.

        Parameters
        ----------
        days : int, default 182
            Number of daily snapshots; at least 56.
        seed : int or None, default 42
            Seed for reproducible data; ``None`` draws a random seed.
        end : date, "canonical" or None, default None
            Last snapshot date, resolved to the Sunday on or before it.
            ``None`` uses the most recent completed Sunday, ``"canonical"``
            pins Sunday 2000-07-02.
        scale : float, default 1.0
            Multiplier on response volumes.

        Returns
        -------
        ADMDatamart
            Datamart with model and predictor data.

        Examples
        --------
        >>> from pdstools import ADMDatamart
        >>> dm = ADMDatamart.from_mock_data()
        >>> dm.plot.bubble_chart()

        """
        from ..sample_data._adm import model_snapshots
        from ..sample_data._binning import predictor_binning
        from ..sample_data._world import sample_world

        world = sample_world(seed=seed, days=days, end=end, scale=scale)
        return cls(model_df=model_snapshots(world), predictor_df=predictor_binning(world))

    def _validate_model_data(
        self,
        df: pl.LazyFrame | None,
        extract_pyname_keys: bool = True,
    ) -> pl.LazyFrame | None:
        """Internal method to validate model data"""
        if df is None:
            logger.info("No model data available.")
            return df

        df = _polars_capitalize(df)
        schema = df.collect_schema()
        if extract_pyname_keys and "Name" in schema.names():
            df = cdh_utils._extract_keys(df)

        missing_context_columns = [col for col in ("Channel", "Direction") if col not in schema.names()]
        if missing_context_columns:
            df = df.with_columns(pl.lit(None, dtype=pl.Categorical).alias(col) for col in missing_context_columns)
            schema = df.collect_schema()

        if "Treatment" in schema.names():
            self.context_keys.append("Treatment")

        # Model technique (NaiveBayes or GradientBoost) added in '24 (US-648869 and related)
        if "ModelTechnique" not in schema.names():
            df = df.with_columns(
                ModelTechnique=pl.lit(None, dtype=pl.String),
            )
            schema = df.collect_schema()
        self.context_keys = [k for k in self.context_keys if k in schema.names()]

        # Issue #667: AGB models emit an additional "totals" row per configuration
        # with empty context keys. It duplicates aggregated data and can carry a
        # miscomputed AUC. Pega reporting filters it out — do the same here so all
        # downstream consumers see consistent data. Only filter when ModelTechnique
        # is known (not null) — otherwise empty context could be a genuine data
        # issue worth surfacing.
        agb_context_cols = [c for c in ("Issue", "Group", "Name", "Treatment") if c in schema.names()]
        if agb_context_cols:
            empty_context = pl.all_horizontal(
                [(pl.col(c).is_null() | (pl.col(c) == "")) for c in agb_context_cols],
            )
            is_agb = (pl.col("ModelTechnique") == "GradientBoost").fill_null(False)
            if "Configuration" in schema and df.filter(is_agb & empty_context).select(pl.len()).collect().item():
                self._agb_importance_models, self._agb_summary_model_ids = self._agb_configuration_models(
                    df, is_agb, empty_context
                )
            df = df.filter(~(is_agb & empty_context))

        # After the summary-row filter above, which relies on empty context keys:
        # missing or null context keys become "Unknown", so every model groups
        # into a channel, direction, issue, group and action.
        df = df.with_columns(
            pl.col(c).fill_null("Unknown")
            for c in ("Channel", "Direction", "Issue", "Group", "Name")
            if c in schema.names()
        )

        snapshot_type = schema.get("SnapshotTime")
        if snapshot_type is None or not snapshot_type.is_temporal():  # pl.Datetime
            df = df.with_columns(
                SnapshotTime=cdh_utils.parse_pega_date_time_formats(),
            ).sort("SnapshotTime", "ModelID")
        else:
            df = df.with_columns(pl.col("SnapshotTime").cast(pl.Datetime)).sort(
                "SnapshotTime",
                "ModelID",
            )

        df = df.with_columns(
            SuccessRate=(pl.col("Positives") / pl.col("ResponseCount")).fill_nan(
                pl.lit(0),
            ),
            IsUpdated=((pl.col("ResponseCount").diff(1) != 0) | (pl.col("Positives").diff(1) != 0))
            .fill_null(True)
            .over("ModelID"),
        ).with_columns(
            LastUpdate=pl.when("IsUpdated").then("SnapshotTime").forward_fill().over("ModelID"),
        )

        df = cdh_utils._apply_schema_types(df, Schema.ADMModelSnapshot)

        return self._normalize_performance_scale(df)

    @staticmethod
    def _agb_configuration_models(
        df: pl.LazyFrame,
        is_agb: pl.Expr,
        empty_context: pl.Expr,
    ) -> tuple[pl.LazyFrame, list[str]]:
        """Map AGB action models to the summary model of their configuration.

        AGB writes, next to the action-level models, one configuration-level
        summary model (empty context keys) whose predictor importance is the
        global importance of the configuration. Only configurations with
        exactly one summary model are mapped; otherwise the link is ambiguous.

        Returns
        -------
        tuple[pl.LazyFrame, list[str]]
            ``ModelID`` and ``_ConfigurationModelID`` of the mapped action
            models, and the IDs of all summary models.
        """
        summary_models = (
            df.filter(is_agb & empty_context)
            .group_by("Configuration")
            .agg(pl.col("ModelID").unique().alias("_ConfigurationModelID"))
            .collect()
        )
        ambiguous = summary_models.filter(pl.col("_ConfigurationModelID").list.len() > 1)
        if ambiguous.height > 0:
            logger.warning(
                "Not using configuration-level AGB predictor importance for %s: "
                "multiple summary models per configuration.",
                ", ".join(sorted(str(c) for c in ambiguous["Configuration"].to_list())),
            )
        unique_summary = (
            summary_models.filter(pl.col("_ConfigurationModelID").list.len() == 1)
            .with_columns(pl.col("_ConfigurationModelID").list.first())
            .lazy()
        )
        mapping = (
            df.filter(is_agb & ~empty_context)
            .select("ModelID", "Configuration")
            .unique()
            .join(unique_summary, on="Configuration")
            .select("ModelID", "_ConfigurationModelID")
        )
        summary_ids = [str(i) for ids in summary_models.get_column("_ConfigurationModelID").to_list() for i in ids]
        return mapping, summary_ids

    @staticmethod
    def _inherit_configuration_importance(
        df: pl.LazyFrame,
        configuration_models: pl.LazyFrame,
    ) -> pl.LazyFrame:
        """Add the configuration-level AGB importance to action predictor rows.

        Action-level AGB models hold their context keys constant, so those
        report zero importance there, and the other importances are rescaled
        without them. The configuration summary model carries the global
        importance of all predictors. Its values are stored on the action rows
        as ``ConfigurationImportance`` and ``ConfigurationActive`` so that
        report caches and filtered datamarts, which never contain summary
        models, keep them. Summary and action snapshots are matched on
        ``SnapshotTime``.

        Parameters
        ----------
        df : pl.LazyFrame
            Validated predictor binning data, including summary models.
        configuration_models : pl.LazyFrame
            ``ModelID`` and ``_ConfigurationModelID`` as returned by
            :meth:`_agb_configuration_models`.

        Returns
        -------
        pl.LazyFrame
            ``df`` with ``ConfigurationImportance`` and ``ConfigurationActive``.
        """
        df = df.with_columns(pl.col("PredictorName").cast(pl.Utf8).alias("_PredictorName"))
        configuration_importance = (
            df.filter(pl.col("EntryType") != "Classifier")
            .select(
                pl.col("ModelID").alias("_ConfigurationModelID"),
                "_PredictorName",
                "SnapshotTime",
                pl.col("FeatureImportance").alias("ConfigurationImportance"),
                (pl.col("EntryType") == "Active").alias("ConfigurationActive"),
            )
            .unique(subset=["_ConfigurationModelID", "_PredictorName", "SnapshotTime"], keep="first")
        )
        inherited = configuration_models.join(configuration_importance, on="_ConfigurationModelID").drop(
            "_ConfigurationModelID"
        )
        return df.join(
            inherited,
            on=["ModelID", "_PredictorName", "SnapshotTime"],
            how="left",
            nulls_equal=True,
            maintain_order="left",
        ).drop("_PredictorName")

    def _validate_predictor_data(
        self,
        df: pl.LazyFrame | None,
    ) -> pl.LazyFrame | None:
        """Internal method to validate predictor data"""
        if df is None:
            logger.info("No predictor data available.")
            return df
        df = _polars_capitalize(df)
        schema = df.collect_schema()

        if "BinResponseCount" not in schema.names():
            df = df.with_columns(
                BinResponseCount=(pl.col("BinPositives") + pl.col("BinNegatives")),
            )
        df = df.with_columns(
            BinPropensity=pl.col("BinPositives") / pl.col("BinResponseCount"),
            BinAdjustedPropensity=((pl.col("BinPositives") + pl.lit(0.5)) / (pl.col("BinResponseCount") + pl.lit(1))),
        )
        snapshot_type = schema.get("SnapshotTime")
        if snapshot_type is None or not snapshot_type.is_temporal():  # pl.Datetime
            df = df.with_columns(SnapshotTime=cdh_utils.parse_pega_date_time_formats())

        if "PredictorCategory" not in schema.names():
            df = self.apply_predictor_categorization(
                df=df,
            )  # actual categorization not passed in?
            if df is None:
                raise ValueError("Predictor categorization returned no data.")
        else:
            # Caches written before context keys had their own category label
            # them "Primary"; upgrade that stale default.
            is_stale_context_key = (pl.col("PredictorCategory") == "Primary") & pl.col("PredictorName").cast(
                pl.Utf8
            ).is_in(list(cdh_utils.CONTEXT_KEY_PREDICTORS))
            df = df.with_columns(
                PredictorCategory=pl.when(is_stale_context_key)
                .then(pl.lit(cdh_utils.CONTEXT_KEYS_CATEGORY))
                .otherwise(
                    pl.coalesce(
                        "PredictorCategory",
                        cdh_utils.default_predictor_categorization(),
                    )
                ),
            )
        df = cdh_utils._apply_schema_types(df, Schema.ADMPredictorBinningSnapshot)

        if (
            self._agb_importance_models is not None
            and "FeatureImportance" in schema
            and "ConfigurationImportance" not in schema
        ):
            df = self._inherit_configuration_importance(df, self._agb_importance_models)
        if self._agb_summary_model_ids:
            # Like the summary models themselves (#667), drop their predictor rows.
            df = df.filter(~pl.col("ModelID").cast(pl.Utf8).is_in(self._agb_summary_model_ids))

        return self._normalize_performance_scale(df)

    @staticmethod
    def _normalize_performance_scale(df: pl.LazyFrame) -> pl.LazyFrame:
        """Normalize Performance from Pega's 50-100 scale to 0.5-1.0 scale."""
        if "Performance" not in df.collect_schema().names():
            return df
        return df.with_columns(
            Performance=pl.when(pl.col("Performance").is_finite() & (pl.col("Performance") > 1.0))
            .then(pl.col("Performance") / 100.0)
            .otherwise(pl.col("Performance")),
        )

    def apply_predictor_categorization(
        self,
        categorization: pl.Expr
        | Callable[..., pl.Expr]
        | dict[str, str | list[str]] = cdh_utils.default_predictor_categorization,
        *,
        use_regexp: bool = False,
        df: pl.LazyFrame | None = None,
    ):
        """Apply a new predictor categorization to the datamart tables

        In certain plots, we use the predictor categorization to indicate what 'kind'
        a certain predictor is, such as IH, Customer, etc. Call this method with a
        custom Polars Expression (or a method that returns one) or a simple mapping
        and it will be applied to the predictor data (and the combined dataset too).
        When the categorization provides no match, the existing categories are kept
        as they are.

        For a reference implementation of a custom predictor categorization,
        refer to `pdstools.utils.cdh_utils.default_predictor_categorization`.

        Parameters
        ----------
        categorization : Union[pl.Expr, Callable[..., pl.Expr], dict[str, Union[str, list[str]]]]
            A Polars Expression (or method that returns one) that returns the
            predictor categories. Should be based on Polars' when.then.otherwise syntax.
            Alternatively can be a dictionary of categories to (list of) string matches
            which can be either literal substring matches (the default) or regular expressions.
            By default, `pdstools.utils.cdh_utils.default_predictor_categorization` is used.
        use_regexp: bool, optional
            Treat the mapping patterns in the `categorization` dictionary as regular expressions
            rather than plain strings. When treated as regular expressions, they will be
            interpreted in non-strict mode, so invalid expressions will return in no match. See
            https://docs.pola.rs/api/python/stable/reference/series/api/polars.Series.str.contains.html
            for exact behavior of the regular expressions.
            By default, False
        df : Optional[pl.LazyFrame], optional
            A Polars Lazyframe to apply the categorization to.
            If not provided, applies it over the predictor data and combined datasets.
            By default, None

        See Also
        --------
        pdstools.utils.cdh_utils.default_predictor_categorization : The default method

        Examples
        --------
        >>> dm = ADMDatamart(my_data) #uses the OOTB predictor categorization

        >>> # Uses a custom Polars expression to set the categories
        >>> dm.apply_predictor_categorization(categorization=pl.when(
        >>> pl.col("PredictorName").cast(pl.Utf8).str.contains("Propensity")
        >>> ).then(pl.lit("External Model")
        >>> )

        >>> # Uses a simple dictionary to set the categories
        >>> dm.apply_predictor_categorization(categorization={
        >>> "External Model" : ["Score", "Propensity"]}
        >>> )

        """

        def categorization_dict_to_polars_expr(categorization):
            # Dynamically constructing when/otherwise expression
            # see https://stackoverflow.com/questions/78818920/how-to-generate-when-then-constructs-in-polars-dynamically
            expr: pl.Expr | None = None
            for key, values in categorization.items():
                if not isinstance(values, list):
                    values = [values]
                for value in values:
                    condition = (
                        pl.col("PredictorName")
                        .cast(pl.Utf8)
                        .str.contains(
                            value,
                            literal=not use_regexp,
                            strict=False,
                        )
                    )
                    branch = pl.when(condition).then(pl.lit(key))
                    expr = branch.otherwise(expr if expr is not None else None)
            if expr is None:
                raise ValueError("Categorization mapping must contain at least one pattern.")
            return expr

        categorization_expr: pl.Expr | None = None
        if isinstance(categorization, dict) and len(categorization) > 0:
            categorization_expr = categorization_dict_to_polars_expr(categorization)
        elif callable(categorization):
            categorization_expr = categorization()
        elif isinstance(categorization, pl.Expr):
            categorization_expr = categorization
        else:
            return df

        def set_categories(df):
            if "PredictorCategory" in df.collect_schema().names():
                predictor_mapping = (
                    df.filter(pl.col("EntryType") != "Classifier")
                    .select("PredictorName", "PredictorCategory")
                    .unique()
                    .with_columns(NewPredictorCategory=categorization_expr)
                    .with_columns(
                        DefaultPredictorCategory=cdh_utils.default_predictor_categorization().alias(
                            "DefaultPredictorCategory",
                        ),
                    )
                    .with_columns(
                        PredictorCategory=pl.coalesce(
                            "NewPredictorCategory",
                            "PredictorCategory",
                            "DefaultPredictorCategory",
                        ),
                    )
                    .drop("NewPredictorCategory", "DefaultPredictorCategory")
                )
                df = df.drop("PredictorCategory").join(
                    predictor_mapping,
                    on="PredictorName",
                    how="left",
                    maintain_order="left",
                )
            else:
                predictor_mapping = (
                    df.filter(pl.col("EntryType") != "Classifier")
                    .select(pl.col("PredictorName").unique())
                    .with_columns(PredictorCategory=categorization_expr)
                )
                df = df.join(predictor_mapping, on="PredictorName", how="left", maintain_order="left")
            return df

        if df is not None:
            return set_categories(df)

        if hasattr(self, "predictor_data") and self.predictor_data is not None:
            self.predictor_data = set_categories(self.predictor_data)
        if hasattr(self, "combined_data") and self.combined_data is not None:
            self.combined_data = set_categories(self.combined_data)
        self.__dict__.pop("unique_predictor_categories", None)
        self.__dict__.pop("predictor_category_color_map", None)

    def save_data(
        self,
        path: os.PathLike | str = ".",
        selected_model_ids: list[str] | None = None,
    ) -> tuple[Path | None, Path | None]:
        """Caches model_data and predictor_data to files.

        Parameters
        ----------
        path : str
            Where to place the files
        selected_model_ids : list[str]
            Optional list of model IDs to restrict to

        Returns
        -------
        (Optional[Path], Optional[Path]):
            The paths to the model and predictor data files

        """
        abs_path = Path(path).resolve()
        time = datetime.datetime.now().strftime("%Y%m%dT%H%M%S.%f")[:-3]
        modeldata_cache, predictordata_cache = None, None
        if self.model_data is not None:
            if selected_model_ids is None:
                modeldata_cache = pega_io.cache_to_file(
                    self.model_data,
                    abs_path,
                    name=f"cached_model_data_{time}",
                )
            else:
                modeldata_cache = pega_io.cache_to_file(
                    self.model_data.filter(pl.col("ModelID").is_in(selected_model_ids)),
                    abs_path,
                    name=f"cached_model_data_{time}",
                )
        if self.predictor_data is not None:
            if selected_model_ids is None:
                predictordata_cache = pega_io.cache_to_file(
                    self.predictor_data,
                    abs_path,
                    name=f"cached_predictor_data_{time}",
                )
            else:
                predictordata_cache = pega_io.cache_to_file(
                    self.predictor_data.filter(
                        pl.col("ModelID").is_in(selected_model_ids),
                    ),
                    abs_path,
                    name=f"cached_predictor_data_{time}",
                )

        return modeldata_cache, predictordata_cache

    def _unique_sorted_from_model_data(self, expr: pl.Expr, alias: str) -> list[str]:
        """Helper for the ``unique_*`` cached_properties on model data.

        Selects ``expr`` from ``model_data``, deduplicates and sorts it, then
        materialises to a Python ``list[str]``. Centralises both the
        ``Optional`` narrowing and the repeated ``select / unique / sort /
        collect / to_list`` chain.
        """
        return self._require_model_data().select(expr.unique().sort().alias(alias)).collect()[alias].to_list()

    @cached_property
    def unique_channels(self) -> list[str]:
        """Sorted list of unique channels in the data.

        Used for making the color schemes in different plots consistent.
        """
        return self._unique_sorted_from_model_data(pl.col("Channel"), "Channel")

    @cached_property
    def unique_configurations(self) -> list[str]:
        """Sorted list of unique configurations in the data.

        Used for making the color schemes in different plots consistent.
        """
        return self._unique_sorted_from_model_data(pl.col("Configuration"), "Configuration")

    @cached_property
    def unique_channel_direction(self) -> list[str]:
        """Sorted list of unique channel+direction combos in the data.

        Used for making the color schemes in different plots consistent.
        """
        return self._unique_sorted_from_model_data(
            pl.concat_str(pl.col("Channel"), pl.col("Direction"), separator="/"),
            "ChannelDirection",
        )

    @cached_property
    def unique_configuration_channel_direction(self) -> list[str]:
        """Sorted list of unique configuration+channel+direction combos.

        Used for making the color schemes in different plots consistent.
        """
        return self._unique_sorted_from_model_data(
            pl.concat_str(
                pl.col("Configuration"),
                pl.col("Channel"),
                pl.col("Direction"),
                separator="/",
            ),
            "ChannelDirection",
        )

    @cached_property
    def unique_predictor_categories(self) -> list[str]:
        """Sorted list of unique predictor categories in the data.

        Used for making the color schemes in different plots consistent.
        """
        return (
            self._require_predictor_data()
            .select(pl.col("PredictorCategory").unique().sort())
            .filter(pl.col("PredictorCategory").is_not_null())
            .collect()["PredictorCategory"]
            .to_list()
        )

    @cached_property
    def predictor_category_color_map(self) -> dict[str, str]:
        """Stable color mapping for predictor categories across all plots.

        Assigns fixed colors to standard ``PredictorCategory`` values found in
        the full dataset, and deterministic fallback colors to custom
        categories. This prevents the same category from receiving different
        colors when different subsets of categories appear in different chart
        partitions.

        Returns
        -------
        dict[str, str]
            Mapping from category name to hex color, e.g.
            ``{"Customer": "#001F5F", "IH": "#10A5AC", ...}``.
        """
        color_map: dict[str, str] = {}
        fallback_index = 0
        for category in self.unique_predictor_categories:
            if category in _STANDARD_PREDICTOR_CATEGORY_COLORS:
                color_map[category] = _STANDARD_PREDICTOR_CATEGORY_COLORS[category]
            else:
                color_map[category] = _fallback_predictor_category_color(fallback_index)
                fallback_index += 1

        return color_map

    @cached_property
    def has_single_snapshot(self) -> bool:
        """True when the model data contains only one unique SnapshotTime.

        Trend / over-time plots are meaningless with a single snapshot.
        Use this property to skip or replace those sections in reports.

        Examples
        --------
        >>> dm = ADMDatamart.from_ds_export(model_filename="models.parquet")
        >>> if dm.has_single_snapshot:
        ...     print("No trend data available")
        """
        return self._require_model_data().select(pl.col("SnapshotTime").n_unique()).collect().item() <= 1

    def get_last_data_for_report(self) -> pl.DataFrame:
        """Get the last snapshot of data formatted for report display.

        This method provides a standardized view of the most recent model data
        with formatting suitable for Health Check reports and other documents.
        It handles null values, type conversions, and creates useful combined
        columns like "Channel/Direction".

        Returns
        -------
        pl.DataFrame
            Collected DataFrame with the following transformations applied:
            - Categorical columns cast to strings
            - String and Null columns filled with "NA"
            - SuccessRate and Performance filled with 0 for nulls/NaNs
            - ResponseCount filled with 0 for nulls
            - Channel/Direction combined column created

        Examples
        --------
        >>> datamart = ADMDatamart.from_ds_export(model_filename="models.csv")
        >>> last_data = datamart.get_last_data_for_report()
        >>> # Use in reports without additional processing
        >>> active_models = last_data.filter(pl.col("ResponseCount") > 1000)
        """
        return (
            self.aggregates.last()
            .with_columns(pl.col(pl.Categorical).cast(pl.Utf8))
            .with_columns(
                [
                    pl.col(pl.Utf8).fill_null("NA"),
                    pl.col(pl.Null).fill_null("NA"),
                    pl.col("SuccessRate").fill_nan(0).fill_null(0),
                    pl.col("Performance").fill_nan(0).fill_null(0),
                    pl.col("ResponseCount").fill_null(0),
                    (pl.concat_str("Channel/Direction".split("/"), separator="/")).alias("Channel/Direction"),
                ]
            )
        ).collect()

    # min and max score (sum of log odds) per model, plus some extra summary statistics per model
    @classmethod
    def _minMaxScoresPerModel(cls, bin_data: pl.LazyFrame) -> pl.LazyFrame:
        minMaxScoresPerPredictor = (
            bin_data.filter(pl.col("EntryType") != "Inactive")
            .sort("BinIndex")
            .group_by(["ModelID", "PredictorName", "EntryType"], maintain_order=True)
            .agg(
                totalPos=pl.col("BinPositives").sum(),
                totalNeg=pl.col("BinNegatives").sum(),
                logOdds=cdh_utils.log_odds_polars("BinPositives", "BinNegatives"),
            )
            .with_columns(
                pl.col("logOdds").list.min().alias("logOddsMin"),
                pl.col("logOdds").list.max().alias("logOddsMax"),
            )
            .drop("logOdds")
        )

        return (
            minMaxScoresPerPredictor.group_by("ModelID", maintain_order=True)
            .agg(
                nActivePredictors=(pl.col("EntryType") == "Active").sum(),
                classifierLogOffset=(1.0 + pl.col.totalPos.filter(EntryType="Classifier").first()).log()
                - (1.0 + pl.col.totalNeg.filter(EntryType="Classifier").first()).log(),
                sumMinLogOdds=pl.col.logOddsMin.filter(EntryType="Active").sum(),
                sumMaxLogOdds=pl.col.logOddsMax.filter(EntryType="Active").sum(),
            )
            .with_columns(
                score_min=(pl.col.classifierLogOffset + pl.col.sumMinLogOdds) / (1 + pl.col.nActivePredictors),
                score_max=(pl.col.classifierLogOffset + pl.col.sumMaxLogOdds) / (1 + pl.col.nActivePredictors),
            )
        )

    def active_ranges(
        self,
        model_ids: str | list[str] | None = None,
        *,
        confidence_level: float = 0.95,
    ) -> pl.LazyFrame:
        """Calculate the active, reachable bins in classifiers.

        For Naive Bayes models, this method calculates the minimum and maximum
        score from predictor-bin log odds and maps that interval to the classifier
        bins. For AGB models, predictor-bin log odds do not represent the tree
        ensemble, so the active range spans the occupied classifier bins instead.

        It returns a LazyFrame with the score min/max, the min/max index, as well as the
        AUC as reported in the datamart data, when calculated from the full range, and when
        calculated from the reachable bins only.

        This information can be used in the Health Check documents or when verifying the
        AUC numbers from the datamart.

        AUC values and confidence-interval bounds are returned on the conventional
        0-to-1 scale. The AUC point estimate uses ``safe_range_auc`` semantics:
        values below 0.5 are reflected around 0.5 so the reported AUC stays in
        the 0.5-to-1.0 range. The ``AUC_ActiveRange_CI_Safe_Lower`` and
        ``AUC_ActiveRange_CI_Safe_Upper`` fields apply the same convention to the
        interval bounds. To display the AUC and safe bounds on Pega's 50-to-100
        scale, multiply them by 100. The raw ``AUC_ActiveRange_CI_Lower`` and
        ``AUC_ActiveRange_CI_Upper`` fields remain the regular clipped interval
        endpoints before that safe-range transform.
        The confidence-interval variance is expressed on the corresponding squared
        0-to-1 scale.

        Naive Bayes intervals are computed per model. AGB configurations share one
        fitted tree ensemble across issue, group, and action segments, so their
        occupied classifier-bin counts are pooled by configuration and a single
        conditional interval is attached to each segment. This interval quantifies
        validation-sample uncertainty conditional on the exported fitted ensemble;
        a single export cannot identify model-fit uncertainty.

        Parameters
        ----------
        model_ids : Optional[Union[str, list[str]]], optional
            An optional list of model id's, or just a single one, to report on. When
            not given, the information is returned for all models.
        confidence_level : float, default=0.95
            Two-sided confidence level used to compute the active-range AUC
            confidence interval.

        Returns
        -------
        pl.LazyFrame
            A table with all the index and AUC information for all the models with the following fields:

            Model Identification:
            - ModelID - The unique identifier for the model

            AUC Metrics:
            - AUC_Datamart - The AUC value as reported in the datamart
            - AUC_FullRange - The AUC calculated from the full range of bins in the classifier
            - AUC_ActiveRange - The AUC calculated from only the active/reachable bins
            - AUC_ActiveRange_CI_Estimate - The AUC estimate at the CI scope
            - AUC_ActiveRange_CI_Variance - The variance of the active-range AUC estimate; null when unavailable
            - AUC_ActiveRange_CI_Lower - Lower CI bound for active-range AUC
            - AUC_ActiveRange_CI_Upper - Upper CI bound for active-range AUC
            - AUC_ActiveRange_CI_Safe_Lower - Lower CI bound after applying Pega's safe AUC convention
            - AUC_ActiveRange_CI_Safe_Upper - Upper CI bound after applying Pega's safe AUC convention
            - AUC_ActiveRange_CI_Available - Whether CI could be estimated
            - AUC_ActiveRange_CI_Reason - Unavailable reason when CI is missing
            - AUC_ActiveRange_CI_Scope - ``model`` for Naive Bayes or ``configuration`` for AGB
            - AUC_ActiveRange_CI_IncludesModelFitUncertainty - Always false for exported classifier-bin intervals

            Classifier Information:
            - Bins - The total number of bins in the classifier
            - nActivePredictors - The number of active predictors in the model

            Log Odds Information (mostly for internal use):
            - classifierLogOffset - The log offset of the classifier (baseline log odds)
            - sumMinLogOdds - The sum of minimum log odds across all active predictors
            - sumMaxLogOdds - The sum of maximum log odds across all active predictors
            - score_min - The minimum score (normalized sum of log odds including classifier offset)
            - score_max - The maximum score (normalized sum of log odds including classifier offset)

            Active Range Information:
            - idx_min - The minimum bin index that can be reached given the current binning of all predictors
            - idx_max - The maximum bin index that can be reached given the current binning of all predictors

        """
        cdh_utils.validate_confidence_level(confidence_level)

        if isinstance(model_ids, str):
            query = pl.col("ModelID") == model_ids
        elif isinstance(model_ids, list):
            query = pl.col("ModelID").is_in(model_ids)
        else:
            query = None

        # Only take last binning snapshot per model ID. Usually there only is
        # one but it is configurable to have multiple. Also, sometimes the snapshot
        # time is null, due to import/export woes. This is problematic
        # for model data but here we just test for it and assume one snapshot.
        most_recent_binning_data = cdh_utils._apply_query(
            self._require_predictor_data().filter(
                (
                    # TODO consider using the "last" function of the aggregates
                    # last("predictor_data") instead of this, but that currently
                    # doesn't do that per Model ID. Probably should.
                    (pl.col("SnapshotTime").n_unique() == 1) | (pl.col("SnapshotTime") == pl.col("SnapshotTime").max())
                ).over("ModelID"),
            ),
            query,
            allow_empty=True,
        )

        if self.model_data is None:
            model_metadata = pl.LazyFrame(
                schema={
                    "ModelID": pl.String,
                    "Configuration": pl.String,
                    "ModelTechnique": pl.String,
                },
            )
        else:
            model_metadata = (
                self.model_data.sort("SnapshotTime")
                .group_by("ModelID")
                .agg(
                    pl.col("Configuration").cast(pl.String).last(),
                    pl.col("ModelTechnique").last(),
                )
            )
        agb_model_ids = model_metadata.filter(pl.col("ModelTechnique") == "GradientBoost").select("ModelID")

        if self.model_data is not None:
            bin_columns = most_recent_binning_data.collect_schema().names()
            deduplication_columns = [column for column in bin_columns if column != "BinIndex"]
            agb_binning_data = (
                most_recent_binning_data.join(
                    agb_model_ids,
                    on="ModelID",
                    how="semi",
                )
                .sort("BinIndex")
                .unique(
                    subset=deduplication_columns,
                    keep="first",
                    maintain_order=True,
                )
            )
            most_recent_binning_data = pl.concat(
                [
                    most_recent_binning_data.join(
                        agb_model_ids,
                        on="ModelID",
                        how="anti",
                    ),
                    agb_binning_data,
                ],
            )

        scores = self._minMaxScoresPerModel(
            most_recent_binning_data.join(
                agb_model_ids,
                on="ModelID",
                how="anti",
            ),
        )

        classifier_bins = (
            most_recent_binning_data.filter(EntryType="Classifier")
            .select(
                "ModelID",
                "BinIndex",
                AUC_Datamart=pl.col("Performance"),
                _ClassifierBound=pl.col("BinLowerBound").cast(pl.Float64),
                _ClassifierPositive=pl.col("BinPositives").cast(pl.Float64),
                _ClassifierNegative=pl.col("BinNegatives").cast(pl.Float64),
            )
            .sort("ModelID", "BinIndex")
            .join(model_metadata, on="ModelID", how="left", maintain_order="left")
            .join(scores, on="ModelID", how="left", maintain_order="left")
            .with_columns(
                _IsAGB=(pl.col("ModelTechnique") == "GradientBoost").fill_null(False),
            )
            .sort("ModelID", "BinIndex")
            .with_columns(
                Bins=pl.len().over("ModelID"),
                _ValidBounds=pl.col("_ClassifierBound").is_not_null().sum().over("ModelID"),
                _BinPosition=(pl.col("BinIndex").rank(method="ordinal").over("ModelID") - 1),
                _MinInsertion=(
                    pl.col("_ClassifierBound").is_not_null() & (pl.col("_ClassifierBound") <= pl.col("score_min"))
                )
                .sum()
                .over("ModelID"),
                _MaxInsertion=(
                    pl.col("_ClassifierBound").is_not_null() & (pl.col("_ClassifierBound") <= pl.col("score_max"))
                )
                .sum()
                .over("ModelID"),
                _Occupied=(pl.col("_ClassifierPositive") + pl.col("_ClassifierNegative")) > 0,
            )
            .with_columns(
                _OccupiedMin=pl.col("_BinPosition").filter(pl.col("_Occupied")).min().over("ModelID"),
                _OccupiedMax=pl.col("_BinPosition").filter(pl.col("_Occupied")).max().over("ModelID") + 1,
            )
            .with_columns(
                idx_min=pl.when(pl.col("_IsAGB"))
                .then(pl.col("_OccupiedMin"))
                .when(
                    pl.col("score_min").is_null() | (pl.col("_ValidBounds") == 0),
                )
                .then(None)
                .when(pl.col("_ValidBounds") == 1)
                .then(-1)
                .otherwise(
                    pl.max_horizontal(
                        1,
                        pl.min_horizontal(
                            "_MinInsertion",
                            "_ValidBounds",
                        ),
                    )
                    - 1,
                )
                .cast(pl.Int32),
                idx_max=pl.when(pl.col("_IsAGB"))
                .then(pl.col("_OccupiedMax"))
                .when(
                    pl.col("score_max").is_null() | (pl.col("_ValidBounds") == 0),
                )
                .then(None)
                .when(pl.col("_ValidBounds") == 1)
                .then(0)
                .otherwise(
                    pl.max_horizontal(
                        1,
                        pl.min_horizontal(
                            "_MaxInsertion",
                            "_ValidBounds",
                        ),
                    ),
                )
                .cast(pl.Int32),
            )
            .with_columns(
                _CIScopeKey=pl.when(pl.col("_IsAGB"))
                .then(pl.coalesce("Configuration", "ModelID"))
                .otherwise(pl.col("ModelID")),
            )
        )

        classifier_info = classifier_bins.group_by("ModelID").agg(
            AUC_Datamart=pl.col("AUC_Datamart").first(),
            Configuration=pl.col("Configuration").first(),
            ModelTechnique=pl.col("ModelTechnique").first(),
            Bins=pl.col("Bins").first(),
            nActivePredictors=pl.col("nActivePredictors").first(),
            classifierLogOffset=pl.when(pl.col("_IsAGB").first())
            .then(None)
            .otherwise(pl.col("classifierLogOffset").first()),
            sumMinLogOdds=pl.when(pl.col("_IsAGB").first()).then(None).otherwise(pl.col("sumMinLogOdds").first()),
            sumMaxLogOdds=pl.when(pl.col("_IsAGB").first()).then(None).otherwise(pl.col("sumMaxLogOdds").first()),
            score_min=pl.when(pl.col("_IsAGB").first()).then(None).otherwise(pl.col("score_min").first()),
            score_max=pl.when(pl.col("_IsAGB").first()).then(None).otherwise(pl.col("score_max").first()),
            idx_min=pl.col("idx_min").first(),
            idx_max=pl.col("idx_max").first(),
            _IsAGB=pl.col("_IsAGB").first(),
            _CIScopeKey=pl.col("_CIScopeKey").first(),
        )

        full_range_auc = _auc_ci_from_binned_rows(
            classifier_bins,
            group_col="ModelID",
            positive_col="_ClassifierPositive",
            negative_col="_ClassifierNegative",
            confidence_level=confidence_level,
        ).select(
            "ModelID",
            AUC_FullRange=pl.col("AUC"),
        )
        active_classifier_bins = classifier_bins.filter(
            (pl.col("_BinPosition") >= pl.col("idx_min")) & (pl.col("_BinPosition") < pl.col("idx_max")),
        )
        active_range_auc = _auc_ci_from_binned_rows(
            active_classifier_bins,
            group_col="ModelID",
            positive_col="_ClassifierPositive",
            negative_col="_ClassifierNegative",
            confidence_level=confidence_level,
        ).select(
            "ModelID",
            AUC_ActiveRange=pl.col("AUC"),
            _ActivePositiveCount=pl.col("_PositiveCount"),
            _ActiveNegativeCount=pl.col("_NegativeCount"),
        )
        agb_ci_bins = (
            active_classifier_bins.filter(pl.col("_IsAGB"))
            .group_by("_CIScopeKey", "_ClassifierBound")
            .agg(
                pl.col("_ClassifierPositive").sum(),
                pl.col("_ClassifierNegative").sum(),
            )
        )
        non_agb_ci_bins = active_classifier_bins.filter(~pl.col("_IsAGB")).select(
            "_CIScopeKey",
            "_ClassifierBound",
            "_ClassifierPositive",
            "_ClassifierNegative",
        )
        scoped_active_range_ci = _auc_ci_from_binned_rows(
            pl.concat([non_agb_ci_bins, agb_ci_bins]),
            group_col="_CIScopeKey",
            positive_col="_ClassifierPositive",
            negative_col="_ClassifierNegative",
            confidence_level=confidence_level,
        ).select(
            "_CIScopeKey",
            AUC_ActiveRange_CI_Estimate=pl.col("AUC"),
            AUC_ActiveRange_CI_Variance=pl.col("AUC_CI_Variance"),
            AUC_ActiveRange_CI_Lower=pl.col("AUC_CI_Lower"),
            AUC_ActiveRange_CI_Upper=pl.col("AUC_CI_Upper"),
            AUC_ActiveRange_CI_Safe_Lower=pl.col("AUC_CI_Safe_Lower"),
            AUC_ActiveRange_CI_Safe_Upper=pl.col("AUC_CI_Safe_Upper"),
            _CIPositiveCount=pl.col("_PositiveCount"),
            _CINegativeCount=pl.col("_NegativeCount"),
        )

        return (
            classifier_info.join(
                full_range_auc,
                on="ModelID",
                how="left",
            )
            .join(
                active_range_auc,
                on="ModelID",
                how="left",
            )
            .join(
                scoped_active_range_ci,
                on="_CIScopeKey",
                how="left",
            )
            .with_columns(
                AUC_ActiveRange_CI_Scope=pl.when(pl.col("_IsAGB"))
                .then(pl.lit("configuration"))
                .otherwise(pl.lit("model")),
                AUC_ActiveRange_CI_IncludesModelFitUncertainty=pl.lit(False),
                AUC_ActiveRange_CI_Available=pl.col(
                    "AUC_ActiveRange_CI_Variance",
                ).is_not_null(),
                AUC_ActiveRange_CI_Reason=pl.when(
                    pl.col("_IsAGB") & (pl.col("idx_min").is_null() | pl.col("idx_max").is_null()),
                )
                .then(pl.lit("empty_active_range"))
                .when(
                    pl.col("idx_min").is_null() | pl.col("idx_max").is_null(),
                )
                .then(pl.lit("missing_score_range"))
                .when(pl.col("AUC_ActiveRange").is_null())
                .then(pl.lit("empty_active_range"))
                .when(
                    (pl.col("_CIPositiveCount") <= 1) | (pl.col("_CINegativeCount") <= 1),
                )
                .then(pl.lit("insufficient_class_volume"))
                .when(pl.col("AUC_ActiveRange_CI_Variance").is_null())
                .then(pl.lit("variance_unavailable"))
                .otherwise(None),
            )
            .sort("ModelID")
            .drop(
                "_ActivePositiveCount",
                "_ActiveNegativeCount",
                "_CIPositiveCount",
                "_CINegativeCount",
                "_IsAGB",
                "_CIScopeKey",
            )
            .select(cs.starts_with("AUC"), ~cs.starts_with("AUC"))
            .select("ModelID", ~cs.starts_with("ModelID"))
        )
