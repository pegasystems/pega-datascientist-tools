from __future__ import annotations

import logging
from math import exp, isfinite, pi, sqrt
from typing import (
    TYPE_CHECKING,
    ClassVar,
    Literal,
    TypeVar,
    cast,
    overload,
)

import polars as pl
from typing_extensions import ParamSpec

from ..utils.cdh_utils import _apply_query, lazy_sample
from ..utils.namespaces import LazyNamespace
from ..utils.plot_utils import DEFAULT_PLOT_POINTS_PER_GROUP, downsample_distribution

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ..utils.plot_utils import Figure
    from ..utils.types import QUERY
    from .ValueFinder import ValueFinder

COLORSCALE_TYPES = list[tuple[float, str]] | list[str]

T = TypeVar("T", bound="Plots")
P = ParamSpec("P")


def _density_curve(values: Iterable[float]) -> tuple[list[float], list[float]]:
    """Estimate a Gaussian-kernel density curve.

    Parameters
    ----------
    values : Iterable[float]
        Values used to estimate the density.

    Returns
    -------
    tuple[list[float], list[float]]
        Grid coordinates and their estimated density. Empty input returns two
        empty arrays.
    """
    finite_values = [float(value) for value in values if isfinite(value)]
    if not finite_values:
        return [], []

    count = len(finite_values)
    mean = sum(finite_values) / count
    standard_deviation = sqrt(sum((value - mean) ** 2 for value in finite_values) / (count - 1)) if count > 1 else 0.0
    bandwidth = 1.06 * standard_deviation * count ** (-0.2)
    if not isfinite(bandwidth) or bandwidth <= 0:
        bandwidth = max(abs(mean) * 0.001, 0.001)

    lower = min(finite_values) - 3 * bandwidth
    upper = max(finite_values) + 3 * bandwidth
    x = [lower + (upper - lower) * index / 199 for index in range(200)]
    denominator = count * bandwidth * sqrt(2 * pi)
    y = [
        sum(exp(-0.5 * ((coordinate - value) / bandwidth) ** 2) for value in finite_values) / denominator
        for coordinate in x
    ]
    return x, y


class Plots(LazyNamespace):
    """Plots."""

    dependencies: ClassVar[list[str]] = ["plotly"]
    dependency_group = "adm"

    def __init__(self, vf: "ValueFinder"):
        self.vf = vf
        super().__init__()

    @overload
    def funnel_chart(
        self,
        by: str,
        query: QUERY | None = None,
        return_df: Literal[False] = False,
    ) -> Figure: ...

    @overload
    def funnel_chart(
        self,
        by: str,
        query: QUERY | None = None,
        return_df: Literal[True] = True,
    ) -> pl.LazyFrame: ...

    def funnel_chart(
        self,
        by: str = "Group",
        query: QUERY | None = None,
        return_df: bool = False,
    ):
        """Funnel chart."""
        df = _apply_query(self.vf.df, query)
        df = (
            df.group_by("Stage")
            .agg(pl.col(by).value_counts(sort=True, name="Count"))
            .explode(by, empty_as_null=True)
            .unnest(by)
            .sort("Stage")
        )
        if return_df:
            return df

        import plotly.express as px

        fig = px.funnel(
            df.with_columns(pl.col(pl.Categorical).cast(pl.Utf8)).collect(),
            y="Count",
            x="Stage",
            color=by,
            text=by,
            title=f"Distribution of {by if by != 'Name' else 'Action'}s over the stages",
            template="none",
        )

        fig.update_xaxes(categoryorder="array", categoryarray=self.vf.nbad_stages)
        fig.update_layout(legend_title_text=by)
        return fig

    def propensity_distribution(
        self,
        sample_size: int = 10_000,
        *,
        max_points_per_group: int | None = DEFAULT_PLOT_POINTS_PER_GROUP,
    ) -> Figure:
        """Plot the propensity distribution for each stage.

        Parameters
        ----------
        sample_size : int, default 10000
            Number of rows per stage used to estimate the density.
        max_points_per_group : int or None, default 250
            Maximum number of box-plot values per stage. ``None`` plots all
            sampled values.

        Returns
        -------
        Figure
            Propensity density and box plots.
        """
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        i = 0
        figs = make_subplots(
            rows=len(self.vf.nbad_stages),
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.005,
        )
        for stage in self.vf.nbad_stages:
            data = self.vf.df.filter(pl.col("Stage") == stage)
            cols = ["ModelPropensity"]
            sample = lazy_sample(data, sample_size).select(cols).drop_nulls().collect()
            x, y = _density_curve(sample["ModelPropensity"].to_list())
            plot_data = downsample_distribution(
                sample,
                value_column="ModelPropensity",
                max_points_per_group=max_points_per_group,
            )
            fig = go.Scatter(
                x=x,
                y=y,
                name=stage,
                showlegend=False,
                line_color="rgba(0,0,0)",
            )
            # TODO mind the size of plotly express boxes, see solution in ADM Datamart Plots
            boxy = go.Box(
                x=plot_data["ModelPropensity"],
                name=stage,
                y0=0,
                boxpoints="outliers",
            )
            figs.add_trace(fig, row=i + 1, col=1)
            figs.add_trace(boxy, row=i + 1, col=1)
            figs.update_yaxes(title_text="Density", row=i + 1, col=1)
            i += 1

        figs.update_xaxes(title_text="ModelPropensity", row=4, col=1)
        figs.update_layout(
            title_text="Propensity Distribution<br><sup>per NBAD stage</sup>",
            legend_title_text="Stage",
            height=800,
        )
        return figs

    def propensity_threshold(
        self,
        sample_size: int = 10_000,
        stage: str = "Eligibility",
        *,
        max_points_per_group: int | None = DEFAULT_PLOT_POINTS_PER_GROUP,
    ) -> Figure:
        """Plot propensity distributions against the configured threshold.

        Parameters
        ----------
        sample_size : int, default 10000
            Number of rows used to estimate the density.
        stage : str, default "Eligibility"
            Stage whose propensity values are plotted.
        max_points_per_group : int or None, default 250
            Maximum number of histogram values per propensity type. ``None``
            plots all sampled values.

        Returns
        -------
        Figure
            Propensity density and histogram plots.
        """
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        colors = ["#001F5F", "#10A5AC", "#F76923"]
        propensities = ["FinalPropensity", "Propensity", "ModelPropensity"]
        i = 0
        figs = make_subplots(rows=len(propensities), cols=1, shared_xaxes=True)
        yrange = [0, 15]
        data = lazy_sample(
            self.vf.df.filter(pl.col("Stage") == stage).select(propensities),
            sample_size,
        ).collect()

        for ptype in propensities:
            plotdf = data[ptype].drop_nulls().to_list()
            x, y = _density_curve(plotdf)
            plot_data = downsample_distribution(
                data.select(ptype),
                value_column=ptype,
                max_points_per_group=max_points_per_group,
            )
            figs.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    name=ptype,
                    showlegend=False,
                    line_color=colors[i],
                    hoverinfo="skip",
                ),
                row=i + 1,
                col=1,
            )
            figs.add_trace(
                go.Histogram(
                    x=plot_data[ptype].drop_nulls(),
                    name=ptype,
                    histnorm="probability density",
                    marker_color=colors[i],
                ),
                row=i + 1,
                col=1,
            )
            figs.update_yaxes(range=yrange, col=1, row=i + 1)
            figs.add_shape(
                type="line",
                x0=self.vf.threshold,
                x1=self.vf.threshold,
                y0=yrange[0],
                y1=yrange[1],
                line=dict(dash="dot"),
                col=1,
                row=i + 1,
            )
            i += 1
        figs.update_xaxes(
            title_text="Propensity",
            ticks="outside",
            showticklabels=True,
            row=3,
            col=1,
        )
        figs.update_yaxes(title_text="density", row=2, col=1)
        figs.update_layout(
            title_text=f"Propensity Distribution <br><sup>{stage} stage</sup>",
            title_x=0.1,
            legend_title="Type",
            height=800,
        )
        return figs

    def _get_thresholds(
        self,
        thresholds: Iterable[float] | None = None,
        quantiles: Iterable[float] | None = None,
        default: Iterable[float] | None = None,
    ) -> Iterable[float]:
        if thresholds is not None and quantiles is not None:
            raise ValueError("Please only supply thresholds OR quantiles, not both.")
        if thresholds is None and quantiles is None:
            return default or [self.vf.threshold]
        if thresholds is not None:
            return thresholds
        if quantiles is not None:
            return map(self.vf.aggregates.get_threshold_from_quantile, quantiles)
        raise ValueError  # pragma: no cover

    def pie_charts(
        self,
        *,
        thresholds: Iterable[float] | None = None,
        quantiles: Iterable[float] | None = None,
        rounding: int = 3,
    ):
        """Pie charts."""
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        thresholds = self._get_thresholds(thresholds, quantiles)
        df = pl.concat(
            [
                self.vf.aggregates.get_counts_for_threshold(th).with_columns(
                    Threshold=pl.lit(th).round(rounding),
                )
                for th in thresholds
            ],
        )
        colors = ["#219e3f", "#fca52e", "#cd001f"]
        fig = make_subplots(
            rows=1,
            cols=len(self.vf.nbad_stages),
            specs=[[{"type": "domain"}] * len(self.vf.nbad_stages)],
            subplot_titles=self.vf.nbad_stages,
        )
        steps = []
        last_threshold = 0.0
        default_n: int | None = None
        for i, ((stage, threshold), _df) in enumerate(
            df.group_by("Stage", "Threshold", maintain_order=True),
        ):
            stage, threshold = cast("str", stage), cast("float", threshold)
            n = i // len(self.vf.nbad_stages)
            default_n = n if threshold == self.vf.threshold else default_n
            visible = [False] * len(df)  # Initialize visibility for all traces

            # Set visibility for the current set of traces
            for j in range(len(self.vf.nbad_stages)):
                visible[n * len(self.vf.nbad_stages) + j] = True

            fig.add_trace(
                go.Pie(
                    values=_df.drop("Threshold", "Stage").row(0),
                    labels=list(
                        _df.rename(
                            {
                                "RelevantActions": "At least one relevant action",
                                "IrrelevantActions": "Only irrelevant actions",
                                "NoActions": "Without actions",
                            },
                        )
                        .drop("Threshold", "Stage")
                        .columns,
                    ),
                    name=stage,
                    visible=default_n is not None and default_n == n,
                    sort=False,
                    marker=dict(colors=colors),
                ),
                1,
                self.vf.nbad_stages.index(stage) + 1,
            )
            # Create a slider step for each threshold
            if threshold != last_threshold:
                step = dict(
                    method="update",
                    label=str(round(threshold, rounding)),
                    args=[
                        {"visible": visible},
                        {
                            "title": f"Distribution of customers per stage at propensity threshold {round(threshold, rounding):.{rounding - 2}%}",
                        },
                    ],
                )
                steps.append(step)
                last_threshold = threshold

        # Add sliders to the figure
        sliders = [
            dict(
                active=default_n or 0,
                currentvalue={"prefix": "Propensity threshold: "},
                pad={"t": 50},
                steps=steps,
            ),
        ]

        fig.update_layout(
            sliders=sliders,
            title_text=f"Distribution of customers per stage at propensity threshold {round(self.vf.threshold, rounding):.1%}",
        )
        if not default_n:
            for i in range(4):
                fig.data[i].visible = True

        for i in range(len(fig.layout.sliders[0].steps)):
            fig.layout.sliders[0].steps[i].label = f"{float(fig.layout.sliders[0].steps[i].label):.{rounding - 2}%}"

        return fig

    def distribution_per_threshold(
        self,
        *,
        thresholds: Iterable[float] | None = None,
        quantiles: Iterable[float] | None = None,
        rounding: int = 3,
    ):
        """Distribution per threshold."""
        import plotly.express as px

        from ..utils import pega_template as pega_template

        thresholds = self._get_thresholds(
            thresholds,
            quantiles,
            ((x + 1) * 0.05 for x in range(20)),
        )

        df = [
            self.vf.aggregates.get_counts_for_threshold(th).with_columns(
                Threshold=pl.lit(th).round(rounding),
            )
            for th in thresholds
        ]

        col_name_map = {
            "RelevantActions": "At least one relevant action",
            "IrrelevantActions": "Only irrelevant actions",
            "NoActions": "Without actions",
        }
        plot_df = pl.concat(df).rename(col_name_map)
        return (
            px.area(
                plot_df,
                x="Threshold",
                y=list(col_name_map.values()),
                facet_col="Stage",
                category_orders={
                    "Stage": [
                        "Eligibility",
                        "Applicability",
                        "Suitability",
                        "Arbitration",
                    ],
                },
                labels={"value": "Number of people", "index": "Threshold"},
                title="Distribution of offers per stage",
                template="pega",
            )
            .update_layout(legend_title_text="Status")
            .update_xaxes(tickformat=",.1%")
        )
