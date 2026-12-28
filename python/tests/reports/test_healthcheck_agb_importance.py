"""Exact-value regressions for AGB importance partitioning in the report."""

import re
from html import unescape
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import pytest
from pdstools import ADMDatamart


@pytest.fixture
def report_cells():
    template = Path(__file__).parents[2] / "pdstools" / "reports" / "HealthCheck.qmd"
    return re.findall(r"```\{python\}\n(.*?)\n```", template.read_text(encoding="utf-8"), re.DOTALL)


@pytest.fixture
def title_helper_cell(report_cells):
    return next(cell for cell in report_cells if "def predictor_importance_title(" in cell)


@pytest.fixture
def agb_report_cell(report_cells, title_helper_cell):
    cell = next(cell for cell in report_cells if 'agb_query = pl.col("ModelTechnique")' in cell)
    return compile(title_helper_cell + "\n" + cell, "HealthCheck.qmd", "exec")


@pytest.fixture
def nb_report_cell(report_cells, title_helper_cell):
    cell = next(cell for cell in report_cells if "nb_importance_groups = " in cell)
    return compile(title_helper_cell + "\n" + cell, "HealthCheck.qmd", "exec")


@pytest.fixture
def importance_dm():
    models = pl.DataFrame(
        {
            "ModelID": ["a1", "a2", "b1", "c1", "untrained", "inactive", "nb"],
            "Name": ["a1", "a2", "b1", "c1", "untrained", "inactive", "nb"],
            "Configuration": ["A", "A", "B", "C", "D", "E", "N"],
            "Channel": ["Web", "Web", "Web", "Email", "Web", "Web", "Web"],
            "Direction": ["Inbound", "Inbound", "Inbound", None, "Inbound", "Inbound", "Inbound"],
            "ModelTechnique": ["GradientBoost"] * 6 + ["NaiveBayes"],
            "SnapshotTime": "20260101",
            "ResponseCount": 1000,
            "Positives": 100,
            "Performance": 0.6,
        }
    ).lazy()
    predictors = pl.DataFrame(
        {
            "ModelID": ["a1", "a1", "a2", "a2", "b1", "b1", "c1", "c1", "untrained", "inactive", "nb"],
            "PredictorName": [
                "Age",
                "Param.Tier",
                "Age",
                "Param.Tier",
                "Age",
                "IH.Clicks",
                "Age",
                "IH.Clicks",
                "Age",
                "Age",
                "Age",
            ],
            "FeatureImportance": [90.0, 10.0, 50.0, 50.0, 10.0, 90.0, 20.0, 80.0, 0.0, 100.0, 100.0],
            "EntryType": "Active",
            "SnapshotTime": "20260101",
            "BinIndex": 1,
            "BinType": "NONE",
            "BinSymbol": "",
            "BinResponseCount": 0,
            "BinPositives": 0,
            "Type": "numeric",
            "Performance": 0.5,
            "ResponseCount": 1000,
            "Positives": 0,
        }
    ).lazy()
    return ADMDatamart(model_df=models, predictor_df=predictors)


@pytest.mark.parametrize("configurations_max", [3, 2])
def test_agb_report_partitioning(agb_report_cell, importance_dm, configurations_max, monkeypatch):
    shown = []
    monkeypatch.setattr(go.Figure, "show", lambda self: shown.append(self))
    report_utils = Mock()
    namespace = {
        "pl": pl,
        "datamart": importance_dm,
        "trend_datamart": importance_dm,
        "active_models_filter_expr": pl.col("Name") != "inactive",
        "configurations_max": configurations_max,
        "report_utils": report_utils,
    }

    exec(agb_report_cell, namespace)

    report_utils.quarto_plot_exception.assert_not_called()
    # The first figure is the existing category overview; the rest are top predictors.
    shares = [
        {name: value for trace in fig.data for name, value in zip(trace.y, trace.x, strict=True)} for fig in shown[1:]
    ]
    titles = [fig.layout.title.text for fig in shown[1:]]
    assert all(fig.layout.title.font.size == 14 for fig in shown[1:])
    assert all(
        fig.layout.margin.t == 80 + 20 * title.count("<br>") for fig, title in zip(shown[1:], titles, strict=True)
    )
    if configurations_max == 3:
        assert shares == [
            pytest.approx({"Age": 70.0, "Param.Tier": 30.0}),
            pytest.approx({"Age": 10.0, "IH.Clicks": 90.0}),
            pytest.approx({"Age": 20.0, "IH.Clicks": 80.0}),
        ]
        assert titles == [
            f"Predictor Importance: {configuration}<br>"
            f"Channel={channel}, Direction={direction}, ModelTechnique=GradientBoost"
            for configuration, channel, direction in [
                ("A", "Web", "Inbound"),
                ("B", "Web", "Inbound"),
                ("C", "Email", "Unknown"),
            ]
        ]
        report_utils.quarto_callout_info.assert_not_called()
    else:
        assert shares == [
            pytest.approx({"Age": 20.0, "IH.Clicks": 80.0}),
            pytest.approx({"Age": 50.0, "Param.Tier": 20.0, "IH.Clicks": 30.0}),
        ]
        assert titles == [
            "Predictor Importance: C<br>Channel=Email, Direction=Unknown, ModelTechnique=GradientBoost",
            "Predictor Importance (configurations combined)<br>"
            "Channel=Web, Direction=Inbound, ModelTechnique=GradientBoost",
        ]
        report_utils.quarto_callout_info.assert_called_once()
        assert "(3) AGB model configurations" in report_utils.quarto_callout_info.call_args.args[0]


@pytest.mark.parametrize("configurations_max", [3, 2])
def test_nb_report_titles_and_fallback(nb_report_cell, importance_dm, configurations_max, monkeypatch):
    dm = ADMDatamart(
        # A/B/C become NB; D/E stay AGB-only and must not count towards the NB facets.
        model_df=importance_dm.model_data.filter(pl.col("Name") != "nb").with_columns(
            pl.when(pl.col("Configuration").is_in(["A", "B", "C"]))
            .then(pl.lit("NaiveBayes"))
            .otherwise(pl.col("ModelTechnique"))
            .alias("ModelTechnique"),
        ),
        predictor_df=importance_dm.predictor_data,
    )
    shown = []
    monkeypatch.setattr(go.Figure, "show", lambda self: shown.append(self))
    report_utils = Mock()
    namespace = {
        "pl": pl,
        "datamart": dm,
        "active_models_filter_expr": ~pl.col("Name").is_in(["inactive", "untrained"]),
        "predictor_analysis_query": pl.col("ResponseCountBin") > 200,
        "configurations_max": configurations_max,
        "report_utils": report_utils,
    }

    exec(nb_report_cell, namespace)

    report_utils.quarto_plot_exception.assert_not_called()
    titles = [fig.layout.title.text for fig in shown]
    if configurations_max == 3:
        assert titles == [
            f"Predictor Importance: {configuration}<br>"
            f"Channel={channel}, Direction={direction}, ModelTechnique=NaiveBayes"
            for configuration, channel, direction in [
                ("A", "Web", "Inbound"),
                ("B", "Web", "Inbound"),
                ("C", "Email", "Unknown"),
            ]
        ]
        report_utils.quarto_callout_info.assert_not_called()
    else:
        assert titles == [
            "Predictor Importance: C<br>Channel=Email, Direction=Unknown, ModelTechnique=NaiveBayes",
            "Predictor Importance (configurations combined)<br>"
            "Channel=Web, Direction=Inbound, ModelTechnique=NaiveBayes",
        ]
        report_utils.quarto_callout_info.assert_called_once()
        assert "(3) Naive Bayes model configurations" in report_utils.quarto_callout_info.call_args.args[0]
    assert all(fig.layout.title.font.size == 14 for fig in shown)


def test_importance_title_wraps_and_escapes_configuration_names(title_helper_cell):
    namespace = {}
    exec(title_helper_cell, namespace)
    title = namespace["predictor_importance_title"](
        {"Channel": "Web", "Direction": "Inbound", "ModelTechnique": "GradientBoost"},
        ["A<test>" + "B" * 100],
    )
    assert "A&lt;test&gt;" in title
    assert "<sup>" not in title
    assert all(len(unescape(line)) <= 65 for line in title.split("<br>"))


@pytest.mark.parametrize("model_name", ["untrained", "nb", "missing"])
def test_agb_report_no_importance(agb_report_cell, importance_dm, model_name, monkeypatch):
    show = Mock()
    monkeypatch.setattr(go.Figure, "show", show)
    report_utils = Mock()

    exec(
        agb_report_cell,
        {
            "pl": pl,
            "datamart": importance_dm,
            "trend_datamart": importance_dm,
            "active_models_filter_expr": pl.col("Name") == model_name,
            "configurations_max": 3,
            "report_utils": report_utils,
        },
    )

    show.assert_not_called()
    report_utils.quarto_plot_exception.assert_not_called()
    report_utils.quarto_callout_info.assert_called_once()


@pytest.fixture
def poor_predictor_cells(report_cells):
    nb_cell = next(cell for cell in report_cells if 'title="Overview of Poor Naive Bayes Predictors"' in cell)
    agb_cell = next(cell for cell in report_cells if 'title="Unused Adaptive Gradient Boosting Predictors"' in cell)
    return compile(nb_cell, "HealthCheck.qmd", "exec"), compile(agb_cell, "HealthCheck.qmd", "exec")


@pytest.fixture
def poor_predictor_dm(importance_dm):
    extra = pl.DataFrame(
        {
            "ModelID": ["a1", "a2", "b1", "a1", "c1", "inactive", "nb"],
            "PredictorName": ["Unused.X", "Unused.X", "Unused.X", "Partly.Z", "Partly.Z", "Unused.Y", "Poor.NB"],
            "FeatureImportance": [0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0],
            "EntryType": ["Inactive", "Inactive", "Inactive", "Inactive", "Active", "Inactive", "Active"],
        }
    )
    predictors = (
        pl.concat(
            [
                importance_dm.predictor_data.collect()
                .select("ModelID", "PredictorName", "FeatureImportance", "EntryType")
                .cast({"ModelID": pl.String, "PredictorName": pl.String, "EntryType": pl.String}),
                extra,
            ],
            how="vertical_relaxed",
        )
        .with_columns(
            # AGB predictors carry Performance 0 (no univariate AUC); NB "Age" is strong, "Poor.NB" weak.
            pl.when(pl.col("ModelID") != "nb")
            .then(0.0)
            .when(pl.col("PredictorName") == "Poor.NB")
            .then(0.505)
            .otherwise(0.7)
            .alias("Performance"),
            SnapshotTime=pl.lit("20260101"),
            BinIndex=pl.lit(1),
            BinType=pl.lit("NONE"),
            BinSymbol=pl.lit(""),
            BinResponseCount=pl.lit(0),
            BinPositives=pl.lit(0),
            Type=pl.lit("numeric"),
            ResponseCount=pl.lit(1000),
            Positives=pl.lit(0),
        )
        .lazy()
    )
    return ADMDatamart(model_df=importance_dm.model_data, predictor_df=predictors)


def _run_poor_predictor_cells(cells, dm, active_models_filter_expr):
    from great_tables import html, loc, style
    from pdstools.utils import report_utils as real_report_utils
    from pdstools.utils.metric_limits import MetricLimits

    displayed = []
    report_utils = Mock(create_metric_gttable=real_report_utils.create_metric_gttable)
    namespace = {
        "pl": pl,
        "datamart": dm,
        "active_models_filter_expr": active_models_filter_expr,
        "active_models_threshold_date_string": "2026-01-01",
        "agb_query": pl.col("ModelTechnique") == "GradientBoost",
        "agb_importance": pl.DataFrame({"x": [1]}),
        "agb_unavailable": "no AGB importance",
        "MetricLimits": MetricLimits,
        "report_utils": report_utils,
        "display": displayed.append,
        "html": html,
        "loc": loc,
        "style": style,
    }
    for cell in cells:
        exec(cell, namespace)
    report_utils.quarto_plot_exception.assert_not_called()
    return displayed, report_utils


def test_poor_predictors_split_by_technique(poor_predictor_cells, poor_predictor_dm):
    displayed, report_utils = _run_poor_predictor_cells(
        poor_predictor_cells, poor_predictor_dm, pl.col("Name") != "inactive"
    )

    nb_table, agb_table = (gt._tbl_data for gt in displayed)
    # AGB zeros no longer drag NB "Age" (AUC 70) or AGB-only predictors into the NB table.
    assert nb_table.select("PredictorName", "Mean").to_dicts() == [{"PredictorName": "Poor.NB", "Mean": 50.5}]
    # Unused.Y is only in the inactive model; untrained models carry no importance.
    assert agb_table.to_dicts() == [
        {
            "PredictorName": "Unused.X",
            "PredictorCategory": "Unused",
            "Configurations": 2,
            "Response Count Min": 1000.0,
            "Response Count Max": 1000.0,
        }
    ]
    report_utils.quarto_callout_info.assert_not_called()


def test_unused_agb_predictors_none(poor_predictor_cells, poor_predictor_dm):
    displayed, report_utils = _run_poor_predictor_cells(
        poor_predictor_cells[1:], poor_predictor_dm, pl.col("Name").is_in(["c1", "nb"])
    )

    assert displayed == []
    report_utils.quarto_callout_info.assert_called_once_with(
        "Every predictor is used by at least one Adaptive Gradient Boosting model."
    )


def test_unused_agb_predictors_without_agb_importance(poor_predictor_cells, poor_predictor_dm):
    agb_cell = poor_predictor_cells[1]
    report_utils = Mock()
    exec(
        agb_cell,
        {"pl": pl, "agb_importance": None, "agb_unavailable": "no AGB importance", "report_utils": report_utils},
    )
    report_utils.quarto_callout_info.assert_called_once_with("no AGB importance")


def test_predictor_count_is_naive_bayes_only(report_cells, poor_predictor_dm, monkeypatch):
    shown = []
    monkeypatch.setattr(go.Figure, "show", lambda self: shown.append(self))
    count_cell = next(cell for cell in report_cells if "& nb_query)" in cell and "predictor_count(" in cell)
    report_utils = Mock()
    exec(
        compile(count_cell, "HealthCheck.qmd", "exec"),
        {
            "pl": pl,
            "datamart": poor_predictor_dm,
            "active_models_filter_expr": pl.lit(True),
            "active_models_threshold_date_string": "2026-01-01",
            "nb_query": pl.col("ModelTechnique").fill_null("").ne("GradientBoost"),
            "report_utils": report_utils,
        },
    )

    report_utils.quarto_plot_exception.assert_not_called()
    (fig,) = shown
    assert fig.layout.title.text.startswith("Naive Bayes Predictor Counts")
    labels = {label for trace in fig.data for label in trace.y}
    assert labels == {"N / Active / numeric", "N / Active / Overall"}


@pytest.fixture
def mixed_technique_dm():
    """One action with a Naive Bayes and an AGB model sharing predictor "Shared"."""
    models = pl.DataFrame(
        {
            "ModelID": ["nb", "agb"],
            "Issue": "Sales",
            "Group": "Cards",
            "Name": "Gold",
            "Configuration": ["NBConfig", "AGBConfig"],
            "Channel": "Web",
            "Direction": "Inbound",
            "ModelTechnique": ["NaiveBayes", "GradientBoost"],
            "SnapshotTime": "20260101",
            "ResponseCount": 1000,
            "Positives": 100,
            "Performance": 0.6,
        }
    ).lazy()
    nb_bins = [
        # (PredictorName, BinIndex, BinSymbol, BinResponseCount, Performance)
        ("Shared", 1, "MISSING", 400, 0.7),
        ("Shared", 2, "A", 600, 0.7),
        ("NB.Only", 1, "MISSING", 50, 0.6),
        ("NB.Only", 2, "B", 950, 0.6),
    ]
    predictors = pl.DataFrame(
        {
            "ModelID": ["nb"] * 4 + ["agb", "agb"],
            "PredictorName": [b[0] for b in nb_bins] + ["Shared", "AGB.Only"],
            "BinIndex": [b[1] for b in nb_bins] + [1, 1],
            "BinSymbol": [b[2] for b in nb_bins] + ["", ""],
            "BinResponseCount": [b[3] for b in nb_bins] + [0, 0],
            "Performance": [b[4] for b in nb_bins] + [0.0, 0.0],
            "FeatureImportance": [0.0] * 4 + [40.0, 60.0],
            "EntryType": "Active",
            "PredictorCategory": "Customer",
            "SnapshotTime": "20260101",
            "BinType": "SYMBOL",
            "BinPositives": 10,
            "Type": "symbolic",
            "ResponseCount": 1000,
            "Positives": 100,
        }
    ).lazy()
    return ADMDatamart(model_df=models, predictor_df=predictors)


def _nb_section_namespace(dm):
    from pdstools.utils import report_utils as real_report_utils
    from pdstools.utils.plot_utils import abbreviate_label

    report_utils = Mock(polars_subset_to_existing_cols=real_report_utils.polars_subset_to_existing_cols)
    return {
        "pl": pl,
        "datamart": dm,
        "datamart_all_columns": dm.combined_data.collect_schema().names(),
        "active_models_filter_expr": pl.lit(True),
        "active_models_threshold_date_string": "2026-01-01",
        "nb_query": pl.col("ModelTechnique").fill_null("").ne("GradientBoost"),
        "barchart_max_bars": 20,
        "abbreviate_label": abbreviate_label,
        "report_utils": report_utils,
    }


def test_predictor_performance_across_actions_is_naive_bayes_only(report_cells, mixed_technique_dm, monkeypatch):
    shown = []
    monkeypatch.setattr(go.Figure, "show", lambda self: shown.append(self))
    cell = next(cell for cell in report_cells if "predictor_performance_heatmap(" in cell)
    namespace = _nb_section_namespace(mixed_technique_dm)
    exec(compile(cell, "HealthCheck.qmd", "exec"), namespace)

    namespace["report_utils"].quarto_plot_exception.assert_not_called()
    (fig,) = shown
    assert fig.layout.title.text.startswith("Top Naive Bayes predictors per Action")
    # AGB-only predictor is absent and "Shared" keeps its NB performance (70 rather than a 50 filler).
    assert list(fig.data[0].y) == ["Shared", "NB.Only"]
    assert [row[0] for row in fig.data[0].z] == pytest.approx([70.0, 60.0])
    assert fig.layout.margin.t == 90


def test_missing_values_is_naive_bayes_only(report_cells, mixed_technique_dm, monkeypatch):
    from pdstools.utils import pega_template

    shown = []
    monkeypatch.setattr(go.Figure, "show", lambda self: shown.append(self))
    cell = next(cell for cell in report_cells if "Percentage without responses" in cell)
    namespace = _nb_section_namespace(mixed_technique_dm)
    namespace.update(px=px, pega_template=pega_template)
    exec(compile(cell, "HealthCheck.qmd", "exec"), namespace)

    namespace["report_utils"].quarto_plot_exception.assert_not_called()
    missing = namespace["missing"]
    (fig,) = shown
    assert fig.layout.title.text.startswith("Missing Naive Bayes Predictor Data")
    # "NB.Only" has 5% missing (below the 10% threshold); AGB rows add no responses.
    assert missing.select("PredictorName", "MissingCount", "PredictorResponseCount").to_dicts() == [
        {"PredictorName": "Shared", "MissingCount": 400, "PredictorResponseCount": 1000}
    ]
    namespace["report_utils"].quarto_print.assert_called_once()
    assert (
        namespace["report_utils"]
        .quarto_print.call_args.args[0]
        .startswith("50% of the Naive Bayes predictors (1 of 2) have 10% or less missing values")
    )


def test_missing_values_treemap_aggregates_node_rates_and_counts(report_cells, monkeypatch):
    from pdstools.utils import pega_template
    from pdstools.utils import report_utils as real_report_utils

    models = pl.DataFrame({"ModelID": ["nb", "agb"], "ModelTechnique": ["NaiveBayes", "GradientBoost"]}).lazy()
    predictors = pl.DataFrame(
        {
            "ModelID": ["nb"] * 12 + ["agb"] * 2,
            "PredictorCategory": ["Customer"] * 6 + ["Other"] * 2 + ["Param"] * 2 + ["IH"] * 2 + ["Customer"] * 2,
            "PredictorName": [
                "Age",
                "Age",
                "Balance",
                "Balance",
                "Complete",
                "Complete",
                "Status",
                "Status",
                "Param.CallToActionStyle",
                "Param.CallToActionStyle",
                "IH.Clicks",
                "IH.Clicks",
                "Age",
                "Age",
            ],
            "BinSymbol": ["MISSING", "A"] * 7,
            "BinResponseCount": [40, 60, 200, 800, 5, 95, 10, 40, 100, 0, 50, 50, 9000, 1000],
        }
    ).lazy()
    datamart = SimpleNamespace(
        predictor_data=predictors,
        aggregates=SimpleNamespace(last=lambda table: {"model_data": models, "predictor_data": predictors}[table]),
    )
    report_utils = Mock(polars_subset_to_existing_cols=real_report_utils.polars_subset_to_existing_cols)
    namespace = {
        "pl": pl,
        "px": px,
        "pega_template": pega_template,
        "datamart": datamart,
        "datamart_all_columns": predictors.collect_schema().names(),
        "active_models_filter_expr": pl.lit(True),
        "active_models_threshold_date_string": "2026-01-01",
        "nb_query": pl.col("ModelTechnique") == "NaiveBayes",
        "report_utils": report_utils,
    }
    shown = []
    monkeypatch.setattr(go.Figure, "show", lambda self: shown.append(self))
    cell = next(cell for cell in report_cells if "Percentage without responses" in cell)
    exec(compile(cell, "HealthCheck.qmd", "exec"), namespace)

    report_utils.quarto_plot_exception.assert_not_called()
    (fig,) = shown
    trace = fig.data[0]
    nodes = {
        node_id: (color, list(customdata))
        for node_id, color, customdata in zip(trace.ids, trace.marker.colors, trace.customdata, strict=True)
    }
    assert nodes["All Predictors"] == (pytest.approx(350 / 1250), ["28.00%", "350", "1K"])
    assert nodes["All Predictors/Customer"] == (pytest.approx(240 / 1100), ["21.82%", "240", "1K"])
    assert nodes["All Predictors/Customer/Age"] == (pytest.approx(0.4), ["40.00%", "40", "100"])
    assert nodes["All Predictors/Other/Status"] == (pytest.approx(0.2), ["20.00%", "10", "50"])
    assert nodes["All Predictors/Param/Param.CallToActionStyle"] == (1.0, ["100.00%", "100", "100"])
    assert not any(node.startswith("All Predictors/IH") for node in nodes)
    assert fig.layout.coloraxis.cmin == 0
    assert fig.layout.coloraxis.cmax == 1
    assert fig.layout.coloraxis.colorscale[-1] == (1, "#DE4342")
    assert "Missing rate=%{customdata[0]}" in trace.hovertemplate
    assert "Predictor observations=%{customdata[2]}" in trace.hovertemplate


def test_sample_missing_values_treemap_shows_all_missing_parameter(report_cells, monkeypatch):
    from pdstools import demo_data
    from pdstools.utils import pega_template

    dm = demo_data(end="canonical").datamart
    namespace = _nb_section_namespace(dm)
    namespace.update(
        px=px,
        pega_template=pega_template,
        active_models_filter_expr=dm.analysis.health_check_active_filter(),
    )
    shown = []
    monkeypatch.setattr(go.Figure, "show", lambda self: shown.append(self))
    cell = next(cell for cell in report_cells if "Percentage without responses" in cell)
    exec(compile(cell, "HealthCheck.qmd", "exec"), namespace)

    namespace["report_utils"].quarto_plot_exception.assert_not_called()
    (fig,) = shown
    trace = fig.data[0]
    nodes = {
        node_id: (color, list(customdata))
        for node_id, color, customdata in zip(trace.ids, trace.marker.colors, trace.customdata, strict=True)
    }
    parameter = "All Predictors/Param/Param.CallToActionStyle"
    assert nodes[parameter][0] == pytest.approx(1.0)
    assert nodes[parameter][1][0] == "100.00%"
    assert 0.1 < nodes["All Predictors/Param/Param.CreativeFormat"][0] < 0.3
    assert "All Predictors/Param/Param.Placement" not in nodes
    all_missing = [
        node_id for node_id, (color, _) in nodes.items() if node_id.count("/") == 2 and color == pytest.approx(1.0)
    ]
    assert all_missing == [parameter]


def test_missing_values_treemap_empty_is_reported(report_cells, mixed_technique_dm, monkeypatch):
    from pdstools.utils import pega_template

    shown = []
    monkeypatch.setattr(go.Figure, "show", lambda self: shown.append(self))
    cell = next(cell for cell in report_cells if "Percentage without responses" in cell)
    namespace = _nb_section_namespace(mixed_technique_dm)
    namespace.update(px=px, pega_template=pega_template, active_models_filter_expr=pl.col("ModelID") == "agb")
    exec(compile(cell, "HealthCheck.qmd", "exec"), namespace)

    assert shown == []
    namespace["report_utils"].quarto_plot_exception.assert_not_called()
    namespace["report_utils"].quarto_callout_info.assert_called_once_with(
        "No Naive Bayes predictors have more than 10% missing values."
    )
