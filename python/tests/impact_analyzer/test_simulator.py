"""Focused unit tests for ImpactSimulator, lift_bars, and diagnostic plots."""

from __future__ import annotations

import plotly.graph_objects as go
import polars as pl
from pdstools.impactanalyzer import (
    SIMULATION_PRESETS,
    ImpactAnalyzer,
    ImpactSimulator,
    SimulationConfig,
    plot_auc_timeline,
    plot_success_rate_timeline,
)


def test_weighted_auc_extremes_and_base_rate_invariance():
    """Unfolded weighted per-action AUC tracks accuracy across [-1, 0, +1].

    At prediction_accuracy=0.0, even with spread action base rates (0.5x..1.8x),
    response-weighted per-action AUC must stay centered at ~0.50 (never inflated
    by between-action base-rate differences). At -1.0 it must stay unfolded
    below 0.50 to expose inverted labels.
    """
    sim_inv = ImpactSimulator(SimulationConfig(prediction_accuracy=-1.0, batch_size=2_500, seed=11))
    snap_inv = sim_inv.step(2)
    assert 0.02 < (snap_inv.weighted_auc or -1.0) < 0.25

    sim_rnd = ImpactSimulator(SimulationConfig(prediction_accuracy=0.0, batch_size=2_500, seed=11))
    snap_rnd = sim_rnd.step(2)
    assert 0.45 <= (snap_rnd.weighted_auc or -1.0) <= 0.55

    sim_pos = ImpactSimulator(SimulationConfig(prediction_accuracy=1.0, batch_size=2_500, seed=11))
    snap_pos = sim_pos.step(2)
    assert 0.80 <= (snap_pos.weighted_auc or -1.0) <= 0.96


def test_pre_and_post_arbitration_filtering_effects():
    """Over-filtering collapses optionality and increases 0-action decisions."""
    healthy = ImpactSimulator(SIMULATION_PRESETS["Healthy NBA"]).step(2)
    over_filtered = ImpactSimulator(SIMULATION_PRESETS["Over-Filtered"]).step(2)

    assert over_filtered.mean_optionality < healthy.mean_optionality
    assert over_filtered.optionality_buckets["0"] > healthy.optionality_buckets["0"]
    assert over_filtered.total_impressions < over_filtered.total_decisions

    post_capped = ImpactSimulator(SIMULATION_PRESETS["Post-Arb Capped"]).step(2)
    assert post_capped.total_impressions < post_capped.total_decisions


def test_lever_heavy_shifts_priority_drivers_and_value_lift():
    """Lever-heavy configuration lets L win arbitration and erodes value lift vs No Levers."""
    healthy_cfg = SIMULATION_PRESETS["Healthy NBA"]
    lever_cfg = SIMULATION_PRESETS["Lever-Heavy"]
    healthy = ImpactSimulator(SimulationConfig(**{**healthy_cfg.__dict__, "batch_size": 5_000})).step(4)
    lever_heavy = ImpactSimulator(SimulationConfig(**{**lever_cfg.__dict__, "batch_size": 5_000})).step(4)

    assert lever_heavy.priority_drivers["L"] > healthy.priority_drivers["L"]
    assert lever_heavy.priority_drivers["L"] > 0.10

    exp_name = "NBA vs Arbitrating with No Levers"
    lever_val_lift = lever_heavy.experiment_summary.filter(pl.col("Experiment") == exp_name).select("Value_Lift").item()
    healthy_val_lift = healthy.experiment_summary.filter(pl.col("Experiment") == exp_name).select("Value_Lift").item()
    assert isinstance(lever_val_lift, float) and lever_val_lift < 0.0
    assert isinstance(healthy_val_lift, float) and lever_val_lift < healthy_val_lift


def test_calibrated_baseline_probability_and_shared_simulator_invariants():
    """Options path preserves configured base rate, shared CUST- IDs, and unique actions per decision."""
    from pdstools.sample_data._ih import IHOptions, interaction_history
    from pdstools.sample_data._spec import simple_spec
    from pdstools.sample_data._world import sample_world

    world = sample_world(seed=7, end="canonical", spec=simple_spec(baseline_probability=0.05))
    opts = IHOptions(prediction_accuracy=0.0, include_diagnostics=True)
    ih = interaction_history(world, 10_000, options=opts, batch_index=1).collect()

    impressions = ih.filter(pl.col("pyOutcome") == "Impression").height
    clicks = ih.filter(pl.col("pyOutcome") == "Clicked").height
    ctr = clicks / impressions
    assert 0.035 <= ctr <= 0.075

    # Shared customer IDs (CUST-...) instead of separate C0001_... IDs
    sample_subjects = ih.select("pySubjectID").head(20).to_series().to_list()
    assert all(s.startswith("CUST-") for s in sample_subjects)

    # Same action is never shown twice with different treatments in a single decision
    dup_actions = (
        ih.filter(pl.col("pyOutcome") == "Impression")
        .group_by("pxInteractionID", "pyName")
        .len()
        .filter(pl.col("len") > 1)
    )
    assert dup_actions.height == 0


def test_auto_reset_vs_drift_on_update_config():
    """update_config resets history by default and preserves it when reset=False."""
    sim = ImpactSimulator(SimulationConfig(batch_size=400, seed=5))
    snap = sim.step(2)
    assert snap.total_decisions == 800
    assert snap.steps == 2

    # Drift mode: keep accumulated decisions across regime change
    sim.update_config(SimulationConfig(prediction_accuracy=-0.8, batch_size=400, seed=5), reset=False)
    assert sim.snapshot().total_decisions == 800
    snap_after = sim.step(1)
    assert snap_after.total_decisions == 1_200
    assert snap_after.steps == 3

    # Default auto-reset mode: clears counts
    sim.update_config(SimulationConfig(prediction_accuracy=0.6, batch_size=400, seed=5))
    snap_reset = sim.snapshot()
    assert snap_reset.total_decisions == 0
    assert snap_reset.steps == 0


def test_to_impact_analyzer_and_lift_bars_return_df():
    """Simulator bridges cleanly into ImpactAnalyzer and lift_bars supports return_df."""
    sim = ImpactSimulator(SIMULATION_PRESETS["Healthy NBA"])
    sim.step(2)
    ia = sim.to_impact_analyzer()
    assert isinstance(ia, ImpactAnalyzer)

    fig_eng = ia.plot.lift_bars("Engagement_Lift")
    fig_val = ia.plot.lift_bars("Value_Lift")
    assert isinstance(fig_eng, go.Figure)
    assert isinstance(fig_val, go.Figure)
    for fig in (fig_eng, fig_val):
        x_lo, x_hi = fig.layout.xaxis.range
        assert x_lo == -x_hi and x_hi >= 0.5

    expected_experiments = list(ImpactAnalyzer.default_ia_experiments.keys())
    df_eng = ia.plot.lift_bars("Engagement_Lift", return_df=True).collect()
    assert list(df_eng["Experiment"]) == expected_experiments
    assert {"Lift", "CI_95", "SE", "Significant"}.issubset(df_eng.columns)

    df_val = ia.plot.lift_bars("Value_Lift", return_df=True).collect()
    assert list(df_val["Experiment"]) == expected_experiments


def test_auc_timeline_figure_and_return_df():
    """plot_auc_timeline returns a Figure and DataFrame on return_df=True."""
    snap = ImpactSimulator(SIMULATION_PRESETS["Healthy NBA"]).step(1)
    fig = plot_auc_timeline(snap)
    df = plot_auc_timeline(snap, return_df=True)
    assert isinstance(fig, go.Figure)
    assert df.height > 0 and len(df.columns) >= 2


def test_auc_timeline_sliding_window_and_reset():
    """plot_auc_timeline keeps up to `window` updates in view and slides past that."""
    sim = ImpactSimulator(SimulationConfig(batch_size=300, seed=7))

    snap3 = sim.step(3)
    df3 = plot_auc_timeline(snap3, window=5, return_df=True)
    fig3 = plot_auc_timeline(snap3, window=5)
    assert list(df3["Update"]) == [1, 2, 3]
    assert list(fig3.layout.xaxis.range) == [0.5, 5.5]
    rect_shapes = [s for s in fig3.layout.shapes if s.type == "rect"]
    assert len(rect_shapes) == 5
    assert fig3.data[0].line.color == "#111827"

    snap7 = sim.step(4)
    df7 = plot_auc_timeline(snap7, window=5, return_df=True)
    fig7 = plot_auc_timeline(snap7, window=5)
    assert list(df7["Update"]) == [3, 4, 5, 6, 7]
    assert list(fig7.layout.xaxis.range) == [2.5, 7.5]

    # Config change with reset=True resets batch/decision counts but keeps AUC timeline continuous
    sim.update_config(SimulationConfig(prediction_accuracy=-0.85, batch_size=300, seed=7), reset=True)
    snap8 = sim.step(1)
    assert snap8.steps == 1
    df8 = plot_auc_timeline(snap8, window=5, return_df=True)
    assert list(df8["Update"]) == [4, 5, 6, 7, 8]
    last_auc = snap8.auc_history[-1][1]
    assert isinstance(last_auc, float) and last_auc < 0.5

    # Explicit reset() clears both timelines
    sim.reset()
    assert sim.snapshot().auc_history == ()
    assert sim.snapshot().success_rate_history == ()


def test_success_rate_timeline_sliding_window_and_config_persistence():
    """plot_success_rate_timeline tracks NBA success rate across updates and config changes."""
    sim = ImpactSimulator(SimulationConfig(batch_size=300, seed=7))
    snap = sim.step(6)
    df = plot_success_rate_timeline(snap, window=4, return_df=True)
    fig = plot_success_rate_timeline(snap, window=4)
    assert isinstance(fig, go.Figure)
    assert list(df["Update"]) == [3, 4, 5, 6]
    assert list(fig.layout.xaxis.range) == [2.5, 6.5]
    assert all(isinstance(r, float) and 0.0 <= r <= 1.0 for r in df["SuccessRate"].to_list())

    sim.update_config(SimulationConfig(prediction_accuracy=-0.85, batch_size=300, seed=7), reset=True)
    snap_after = sim.step(1)
    df_after = plot_success_rate_timeline(snap_after, window=4, return_df=True)
    assert list(df_after["Update"]) == [4, 5, 6, 7]


def test_empathetic_nba_preset_pure_propensity_and_high_optionality():
    """Empathetic NBA uses pure propensity (100% p-led), healthy AUC, and >7 mean optionality."""
    snap = ImpactSimulator(SIMULATION_PRESETS["Empathetic NBA"]).step(2)
    assert snap.mean_optionality > 7.0
    assert snap.priority_drivers["p"] == 1.0
    assert snap.priority_drivers["V"] == 0.0
    assert snap.priority_drivers["C"] == 0.0
    assert snap.priority_drivers["L"] == 0.0
    assert isinstance(snap.weighted_auc, float) and snap.weighted_auc > 0.60


def test_to_decision_analyzer_uses_real_v2_optionality_and_sensitivity():
    """ImpactSimulator.to_decision_analyzer() returns a V2 DecisionAnalyzer with working plots."""
    sim = ImpactSimulator(SIMULATION_PRESETS["Lever-Heavy"])
    sim.step(1)
    da = sim.to_decision_analyzer()
    assert da.extract_type == "decision_analyzer"

    opt_fig = da.plot.propensity_vs_optionality("Arbitration")
    assert isinstance(opt_fig, go.Figure)

    sens_df = da.scoring.get_sensitivity(win_rank=1).collect()
    sens_map = dict(zip(sens_df["Factor"].to_list(), sens_df["Influence"].to_list(), strict=True))
    assert sens_map["Priority"] > 0
    assert sens_map["Levers"] > 0

    sens_fig = da.plot.sensitivity(win_rank=1, total_decisions=sens_map["Priority"])
    assert isinstance(sens_fig, go.Figure)

    # Pure-propensity scenario (V=C=L=1): counterfactual rank_VCL must not leak the
    # Output-stage winner via Stage Order tie-breaking, so Propensity shows high influence.
    emp_sim = ImpactSimulator(SIMULATION_PRESETS["Empathetic NBA"])
    emp_sim.step(1)
    emp_sens = emp_sim.to_decision_analyzer().scoring.get_sensitivity(win_rank=1).collect()
    emp_map = dict(zip(emp_sens["Factor"].to_list(), emp_sens["Influence"].to_list(), strict=True))
    assert emp_map["Priority"] > 0
    assert emp_map["Propensity"] / emp_map["Priority"] > 0.80
    assert emp_map["Value"] == 0
    assert emp_map["Context Weights"] == 0
    assert emp_map["Levers"] == 0


def test_re_rank_constant_factor_has_zero_influence_on_tied_priorities():
    """Removing a factor that is constant across candidates must report 0 influence even on ties."""
    from datetime import datetime

    from pdstools.decision_analyzer import DecisionAnalyzer

    # Action B won (Stage Order 10000) despite tying Action A on priority (0.1),
    # while Value = Context Weight = Levers = 1.0 for both. Dropping Value/C/L
    # changes no priority and must not attribute influence to them via alphabetical tie-breaking.
    now = datetime(2026, 12, 30, 10, 0, 0)
    df = pl.DataFrame(
        {
            "pxInteractionID": ["I1", "I1"],
            "pxDecisionTime": [now, now],
            "pyIssue": ["Sales", "Sales"],
            "pyGroup": ["Cards", "Cards"],
            "pyName": ["ActionA", "ActionB"],
            "Primary_ContainerPayload_Channel": ["Web", "Web"],
            "Primary_ContainerPayload_Direction": ["Inbound", "Inbound"],
            "Stage_pyName": ["ArbitrationPriorityThresholds", "Output"],
            "Stage_pyStageGroup": ["Arbitration", "Output"],
            "Stage_pyOrder": [3600, 10000],
            "pxStrategyName": ["NBAStrategyFramework", "NBAStrategyFramework"],
            "pxComponentName": ["Arbitration", "Results"],
            "pxComponentType": ["Prioritize", "Result"],
            "FinalPropensity": [0.1, 0.1],
            "Value": [1.0, 1.0],
            "ContextWeight": [1.0, 1.0],
            "Weight": [1.0, 1.0],
            "Priority": [0.1, 0.1],
        }
    )
    da = DecisionAnalyzer(df.lazy())
    sens = da.scoring.get_sensitivity(win_rank=1).collect()
    sens_map = dict(zip(sens["Factor"].to_list(), sens["Influence"].to_list(), strict=True))
    assert sens_map == {"Priority": 1, "Propensity": 0, "Value": 0, "Context Weights": 0, "Levers": 0}


def test_options_path_honors_planted_experiment_lifts():
    """Passing IHOptions alongside spec.experiments steers control-arm lifts as configured."""
    from dataclasses import replace

    from pdstools.sample_data._ih import IHOptions, interaction_history
    from pdstools.sample_data._impact import impact_analyzer_data
    from pdstools.sample_data._spec import simple_spec
    from pdstools.sample_data._world import sample_world
    from pdstools.sample_data.schema import ExperimentLift

    base_spec = simple_spec(baseline_probability=0.05)
    steered_spec = replace(
        base_spec,
        experiments=(ExperimentLift("NBAPrioritization", engagement_lift=0.80, value_lift=0.80),),
    )
    opts = IHOptions(prediction_accuracy=0.0)
    ih_base = interaction_history(sample_world(seed=9, end="canonical", spec=base_spec), 4_000, options=opts)
    ih_steered = interaction_history(sample_world(seed=9, end="canonical", spec=steered_spec), 4_000, options=opts)

    exp = "NBA vs Random Relevant Action"
    lift_base = (
        ImpactAnalyzer(impact_analyzer_data(ih_base, base_spec))
        .summarize_experiments()
        .filter(pl.col("Experiment") == exp)
        .select("CTR_Lift")
        .collect()
        .item()
    )
    lift_steered = (
        ImpactAnalyzer(impact_analyzer_data(ih_steered, steered_spec))
        .summarize_experiments()
        .filter(pl.col("Experiment") == exp)
        .select("CTR_Lift")
        .collect()
        .item()
    )
    assert isinstance(lift_base, float) and isinstance(lift_steered, float)
    assert lift_steered > lift_base + 0.30
