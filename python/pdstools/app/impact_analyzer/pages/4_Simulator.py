# python/pdstools/app/impact_analyzer/pages/4_Simulator.py
"""Impact Analyzer Live Simulator page.

Presents a 1-page interactive control panel over
:class:`pdstools.impactanalyzer.ImpactSimulator` with direct
measurement diagnostics (unfolded weighted per-action AUC timeline,
arbitration optionality, priority drivers) above side-by-side
Engagement Lift and Expected Value Lift 95% CI bar charts.
"""

from __future__ import annotations

import math
from typing import Literal

import polars as pl
import streamlit as st

from pdstools.impactanalyzer import (
    SIMULATION_PRESETS,
    ImpactSimulator,
    SimulationConfig,
    plot_auc_timeline,
    plot_success_rate_timeline,
)
from pdstools.utils.streamlit_utils import standard_page_config

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
standard_page_config(page_title="IA Live Simulator · Impact Analyzer")

_DEFAULT_PRESET = "Healthy NBA"
_CUSTOM_PRESET = "Custom"
_PRESET_OPTIONS = [*SIMULATION_PRESETS.keys(), _CUSTOM_PRESET]

_PRESET_DESCRIPTIONS: dict[str, str] = {
    "Healthy NBA": "Balanced adaptive propensity, healthy optionality, and value-aware arbitration.",
    "Empathetic NBA": "Pure propensity arbitration (no Value, Context Weights, or Levers) with healthy optionality.",
    "Inverted Labels": "Negative prediction accuracy (-85%) exposes inverted outcome labels (AUC < 0.50).",
    "Over-Filtered": "Strict pre-arbitration engagement rules collapse optionality and starve decisions.",
    "Lever-Heavy": "Aggressive business levers override propensity and erode expected value lift.",
    "Post-Arb Capped": "Tight post-arbitration caps (volume / contact policies) compress NBA lift.",
    _CUSTOM_PRESET: "Manually adjusted simulation parameters.",
}


def _strength_to_cov_range(strength_pct: int) -> tuple[int, tuple[float, float]]:
    """Map a 0–100% arbitration factor strength to (coverage_pct, (lo, 1.0))."""
    s = max(0.0, min(1.0, strength_pct / 100.0))
    if s <= 0.0:
        return 0, (1.0, 1.0)
    cov_pct = min(100, round(s * 150.0 / 5.0) * 5)
    lo = max(0.05, min(1.0, round((0.05**s) / 0.05) * 0.05))
    return cov_pct, (round(lo, 2), 1.0)


def _cov_range_to_strength_pct(coverage: float, factor_range: tuple[float, float]) -> int:
    """Invert (coverage, (lo, hi)) to a 0–100% strength slider position (step 5)."""
    lo, hi = factor_range
    if coverage <= 0.0 or hi <= lo:
        return 0
    ratio = max(1.0, hi / max(lo, 0.05))
    s_range = math.log(ratio) / math.log(20.0)
    s = max(0.0, min(1.0, s_range * math.sqrt(coverage)))
    return min(100, max(0, round(s * 100.0 / 5.0) * 5))


def _widget_defaults_from_config(cfg: SimulationConfig) -> dict[str, object]:
    """Compute transient sidebar widget values from a SimulationConfig."""
    return {
        "_sim_accuracy_pct": round(cfg.prediction_accuracy * 100),
        "_sim_n_actions": cfg.n_actions,
        "_sim_treatments": cfg.treatments_per_action,
        "_sim_eligibility_pct": round(cfg.eligibility_pass * 100),
        "_sim_applicability_pct": round(cfg.applicability_pass * 100),
        "_sim_suitability_pct": round(cfg.suitability_pass * 100),
        "_sim_post_arb_pct": round(cfg.post_arbitration_survival * 100),
        "_sim_v_strength_pct": _cov_range_to_strength_pct(cfg.value_coverage, cfg.value_range),
        "_sim_c_strength_pct": _cov_range_to_strength_pct(cfg.context_coverage, cfg.context_range),
        "_sim_l_strength_pct": _cov_range_to_strength_pct(cfg.lever_coverage, cfg.lever_range),
        "_sim_v_cov_pct": round(cfg.value_coverage * 100),
        "_sim_c_cov_pct": round(cfg.context_coverage * 100),
        "_sim_l_cov_pct": round(cfg.lever_coverage * 100),
        "_sim_v_range": cfg.value_range,
        "_sim_c_range": cfg.context_range,
        "_sim_l_range": cfg.lever_range,
    }


def _sync_widget_keys_from_config(cfg: SimulationConfig) -> None:
    """Populate transient sidebar widget keys from a SimulationConfig."""
    for key, value in _widget_defaults_from_config(cfg).items():
        st.session_state[key] = value


def _config_from_widget_keys() -> SimulationConfig:
    """Build a SimulationConfig from the current transient widget values."""
    base: SimulationConfig = st.session_state["sim_config"]
    v_lo, v_hi = st.session_state["_sim_v_range"]
    c_lo, c_hi = st.session_state["_sim_c_range"]
    l_lo, l_hi = st.session_state["_sim_l_range"]
    return SimulationConfig(
        prediction_accuracy=st.session_state["_sim_accuracy_pct"] / 100.0,
        n_actions=int(st.session_state["_sim_n_actions"]),
        treatments_per_action=int(st.session_state["_sim_treatments"]),
        eligibility_pass=st.session_state["_sim_eligibility_pct"] / 100.0,
        applicability_pass=st.session_state["_sim_applicability_pct"] / 100.0,
        suitability_pass=st.session_state["_sim_suitability_pct"] / 100.0,
        post_arbitration_survival=st.session_state["_sim_post_arb_pct"] / 100.0,
        value_coverage=st.session_state["_sim_v_cov_pct"] / 100.0,
        context_coverage=st.session_state["_sim_c_cov_pct"] / 100.0,
        lever_coverage=st.session_state["_sim_l_cov_pct"] / 100.0,
        value_range=(float(v_lo), float(v_hi)),
        context_range=(float(c_lo), float(c_hi)),
        lever_range=(float(l_lo), float(l_hi)),
        batch_size=base.batch_size,
        baseline_probability=base.baseline_probability,
        seed=base.seed,
    )


def _apply_config(new_cfg: SimulationConfig, preset_name: str) -> None:
    """Update simulator config, auto-resetting unless drift mode is enabled."""
    sim: ImpactSimulator = st.session_state["sim_instance"]
    keep_history: bool = st.session_state["sim_keep_history"]
    st.session_state["sim_config"] = new_cfg
    st.session_state["sim_preset"] = preset_name
    st.session_state["_sim_preset_select"] = preset_name
    sim.update_config(new_cfg, reset=not keep_history)
    if not keep_history or sim.snapshot().total_decisions == 0:
        sim.step()
    st.session_state["_sim_skip_auto_step"] = True


def _on_preset_change() -> None:
    choice = st.session_state["_sim_preset_select"]
    if choice in SIMULATION_PRESETS:
        cfg = SIMULATION_PRESETS[choice]
        _sync_widget_keys_from_config(cfg)
        _apply_config(cfg, choice)


def _on_param_change() -> None:
    new_cfg = _config_from_widget_keys()
    matched = next(
        (name for name, preset_cfg in SIMULATION_PRESETS.items() if preset_cfg == new_cfg),
        _CUSTOM_PRESET,
    )
    _apply_config(new_cfg, matched)


def _on_strength_change(factor: str) -> None:
    cov_pct, factor_range = _strength_to_cov_range(int(st.session_state[f"_sim_{factor}_strength_pct"]))
    st.session_state[f"_sim_{factor}_cov_pct"] = cov_pct
    st.session_state[f"_sim_{factor}_range"] = factor_range
    _on_param_change()


def _on_advanced_factor_change(factor: str) -> None:
    cov = st.session_state[f"_sim_{factor}_cov_pct"] / 100.0
    lo, hi = st.session_state[f"_sim_{factor}_range"]
    st.session_state[f"_sim_{factor}_strength_pct"] = _cov_range_to_strength_pct(cov, (float(lo), float(hi)))
    _on_param_change()


def _on_keep_history_change() -> None:
    st.session_state["sim_keep_history"] = bool(st.session_state["_sim_keep_history_toggle"])
    st.session_state["_sim_skip_auto_step"] = True


def _init_state() -> None:
    """Initialize persisted simulator state once and re-seed missing widget keys."""
    if "sim_instance" not in st.session_state:
        default_cfg = SIMULATION_PRESETS[_DEFAULT_PRESET]
        sim = ImpactSimulator(default_cfg)
        st.session_state["sim_instance"] = sim
        st.session_state["sim_config"] = default_cfg
        st.session_state["sim_preset"] = _DEFAULT_PRESET
        st.session_state["sim_playing"] = True
        st.session_state["sim_keep_history"] = False

    # Streamlit clears transient widget keys whenever a user navigates away
    # from this page; always re-seed any missing keys from persisted state so
    # sliders never collapse to their min_value on return.
    if "_sim_preset_select" not in st.session_state:
        st.session_state["_sim_preset_select"] = st.session_state["sim_preset"]
    if "_sim_keep_history_toggle" not in st.session_state:
        st.session_state["_sim_keep_history_toggle"] = st.session_state["sim_keep_history"]
    for key, value in _widget_defaults_from_config(st.session_state["sim_config"]).items():
        if key not in st.session_state:
            st.session_state[key] = value


_init_state()

# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Playback")
    col_play, col_reset = st.columns(2)
    play_label = "Pause" if st.session_state["sim_playing"] else "Play"
    if col_play.button(play_label, key="_sim_play_btn", width="stretch"):
        st.session_state["sim_playing"] = not st.session_state["sim_playing"]
        st.rerun()
    if col_reset.button("Reset", key="_sim_reset_btn", width="stretch"):
        sim: ImpactSimulator = st.session_state["sim_instance"]
        sim.reset()
        sim.step()
        st.session_state["_sim_skip_auto_step"] = True

    st.toggle(
        "Keep history (drift)",
        key="_sim_keep_history_toggle",
        on_change=_on_keep_history_change,
        help="When off, changing parameters resets accumulated counts. Turn on to simulate mid-stream regime drift.",
    )

    st.divider()
    st.markdown("### Scenario Preset")
    st.selectbox(
        "Preset",
        options=_PRESET_OPTIONS,
        key="_sim_preset_select",
        on_change=_on_preset_change,
        label_visibility="collapsed",
    )
    st.caption(_PRESET_DESCRIPTIONS.get(st.session_state["sim_preset"], ""))

    st.divider()
    st.markdown("### 1. Prediction Accuracy")
    st.slider(
        "Prediction accuracy (%)",
        min_value=-100,
        max_value=100,
        step=5,
        key="_sim_accuracy_pct",
        on_change=_on_param_change,
        help="-100% = inverted labels, 0% = random propensity, +100% = strong adaptive model.",
    )

    st.markdown("### 2. Catalog")
    st.slider(
        "Actions",
        min_value=4,
        max_value=48,
        step=2,
        key="_sim_n_actions",
        on_change=_on_param_change,
    )
    st.slider(
        "Treatments / action",
        min_value=1,
        max_value=4,
        step=1,
        key="_sim_treatments",
        on_change=_on_param_change,
    )
    st.caption(
        f"{int(st.session_state['_sim_n_actions']) * int(st.session_state['_sim_treatments'])} "
        "total action-treatment pairs"
    )

    st.markdown("### 3. Pre / Post-Arbitration Survival")
    st.slider(
        "Eligibility pass (%)",
        min_value=0,
        max_value=100,
        step=5,
        key="_sim_eligibility_pct",
        on_change=_on_param_change,
    )
    st.slider(
        "Applicability pass (%)",
        min_value=0,
        max_value=100,
        step=5,
        key="_sim_applicability_pct",
        on_change=_on_param_change,
    )
    st.slider(
        "Suitability pass (%)",
        min_value=0,
        max_value=100,
        step=5,
        key="_sim_suitability_pct",
        on_change=_on_param_change,
    )
    st.slider(
        "Post-arbitration survival (%)",
        min_value=5,
        max_value=100,
        step=5,
        key="_sim_post_arb_pct",
        on_change=_on_param_change,
        help="Fraction of arbitrated offers surviving volume constraints & contact policies.",
    )

    st.markdown("### 4. Arbitration Factors (V, C, L)")
    st.slider(
        "Value (V) strength (%)",
        min_value=0,
        max_value=100,
        step=5,
        key="_sim_v_strength_pct",
        on_change=_on_strength_change,
        args=("v",),
        help="Controls both Value coverage and spread (0% = off, 100% = full coverage with 20× spread).",
    )
    st.slider(
        "Context (C) strength (%)",
        min_value=0,
        max_value=100,
        step=5,
        key="_sim_c_strength_pct",
        on_change=_on_strength_change,
        args=("c",),
        help="Controls both Context Weight coverage and spread (0% = off, 100% = full coverage with 20× spread).",
    )
    st.slider(
        "Lever (L) strength (%)",
        min_value=0,
        max_value=100,
        step=5,
        key="_sim_l_strength_pct",
        on_change=_on_strength_change,
        args=("l",),
        help="Controls both Business Lever coverage and spread (0% = off, 100% = full coverage with 20× spread).",
    )
    with st.expander("Advanced: coverage & ranges (V / C / L)", expanded=False):
        st.slider(
            "Value (V) coverage (%)",
            min_value=0,
            max_value=100,
            step=5,
            key="_sim_v_cov_pct",
            on_change=_on_advanced_factor_change,
            args=("v",),
        )
        st.slider(
            "Value range",
            min_value=0.05,
            max_value=1.0,
            step=0.05,
            key="_sim_v_range",
            on_change=_on_advanced_factor_change,
            args=("v",),
        )
        st.slider(
            "Context (C) coverage (%)",
            min_value=0,
            max_value=100,
            step=5,
            key="_sim_c_cov_pct",
            on_change=_on_advanced_factor_change,
            args=("c",),
        )
        st.slider(
            "Context range",
            min_value=0.05,
            max_value=1.0,
            step=0.05,
            key="_sim_c_range",
            on_change=_on_advanced_factor_change,
            args=("c",),
        )
        st.slider(
            "Lever (L) coverage (%)",
            min_value=0,
            max_value=100,
            step=5,
            key="_sim_l_cov_pct",
            on_change=_on_advanced_factor_change,
            args=("l",),
        )
        st.slider(
            "Lever range",
            min_value=0.05,
            max_value=1.0,
            step=0.05,
            key="_sim_l_range",
            on_change=_on_advanced_factor_change,
            args=("l",),
        )

    st.divider()
    if st.button(
        "Load into Impact Analyzer",
        key="_sim_load_into_ia_btn",
        type="primary",
        width="stretch",
        help="Send the current simulated actuals to Channel Performance and Click Through Rates.",
    ):
        st.session_state["impact_analyzer"] = st.session_state["sim_instance"].to_impact_analyzer()
        st.session_state["ia_is_sample_data"] = False
        st.session_state["ia_source_kind"] = "simulator"
        st.session_state["ia_source_label"] = f"Simulator ({st.session_state['sim_preset']})"
        st.success("Loaded into Impact Analyzer. Open Channel Performance or Click Through Rates to inspect.")

# ---------------------------------------------------------------------------
# Main page header + live fragment
# ---------------------------------------------------------------------------
st.html(
    """
    <style>
    [data-testid="stMainBlockContainer"] {
        padding-top: 2.75rem !important;
        padding-bottom: 1rem !important;
    }
    .st-key-sim_kpi_panel {
        background: linear-gradient(180deg, rgba(31, 107, 255, 0.055) 0%, rgba(31, 107, 255, 0.025) 100%);
        border: 1px solid rgba(31, 107, 255, 0.18) !important;
        border-radius: 12px !important;
        padding: 0.75rem 1.25rem 0.5rem 1.25rem !important;
    }
    .st-key-sim_ia_panel {
        background: linear-gradient(180deg, rgba(245, 158, 11, 0.075) 0%, rgba(245, 158, 11, 0.03) 100%);
        border: 1px solid rgba(245, 158, 11, 0.24) !important;
        border-radius: 12px !important;
        padding: 0.75rem 1.25rem 0.5rem 1.25rem !important;
    }
    </style>
    """
)
st.markdown("# Impact Analyzer Live Simulator")
st.caption(
    "Live Impact Analyzer decisioning simulator — adjust prediction accuracy, engagement policies, "
    "arbitration factors, and post-arbitration caps to watch direct diagnostics and 95% CI lifts respond."
)

_RUN_EVERY = 1.5 if st.session_state["sim_playing"] else None


@st.fragment(run_every=_RUN_EVERY)
def _render_live_dashboard() -> None:
    sim: ImpactSimulator = st.session_state["sim_instance"]
    skip_auto_step = st.session_state.pop("_sim_skip_auto_step", False)
    if st.session_state["sim_playing"] and not skip_auto_step:
        sim.step()
    snap = sim.snapshot()
    ia = sim.to_impact_analyzer()
    da = sim.to_decision_analyzer()

    # Compact telemetry bar & stats strip
    mode_label = "Drift (keeping history)" if st.session_state["sim_keep_history"] else "Auto-reset on change"
    status_badge = ":green-badge[LIVE]" if st.session_state["sim_playing"] else ":gray-badge[PAUSED]"
    nba_stats = ia.summarize_control_groups().collect()
    nba_impr = 0.0
    nba_acc = 0.0
    for row in nba_stats.iter_rows(named=True):
        if row.get("ControlGroup") == "NBA":
            nba_impr = float(row.get("Impressions") or 0.0)
            nba_acc = float(row.get("Accepts") or 0.0)
            break
    nba_ctr = (nba_acc / nba_impr) if nba_impr > 0 else 0.0
    ctrl_pct = snap.config.ia_target_fraction * 100.0

    st.markdown(
        f"{status_badge} &nbsp; Preset: **`{st.session_state['sim_preset']}`** · "
        f"Decisions: **{snap.total_decisions:,}** ({snap.steps} batch{'es' if snap.steps != 1 else ''}) · "
        f"Impressions: **{snap.total_impressions:,}** · "
        f"NBA CTR: **{nba_ctr:.2%}** · "
        f"Control Share: **5 × {ctrl_pct:.0f}%** · "
        f"Mode: {mode_label}"
    )

    from pdstools.utils.metric_limits import MetricLimits

    with st.container(key="sim_kpi_panel", border=True):
        st.markdown("##### Key Performance Indicators")

        # Top half: 4 direct-measurement diagnostic cards (narrower trendlines + wider DA charts)
        col_sr, col_auc, col_opt, col_drv = st.columns([0.85, 0.85, 1.15, 1.15])

        with col_sr:
            sr_headline = f"{nba_ctr:.2%}" if nba_impr > 0 else "n/a"
            sr_subtitle = f"{int(round(nba_acc)):,} / {int(round(nba_impr)):,} responses"
            st.metric(
                "Success Rate",
                sr_headline,
                delta=sr_subtitle,
                delta_color="off",
                delta_arrow="off",
                help=(
                    "Cumulative NBA positive response rate (Accepts / Impressions). "
                    "The dashed reference line marks the configured channel baseline probability."
                ),
            )
            sr_fig = plot_success_rate_timeline(snap)
            sr_fig.update_layout(paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(sr_fig)

        with col_auc:
            auc_limits = MetricLimits.get_limit_for_metric("ModelPerformance") or {}
            auc_min = float(auc_limits.get("minimum") or 0.52)
            auc_bp_min = float(auc_limits.get("best_practice_min") or 0.55)
            auc_bp_max = float(auc_limits.get("best_practice_max") or 0.80)
            auc_max = float(auc_limits.get("maximum") or 0.90)

            auc_delta_color: Literal["normal", "inverse", "off"]
            if snap.weighted_auc is not None:
                pega_auc = max(snap.weighted_auc, 1.0 - snap.weighted_auc) * 100.0
                if snap.weighted_auc < (1.0 - auc_min):
                    auc_headline = "Mismatched Labels"
                    auc_delta = f"Pega AUC {pega_auc:.1f} (unfolded {snap.weighted_auc:.2f})"
                    auc_delta_color = "inverse"
                elif snap.weighted_auc < auc_min:
                    auc_headline = "Random Predictions"
                    auc_delta = f"Pega AUC {pega_auc:.1f} (< {auc_min * 100:.0f} min)"
                    auc_delta_color = "inverse"
                elif snap.weighted_auc < auc_bp_min:
                    auc_headline = "Weak Discrimination"
                    auc_delta = f"Pega AUC {pega_auc:.1f} (< {auc_bp_min * 100:.0f} target)"
                    auc_delta_color = "off"
                elif snap.weighted_auc <= auc_bp_max:
                    auc_headline = "Healthy AUC"
                    auc_delta = f"Pega AUC {pega_auc:.1f} ({auc_bp_min * 100:.0f}–{auc_bp_max * 100:.0f} target)"
                    auc_delta_color = "normal"
                elif snap.weighted_auc <= auc_max:
                    auc_headline = "Very High AUC"
                    auc_delta = f"Pega AUC {pega_auc:.1f} (> {auc_bp_max * 100:.0f} typical)"
                    auc_delta_color = "off"
                else:
                    auc_headline = "Suspiciously High"
                    auc_delta = f"Pega AUC {pega_auc:.1f} (> {auc_max * 100:.0f} max)"
                    auc_delta_color = "inverse"
            else:
                auc_headline = "Insufficient Data"
                auc_delta = "Awaiting responses"
                auc_delta_color = "off"
            st.metric(
                "Weighted Per-Action AUC",
                auc_headline,
                delta=auc_delta,
                delta_color=auc_delta_color,
                delta_arrow="off",
                help=(
                    "Evaluated against MetricLimits ModelPerformance thresholds (55–80 target on Pega's folded "
                    "50–100 scale). The timeline below plots unfolded [0, 1] AUC so mismatched labels drop below 0.50."
                ),
            )
            auc_fig = plot_auc_timeline(snap)
            auc_fig.update_layout(paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(auc_fig)

        with col_opt:
            opt_df = da.aggregates.get_optionality_data().filter(pl.col(da.level) == "Arbitration").collect()
            total_opt_decisions = int(opt_df["Interactions"].sum()) if opt_df.height > 0 else 0
            if total_opt_decisions > 0:
                zero_count = int(opt_df.filter(pl.col("nOffers") == 0)["Interactions"].sum())
                zero_share = zero_count / total_opt_decisions
                mean_opt = float((opt_df["nOffers"] * opt_df["Interactions"]).sum() / total_opt_decisions)
            else:
                zero_share = 1.0
                mean_opt = 0.0

            opt_limits = MetricLimits.get_limit_for_metric("InboundOptionality") or {}
            no_action_limits = MetricLimits.get_limit_for_metric("InboundNoActionRatio") or {}
            opt_min = float(opt_limits.get("minimum") or 2.0)
            opt_bp_min = float(opt_limits.get("best_practice_min") or 7.0)
            no_action_bp_max = float(no_action_limits.get("best_practice_max") or 0.10)

            opt_delta_color: Literal["normal", "inverse", "off"]
            if zero_share > no_action_bp_max:
                opt_headline = "High No-Decision %"
                opt_subtitle = f"{zero_share:.0%} without actions · mean {mean_opt:.1f}"
                opt_delta_color = "inverse"
            elif mean_opt < opt_min:
                opt_headline = "Critically Low"
                opt_subtitle = f"Mean {mean_opt:.1f} actions (< {opt_min:.0f} min)"
                opt_delta_color = "inverse"
            elif mean_opt < opt_bp_min:
                opt_headline = "Low Optionality"
                opt_subtitle = f"Mean {mean_opt:.1f} actions (< {opt_bp_min:.0f} target)"
                opt_delta_color = "off"
            else:
                opt_headline = "Healthy Optionality"
                opt_subtitle = f"Mean {mean_opt:.1f} actions · {zero_share:.0%} no-action"
                opt_delta_color = "normal"

            st.metric(
                "Optionality at Arbitration",
                opt_headline,
                delta=opt_subtitle,
                delta_color=opt_delta_color,
                delta_arrow="off",
                help=(
                    "Computed by DecisionAnalyzer: surviving actions entering arbitration per decision, "
                    "evaluated against MetricLimits Decision Health thresholds (target ≥ 7 actions, ≤ 10% no-action)."
                ),
            )
            if opt_df.height > 0:
                opt_fig = da.plot.propensity_vs_optionality("Arbitration")
                opt_fig.update_layout(
                    title="Optionality at Arbitration",
                    height=240,
                    margin=dict(l=45, r=45, t=42, b=40),
                    showlegend=False,
                    paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(opt_fig)
            else:
                st.info("No actions survived to Arbitration.")

        with col_drv:
            sens_df = da.scoring.get_sensitivity(win_rank=1).collect()
            sens_map = dict(zip(sens_df["Factor"].to_list(), sens_df["Influence"].to_list(), strict=True))
            total_wins = int(sens_map.get("Priority") or 0)
            if total_wins > 0:
                v_rate = float(sens_map.get("Value") or 0) / total_wins
                c_rate = float(sens_map.get("Context Weights") or 0) / total_wins
                l_rate = float(sens_map.get("Levers") or 0) / total_wins
                if (c_rate + l_rate) >= 0.35:
                    driver_label = "Marketing Led"
                    driver_subtitle = "Big influence of Levers and/or Context Weights"
                elif v_rate >= 0.25:
                    driver_label = "Revenue Led"
                    driver_subtitle = "Balanced mix of Propensity and Value"
                else:
                    driver_label = "Empathy Led"
                    driver_subtitle = "Propensity dominates"
            else:
                driver_label = "No Arbitration Wins"
                driver_subtitle = "No actions reached Arbitration"
            st.metric(
                "Priority Drivers",
                driver_label,
                delta=driver_subtitle,
                delta_color="off",
                delta_arrow="off",
                help=(
                    "Computed by DecisionAnalyzer global sensitivity: % of decisions whose winner changes "
                    "when each prioritization factor (Propensity, Value, Context Weights, Levers) is removed."
                ),
            )
            if total_wins > 0:
                sens_fig = da.plot.sensitivity(win_rank=1, total_decisions=total_wins)
                sens_fig.update_layout(
                    title="Prioritization Sensitivity",
                    height=240,
                    margin=dict(l=20, r=20, t=42, b=40),
                    paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(sens_fig)
            else:
                st.info("No arbitration decisions available for sensitivity analysis.")

    with st.container(key="sim_ia_panel", border=True):
        st.markdown("##### Impact Analyzer KPIs — 5 Experiments (95% CI error bars)")

        # Bottom half: side-by-side 5-bar Engagement Lift & Value Lift (95% CI)
        col_eng, col_val = st.columns(2)
        with col_eng:
            eng_fig = ia.plot.lift_bars(
                "Engagement_Lift",
                title="Engagement Lift (95% CI)",
            )
            eng_fig.update_layout(height=270, paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(eng_fig)
        with col_val:
            val_fig = ia.plot.lift_bars(
                "Value_Lift",
                title="Expected Value Lift (95% CI)",
            )
            val_fig.update_layout(height=270, paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(val_fig)


_render_live_dashboard()
