"""AppTest state-transition tests for the Impact Analyzer live simulator page."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pdstools.impactanalyzer import ImpactAnalyzer
from streamlit.testing.v1 import AppTest

if TYPE_CHECKING:
    from pathlib import Path


def _open_simulator(ia_app_dir: Path) -> AppTest:
    at = AppTest.from_file(str(ia_app_dir / "pages" / "4_Simulator.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"4_Simulator.py raised: {at.exception}"
    return at


def test_simulator_initial_render_and_playback_reset(ia_app_dir: Path):
    """Initial render starts in play mode, steps on rerun, pauses, and resets cleanly."""
    at = _open_simulator(ia_app_dir)

    assert any("# Impact Analyzer Live Simulator" in m.value for m in at.markdown)
    assert at.session_state["sim_playing"] is True
    assert len(at.metric) >= 3
    initial_decisions = at.session_state["sim_instance"].snapshot().total_decisions
    assert initial_decisions > 0

    # Next tick while playing accumulates another batch
    at.run()
    assert not at.exception
    assert at.session_state["sim_instance"].snapshot().total_decisions == initial_decisions * 2

    # Click Pause -> stops auto-play and holds count steady on rerun
    at.button(key="_sim_play_btn").click().run()
    assert not at.exception
    assert at.session_state["sim_playing"] is False
    at.run()
    assert at.session_state["sim_instance"].snapshot().total_decisions == initial_decisions * 2

    # Click Reset (resets and runs 1 fresh step)
    at.button(key="_sim_reset_btn").click().run()
    assert not at.exception
    assert at.session_state["sim_instance"].snapshot().total_decisions == initial_decisions


def test_simulator_preset_switch_and_auto_reset_vs_drift(ia_app_dir: Path):
    """Changing preset auto-resets by default and preserves history when drift toggle is on."""
    at = _open_simulator(ia_app_dir)
    batch_size = at.session_state["sim_config"].batch_size

    # Accumulate 2 batches while playing
    at.run()
    assert at.session_state["sim_instance"].snapshot().total_decisions == batch_size * 2

    # Switch preset with drift OFF -> auto-resets to 1 batch of Inverted Labels
    at.selectbox(key="_sim_preset_select").select("Inverted Labels").run()
    assert not at.exception
    assert at.session_state["sim_preset"] == "Inverted Labels"
    assert at.session_state["sim_config"].prediction_accuracy < 0
    assert at.session_state["sim_instance"].snapshot().total_decisions == batch_size

    # Enable "Keep history (drift)" toggle and change accuracy slider -> keeps accumulated count
    at.toggle(key="_sim_keep_history_toggle").set_value(True).run()
    assert at.session_state["sim_keep_history"] is True
    at.slider(key="_sim_accuracy_pct").set_value(80).run()
    assert not at.exception
    assert at.session_state["sim_config"].prediction_accuracy == 0.8
    assert at.session_state["sim_instance"].snapshot().total_decisions == batch_size

    # Next playing tick accumulates on top of prior history
    at.run()
    assert at.session_state["sim_instance"].snapshot().total_decisions == batch_size * 2


def test_simulator_load_into_impact_analyzer(ia_app_dir: Path):
    """Clicking 'Load into Impact Analyzer' populates session_state['impact_analyzer']."""
    at = _open_simulator(ia_app_dir)
    assert "impact_analyzer" not in at.session_state

    at.button(key="_sim_load_into_ia_btn").click().run()
    assert not at.exception
    assert isinstance(at.session_state["impact_analyzer"], ImpactAnalyzer)
    assert at.session_state["ia_is_sample_data"] is False
    assert any("Loaded into Impact Analyzer" in s.value for s in at.success)


def test_simulator_re_seeds_sliders_after_widget_key_cleanup(ia_app_dir: Path):
    """Returning to the page after Streamlit evicts transient widget keys restores slider values."""
    at = _open_simulator(ia_app_dir)
    at.selectbox(key="_sim_preset_select").select("Over-Filtered").run()
    assert not at.exception

    # Simulate Streamlit dropping transient _sim_* keys on page navigation while
    # keeping persisted sim_* state in session_state.
    returned = AppTest.from_file(str(ia_app_dir / "pages" / "4_Simulator.py"), default_timeout=30)
    for key in ("sim_instance", "sim_config", "sim_preset", "sim_playing", "sim_keep_history"):
        returned.session_state[key] = at.session_state[key]
    returned.run()
    assert not returned.exception

    cfg = returned.session_state["sim_config"]
    assert returned.selectbox(key="_sim_preset_select").value == "Over-Filtered"
    assert returned.slider(key="_sim_accuracy_pct").value == round(cfg.prediction_accuracy * 100)
    assert returned.slider(key="_sim_eligibility_pct").value == round(cfg.eligibility_pass * 100)
    assert returned.slider(key="_sim_n_actions").value == cfg.n_actions


def test_simulator_factor_strength_slider_updates_coverage_and_range(ia_app_dir: Path):
    """Maxing out Lever strength sets full coverage and 20x spread so L dominates wins."""
    at = _open_simulator(ia_app_dir)
    at.slider(key="_sim_l_strength_pct").set_value(100).run()
    assert not at.exception

    cfg = at.session_state["sim_config"]
    assert cfg.lever_coverage == 1.0
    assert cfg.lever_range == (0.05, 1.0)
    assert at.slider(key="_sim_l_cov_pct").value == 100
    assert at.slider(key="_sim_l_range").value == (0.05, 1.0)
