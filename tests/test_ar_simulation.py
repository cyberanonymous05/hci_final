import json

import pytest

from ar.rules import load_ar_rules
from ar.simulate import (
    Hysteresis,
    adversarial_state_sequence,
    format_markdown,
    generate_state_sequence,
    run_all,
    run_simulation,
)

ENV, _ = load_ar_rules()


def test_hysteresis_holds_state_until_dwell_elapses():
    h = Hysteresis(600.0)
    assert h.update("focus", 0) == "focus"
    assert h.update("frustration", 100) == "focus"
    assert h.update("frustration", 300) == "focus"
    assert h.update("frustration", 800) == "frustration"


def test_hysteresis_resets_clock_when_candidate_changes():
    h = Hysteresis(600.0)
    h.update("focus", 0)
    h.update("frustration", 100)
    h.update("boredom", 400)  # candidate flipped; clock restarts
    assert h.update("boredom", 800) == "focus"  # only 400 ms dwell so far
    assert h.update("boredom", 1100) == "boredom"


def test_hysteresis_suppresses_flicker():
    h = Hysteresis(600.0)
    states = ["focus", "frustration", "boredom"]
    held = [h.update(states[i % 3], i * 16.7) for i in range(300)]
    assert set(held) == {"focus"}  # nothing survives 600 ms at 60 Hz alternation


def test_generated_sequence_is_deterministic_and_correct_length():
    a = generate_state_sequence(500, seed=42)
    b = generate_state_sequence(500, seed=42)
    assert a == b
    assert len(a) == 500
    assert generate_state_sequence(500, seed=7) != a


def test_generated_sequence_has_persistent_dwells():
    # An i.i.d. sequence would make hysteresis look far better than it is, so the
    # generator must produce runs, not noise.
    seq = generate_state_sequence(5000, seed=42, mean_dwell_frames=90)
    runs = 1 + sum(1 for a, b in zip(seq, seq[1:]) if a != b)
    assert runs < len(seq) / 10


def test_adversarial_sequence_alternates_every_frame():
    seq = adversarial_state_sequence(10)
    assert all(a != b for a, b in zip(seq, seq[1:]))


def test_simulation_respects_envelope_on_realistic_input():
    r = run_simulation(generate_state_sequence(2000, seed=42))
    assert r["envelope_respected"]
    assert r["depth_range_m"][0] >= ENV.depth_min_m - 1e-9
    assert r["depth_range_m"][1] <= ENV.depth_max_m + 1e-9


def test_simulation_respects_envelope_on_adversarial_input():
    r = run_simulation(adversarial_state_sequence(2000))
    assert r["smoothness"]["max_depth_delta_m"] <= ENV.max_depth_delta_m_per_frame + 1e-9
    assert (
        r["smoothness"]["max_lateral_delta_deg"] <= ENV.max_lateral_delta_deg_per_frame + 1e-9
    )


def test_hysteresis_reduces_transitions():
    seq = generate_state_sequence(5000, seed=42)
    with_h = run_simulation(seq, min_dwell_ms=600.0)
    without_h = run_simulation(seq, min_dwell_ms=0.0)
    assert with_h["transitions"] <= without_h["transitions"]


def test_simulation_is_deterministic():
    seq = generate_state_sequence(1000, seed=42)
    a = run_simulation(seq, measure_overhead=False)
    b = run_simulation(seq, measure_overhead=False)
    assert a["controller"] == b["controller"]
    assert a["smoothness"] == b["smoothness"]
    assert a["transitions"] == b["transitions"]


def test_controller_cost_is_a_small_fraction_of_the_frame_budget():
    # The controller is arithmetic on a handful of floats. If this ever approaches the
    # budget, something has gone structurally wrong — it is not a tuning issue.
    r = run_simulation(generate_state_sequence(2000, seed=42))
    assert r["controller_cost"]["budget_fraction_p99"] < 0.5


def test_state_distribution_sums_to_one():
    r = run_simulation(generate_state_sequence(1000, seed=42), measure_overhead=False)
    assert sum(r["state_distribution"].values()) == pytest.approx(1.0)


def test_run_all_writes_results(tmp_path):
    results = run_all(n_frames=500, seed=42, out_dir=tmp_path)
    assert set(results["arms"]) == {"realistic", "adversarial", "no_hysteresis"}
    payload = json.loads((tmp_path / "ar_simulation.json").read_text())
    assert payload["arms"]["realistic"]["envelope_respected"]
    md = (tmp_path / "ar_summary.md").read_text()
    assert "AR Adaptive Layer" in md


def test_markdown_summary_retains_the_scope_caveat():
    # The caveat is part of the deliverable. If it gets edited out, this fails.
    md = format_markdown(run_all(n_frames=300, seed=42))
    assert "requires a study with participants" in md
    assert "NOT a measurement of any physical headset" in md
