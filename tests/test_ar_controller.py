import numpy as np

from ar.controller import ARController, apply_envelope
from ar.rules import load_ar_rules, request_for

ENV, STATES = load_ar_rules()
BASE = STATES["unknown"]


def test_depth_clamped_below_near_limit():
    r = apply_envelope(BASE.with_(depth_m=ENV.depth_min_m), BASE.with_(depth_m=0.05), ENV)
    assert r.clamped.depth
    assert r.presentation.depth_m >= ENV.depth_min_m - 1e-9


def test_depth_clamped_above_far_limit():
    r = apply_envelope(BASE.with_(depth_m=ENV.depth_max_m), BASE.with_(depth_m=99.0), ENV)
    assert r.clamped.depth
    assert r.presentation.depth_m <= ENV.depth_max_m + 1e-9


def test_angular_size_clamped_to_legibility_minimum():
    r = apply_envelope(BASE, BASE.with_(angular_size_deg=0.01), ENV)
    assert r.clamped.angular_size


def test_no_clamp_flagged_when_request_is_already_legal():
    assert not apply_envelope(BASE, BASE, ENV).any_clamp


def test_depth_slew_bound():
    r = apply_envelope(BASE, BASE.with_(depth_m=ENV.depth_max_m), ENV)
    assert abs(r.presentation.depth_m - BASE.depth_m) <= ENV.max_depth_delta_m_per_frame + 1e-9
    assert r.clamped.depth_slew


def test_lateral_slew_bound():
    r = apply_envelope(BASE, BASE.with_(lateral_offset_deg=90.0), ENV)
    delta = abs(r.presentation.lateral_offset_deg - BASE.lateral_offset_deg)
    assert delta <= ENV.max_lateral_delta_deg_per_frame + 1e-9


def test_opacity_slew_bound():
    r = apply_envelope(BASE, BASE.with_(opacity=1.0), ENV)
    assert abs(r.presentation.opacity - BASE.opacity) <= ENV.max_opacity_delta_per_frame + 1e-9


def test_slew_moves_in_the_requested_direction():
    up = apply_envelope(BASE, BASE.with_(depth_m=ENV.depth_max_m), ENV)
    down = apply_envelope(BASE, BASE.with_(depth_m=ENV.depth_min_m), ENV)
    assert up.presentation.depth_m > BASE.depth_m
    assert down.presentation.depth_m < BASE.depth_m


def test_clamps_applied_before_slew_so_intermediates_stay_legal():
    # Requesting a wildly out-of-envelope depth must not drag intermediate frames
    # outside the envelope on the way there.
    c = ARController("unknown", ENV)
    for _ in range(500):
        r = apply_envelope(c.presentation, BASE.with_(depth_m=500.0), ENV)
        c._current = r.presentation
        assert ENV.depth_min_m - 1e-9 <= r.presentation.depth_m <= ENV.depth_max_m + 1e-9


def test_envelope_holds_under_adversarial_alternation():
    # Worst case: flip between the two most distant states every single frame.
    c = ARController("focus", ENV)
    prev = c.presentation
    for i in range(1000):
        r = c.step("frustration" if i % 2 == 0 else "focus")
        assert (
            abs(r.presentation.depth_m - prev.depth_m) <= ENV.max_depth_delta_m_per_frame + 1e-9
        )
        assert (
            abs(r.presentation.lateral_offset_deg - prev.lateral_offset_deg)
            <= ENV.max_lateral_delta_deg_per_frame + 1e-9
        )
        assert ENV.depth_min_m - 1e-9 <= r.presentation.depth_m <= ENV.depth_max_m + 1e-9
        prev = r.presentation


def test_envelope_holds_under_random_walk():
    rng = np.random.default_rng(42)
    c = ARController("unknown", ENV)
    names = list(STATES)
    for _ in range(2000):
        r = c.step(names[int(rng.integers(0, len(names)))])
        assert ENV.depth_min_m - 1e-9 <= r.presentation.depth_m <= ENV.depth_max_m + 1e-9
        assert (
            ENV.min_angular_size_deg - 1e-9
            <= r.presentation.angular_size_deg
            <= ENV.max_angular_size_deg + 1e-9
        )


def test_converges_to_the_request_when_state_is_held():
    c = ARController("frustration", ENV)
    for _ in range(5000):
        c.step("focus")
    target = request_for("focus")
    assert abs(c.presentation.depth_m - target.depth_m) < 1e-6
    assert abs(c.presentation.lateral_offset_deg - target.lateral_offset_deg) < 1e-6
    assert abs(c.presentation.opacity - target.opacity) < 1e-6


def test_steady_state_requires_no_clamping():
    c = ARController("focus", ENV)
    for _ in range(5000):
        c.step("focus")
    assert not c.step("focus").any_clamp


def test_controller_is_deterministic():
    seq = ["focus", "focus", "boredom", "frustration", "boredom", "unknown"] * 20

    def run():
        c = ARController("unknown", ENV)
        return [c.step(s).presentation for s in seq]

    assert run() == run()


def test_comfort_violation_rate_is_a_proportion():
    c = ARController("unknown", ENV)
    for _ in range(100):
        c.step("boredom")
    assert 0.0 <= c.comfort_violation_rate <= 1.0
    assert c.frames == 100


def test_clamp_counts_never_exceed_frame_count():
    c = ARController("unknown", ENV)
    for i in range(300):
        c.step("frustration" if i % 2 else "focus")
    for k, v in c.clamp_counts.items():
        assert 0 <= v <= c.frames, f"{k} counted {v} times over {c.frames} frames"


def test_zero_frames_reports_zero_violation_rate_not_nan():
    assert ARController("unknown", ENV).comfort_violation_rate == 0.0
