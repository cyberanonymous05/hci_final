import json
from pathlib import Path

from ar.rules import ARPresentation, ComfortEnvelope, load_ar_rules, request_for


def test_rules_file_exists_where_typescript_expects_it():
    # The single-source-of-truth contract: if this path moves, the TS import breaks.
    from ar.rules import RULES_PATH

    assert RULES_PATH.exists(), f"missing shared rule table at {RULES_PATH}"
    assert RULES_PATH.parts[-3:] == ("src", "ar", "arRules.json")


def test_load_returns_envelope_and_all_states():
    env, states = load_ar_rules()
    assert isinstance(env, ComfortEnvelope)
    # AR covers EAGER's full 4-class vocabulary (engaged/bored/confused/frustrated,
    # aliased to focus/boredom/confusion/frustration) plus the unknown fallback.
    assert set(states) == {"frustration", "boredom", "confusion", "focus", "unknown"}
    assert all(isinstance(v, ARPresentation) for v in states.values())


def test_envelope_bounds_are_ordered_and_sane():
    env, _ = load_ar_rules()
    assert 0 < env.depth_min_m < env.depth_max_m
    assert 0 < env.min_angular_size_deg < env.max_angular_size_deg
    assert env.max_depth_delta_m_per_frame > 0
    assert env.max_lateral_delta_deg_per_frame > 0
    assert env.max_opacity_delta_per_frame > 0


def test_every_state_request_starts_inside_the_envelope():
    # A rule table that ships out-of-envelope defaults would make the violation rate
    # unreadable — you could not tell rule aggressiveness from config error.
    env, states = load_ar_rules()
    for name, p in states.items():
        assert env.depth_min_m <= p.depth_m <= env.depth_max_m, f"{name} depth out of envelope"
        assert (
            env.min_angular_size_deg <= p.angular_size_deg <= env.max_angular_size_deg
        ), f"{name} angular size out of envelope"
        assert 0.0 <= p.opacity <= 1.0, f"{name} opacity out of range"
        assert p.panels >= 1, f"{name} must show at least one panel"
        assert p.anchor in {"world", "body", "head"}, f"{name} has an unknown anchor mode"


def test_unknown_state_falls_back():
    _, states = load_ar_rules()
    assert request_for("not-a-real-state") == states["unknown"]


def test_design_intent_holds_in_the_config():
    # These assertions encode the spec's design table. If someone retunes the rules and
    # inverts the intent, this fails rather than silently changing the paper's claims.
    _, s = load_ar_rules()
    # Frustration pulls content near and simplifies; focus pushes it away.
    assert s["frustration"].depth_m < s["focus"].depth_m
    assert s["frustration"].panels < s["boredom"].panels
    # Focus stays out of the way: lowest opacity, widest lateral offset.
    assert s["focus"].opacity == min(v.opacity for v in s.values())
    assert s["focus"].lateral_offset_deg == max(v.lateral_offset_deg for v in s.values())
    # Boredom spreads content into the periphery with more, smaller panels.
    assert s["boredom"].panels == max(v.panels for v in s.values())
    assert s["boredom"].angular_size_deg < s["frustration"].angular_size_deg
    # Head-locked content is the most discomfort-prone mode; reserve it for one state.
    head_locked = [k for k, v in s.items() if v.anchor == "head"]
    assert head_locked == ["frustration"]


def test_loading_an_explicit_path_bypasses_the_cache(tmp_path: Path):
    env, states = load_ar_rules()
    custom = tmp_path / "custom.json"
    raw = json.loads(
        (Path(__file__).resolve().parent.parent / "web/src/ar/arRules.json").read_text()
    )
    raw["envelope"]["depth_m"] = [0.9, 1.1]
    custom.write_text(json.dumps(raw))
    env2, _ = load_ar_rules(custom)
    assert env2.depth_min_m == 0.9
    # Default cache must be untouched by the explicit-path load.
    assert load_ar_rules()[0].depth_min_m == env.depth_min_m
