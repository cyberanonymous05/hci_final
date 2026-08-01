"""Comfort-constrained AR adaptation controller (Python mirror of arRuleEngine.ts).

Kept deliberately dependency-free and line-by-line comparable to the TypeScript so the
parity test is meaningful. Any behavioural change here must be made in both files.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from ar.rules import ARPresentation, ComfortEnvelope, load_ar_rules, request_for

CLAMP_KEYS = ("depth", "angular_size", "depth_slew", "lateral_slew", "opacity_slew")


@dataclass
class ClampReport:
    """Which comfort constraints fired on a frame. Counted, never silently swallowed."""

    depth: bool = False
    angular_size: bool = False
    depth_slew: bool = False
    lateral_slew: bool = False
    opacity_slew: bool = False

    @property
    def any(self) -> bool:
        return any(getattr(self, k) for k in CLAMP_KEYS)

    def as_dict(self) -> dict[str, bool]:
        return {k: getattr(self, k) for k in CLAMP_KEYS}


@dataclass
class ARFrameResult:
    presentation: ARPresentation
    clamped: ClampReport

    @property
    def any_clamp(self) -> bool:
        return self.clamped.any


def _clamp_to(v: float, lo: float, hi: float) -> tuple[float, bool]:
    if v < lo:
        return lo, True
    if v > hi:
        return hi, True
    return v, False


def _slew(prev: float, nxt: float, max_delta: float) -> tuple[float, bool]:
    """Limit ``nxt`` to within ``max_delta`` of ``prev``."""
    d = nxt - prev
    if abs(d) <= max_delta:
        return nxt, False
    return prev + math.copysign(max_delta, d), True


def apply_envelope(
    prev: ARPresentation,
    request: ARPresentation,
    env: ComfortEnvelope | None = None,
) -> ARFrameResult:
    """Absolute clamps first, then slew limits.

    Order matters. Slew-limiting toward an out-of-envelope target would let the
    intermediate frames sit outside the comfort envelope, which is exactly the
    situation the envelope exists to prevent.
    """
    if env is None:
        env, _ = load_ar_rules()
    clamped = ClampReport()

    depth_abs, clamped.depth = _clamp_to(request.depth_m, env.depth_min_m, env.depth_max_m)
    size_abs, clamped.angular_size = _clamp_to(
        request.angular_size_deg, env.min_angular_size_deg, env.max_angular_size_deg
    )

    depth, clamped.depth_slew = _slew(prev.depth_m, depth_abs, env.max_depth_delta_m_per_frame)
    lateral, clamped.lateral_slew = _slew(
        prev.lateral_offset_deg,
        request.lateral_offset_deg,
        env.max_lateral_delta_deg_per_frame,
    )
    opacity, clamped.opacity_slew = _slew(
        prev.opacity, request.opacity, env.max_opacity_delta_per_frame
    )

    # Angular size tracks depth continuously rather than snapping — a slew-limited
    # approach in depth paired with an instant size change reads as a scale pop.
    size_step = abs(size_abs - prev.angular_size_deg)
    denom = abs(depth_abs - prev.depth_m)
    depth_progress = 1.0 if denom < 1e-9 else min(1.0, abs(depth - prev.depth_m) / denom)
    direction = 0.0 if size_abs == prev.angular_size_deg else math.copysign(1.0, size_abs - prev.angular_size_deg)
    angular = prev.angular_size_deg + direction * size_step * depth_progress

    presentation = ARPresentation(
        anchor=request.anchor,
        depth_m=depth,
        angular_size_deg=angular,
        lateral_offset_deg=lateral,
        panels=request.panels,
        opacity=opacity,
        damping=request.damping,
    )
    return ARFrameResult(presentation=presentation, clamped=clamped)


@dataclass
class ARController:
    """Stateful, deterministic frame-by-frame controller.

    Determinism is what makes the offline evaluation meaningful: the same replayed
    state sequence must always produce the same presentation sequence and the same
    reported metrics.
    """

    initial_state: str = "unknown"
    env: ComfortEnvelope | None = None
    clamp_counts: dict[str, int] = field(default_factory=lambda: {k: 0 for k in CLAMP_KEYS})
    frames: int = 0
    clamped_frames: int = 0

    def __post_init__(self) -> None:
        if self.env is None:
            self.env, _ = load_ar_rules()
        req = request_for(self.initial_state)
        # Seed from the envelope-legal version of the request so frame 0 is already valid.
        self._current = apply_envelope(req, req, self.env).presentation

    def step(self, state: str) -> ARFrameResult:
        result = apply_envelope(self._current, request_for(state), self.env)
        self._current = result.presentation
        self.frames += 1
        if result.any_clamp:
            self.clamped_frames += 1
        for k in CLAMP_KEYS:
            if getattr(result.clamped, k):
                self.clamp_counts[k] += 1
        return result

    @property
    def presentation(self) -> ARPresentation:
        return self._current

    @property
    def comfort_violation_rate(self) -> float:
        """Fraction of frames on which at least one comfort constraint fired."""
        return 0.0 if self.frames == 0 else self.clamped_frames / self.frames

    def report(self) -> dict[str, Any]:
        return {
            "frames": self.frames,
            "comfort_violation_rate": self.comfort_violation_rate,
            "clamp_counts": dict(self.clamp_counts),
        }
