"""Shared AR rule config — loaded from the same JSON the TypeScript runtime uses.

Single source of truth is deliberate. If the paper's numbers came from a Python copy of
the rule table that had drifted from the shipped one, the numbers would describe a
system that does not exist.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

# web/src/ar/arRules.json, relative to the repo root
RULES_PATH = Path(__file__).resolve().parent.parent / "web" / "src" / "ar" / "arRules.json"


@dataclass(frozen=True)
class ComfortEnvelope:
    """Human-factors limits the controller is not permitted to leave."""

    depth_min_m: float
    depth_max_m: float
    min_angular_size_deg: float
    max_angular_size_deg: float
    max_depth_delta_m_per_frame: float
    max_lateral_delta_deg_per_frame: float
    max_opacity_delta_per_frame: float

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "ComfortEnvelope":
        return ComfortEnvelope(
            depth_min_m=float(d["depth_m"][0]),
            depth_max_m=float(d["depth_m"][1]),
            min_angular_size_deg=float(d["min_angular_size_deg"]),
            max_angular_size_deg=float(d["max_angular_size_deg"]),
            max_depth_delta_m_per_frame=float(d["max_depth_delta_m_per_frame"]),
            max_lateral_delta_deg_per_frame=float(d["max_lateral_delta_deg_per_frame"]),
            max_opacity_delta_per_frame=float(d["max_opacity_delta_per_frame"]),
        )


@dataclass(frozen=True)
class ARPresentation:
    """A spatial presentation — either a request from the rule table, or a safe result."""

    anchor: str
    depth_m: float
    angular_size_deg: float
    lateral_offset_deg: float
    panels: int
    opacity: float
    damping: float

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "ARPresentation":
        return ARPresentation(
            anchor=str(d["anchor"]),
            depth_m=float(d["depth_m"]),
            angular_size_deg=float(d["angular_size_deg"]),
            lateral_offset_deg=float(d["lateral_offset_deg"]),
            panels=int(d["panels"]),
            opacity=float(d["opacity"]),
            damping=float(d["damping"]),
        )

    def with_(self, **kw: Any) -> "ARPresentation":
        return replace(self, **kw)


_CACHE: tuple[ComfortEnvelope, dict[str, ARPresentation]] | None = None
_ALIAS_CACHE: dict[str, str] | None = None


def load_ar_rules(
    path: Path | str | None = None,
) -> tuple[ComfortEnvelope, dict[str, ARPresentation]]:
    """Load (envelope, per-state presentations). Cached for the default path."""
    global _CACHE, _ALIAS_CACHE
    if path is None and _CACHE is not None:
        return _CACHE
    p = Path(path) if path is not None else RULES_PATH
    raw = json.loads(p.read_text())
    env = ComfortEnvelope.from_dict(raw["envelope"])
    states = {k: ARPresentation.from_dict(v) for k, v in raw["states"].items()}
    if path is None:
        _CACHE = (env, states)
        _ALIAS_CACHE = dict(raw.get("aliases", {}))
    return env, states


def load_aliases(path: Path | str | None = None) -> dict[str, str]:
    """State-vocabulary alias map. See ``normalize_state`` for the rationale."""
    global _ALIAS_CACHE
    if path is None and _ALIAS_CACHE is not None:
        return _ALIAS_CACHE
    p = Path(path) if path is not None else RULES_PATH
    aliases = dict(json.loads(p.read_text()).get("aliases", {}))
    if path is None:
        _ALIAS_CACHE = aliases
    return aliases


def normalize_state(state: str) -> str:
    """Map either subsystem's vocabulary into the canonical AR state set.

    Two subsystems feed the AR layer with different vocabularies::

        SP1    -> focus | boredom | frustration | unknown
        EAGER  -> engaged | bored | confused | frustrated

    Rather than squeeze EAGER's four states into SP1's three -- which would collapse
    ``confused`` and ``frustrated``, states that want *opposite* spatial treatment --
    the rule table carries a canonical superset and this map normalises into it.

    Three aliases are pure spelling. The fourth, ``engaged -> focus``, is a genuine
    judgement call: both denote "productively occupied, do not interrupt", so they get
    the same spatial treatment. That is a stated heuristic, not a validated
    equivalence, and the paper must present it as one.
    """
    return load_aliases().get(state, state)


def request_for(state: str, states: dict[str, ARPresentation] | None = None) -> ARPresentation:
    """The raw rule-table request for a state, before any constraint is applied.

    Accepts either vocabulary; unrecognised states fall back to ``unknown``.
    """
    if states is None:
        _, states = load_ar_rules()
    return states.get(normalize_state(state), states["unknown"])
