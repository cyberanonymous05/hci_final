// Affect stream for the showcase, from either the real model or a deterministic
// simulation.
//
// The simulated path is not decoration: a demo that only works when
// server/multitask_app.py is up, the webcam is permitted, and the room is lit
// well enough to land a face is a demo that fails in front of an audience. The
// showcase therefore falls back rather than showing an empty dashboard, and
// always states on screen which source it is on -- a simulated reading presented
// as a live one would be the dishonest version of this.

import type { MultiTaskMsg } from "../multitaskWs";

export const DIMENSIONS = [
  "Engagement",
  "Boredom",
  "Confusion",
  "Frustration",
] as const;

export type Dimension = (typeof DIMENSIONS)[number];

export interface AffectFrame {
  scores: Record<Dimension, number>;
  confidence: number;
  gate: "apply" | "defer";
  source: "live" | "simulated";
  latencyMs: number;
}

export const NEUTRAL_FRAME: AffectFrame = {
  scores: { Engagement: 0.5, Boredom: 0, Confusion: 0, Frustration: 0 },
  confidence: 0,
  gate: "defer",
  source: "simulated",
  latencyMs: 0,
};

/** Incommensurable periods per dimension so the four traces drift in and out of
 *  phase instead of pulsing together, which is what makes a simulated stream
 *  read as canned. */
const PERIODS: Record<Dimension, number> = {
  Engagement: 11_000,
  Boredom: 17_000,
  Confusion: 23_000,
  Frustration: 29_000,
};

const PHASE: Record<Dimension, number> = {
  Engagement: 0,
  Boredom: 2.1,
  Confusion: 4.2,
  Frustration: 1.3,
};

/** Deterministic in `tMs`, so the same moment always renders the same frame --
 *  a screenshot for the paper can be reproduced exactly. */
export function simulatedFrame(tMs: number): AffectFrame {
  const scores = {} as Record<Dimension, number>;
  for (const d of DIMENSIONS) {
    // Two harmonics: one slow sweep plus a faster ripple, so the trace has
    // structure at more than one timescale rather than being a clean sine.
    const a = Math.sin((tMs / PERIODS[d]) * Math.PI * 2 + PHASE[d]);
    const b = Math.sin((tMs / (PERIODS[d] / 3)) * Math.PI * 2 + PHASE[d] * 2);
    scores[d] = clamp01(0.5 + 0.42 * a + 0.1 * b);
  }
  // Engagement anti-correlates with Boredom in the data; letting them drift
  // independently produces frames that could not occur.
  scores.Engagement = clamp01(scores.Engagement * (1 - 0.45 * scores.Boredom));

  const confidence = clamp01(0.55 + 0.4 * Math.sin((tMs / 7000) * Math.PI * 2));
  return {
    scores,
    confidence,
    gate: confidence >= 0.6 ? "apply" : "defer",
    source: "simulated",
    latencyMs: 10.4,
  };
}

export function frameFromMessage(m: MultiTaskMsg): AffectFrame {
  const scores = {} as Record<Dimension, number>;
  for (const d of DIMENSIONS) scores[d] = clamp01(m.dimensions[d]?.p_high ?? 0);
  return {
    scores,
    confidence: m.confidence,
    gate: m.gate,
    source: "live",
    latencyMs: m.latency_ms,
  };
}

/** Exponential smoothing toward the newest frame.
 *
 *  The model emits at ~10 Hz and its per-frame estimates are noisy; animating
 *  straight from them makes every gauge jitter, which reads as an unstable
 *  system rather than an unstable estimate. `halfLifeMs` is the time for the
 *  displayed value to cover half the remaining distance, so the smoothing is
 *  frame-rate independent -- a fixed per-frame alpha would smooth differently on
 *  a 60 Hz and a 120 Hz display. */
export function smoothToward(
  shown: number,
  target: number,
  dtMs: number,
  halfLifeMs = 320,
): number {
  const k = 1 - Math.pow(0.5, dtMs / halfLifeMs);
  return shown + (target - shown) * k;
}

function clamp01(x: number): number {
  return Math.min(1, Math.max(0, Number.isFinite(x) ? x : 0));
}
