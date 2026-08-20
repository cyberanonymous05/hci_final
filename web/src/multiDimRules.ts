// Adaptive interface rules driven by all FOUR predicted dimensions independently,
// rather than a single mutually-exclusive state (web/src/ruleEngine.ts / rules.json).
// Each dimension modulates a different, largely-orthogonal UI axis, so e.g. a user
// who is simultaneously somewhat bored AND somewhat confused (both real, both
// non-exclusive per DAiSEE's own label structure) gets both adaptations at once
// instead of the system having to arbitrarily pick one "dominant" state.
//
// Two axes are deliberately *not* independent of each other -- see CONFLICT below.

import type { MultiTaskMsg } from "./multitaskWs";

export interface MultiDimUIConfig {
  /** 0 (no scaffolding) .. 1 (max scaffolding): hints/simplified wording, driven by Confusion */
  scaffolding: number;
  /** 0 (no slowdown) .. 1 (max slowdown): pacing / time pressure, driven by Frustration */
  pace: number;
  /** 0 (minimal) .. 1 (dense): extra/novel content offered, driven by Boredom */
  density: number;
  /** 0 (get out of the way) .. 1 (prompt for attention): chrome salience, driven by (1 - Engagement) */
  salience: number;
  /** 0 (full text) .. 1 (summary only): cut reading volume, driven by Frustration */
  condense: number;
  /** 0 (steady) .. 1 (visually refreshed): novelty + encouragement, driven by Boredom */
  refresh: number;
}

/** What the interface looks like when the model has nothing confident to say.
 *  Not all-zero: a UI with zero density and zero salience is not "neutral", it
 *  is an actively stripped-back one. These are the unadapted defaults. */
export const NEUTRAL: MultiDimUIConfig = {
  scaffolding: 0,
  pace: 0,
  density: 0.4,
  salience: 0.4,
  condense: 0,
  refresh: 0,
};

export function applyMultiDimRules(msg: MultiTaskMsg | null): MultiDimUIConfig {
  if (!msg) return { ...NEUTRAL };

  // The server already decides whether its own estimate is trustworthy enough to
  // act on (eager/gate.py, calibrated confidence vs tau) and ships that verdict
  // as `gate`. Adapting on a "defer" frame contradicts the system's own
  // explanation panel, which simultaneously labels the reading "needs
  // confirmation" -- the interface would be changing on evidence it is telling
  // the user not to trust.
  if (msg.gate === "defer") return { ...NEUTRAL };

  // `activation` rather than `p_high`: the two estimators behind these four
  // dimensions decide at different points (deep Frustration at 0.20, blendshape
  // Engagement at 0.50), and the ACTIVATION thresholds below assume a common
  // scale. Using raw p_high made condense and scaffolding fire essentially never
  // while every offline metric said the model worked. Falls back to p_high for
  // servers that predate the field.
  const level = (d: keyof MultiTaskMsg["dimensions"], fallback = 0) => {
    const s = msg.dimensions[d];
    return s?.activation ?? s?.p_high ?? fallback;
  };
  const conf = level("Confusion");
  const frus = level("Frustration");
  const bore = level("Boredom");
  const engage = level("Engagement", 0.5);

  // CONFLICT: Boredom asks for *more* material, Frustration asks for *less*.
  // Held simultaneously -- which DAiSEE's non-exclusive labels permit and which
  // does occur -- the naive independent mapping hands a frustrated user extra
  // reading, the single worst response available. Frustration therefore
  // attenuates density rather than competing with it: the bored-and-frustrated
  // user gets variety (refresh) without added volume.
  const density = bore * (1 - frus);

  return {
    scaffolding: conf,
    pace: frus,
    density,
    salience: 1 - engage,
    condense: frus,
    refresh: bore,
  };
}
