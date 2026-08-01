// Adaptive interface rules driven by all FOUR predicted dimensions independently,
// rather than a single mutually-exclusive state (web/src/ruleEngine.ts / rules.json).
// Each dimension modulates a different, largely-orthogonal UI axis, so e.g. a user
// who is simultaneously somewhat bored AND somewhat confused (both real, both
// non-exclusive per DAiSEE's own label structure) gets both adaptations at once
// instead of the system having to arbitrarily pick one "dominant" state.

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
}

export function applyMultiDimRules(msg: MultiTaskMsg | null): MultiDimUIConfig {
  if (!msg) return { scaffolding: 0, pace: 0, density: 0.4, salience: 0.4 };
  const conf = msg.dimensions.Confusion?.p_high ?? 0;
  const frus = msg.dimensions.Frustration?.p_high ?? 0;
  const bore = msg.dimensions.Boredom?.p_high ?? 0;
  const engage = msg.dimensions.Engagement?.p_high ?? 0.5;
  return {
    scaffolding: conf,
    pace: frus,
    density: bore,
    salience: 1 - engage,
  };
}
