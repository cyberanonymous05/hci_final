// Turns a UI config into "what changed, and why" -- the causal statement behind
// each adaptation, rather than only naming the winning dimension.
//
// Two things here are load-bearing:
//
//   * ACTIVATION thresholds live in this file and are imported by TaskRunner,
//     not duplicated in it. When the two drifted apart the panel would narrate
//     adaptations that never rendered (or stay silent on ones that did), which
//     is worse than no explanation: it is a confident, checkable falsehood about
//     the user's own screen.
//
//   * Suppressions are reported, not just activations. When Frustration holds
//     back the extra material Boredom asked for, the user sees content *not*
//     appear; an explanation panel that only ever narrates additions leaves that
//     as an unexplained absence. Saying "held back because you seem frustrated"
//     is the difference between a system that looks arbitrary and one that looks
//     considered.

import type { MultiTaskMsg } from "../multitaskWs";
import type { MultiDimUIConfig } from "../multiDimRules";

/** Thresholds at which each axis visibly changes the interface. Shared with
 *  TaskRunner so the narration and the render cannot disagree. */
export const ACTIVATION = {
  scaffolding: 0.5,
  density: 0.6,
  pace: 0.6,
  condense: 0.6,
  refresh: 0.6,
} as const;

export interface Rationale {
  /** stable id for logging/analysis, not shown to the user */
  id: string;
  /** what the user can see happening, in the interface's own terms */
  change: string;
  /** the state that caused it, with its strength */
  because: string;
  /** true when this describes something withheld rather than applied */
  suppression?: boolean;
}

const READABLE_FEATURE: Record<string, string> = {
  browDownLeft: "left eyebrow lowered", browDownRight: "right eyebrow lowered",
  browInnerUp: "inner eyebrows raised", eyeSquintLeft: "left eye squinting",
  eyeSquintRight: "right eye squinting", eyeWideLeft: "left eye widened",
  eyeWideRight: "right eye widened", mouthFrownLeft: "left mouth corner down",
  mouthFrownRight: "right mouth corner down", jawOpen: "jaw open",
  mouthPucker: "lips pursed", eyeBlinkLeft: "left eye blinking",
  eyeBlinkRight: "right eye blinking", ear: "blink rate", mar: "mouth openness",
  yaw: "head turn (left/right)", pitch: "head tilt (up/down)",
  roll: "head tilt (sideways)",
};

export function readableFeature(feature: string): string {
  return READABLE_FEATURE[feature] ?? feature;
}

function pct(x: number): string {
  return `${Math.round(x * 100)}%`;
}

/** The facial evidence that pushed the reading up, strongest first. Negative
 *  SHAP values are evidence *against* the state and would read as
 *  contradictions if listed as reasons for it. */
export function supportingEvidence(msg: MultiTaskMsg, limit = 2): string[] {
  return msg.explanation
    .filter((e) => e.shap > 0)
    .sort((a, b) => b.shap - a.shap)
    .slice(0, limit)
    .map((e) => readableFeature(e.feature));
}

export function explainAdaptations(
  msg: MultiTaskMsg | null,
  ui: MultiDimUIConfig,
): Rationale[] {
  if (!msg) return [];
  if (msg.gate === "defer") {
    return [{
      id: "gate-defer",
      change: "Interface held at its normal settings",
      because:
        `the reading is only ${pct(msg.confidence)} confident, below the ` +
        `threshold needed to act on it`,
    }];
  }

  const d = msg.dimensions;
  const bore = d.Boredom?.p_high ?? 0;
  const frus = d.Frustration?.p_high ?? 0;
  const conf = d.Confusion?.p_high ?? 0;
  const eng = d.Engagement?.p_high ?? 0;

  const out: Rationale[] = [];

  if (ui.condense >= ACTIVATION.condense) {
    out.push({
      id: "condense",
      change: "Cut the passage down to its key point",
      because: `frustration is high (${pct(frus)}) — less to read, not re-worded`,
    });
  }

  if (ui.scaffolding >= ACTIVATION.scaffolding) {
    out.push({
      id: "scaffolding",
      change: ui.condense >= ACTIVATION.condense
        ? "Added a hint alongside the shortened text"
        : "Simplified the wording and added a hint",
      because: `confusion is high (${pct(conf)})`,
    });
  }

  if (ui.pace >= ACTIVATION.pace) {
    out.push({
      id: "pace",
      change: "Eased the pacing and removed time pressure",
      because: `frustration is high (${pct(frus)})`,
    });
  }

  if (ui.refresh >= ACTIVATION.refresh) {
    out.push({
      id: "refresh",
      change: "Refreshed the look of the page",
      because: `boredom is high (${pct(bore)})`,
    });
  }

  if (ui.density >= ACTIVATION.density) {
    out.push({
      id: "density",
      change: "Offered extra material to explore",
      because: `boredom is high (${pct(bore)}) and nothing is competing with it`,
    });
  } else if (bore >= ACTIVATION.density && frus > 0) {
    // The conflict rule in multiDimRules made this choice; without narrating it
    // the withheld content is simply missing with no account of why.
    out.push({
      id: "density-suppressed",
      change: "Held back the extra material boredom would normally add",
      because:
        `frustration (${pct(frus)}) outweighs it — more to read is the wrong ` +
        `answer to being stuck`,
      suppression: true,
    });
  }

  if (out.length === 0) {
    out.push({
      id: "steady",
      change: "Left the interface as it is",
      because: eng >= 0.5
        ? `engagement is steady (${pct(eng)}) — nothing needs changing`
        : "no state is strong enough to act on",
    });
  }
  return out;
}
