import arRules from "./arRules.json";

export type AnchorMode = "world" | "body" | "head";

/** A requested spatial presentation, straight from the rule table. */
export interface ARPresentation {
  anchor: AnchorMode;
  depth_m: number;
  angular_size_deg: number;
  lateral_offset_deg: number;
  panels: number;
  opacity: number;
  damping: number;
}

/** Human-factors envelope the controller is not allowed to leave. */
export interface ComfortEnvelope {
  depth_m: [number, number];
  min_angular_size_deg: number;
  max_angular_size_deg: number;
  max_depth_delta_m_per_frame: number;
  max_lateral_delta_deg_per_frame: number;
  max_opacity_delta_per_frame: number;
}

/** Which constraints fired on a given frame. Counted, never silently swallowed. */
export interface ClampReport {
  depth: boolean;
  angularSize: boolean;
  depthSlew: boolean;
  lateralSlew: boolean;
  opacitySlew: boolean;
}

export interface ARFrameResult {
  presentation: ARPresentation;
  clamped: ClampReport;
  /** true if any constraint fired this frame */
  anyClamp: boolean;
}

// JSON import widens the tuple `depth_m: [number, number]` to `number[]`, so route the
// cast through `unknown` — the runtime shape matches ComfortEnvelope by construction.
const RULES = arRules as unknown as {
  aliases: Record<string, string>;
  envelope: ComfortEnvelope;
  states: Record<string, ARPresentation>;
};

export const DEFAULT_ENVELOPE: ComfortEnvelope = RULES.envelope;

/**
 * Two subsystems feed the AR layer with different state vocabularies:
 *   SP1    → focus | boredom | frustration | unknown
 *   EAGER  → engaged | bored | confused | frustrated
 *
 * Rather than squeeze EAGER's four states into SP1's three (which would collapse
 * `confused` and `frustrated`, states that want *opposite* spatial treatment), the AR
 * rule table carries a canonical superset and this alias map normalises into it.
 *
 * Three aliases are pure spelling: bored/boredom, frustrated/frustration,
 * confused/confusion. The fourth, `engaged → focus`, is a genuine judgement call:
 * both denote "the user is productively occupied, do not interrupt", so they get the
 * same spatial treatment. That is a stated heuristic, not a validated equivalence, and
 * the paper must present it as one.
 */
export const STATE_ALIASES: Record<string, string> = RULES.aliases;

export function normalizeState(state: string): string {
  return STATE_ALIASES[state] ?? state;
}

/** Canonical AR states, i.e. the keys the rule table actually defines. */
export const AR_STATES: string[] = Object.keys(RULES.states);

export function noClamp(): ClampReport {
  return { depth: false, angularSize: false, depthSlew: false, lateralSlew: false, opacitySlew: false };
}

/**
 * Raw rule lookup — the *request*, before any constraint is applied.
 * Accepts either vocabulary; unrecognised states fall back to `unknown`.
 */
export function requestFor(state: string): ARPresentation {
  return RULES.states[normalizeState(state)] ?? RULES.states.unknown;
}

function clampTo(v: number, lo: number, hi: number): [number, boolean] {
  if (v < lo) return [lo, true];
  if (v > hi) return [hi, true];
  return [v, false];
}

/** Limit `next` to within `maxDelta` of `prev`. Returns [value, didLimit]. */
function slew(prev: number, next: number, maxDelta: number): [number, boolean] {
  const d = next - prev;
  if (Math.abs(d) <= maxDelta) return [next, false];
  return [prev + Math.sign(d) * maxDelta, true];
}

/**
 * Applies the comfort envelope to a requested presentation, given the presentation
 * currently on screen. Order matters: absolute clamps first (is this position
 * physically comfortable at all?), then slew limits (can we legally move there this
 * frame?). Doing it the other way round would let a slew-limited step land outside
 * the envelope.
 */
export function applyEnvelope(
  prev: ARPresentation,
  request: ARPresentation,
  env: ComfortEnvelope = DEFAULT_ENVELOPE,
): ARFrameResult {
  const clamped = noClamp();

  const [depthAbs, depthHit] = clampTo(request.depth_m, env.depth_m[0], env.depth_m[1]);
  clamped.depth = depthHit;

  const [sizeAbs, sizeHit] = clampTo(
    request.angular_size_deg,
    env.min_angular_size_deg,
    env.max_angular_size_deg,
  );
  clamped.angularSize = sizeHit;

  const [depth, depthSlewHit] = slew(prev.depth_m, depthAbs, env.max_depth_delta_m_per_frame);
  clamped.depthSlew = depthSlewHit;

  const [lateral, latSlewHit] = slew(
    prev.lateral_offset_deg,
    request.lateral_offset_deg,
    env.max_lateral_delta_deg_per_frame,
  );
  clamped.lateralSlew = latSlewHit;

  const [opacity, opSlewHit] = slew(prev.opacity, request.opacity, env.max_opacity_delta_per_frame);
  clamped.opacitySlew = opSlewHit;

  // Angular size follows depth continuously rather than snapping: a slew-limited
  // approach in depth with an instant size jump reads as a scale pop.
  const sizeStep = Math.abs(sizeAbs - prev.angular_size_deg);
  const depthProgress =
    Math.abs(depthAbs - prev.depth_m) < 1e-9
      ? 1
      : Math.min(1, Math.abs(depth - prev.depth_m) / Math.abs(depthAbs - prev.depth_m));
  const angular_size_deg =
    prev.angular_size_deg + Math.sign(sizeAbs - prev.angular_size_deg) * sizeStep * depthProgress;

  const presentation: ARPresentation = {
    anchor: request.anchor,
    depth_m: depth,
    angular_size_deg,
    lateral_offset_deg: lateral,
    panels: request.panels,
    opacity,
    damping: request.damping,
  };

  const anyClamp =
    clamped.depth || clamped.angularSize || clamped.depthSlew || clamped.lateralSlew || clamped.opacitySlew;

  return { presentation, clamped, anyClamp };
}

/**
 * Stateful controller: feed it affect states frame by frame, it returns the
 * presentation actually safe to render. Deterministic — same input sequence always
 * yields the same output sequence, which is what makes the offline eval meaningful.
 */
export class ARController {
  private current: ARPresentation;
  private env: ComfortEnvelope;
  readonly clampCounts: Record<keyof ClampReport, number> = {
    depth: 0,
    angularSize: 0,
    depthSlew: 0,
    lateralSlew: 0,
    opacitySlew: 0,
  };
  private frames = 0;
  private clampedFrames = 0;

  constructor(initialState = "unknown", env: ComfortEnvelope = DEFAULT_ENVELOPE) {
    this.env = env;
    // Seed from the envelope-legal version of the initial request so frame 0 is valid.
    const req = requestFor(initialState);
    this.current = applyEnvelope(req, req, env).presentation;
  }

  step(state: string): ARFrameResult {
    const result = applyEnvelope(this.current, requestFor(state), this.env);
    this.current = result.presentation;
    this.frames += 1;
    if (result.anyClamp) this.clampedFrames += 1;
    (Object.keys(this.clampCounts) as (keyof ClampReport)[]).forEach((k) => {
      if (result.clamped[k]) this.clampCounts[k] += 1;
    });
    return result;
  }

  get presentation(): ARPresentation {
    return { ...this.current };
  }

  /** Fraction of frames on which at least one comfort constraint fired. */
  get comfortViolationRate(): number {
    return this.frames === 0 ? 0 : this.clampedFrames / this.frames;
  }

  get frameCount(): number {
    return this.frames;
  }
}
