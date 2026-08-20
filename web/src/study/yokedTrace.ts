// Record and replay of an adaptation trace, for the Yoked control condition.
//
// Static vs Adaptive confounds two things: that the interface *changed*, and
// that it changed *for this participant at the right moment*. A yoked control
// fires the identical adaptations at the identical times, driven by someone
// else's session, so an Adaptive-over-Yoked difference is attributable to the
// timing being correct -- which is the actual hypothesis. With an Engagement
// estimator at ROC-AUC 0.722 rather than 0.95, that is where the result lives.
//
// The yoked participant's camera still runs and their real affect is still
// logged. Only the *adaptation* comes from the replayed trace. That matters for
// two reasons: the experience must be indistinguishable from Adaptive (same
// camera light, same permission prompt), and their own affect readings are still
// wanted for the self-report correlation.

import type { MultiDimUIConfig } from "../multiDimRules";

export interface TraceSample {
  /** milliseconds since task start */
  t_ms: number;
  ui: MultiDimUIConfig;
}

export interface YokedTrace {
  sourceParticipantId: string;
  sourceCondition: string;
  samples: TraceSample[];
}

/** Only record when the interface actually changed state, not every frame.
 *  At 10 fps a 3-minute task is 1,800 frames; the adaptations that matter are
 *  the handful of threshold crossings, and storing every frame makes the trace
 *  unreadable and the replay indistinguishable from noise. */
export const RECORD_EPSILON = 0.05;

export function shouldRecord(prev: MultiDimUIConfig | null, next: MultiDimUIConfig): boolean {
  if (!prev) return true;
  const keys: (keyof MultiDimUIConfig)[] =
    ["scaffolding", "pace", "density", "salience", "condense", "refresh"];
  return keys.some((k) => Math.abs(prev[k] - next[k]) >= RECORD_EPSILON);
}

export class TraceRecorder {
  private samples: TraceSample[] = [];
  private last: MultiDimUIConfig | null = null;
  private t0: number | null = null;

  start(now: number) {
    this.t0 = now;
    this.samples = [];
    this.last = null;
  }

  observe(ui: MultiDimUIConfig, now: number) {
    if (this.t0 === null) return;
    if (!shouldRecord(this.last, ui)) return;
    this.samples.push({ t_ms: now - this.t0, ui: { ...ui } });
    this.last = { ...ui };
  }

  build(participantId: string, condition: string): YokedTrace {
    return { sourceParticipantId: participantId, sourceCondition: condition,
             samples: this.samples };
  }
}

/** The config to show at `elapsed_ms`: the most recent sample at or before it.
 *
 *  Step, not interpolate. The recorded trace is a sequence of states the
 *  interface actually held; smoothing between them would show the yoked
 *  participant configurations the source participant never saw, which is a
 *  different stimulus rather than a replayed one. */
export function sampleAt(trace: YokedTrace, elapsedMs: number): MultiDimUIConfig | null {
  const s = trace.samples;
  if (s.length === 0) return null;
  if (elapsedMs < s[0].t_ms) return null;   // before the first change: unadapted
  let lo = 0, hi = s.length - 1, best = 0;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (s[mid].t_ms <= elapsedMs) { best = mid; lo = mid + 1; } else { hi = mid - 1; }
  }
  return s[best].ui;
}

export function isValidTrace(v: unknown): v is YokedTrace {
  if (typeof v !== "object" || v === null) return false;
  const t = v as Partial<YokedTrace>;
  if (typeof t.sourceParticipantId !== "string") return false;
  if (!Array.isArray(t.samples)) return false;
  return t.samples.every(
    (s) => typeof s?.t_ms === "number" && Number.isFinite(s.t_ms) &&
           typeof s?.ui === "object" && s.ui !== null &&
           typeof (s.ui as MultiDimUIConfig).salience === "number");
}

const KEY = "study.yokedTrace.v1";

/** Persisted so the next participant in a Latin square can be yoked to the
 *  previous one without the researcher shuttling files between sessions. */
export function storeTrace(t: YokedTrace): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(t));
  } catch { /* private mode / sandbox: fall back to file import */ }
}

export function loadStoredTrace(): YokedTrace | null {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return null;
    const parsed: unknown = JSON.parse(raw);
    return isValidTrace(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

/** Hands the trace to the server's FIFO queue (server/multitask_app.py POST
 *  /trace) so a Yoked participant on a *different* device can pick it up --
 *  localStorage above only reaches a Yoked session on this same machine.
 *  Best-effort: a failed POST does not block finishing the Adaptive session,
 *  since the localStorage copy still covers the same-machine case. */
export async function postTraceToServer(healthUrl: string, t: YokedTrace): Promise<void> {
  try {
    const base = healthUrl.replace(/\/health$/, "");
    await fetch(`${base}/trace`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(t),
    });
  } catch { /* localStorage remains the same-machine fallback */ }
}

/** Pulls the next queued trace from the server. Falls back to the
 *  same-machine localStorage copy if the server has none queued yet (or is
 *  unreachable), so local single-laptop sessions keep working unchanged. */
export async function fetchNextTrace(healthUrl: string): Promise<YokedTrace | null> {
  try {
    const base = healthUrl.replace(/\/health$/, "");
    const res = await fetch(`${base}/trace/next`);
    if (res.ok) {
      const parsed: unknown = await res.json();
      if (isValidTrace(parsed)) return parsed;
    }
  } catch { /* fall through to localStorage */ }
  return loadStoredTrace();
}
