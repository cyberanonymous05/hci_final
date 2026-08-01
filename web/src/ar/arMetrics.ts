/**
 * Frame-timing and spatial-stability instrumentation for the AR layer.
 *
 * Everything here reports *distributions*, not means. In XR the mean frame time is
 * close to useless — a session that hits 90 Hz on average but stalls for 40 ms once a
 * second feels broken. The tail is the signal.
 */

export interface TimingSummary {
  frames: number;
  p50_ms: number;
  p95_ms: number;
  p99_ms: number;
  max_ms: number;
  mean_ms: number;
  fps_from_p50: number;
  /** fraction of frames within the target budget */
  budgetCompliance: number;
  /** fraction of frames exceeding 2x budget — the standard "dropped" definition */
  droppedRatio: number;
  budget_ms: number;
}

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface StabilitySummary {
  samples: number;
  /** RMS deviation from the anchor's mean position, in metres */
  jitterRms_m: number;
  /** net displacement from first to last sample, in metres */
  drift_m: number;
  /** largest single-sample deviation from the mean, in metres */
  maxDeviation_m: number;
}

/** Linear-interpolated percentile over an already-sorted ascending array. */
export function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return NaN;
  if (sorted.length === 1) return sorted[0];
  const idx = (sorted.length - 1) * p;
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

/** Rolling collector for per-frame durations. */
export class FrameTimer {
  private samples: number[] = [];
  private lastTs: number | null = null;
  readonly budgetMs: number;

  /** Default budget is a 90 Hz target (11.1 ms), the common standalone-XR refresh. */
  constructor(budgetMs = 1000 / 90) {
    this.budgetMs = budgetMs;
  }

  /** Call once per frame with the frame's timestamp; derives the delta itself. */
  tick(timestampMs: number): void {
    if (this.lastTs !== null) this.samples.push(timestampMs - this.lastTs);
    this.lastTs = timestampMs;
  }

  /** Call with an already-measured duration (e.g. from an explicit start/end pair). */
  record(durationMs: number): void {
    this.samples.push(durationMs);
  }

  reset(): void {
    this.samples = [];
    this.lastTs = null;
  }

  get raw(): number[] {
    return [...this.samples];
  }

  summary(): TimingSummary {
    const s = [...this.samples].sort((a, b) => a - b);
    const n = s.length;
    if (n === 0) {
      return {
        frames: 0,
        p50_ms: NaN,
        p95_ms: NaN,
        p99_ms: NaN,
        max_ms: NaN,
        mean_ms: NaN,
        fps_from_p50: NaN,
        budgetCompliance: NaN,
        droppedRatio: NaN,
        budget_ms: this.budgetMs,
      };
    }
    const p50 = percentile(s, 0.5);
    // Relative epsilon: a frame landing exactly on the budget is compliant. Without it,
    // floating-point deltas (e.g. i*(1000/90) timestamps) drift ~1 ULP over budget and a
    // frame at the target refresh is wrongly counted as dropped.
    const eps = this.budgetMs * 1e-9;
    const within = s.filter((d) => d <= this.budgetMs + eps).length;
    const dropped = s.filter((d) => d > 2 * this.budgetMs + eps).length;
    return {
      frames: n,
      p50_ms: p50,
      p95_ms: percentile(s, 0.95),
      p99_ms: percentile(s, 0.99),
      max_ms: s[n - 1],
      mean_ms: s.reduce((a, b) => a + b, 0) / n,
      fps_from_p50: 1000 / p50,
      budgetCompliance: within / n,
      droppedRatio: dropped / n,
      budget_ms: this.budgetMs,
    };
  }
}

/**
 * Measures how still a nominally-static anchor actually is.
 *
 * Note on interpretation: this measures the stability of *our content under the
 * platform's tracking*, not the quality of the tracking itself. Absolute numbers are
 * device-specific, so the device must be named in any table that reports them.
 */
export class AnchorStability {
  private samples: Vec3[] = [];

  sample(p: Vec3): void {
    this.samples.push({ ...p });
  }

  reset(): void {
    this.samples = [];
  }

  summary(): StabilitySummary {
    const n = this.samples.length;
    if (n === 0) {
      return { samples: 0, jitterRms_m: NaN, drift_m: NaN, maxDeviation_m: NaN };
    }
    const mean = this.samples.reduce(
      (acc, p) => ({ x: acc.x + p.x / n, y: acc.y + p.y / n, z: acc.z + p.z / n }),
      { x: 0, y: 0, z: 0 },
    );
    let sumSq = 0;
    let maxDev = 0;
    for (const p of this.samples) {
      const d2 = (p.x - mean.x) ** 2 + (p.y - mean.y) ** 2 + (p.z - mean.z) ** 2;
      sumSq += d2;
      maxDev = Math.max(maxDev, Math.sqrt(d2));
    }
    const first = this.samples[0];
    const last = this.samples[n - 1];
    const drift = Math.sqrt(
      (last.x - first.x) ** 2 + (last.y - first.y) ** 2 + (last.z - first.z) ** 2,
    );
    return {
      samples: n,
      jitterRms_m: Math.sqrt(sumSq / n),
      drift_m: drift,
      maxDeviation_m: maxDev,
    };
  }
}

/**
 * Isolates the cost of the adaptation controller itself.
 *
 * Used to run the render loop with the controller enabled and disabled under otherwise
 * identical conditions, so the paper can state adaptation overhead as a measured
 * difference rather than an assertion.
 */
export interface OverheadResult {
  withController: TimingSummary;
  withoutController: TimingSummary;
  /** p50 difference in ms; positive means the controller costs time */
  overhead_p50_ms: number;
  overhead_p95_ms: number;
}

export function compareOverhead(withC: FrameTimer, withoutC: FrameTimer): OverheadResult {
  const a = withC.summary();
  const b = withoutC.summary();
  return {
    withController: a,
    withoutController: b,
    overhead_p50_ms: a.p50_ms - b.p50_ms,
    overhead_p95_ms: a.p95_ms - b.p95_ms,
  };
}
