import { describe, it, expect } from "vitest";
import { FrameTimer, AnchorStability, percentile, compareOverhead } from "./arMetrics";

describe("percentile", () => {
  it("returns exact values at the endpoints", () => {
    const s = [1, 2, 3, 4, 5];
    expect(percentile(s, 0)).toBe(1);
    expect(percentile(s, 1)).toBe(5);
  });

  it("returns the median of an odd-length array", () => {
    expect(percentile([1, 2, 3, 4, 5], 0.5)).toBe(3);
  });

  it("interpolates between neighbours", () => {
    // 4 elements, p=0.5 -> idx 1.5 -> halfway between 2 and 3
    expect(percentile([1, 2, 3, 4], 0.5)).toBeCloseTo(2.5, 9);
  });

  it("handles single-element and empty input", () => {
    expect(percentile([7], 0.9)).toBe(7);
    expect(Number.isNaN(percentile([], 0.5))).toBe(true);
  });
});

describe("FrameTimer", () => {
  it("derives deltas from timestamps, producing n-1 samples", () => {
    const t = new FrameTimer();
    [0, 10, 20, 30].forEach((ts) => t.tick(ts));
    expect(t.raw).toEqual([10, 10, 10]);
    expect(t.summary().frames).toBe(3);
  });

  it("computes a known percentile set exactly", () => {
    const t = new FrameTimer();
    for (let i = 1; i <= 100; i++) t.record(i);
    const s = t.summary();
    expect(s.p50_ms).toBeCloseTo(50.5, 6);
    expect(s.max_ms).toBe(100);
    expect(s.mean_ms).toBeCloseTo(50.5, 6);
  });

  it("reports full budget compliance when every frame is fast", () => {
    const t = new FrameTimer(11.1);
    for (let i = 0; i < 100; i++) t.record(5);
    const s = t.summary();
    expect(s.budgetCompliance).toBe(1);
    expect(s.droppedRatio).toBe(0);
  });

  it("counts only frames over 2x budget as dropped", () => {
    const t = new FrameTimer(10);
    // 90 fast, 5 over budget but not dropped, 5 dropped
    for (let i = 0; i < 90; i++) t.record(5);
    for (let i = 0; i < 5; i++) t.record(15);
    for (let i = 0; i < 5; i++) t.record(25);
    const s = t.summary();
    expect(s.budgetCompliance).toBeCloseTo(0.9, 9);
    expect(s.droppedRatio).toBeCloseTo(0.05, 9);
  });

  it("derives fps from the median, not the mean", () => {
    const t = new FrameTimer();
    for (let i = 0; i < 99; i++) t.record(10);
    t.record(1000); // one catastrophic stall
    const s = t.summary();
    expect(s.fps_from_p50).toBeCloseTo(100, 6); // median untouched by the outlier
    expect(s.mean_ms).toBeGreaterThan(15); // mean is dragged up
  });

  it("returns NaN fields rather than throwing on an empty timer", () => {
    const s = new FrameTimer().summary();
    expect(s.frames).toBe(0);
    expect(Number.isNaN(s.p50_ms)).toBe(true);
  });

  it("resets cleanly", () => {
    const t = new FrameTimer();
    t.record(5);
    t.reset();
    expect(t.summary().frames).toBe(0);
  });
});

describe("AnchorStability", () => {
  it("reports zero jitter and zero drift for a perfectly static anchor", () => {
    const a = new AnchorStability();
    for (let i = 0; i < 50; i++) a.sample({ x: 1, y: 2, z: 3 });
    const s = a.summary();
    expect(s.jitterRms_m).toBeCloseTo(0, 12);
    expect(s.drift_m).toBeCloseTo(0, 12);
  });

  it("computes RMS jitter against a known ground truth", () => {
    // Two points symmetric about the mean, each 0.1 m away on x -> RMS = 0.1
    const a = new AnchorStability();
    a.sample({ x: -0.1, y: 0, z: 0 });
    a.sample({ x: 0.1, y: 0, z: 0 });
    expect(a.summary().jitterRms_m).toBeCloseTo(0.1, 12);
  });

  it("separates drift from jitter", () => {
    // Monotonic slide along x: large drift, and jitter from the spread about the mean
    const a = new AnchorStability();
    for (let i = 0; i < 11; i++) a.sample({ x: i * 0.01, y: 0, z: 0 });
    const s = a.summary();
    expect(s.drift_m).toBeCloseTo(0.1, 9);
    expect(s.jitterRms_m).toBeGreaterThan(0);
  });

  it("reports max deviation as the worst single excursion", () => {
    const a = new AnchorStability();
    for (let i = 0; i < 9; i++) a.sample({ x: 0, y: 0, z: 0 });
    a.sample({ x: 0.5, y: 0, z: 0 });
    expect(a.summary().maxDeviation_m).toBeGreaterThan(a.summary().jitterRms_m);
  });

  it("handles an empty sample set", () => {
    expect(new AnchorStability().summary().samples).toBe(0);
  });
});

describe("compareOverhead", () => {
  it("reports a positive overhead when the controller run is slower", () => {
    const withC = new FrameTimer();
    const withoutC = new FrameTimer();
    for (let i = 0; i < 100; i++) {
      withC.record(10.4);
      withoutC.record(10.0);
    }
    const r = compareOverhead(withC, withoutC);
    expect(r.overhead_p50_ms).toBeCloseTo(0.4, 6);
  });

  it("reports near-zero overhead for identical runs", () => {
    const a = new FrameTimer();
    const b = new FrameTimer();
    for (let i = 0; i < 50; i++) {
      a.record(8);
      b.record(8);
    }
    expect(compareOverhead(a, b).overhead_p50_ms).toBeCloseTo(0, 9);
  });
});
