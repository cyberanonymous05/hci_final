import { describe, it, expect } from "vitest";
import {
  ARController,
  DEFAULT_ENVELOPE,
  applyEnvelope,
  requestFor,
  type ARPresentation,
} from "./arRuleEngine";

const base: ARPresentation = {
  anchor: "world",
  depth_m: 1.5,
  angular_size_deg: 6,
  lateral_offset_deg: 18,
  panels: 2,
  opacity: 0.6,
  damping: 0.5,
};

describe("requestFor", () => {
  it("returns the configured presentation per state", () => {
    expect(requestFor("focus").anchor).toBe("world");
    expect(requestFor("frustration").anchor).toBe("head");
    expect(requestFor("boredom").anchor).toBe("body");
  });

  it("falls back to unknown for unrecognised states", () => {
    expect(requestFor("not-a-state")).toEqual(requestFor("unknown"));
  });

  it("pulls content nearer under frustration than under focus", () => {
    expect(requestFor("frustration").depth_m).toBeLessThan(requestFor("focus").depth_m);
  });

  it("uses fewer panels under frustration than under boredom", () => {
    expect(requestFor("frustration").panels).toBeLessThan(requestFor("boredom").panels);
  });
});

describe("comfort envelope — absolute clamps", () => {
  it("clamps depth below the near limit and flags it", () => {
    const req = { ...base, depth_m: 0.05 };
    const r = applyEnvelope({ ...base, depth_m: DEFAULT_ENVELOPE.depth_m[0] }, req);
    expect(r.clamped.depth).toBe(true);
    expect(r.presentation.depth_m).toBeGreaterThanOrEqual(DEFAULT_ENVELOPE.depth_m[0]);
  });

  it("clamps depth above the far limit and flags it", () => {
    const req = { ...base, depth_m: 99 };
    const r = applyEnvelope({ ...base, depth_m: DEFAULT_ENVELOPE.depth_m[1] }, req);
    expect(r.clamped.depth).toBe(true);
    expect(r.presentation.depth_m).toBeLessThanOrEqual(DEFAULT_ENVELOPE.depth_m[1]);
  });

  it("clamps angular size below the legibility minimum", () => {
    const r = applyEnvelope(base, { ...base, angular_size_deg: 0.01 });
    expect(r.clamped.angularSize).toBe(true);
  });

  it("does not flag a clamp when the request is already inside the envelope", () => {
    const r = applyEnvelope(base, base);
    expect(r.anyClamp).toBe(false);
  });
});

describe("comfort envelope — slew limiting", () => {
  it("bounds per-frame depth change", () => {
    const r = applyEnvelope(base, { ...base, depth_m: 3.0 });
    const delta = Math.abs(r.presentation.depth_m - base.depth_m);
    expect(delta).toBeLessThanOrEqual(DEFAULT_ENVELOPE.max_depth_delta_m_per_frame + 1e-9);
    expect(r.clamped.depthSlew).toBe(true);
  });

  it("bounds per-frame lateral change", () => {
    const r = applyEnvelope(base, { ...base, lateral_offset_deg: 90 });
    const delta = Math.abs(r.presentation.lateral_offset_deg - base.lateral_offset_deg);
    expect(delta).toBeLessThanOrEqual(DEFAULT_ENVELOPE.max_lateral_delta_deg_per_frame + 1e-9);
  });

  it("bounds per-frame opacity change", () => {
    const r = applyEnvelope(base, { ...base, opacity: 1.0 });
    const delta = Math.abs(r.presentation.opacity - base.opacity);
    expect(delta).toBeLessThanOrEqual(DEFAULT_ENVELOPE.max_opacity_delta_per_frame + 1e-9);
  });

  it("slews in the correct direction", () => {
    const up = applyEnvelope(base, { ...base, depth_m: 3.0 });
    const down = applyEnvelope(base, { ...base, depth_m: 0.6 });
    expect(up.presentation.depth_m).toBeGreaterThan(base.depth_m);
    expect(down.presentation.depth_m).toBeLessThan(base.depth_m);
  });
});

describe("ARController", () => {
  it("never exceeds the slew bound across an adversarial alternating sequence", () => {
    const c = new ARController("focus");
    let prev = c.presentation;
    // Worst case for the controller: flip between the two most distant states
    // every single frame for 500 frames.
    for (let i = 0; i < 500; i++) {
      const r = c.step(i % 2 === 0 ? "frustration" : "focus");
      expect(Math.abs(r.presentation.depth_m - prev.depth_m)).toBeLessThanOrEqual(
        DEFAULT_ENVELOPE.max_depth_delta_m_per_frame + 1e-9,
      );
      expect(
        Math.abs(r.presentation.lateral_offset_deg - prev.lateral_offset_deg),
      ).toBeLessThanOrEqual(DEFAULT_ENVELOPE.max_lateral_delta_deg_per_frame + 1e-9);
      prev = r.presentation;
    }
  });

  it("keeps depth inside the envelope for every frame of a random sequence", () => {
    const c = new ARController("unknown");
    const states = ["focus", "boredom", "frustration", "unknown"];
    // Deterministic pseudo-random walk (LCG) so this test is reproducible.
    let seed = 42;
    for (let i = 0; i < 1000; i++) {
      seed = (seed * 1103515245 + 12345) % 2147483648;
      const r = c.step(states[seed % states.length]);
      expect(r.presentation.depth_m).toBeGreaterThanOrEqual(DEFAULT_ENVELOPE.depth_m[0] - 1e-9);
      expect(r.presentation.depth_m).toBeLessThanOrEqual(DEFAULT_ENVELOPE.depth_m[1] + 1e-9);
    }
  });

  it("converges to the requested depth when a state is held long enough", () => {
    const c = new ARController("frustration");
    for (let i = 0; i < 2000; i++) c.step("focus");
    expect(c.presentation.depth_m).toBeCloseTo(requestFor("focus").depth_m, 3);
  });

  it("reports a comfort violation rate in [0,1]", () => {
    const c = new ARController("unknown");
    for (let i = 0; i < 100; i++) c.step("boredom");
    expect(c.comfortViolationRate).toBeGreaterThanOrEqual(0);
    expect(c.comfortViolationRate).toBeLessThanOrEqual(1);
    expect(c.frameCount).toBe(100);
  });

  it("is deterministic — identical input sequences give identical output", () => {
    const seq = ["focus", "focus", "boredom", "frustration", "boredom", "unknown"];
    const run = () => {
      const c = new ARController("unknown");
      return seq.map((s) => c.step(s).presentation);
    };
    expect(run()).toEqual(run());
  });

  it("holds a steady state with zero clamping once converged", () => {
    const c = new ARController("focus");
    for (let i = 0; i < 2000; i++) c.step("focus");
    // After convergence the next frame should require no constraint at all.
    expect(c.step("focus").anyClamp).toBe(false);
  });
});
