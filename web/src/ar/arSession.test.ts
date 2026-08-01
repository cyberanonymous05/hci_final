import { describe, it, expect } from "vitest";
import { detectCapability, ARRuntime } from "./arSession";

describe("detectCapability", () => {
  it("falls back when navigator.xr is absent", async () => {
    const c = await detectCapability({} as never);
    expect(c.mode).toBe("fallback-2d");
    expect(c.reason).toMatch(/unavailable/);
  });

  it("selects immersive-ar when the device supports it", async () => {
    const nav = { xr: { isSessionSupported: async () => true } };
    expect((await detectCapability(nav)).mode).toBe("immersive-ar");
  });

  it("falls back when the device reports no support", async () => {
    const nav = { xr: { isSessionSupported: async () => false } };
    const c = await detectCapability(nav);
    expect(c.mode).toBe("fallback-2d");
    expect(c.reason).toMatch(/not supported/);
  });

  it("falls back rather than throwing when the probe itself fails", async () => {
    const nav = {
      xr: {
        isSessionSupported: async () => {
          throw new Error("boom");
        },
      },
    };
    const c = await detectCapability(nav);
    expect(c.mode).toBe("fallback-2d");
    expect(c.reason).toMatch(/threw/);
  });
});

describe("ARRuntime hysteresis", () => {
  it("does not switch state before the dwell time elapses", () => {
    const rt = new ARRuntime({ minDwellMs: 600 });
    rt.frame("focus", 0);
    rt.frame("frustration", 100);
    rt.frame("frustration", 300);
    expect(rt.currentState).toBe("focus");
  });

  it("switches once the dwell time is satisfied", () => {
    const rt = new ARRuntime({ minDwellMs: 600 });
    rt.frame("focus", 0);
    rt.frame("frustration", 100);
    rt.frame("frustration", 800);
    expect(rt.currentState).toBe("frustration");
  });

  it("resets the dwell clock when the candidate changes", () => {
    const rt = new ARRuntime({ minDwellMs: 600 });
    rt.frame("focus", 0);
    rt.frame("frustration", 100);
    rt.frame("boredom", 400); // candidate flipped, clock restarts at 400
    rt.frame("boredom", 800); // only 400 ms of dwell so far
    expect(rt.currentState).toBe("focus");
    rt.frame("boredom", 1100); // now 700 ms
    expect(rt.currentState).toBe("boredom");
  });

  it("suppresses spatial churn under a rapidly flickering signal", () => {
    const rt = new ARRuntime({ minDwellMs: 600 });
    const states = ["focus", "frustration", "boredom"];
    for (let i = 0; i < 300; i++) rt.frame(states[i % 3], i * 16.7);
    // 16.7 ms per frame means no candidate ever survives 600 ms
    expect(rt.currentState).toBe("focus");
  });
});

describe("ARRuntime reporting", () => {
  it("records frame timing across a simulated 90 Hz session", () => {
    const rt = new ARRuntime({ targetHz: 90 });
    for (let i = 0; i < 200; i++) rt.frame("focus", i * (1000 / 90));
    const r = rt.report();
    expect(r.timing.frames).toBe(199);
    expect(r.timing.budgetCompliance).toBeCloseTo(1, 6);
    expect(r.timing.fps_from_p50).toBeCloseTo(90, 3);
  });

  it("exposes a comfort violation rate in [0,1]", () => {
    const rt = new ARRuntime();
    for (let i = 0; i < 100; i++) rt.frame("boredom", i * 11.1);
    const r = rt.report();
    expect(r.comfortViolationRate).toBeGreaterThanOrEqual(0);
    expect(r.comfortViolationRate).toBeLessThanOrEqual(1);
  });

  it("leaves the presentation untouched when the controller is disabled", () => {
    const rt = new ARRuntime({ controllerEnabled: false });
    const first = rt.frame("focus", 0);
    for (let i = 1; i < 100; i++) rt.frame("frustration", i * 11.1);
    expect(rt.frame("frustration", 2000)).toEqual(first);
    expect(rt.report().frames).toBe(0); // controller never stepped
  });

  it("is deterministic across identical runs", () => {
    const run = () => {
      const rt = new ARRuntime();
      const out: number[] = [];
      const states = ["focus", "boredom", "frustration"];
      for (let i = 0; i < 200; i++) out.push(rt.frame(states[i % 3], i * 50).depth_m);
      return out;
    };
    expect(run()).toEqual(run());
  });
});
