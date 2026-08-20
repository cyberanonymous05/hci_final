import { describe, it, expect } from "vitest";
import {
  DIMENSIONS, simulatedFrame, frameFromMessage, smoothToward,
} from "./affectSource";
import type { MultiTaskMsg } from "../multitaskWs";

describe("simulatedFrame", () => {
  it("is deterministic, so a paper screenshot can be reproduced exactly", () => {
    expect(simulatedFrame(12_345)).toEqual(simulatedFrame(12_345));
  });

  it("keeps every dimension in [0,1]", () => {
    for (let t = 0; t < 120_000; t += 977) {
      const f = simulatedFrame(t);
      for (const d of DIMENSIONS) {
        expect(f.scores[d]).toBeGreaterThanOrEqual(0);
        expect(f.scores[d]).toBeLessThanOrEqual(1);
      }
    }
  });

  it("does not hold all four dimensions in lockstep", () => {
    // Identical periods would make the demo visibly canned.
    const a = simulatedFrame(30_000);
    const spread = Math.max(...DIMENSIONS.map((d) => a.scores[d]))
      - Math.min(...DIMENSIONS.map((d) => a.scores[d]));
    expect(spread).toBeGreaterThan(0.05);
  });

  it("defers when its own confidence is low", () => {
    for (let t = 0; t < 30_000; t += 250) {
      const f = simulatedFrame(t);
      expect(f.gate).toBe(f.confidence >= 0.6 ? "apply" : "defer");
    }
  });
});

describe("frameFromMessage", () => {
  it("carries the server's gate through rather than recomputing it", () => {
    const m = {
      dimensions: Object.fromEntries(
        DIMENSIONS.map((d) => [d, { p_high: 0.9, p_low: 0.1 }]),
      ),
      leading_dimension: "Engagement",
      confidence: 0.99,
      gate: "defer",
      state: "x",
      explanation: [],
      latency_ms: 9,
    } as unknown as MultiTaskMsg;
    expect(frameFromMessage(m).gate).toBe("defer");
    expect(frameFromMessage(m).source).toBe("live");
  });
});

describe("smoothToward", () => {
  it("covers half the gap in one half-life regardless of frame rate", () => {
    expect(smoothToward(0, 1, 320, 320)).toBeCloseTo(0.5, 6);
    // Two 160 ms steps must land in the same place as one 320 ms step, or the
    // animation speed would depend on the display's refresh rate.
    const twoSteps = smoothToward(smoothToward(0, 1, 160, 320), 1, 160, 320);
    expect(twoSteps).toBeCloseTo(0.5, 6);
  });

  it("converges to the target and never overshoots", () => {
    let v = 0;
    for (let i = 0; i < 200; i++) v = smoothToward(v, 1, 16);
    expect(v).toBeGreaterThan(0.99);
    expect(v).toBeLessThanOrEqual(1);
  });
});
