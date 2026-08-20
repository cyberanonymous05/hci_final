import { describe, it, expect } from "vitest";
import { applyMultiDimRules, NEUTRAL } from "./multiDimRules";
import type { MultiTaskMsg } from "./multitaskWs";

function msg(
  d: Partial<Record<"Engagement" | "Boredom" | "Confusion" | "Frustration", number>>,
  gate: "apply" | "defer" = "apply",
): MultiTaskMsg {
  const dim = (p: number | undefined) => ({ p_high: p ?? 0, p_low: 1 - (p ?? 0) });
  return {
    dimensions: {
      Engagement: dim(d.Engagement),
      Boredom: dim(d.Boredom),
      Confusion: dim(d.Confusion),
      Frustration: dim(d.Frustration),
    },
    leading_dimension: null,
    confidence: 0.9,
    gate,
    state: "x",
    explanation: [],
    latency_ms: 1,
  };
}

describe("applyMultiDimRules", () => {
  it("returns the unadapted defaults when there is no reading at all", () => {
    expect(applyMultiDimRules(null)).toEqual(NEUTRAL);
  });

  it("does not adapt on a deferred frame, however extreme the scores", () => {
    // The server gates on its own calibrated confidence; acting on a deferred
    // frame would contradict the explanation panel, which labels the same frame
    // "needs confirmation".
    const extreme = msg(
      { Confusion: 1, Frustration: 1, Boredom: 1, Engagement: 0 },
      "defer",
    );
    expect(applyMultiDimRules(extreme)).toEqual(NEUTRAL);
  });

  it("maps each dimension onto its own axis when gated to apply", () => {
    const c = applyMultiDimRules(
      msg({ Confusion: 0.8, Frustration: 0, Boredom: 0.5, Engagement: 0.25 }),
    );
    expect(c.scaffolding).toBeCloseTo(0.8);
    expect(c.salience).toBeCloseTo(0.75);
    expect(c.refresh).toBeCloseTo(0.5);
  });

  it("drives condense and pace from Frustration", () => {
    const c = applyMultiDimRules(msg({ Frustration: 0.9 }));
    expect(c.condense).toBeCloseTo(0.9);
    expect(c.pace).toBeCloseTo(0.9);
  });

  it("never hands a frustrated reader extra content, even when also bored", () => {
    // The conflict this file exists to resolve: Boredom asks for more material,
    // Frustration for less. Independently mapped, bored+frustrated would add
    // reading to someone already struggling.
    const bored = applyMultiDimRules(msg({ Boredom: 1 }));
    expect(bored.density).toBeCloseTo(1);

    const both = applyMultiDimRules(msg({ Boredom: 1, Frustration: 1 }));
    expect(both.density).toBeCloseTo(0);
    // ...but variety is still offered, which is the non-conflicting half.
    expect(both.refresh).toBeCloseTo(1);
  });

  it("scales density down smoothly rather than switching it off", () => {
    const c = applyMultiDimRules(msg({ Boredom: 0.8, Frustration: 0.5 }));
    expect(c.density).toBeCloseTo(0.4);
  });

  it("supports several states at once, which DAiSEE labels permit", () => {
    const c = applyMultiDimRules(
      msg({ Confusion: 0.7, Frustration: 0.2, Boredom: 0.6, Engagement: 0.3 }),
    );
    expect(c.scaffolding).toBeGreaterThan(0);
    expect(c.condense).toBeGreaterThan(0);
    expect(c.refresh).toBeGreaterThan(0);
    expect(c.salience).toBeGreaterThan(0);
  });
});
