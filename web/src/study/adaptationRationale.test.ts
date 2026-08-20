import { describe, it, expect } from "vitest";
import { explainAdaptations, supportingEvidence, ACTIVATION } from "./adaptationRationale";
import { applyMultiDimRules } from "../multiDimRules";
import type { MultiTaskMsg } from "../multitaskWs";

function msg(
  d: Partial<Record<"Engagement" | "Boredom" | "Confusion" | "Frustration", number>>,
  opts: { gate?: "apply" | "defer"; explanation?: MultiTaskMsg["explanation"] } = {},
): MultiTaskMsg {
  const dim = (p: number | undefined) => ({ p_high: p ?? 0, p_low: 1 - (p ?? 0) });
  return {
    dimensions: {
      Engagement: dim(d.Engagement), Boredom: dim(d.Boredom),
      Confusion: dim(d.Confusion), Frustration: dim(d.Frustration),
    },
    leading_dimension: null,
    confidence: 0.88,
    gate: opts.gate ?? "apply",
    state: "x",
    explanation: opts.explanation ?? [],
    latency_ms: 10.4,
  };
}

const explainFor = (d: Parameters<typeof msg>[0], o?: Parameters<typeof msg>[1]) => {
  const m = msg(d, o);
  return explainAdaptations(m, applyMultiDimRules(m));
};

describe("explainAdaptations", () => {
  it("names the change and the state that caused it", () => {
    const r = explainFor({ Frustration: 0.82 });
    const condense = r.find((x) => x.id === "condense")!;
    expect(condense.change).toMatch(/key point/i);
    expect(condense.because).toContain("82%");
    expect(condense.because).toMatch(/frustration/i);
  });

  it("explains a deferred frame instead of narrating adaptations", () => {
    const r = explainFor({ Frustration: 1, Confusion: 1 }, { gate: "defer" });
    expect(r).toHaveLength(1);
    expect(r[0].id).toBe("gate-defer");
    expect(r[0].change).toMatch(/normal settings/i);
  });

  it("explains content that was withheld, not only content added", () => {
    // Bored enough to normally add material, but frustrated -- the user sees an
    // absence, which needs accounting for.
    const r = explainFor({ Boredom: 0.9, Frustration: 0.8 });
    const s = r.find((x) => x.id === "density-suppressed")!;
    expect(s).toBeDefined();
    expect(s.suppression).toBe(true);
    expect(s.because).toMatch(/frustration/i);
    expect(r.find((x) => x.id === "density")).toBeUndefined();
  });

  it("adds material when boredom is unopposed", () => {
    const r = explainFor({ Boredom: 0.9 });
    expect(r.find((x) => x.id === "density")).toBeDefined();
    expect(r.find((x) => x.id === "density-suppressed")).toBeUndefined();
  });

  it("says so when it is deliberately doing nothing", () => {
    const r = explainFor({ Engagement: 0.8 });
    expect(r.find((x) => x.id === "steady")).toBeDefined();
  });

  it("narrates several simultaneous adaptations", () => {
    const r = explainFor({ Confusion: 0.8, Frustration: 0.75 });
    expect(r.map((x) => x.id)).toEqual(
      expect.arrayContaining(["condense", "scaffolding", "pace"]),
    );
  });

  it("never narrates a change the interface did not make", () => {
    // Every reported activation must be at or above the threshold TaskRunner
    // renders on; a narration that outruns the render is a checkable falsehood.
    for (let v = 0; v <= 1.0001; v += 0.05) {
      const ui = applyMultiDimRules(msg({ Confusion: v, Frustration: v, Boredom: v }));
      const ids = new Set(explainFor({ Confusion: v, Frustration: v, Boredom: v })
        .map((r) => r.id));
      if (ids.has("condense")) expect(ui.condense).toBeGreaterThanOrEqual(ACTIVATION.condense);
      if (ids.has("scaffolding")) expect(ui.scaffolding).toBeGreaterThanOrEqual(ACTIVATION.scaffolding);
      if (ids.has("density")) expect(ui.density).toBeGreaterThanOrEqual(ACTIVATION.density);
    }
  });
});

describe("supportingEvidence", () => {
  it("lists only features that support the reading, strongest first", () => {
    const m = msg({ Frustration: 0.8 }, {
      explanation: [
        { feature: "browDownLeft", value: 0.4, shap: 0.12 },
        { feature: "jawOpen", value: 0.1, shap: -0.30 },
        { feature: "mouthFrownRight", value: 0.5, shap: 0.21 },
      ],
    });
    expect(supportingEvidence(m)).toEqual(["right mouth corner down", "left eyebrow lowered"]);
  });
});
