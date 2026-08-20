import { describe, it, expect } from "vitest";
import { StudyLogger } from "./studyLogger";

describe("affect logging for the self-report correlation", () => {
  it("summarises mean and peak per dimension", () => {
    const l = new StudyLogger("yoked", "P01");
    l.logAffect({ Frustration: 0.2, Engagement: 0.8 });
    l.logAffect({ Frustration: 0.6, Engagement: 0.4 });
    const a = l.affectSummary!;
    expect(a.Frustration.mean).toBeCloseTo(0.4);
    expect(a.Frustration.max).toBeCloseTo(0.6);
    expect(a.Engagement.mean).toBeCloseTo(0.6);
  });

  it("is null before anything is logged, so no correlation is computed on nothing", () => {
    expect(new StudyLogger("static", "P01").affectSummary).toBeNull();
  });

  it("ignores non-finite readings rather than poisoning the mean", () => {
    const l = new StudyLogger("static", "P01");
    l.logAffect({ Boredom: 0.5 });
    l.logAffect({ Boredom: NaN });
    l.logAffect({ Boredom: undefined });
    expect(l.affectSummary!.Boredom.mean).toBeCloseTo(0.5);
  });

  it("is exported for every condition, including ones that do not adapt", () => {
    // The correlation question is about the estimator, not the adaptation, so
    // Static and Yoked sessions supply observations too.
    const l = new StudyLogger("static", "P01");
    l.logAffect({ Confusion: 0.3 });
    const out = l.export() as Record<string, unknown>;
    expect(out.affect).not.toBeNull();
    expect(out.affectSamples).toBe(1);
  });
});
