import { describe, it, expect } from "vitest";
import { StudyLogger } from "./studyLogger";

describe("StudyLogger", () => {
  it("computes error rate from answered questions", () => {
    const log = new StudyLogger("static", "p1");
    log.startTask("t1");
    log.answerQuestion("q1", true);
    log.answerQuestion("q2", false);
    log.answerQuestion("q3", true);
    log.endTask("t1");
    expect(log.errorRate).toBeCloseTo(1 / 3);
    expect(log.completionTimeSec).not.toBeNull();
    expect(log.completionTimeSec!).toBeGreaterThanOrEqual(0);
  });

  it("returns null metrics before task start/end", () => {
    const log = new StudyLogger("adaptive-2d", "p2");
    expect(log.completionTimeSec).toBeNull();
    expect(log.errorRate).toBeNull();
  });

  it("exports condition and participant id", () => {
    const log = new StudyLogger("adaptive-ar", "p3");
    const out = log.export();
    expect(out.condition).toBe("adaptive-ar");
    expect(out.participantId).toBe("p3");
  });
});
