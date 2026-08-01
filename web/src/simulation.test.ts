import { describe, it, expect } from "vitest";
import { simulate } from "./simulation";

describe("simulate", () => {
  it("counts transitions after hysteresis", () => {
    // long enough runs to pass a 100ms dwell at 50ms steps
    const seq = ["focus","focus","focus","frustration","frustration","frustration"];
    const r = simulate(seq, 100, 50);
    expect(r.transitions).toBe(1);
    expect(r.distribution["frustration"]).toBeGreaterThan(0);
  });
});
