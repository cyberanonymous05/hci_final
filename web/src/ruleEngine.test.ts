import { describe, it, expect } from "vitest";
import { applyRules, Hysteresis } from "./ruleEngine";

describe("applyRules", () => {
  it("returns a config for frustration", () => {
    const c = applyRules("frustration");
    expect(c.palette).toBe("calm");
    expect(c.summarize).toBe(true);
  });
});

describe("Hysteresis", () => {
  it("holds until min dwell elapses", () => {
    const h = new Hysteresis(500);
    expect(h.update("focus", 0)).toBe("focus");        // first sets baseline
    expect(h.update("frustration", 100)).toBe("focus"); // too soon
    expect(h.update("frustration", 700)).toBe("frustration");
  });
});
