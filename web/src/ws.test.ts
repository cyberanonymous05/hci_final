import { describe, it, expect } from "vitest";
import { parseState } from "./ws";

describe("parseState", () => {
  it("parses canonical schema", () => {
    const m = parseState(JSON.stringify({
      state: "focus", valence: 0.1, arousal: 0.5, confidence: 0.8, latency_ms: 12 }));
    expect(m.state).toBe("focus");
    expect(m.arousal).toBe(0.5);
  });
});
