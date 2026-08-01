import { describe, it, expect } from "vitest";
import { parseEager, topEvidence, explanation } from "./evidencePanel";

const sample = JSON.stringify({
  state: "confused", confidence: 0.72, gate: "apply",
  attribution: { face: 0.1, gaze: 0.33, blink: 0.41, headpose: 0.05, typing: 0.03, mouse: 0.08 },
  per_modality_u: { face: 0.5, gaze: 0.2, blink: 0.1, headpose: 0.8, typing: 0.9, mouse: 0.7 },
  latency_ms: 12,
});

describe("evidence panel", () => {
  it("parses and ranks top evidence", () => {
    const m = parseEager(sample);
    const top = topEvidence(m, 2);
    expect(top[0].modality).toBe("blink");
    expect(top[1].modality).toBe("gaze");
  });

  it("builds explanation string", () => {
    const s = explanation(parseEager(sample), 3);
    expect(s.startsWith("confused")).toBe(true);
    expect(s).toContain("blink");
  });

  it("prefixes defer with confirmation note", () => {
    const deferMsg = { ...parseEager(sample), gate: "defer" as const };
    expect(explanation(deferMsg, 2).startsWith("[needs confirmation]")).toBe(true);
  });
});
