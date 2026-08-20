import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import {
  TraceRecorder, sampleAt, shouldRecord, isValidTrace, storeTrace, loadStoredTrace,
} from "./yokedTrace";
import { NEUTRAL, type MultiDimUIConfig } from "../multiDimRules";

const cfg = (o: Partial<MultiDimUIConfig> = {}): MultiDimUIConfig => ({ ...NEUTRAL, ...o });

describe("shouldRecord", () => {
  it("records the first state and real changes only", () => {
    expect(shouldRecord(null, cfg())).toBe(true);
    expect(shouldRecord(cfg(), cfg())).toBe(false);
    // sub-epsilon jitter at 10fps would make the trace 1,800 samples of noise
    expect(shouldRecord(cfg({ condense: 0.40 }), cfg({ condense: 0.41 }))).toBe(false);
    expect(shouldRecord(cfg({ condense: 0.40 }), cfg({ condense: 0.60 }))).toBe(true);
  });
});

describe("TraceRecorder", () => {
  it("timestamps relative to task start, not wall clock", () => {
    const r = new TraceRecorder();
    r.start(1000);
    r.observe(cfg({ condense: 0 }), 1000);
    r.observe(cfg({ condense: 0.9 }), 3500);
    const t = r.build("P01", "adaptive-2d");
    expect(t.samples.map((s) => s.t_ms)).toEqual([0, 2500]);
    expect(t.sourceParticipantId).toBe("P01");
  });

  it("ignores observations before start", () => {
    const r = new TraceRecorder();
    r.observe(cfg(), 500);
    expect(r.build("P01", "adaptive-2d").samples).toHaveLength(0);
  });
});

describe("sampleAt", () => {
  const trace = {
    sourceParticipantId: "P01", sourceCondition: "adaptive-2d",
    samples: [
      { t_ms: 1000, ui: cfg({ condense: 0.1 }) },
      { t_ms: 5000, ui: cfg({ condense: 0.9 }) },
      { t_ms: 9000, ui: cfg({ condense: 0.3 }) },
    ],
  };

  it("is unadapted before the first recorded change", () => {
    expect(sampleAt(trace, 0)).toBeNull();
    expect(sampleAt(trace, 999)).toBeNull();
  });

  it("steps rather than interpolating", () => {
    // Interpolating would show the yoked participant a configuration the source
    // participant never saw -- a different stimulus, not a replayed one.
    expect(sampleAt(trace, 3000)!.condense).toBeCloseTo(0.1);
    expect(sampleAt(trace, 5000)!.condense).toBeCloseTo(0.9);
    expect(sampleAt(trace, 8999)!.condense).toBeCloseTo(0.9);
    expect(sampleAt(trace, 9000)!.condense).toBeCloseTo(0.3);
  });

  it("holds the last state past the end of the trace", () => {
    expect(sampleAt(trace, 999_999)!.condense).toBeCloseTo(0.3);
  });

  it("handles an empty trace", () => {
    expect(sampleAt({ ...trace, samples: [] }, 100)).toBeNull();
  });

  it("replays the same adaptations a recorder captured", () => {
    const r = new TraceRecorder();
    r.start(0);
    r.observe(cfg({ scaffolding: 0 }), 0);
    r.observe(cfg({ scaffolding: 0.8 }), 2000);
    const t = r.build("P01", "adaptive-2d");
    expect(sampleAt(t, 1999)!.scaffolding).toBeCloseTo(0);
    expect(sampleAt(t, 2000)!.scaffolding).toBeCloseTo(0.8);
  });
});

describe("trace persistence", () => {
  const store = new Map<string, string>();
  beforeEach(() => {
    store.clear();
    vi.stubGlobal("localStorage", {
      getItem: (k: string) => store.get(k) ?? null,
      setItem: (k: string, v: string) => { store.set(k, v); },
      removeItem: (k: string) => { store.delete(k); },
    });
  });
  afterEach(() => vi.unstubAllGlobals());

  it("round-trips", () => {
    const t = { sourceParticipantId: "P01", sourceCondition: "adaptive-2d",
                samples: [{ t_ms: 0, ui: cfg() }] };
    storeTrace(t);
    expect(loadStoredTrace()).toEqual(t);
  });

  it("rejects a malformed stored trace instead of replaying garbage", () => {
    store.set("study.yokedTrace.v1", JSON.stringify({ sourceParticipantId: 5 }));
    expect(loadStoredTrace()).toBeNull();
    store.set("study.yokedTrace.v1", "{not json");
    expect(loadStoredTrace()).toBeNull();
  });

  it("survives storage that throws", () => {
    vi.stubGlobal("localStorage", {
      getItem: () => { throw new Error("blocked"); },
      setItem: () => { throw new Error("blocked"); },
      removeItem: () => { throw new Error("blocked"); },
    });
    expect(() => storeTrace({ sourceParticipantId: "P", sourceCondition: "a", samples: [] })).not.toThrow();
    expect(loadStoredTrace()).toBeNull();
  });
});

describe("isValidTrace", () => {
  it("rejects anything that would break replay", () => {
    expect(isValidTrace(null)).toBe(false);
    expect(isValidTrace({ sourceParticipantId: "P", samples: "no" })).toBe(false);
    expect(isValidTrace({ sourceParticipantId: "P", samples: [{ t_ms: "x", ui: cfg() }] })).toBe(false);
    expect(isValidTrace({ sourceParticipantId: "P", sourceCondition: "a",
                          samples: [{ t_ms: 0, ui: cfg() }] })).toBe(true);
  });
});
