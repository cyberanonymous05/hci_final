import { describe, it, expect, beforeEach, vi, afterEach } from "vitest";
import { loadProgress, saveProgress, lessonStats, courseFraction, EMPTY } from "./progress";
import { LESSONS } from "./courseContent";
import type { Progress } from "./progress";

const store = new Map<string, string>();
const fakeLocalStorage = {
  getItem: (k: string) => store.get(k) ?? null,
  setItem: (k: string, v: string) => { store.set(k, v); },
  removeItem: (k: string) => { store.delete(k); },
};

beforeEach(() => {
  store.clear();
  vi.stubGlobal("localStorage", fakeLocalStorage);
});
afterEach(() => vi.unstubAllGlobals());

describe("persistence", () => {
  it("round-trips progress", () => {
    const p: Progress = { sectionsRead: { "dla-1": true }, answers: { "dla-q1": 1 } };
    saveProgress(p);
    expect(loadProgress()).toEqual(p);
  });

  it("survives a storage backend that throws", () => {
    // Sandboxed frames and private-browsing modes throw rather than returning
    // null; a learning site must degrade to a session, not a white screen.
    vi.stubGlobal("localStorage", {
      getItem: () => { throw new Error("denied"); },
      setItem: () => { throw new Error("denied"); },
      removeItem: () => { throw new Error("denied"); },
    });
    expect(() => saveProgress({ sectionsRead: {}, answers: {} })).not.toThrow();
    expect(loadProgress()).toEqual(EMPTY);
  });

  it("recovers from a corrupted value instead of crashing every load", () => {
    store.set("pfr.progress.v1", "{not json");
    expect(loadProgress()).toEqual(EMPTY);

    store.set("pfr.progress.v1", JSON.stringify({ sectionsRead: "nope", answers: 5 }));
    expect(loadProgress()).toEqual(EMPTY);
  });
});

describe("lessonStats", () => {
  const lesson = LESSONS[0];

  it("is zero on a fresh start", () => {
    const s = lessonStats(lesson, EMPTY);
    expect(s.fraction).toBe(0);
    expect(s.complete).toBe(false);
  });

  it("counts a wrong answer as answered but not correct", () => {
    const q = lesson.questions[0];
    const wrong = (q.correctIndex + 1) % q.choices.length;
    const s = lessonStats(lesson, { sectionsRead: {}, answers: { [q.id]: wrong } });
    expect(s.answered).toBe(1);
    expect(s.correct).toBe(0);
    // Progress reflects work done, not score -- a learner who answered every
    // question should reach 100% whether or not they got them right.
    expect(s.fraction).toBeGreaterThan(0);
  });

  it("reaches complete when every section and question is done", () => {
    const p: Progress = {
      sectionsRead: Object.fromEntries(lesson.sections.map((s) => [s.id, true as const])),
      answers: Object.fromEntries(lesson.questions.map((q) => [q.id, q.correctIndex])),
    };
    const s = lessonStats(lesson, p);
    expect(s.complete).toBe(true);
    expect(s.fraction).toBe(1);
  });
});

describe("courseFraction", () => {
  it("spans 0..1 across all lessons", () => {
    expect(courseFraction(LESSONS, EMPTY)).toBe(0);
    const all: Progress = { sectionsRead: {}, answers: {} };
    for (const l of LESSONS) {
      for (const s of l.sections) all.sectionsRead[s.id] = true;
      for (const q of l.questions) all.answers[q.id] = q.correctIndex;
    }
    expect(courseFraction(LESSONS, all)).toBe(1);
  });
});

describe("course content integrity", () => {
  it("gives every section all four registers, since each maps to a state", () => {
    for (const l of LESSONS) {
      for (const s of l.sections) {
        for (const k of ["body", "simplified", "summary", "extension"] as const) {
          expect(s[k], `${s.id}.${k}`).toBeTruthy();
        }
        // The frustration path must actually be shorter, or "condense" changes
        // nothing the learner can perceive.
        expect(s.summary.length, `${s.id} summary`).toBeLessThan(s.body.length);
      }
    }
  });

  it("has a valid, in-range answer and an explanation for every question", () => {
    const ids = new Set<string>();
    for (const l of LESSONS) {
      for (const q of l.questions) {
        expect(ids.has(q.id), `duplicate id ${q.id}`).toBe(false);
        ids.add(q.id);
        expect(q.correctIndex).toBeGreaterThanOrEqual(0);
        expect(q.correctIndex).toBeLessThan(q.choices.length);
        expect(q.explanation).toBeTruthy();
        expect(q.hint).toBeTruthy();
      }
    }
  });
});
