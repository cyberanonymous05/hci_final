// Learner progress: which sections have been read, which questions answered.
//
// Persistence is best-effort. localStorage throws rather than returning null in
// a sandboxed frame, in Safari private browsing, and when a browser is
// configured to block site data -- so every access is guarded and a failure
// degrades to an in-memory session rather than taking the page down. Losing
// progress is a bad afternoon; a white screen is a broken product.

import type { Lesson } from "./courseContent";

const KEY = "pfr.progress.v1";

export interface Progress {
  /** section id -> true once scrolled past / advanced */
  sectionsRead: Record<string, true>;
  /** question id -> the index the learner chose */
  answers: Record<string, number>;
}

export const EMPTY: Progress = { sectionsRead: {}, answers: {} };

export function loadProgress(): Progress {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return { ...EMPTY };
    const parsed = JSON.parse(raw) as Partial<Progress>;
    // Defensive: a hand-edited or half-written value should not crash the app
    // on every subsequent load, which is the failure mode of trusting the shape.
    return {
      sectionsRead: isRecord(parsed.sectionsRead) ? parsed.sectionsRead as Record<string, true> : {},
      answers: isRecord(parsed.answers) ? parsed.answers as Record<string, number> : {},
    };
  } catch {
    return { ...EMPTY };
  }
}

export function saveProgress(p: Progress): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(p));
  } catch {
    /* quota, private mode, or a sandboxed frame: keep going in memory */
  }
}

export function clearProgress(): void {
  try {
    localStorage.removeItem(KEY);
  } catch { /* nothing to do */ }
}

export interface LessonStats {
  sectionsRead: number;
  sectionsTotal: number;
  answered: number;
  correct: number;
  questionsTotal: number;
  /** 0..1 over sections and questions together */
  fraction: number;
  complete: boolean;
}

export function lessonStats(lesson: Lesson, p: Progress): LessonStats {
  const sectionsRead = lesson.sections.filter((s) => p.sectionsRead[s.id]).length;
  const answeredQs = lesson.questions.filter((q) => q.id in p.answers);
  const correct = answeredQs.filter((q) => p.answers[q.id] === q.correctIndex).length;

  const total = lesson.sections.length + lesson.questions.length;
  const done = sectionsRead + answeredQs.length;
  return {
    sectionsRead,
    sectionsTotal: lesson.sections.length,
    answered: answeredQs.length,
    correct,
    questionsTotal: lesson.questions.length,
    fraction: total === 0 ? 0 : done / total,
    complete: total > 0 && done === total,
  };
}

export function courseFraction(lessons: Lesson[], p: Progress): number {
  const totals = lessons.reduce(
    (acc, l) => {
      const s = lessonStats(l, p);
      acc.done += s.sectionsRead + s.answered;
      acc.total += s.sectionsTotal + s.questionsTotal;
      return acc;
    },
    { done: 0, total: 0 },
  );
  return totals.total === 0 ? 0 : totals.done / totals.total;
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}
