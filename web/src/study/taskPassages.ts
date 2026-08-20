// Three matched reading passages for the study task (protocol §3: a 3-minute
// task cannot reuse the same passage across all three conditions in one session
// without a ceiling effect from re-reading, so each condition gets a different
// one). Sourced from the three lessons in ../learn/courseContent.ts, which were
// written for this purpose and share structure (3 sections, 3 questions each).
// Flesch Reading Ease of the `body` register, verified within +/-5 points:
// dla 48.8, automata 49.0, percolation 49.2 (docs/EXPERIMENT_LOG.md).

import { LESSONS } from "../learn/courseContent";
import type { TaskSection, Question } from "./taskContent";

export interface TaskPassage {
  taskId: string;
  sections: TaskSection[];
  questions: Question[];
}

function toPassage(lessonId: string): TaskPassage {
  const lesson = LESSONS.find((l) => l.id === lessonId);
  if (!lesson) throw new Error(`Unknown passage id: ${lessonId}`);
  return {
    taskId: lesson.id,
    sections: lesson.sections.map((s) => ({
      id: s.id,
      heading: s.heading,
      body: s.body,
      simplifiedBody: s.simplified,
      extension: s.extension,
      summary: s.summary,
    })),
    questions: lesson.questions.map((q) => ({
      id: q.id,
      prompt: q.prompt,
      choices: q.choices,
      correctIndex: q.correctIndex,
      hint: q.hint,
    })),
  };
}

export const PASSAGE_IDS = ["dla", "automata", "percolation"] as const;
export type PassageId = (typeof PASSAGE_IDS)[number];

export const PASSAGES: Record<PassageId, TaskPassage> = {
  dla: toPassage("dla"),
  automata: toPassage("automata"),
  percolation: toPassage("percolation"),
};

/** Falls back to "dla" for a missing or unrecognised ?passage= value, rather
 *  than crashing a session over a typo'd URL. */
export function resolvePassage(id: string | null): PassageId {
  return (PASSAGE_IDS as readonly string[]).includes(id ?? "")
    ? (id as PassageId)
    : "dla";
}
