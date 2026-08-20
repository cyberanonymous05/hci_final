// Shared task UI for all three conditions. Scoring logic is identical across
// arms; `sections`/`questions`/`taskId` (the passage, protocol §3) and
// `uiConfig` (undefined => static, no adaptation) vary between conditions.

import { useState } from "react";
import type { TaskSection, Question } from "./taskContent";
import type { MultiDimUIConfig } from "../multiDimRules";
import { ACTIVATION } from "./adaptationRationale";
import { StudyLogger } from "./studyLogger";

export function TaskRunner({
  sections: SECTIONS,
  questions: QUESTIONS,
  taskId: TASK_ID,
  uiConfig,
  logger,
  onComplete,
}: {
  sections: TaskSection[];
  questions: Question[];
  taskId: string;
  uiConfig: MultiDimUIConfig | null; // null = static condition, no adaptation
  logger: StudyLogger;
  onComplete: (score: number, total: number) => void;
}) {
  const [sectionIdx, setSectionIdx] = useState(0);
  const [answers, setAnswers] = useState<Record<string, number>>({});
  const [started, setStarted] = useState(false);

  if (!started) {
    return (
      <button
        className="task-start-btn"
        onClick={() => {
          logger.startTask(TASK_ID);
          setStarted(true);
        }}
      >
        Start task
      </button>
    );
  }

  // Thresholds come from adaptationRationale so the explanation panel and this
  // render cannot disagree about what the interface is currently doing.
  const showExtension = (uiConfig?.density ?? 0) >= ACTIVATION.density;
  const showScaffolding = (uiConfig?.scaffolding ?? 0) >= ACTIVATION.scaffolding;
  const slow = (uiConfig?.pace ?? 0) >= ACTIVATION.pace;
  const condensed = (uiConfig?.condense ?? 0) >= ACTIVATION.condense;
  const refreshed = (uiConfig?.refresh ?? 0) >= ACTIVATION.refresh;

  if (sectionIdx < SECTIONS.length) {
    const s = SECTIONS[sectionIdx];
    // Condense wins over scaffolding when both fire: a reader who is both
    // confused and frustrated is helped more by less text than by re-worded
    // text of the same length.
    const body = condensed && s.summary
      ? s.summary
      : showScaffolding && s.simplifiedBody ? s.simplifiedBody : s.body;
    return (
      <div className="task-section" data-slow-pace={slow} data-refreshed={refreshed}>
        <h3>{s.heading}</h3>
        {condensed && <p className="task-condense-badge">Key point only</p>}
        {!condensed && showScaffolding && (
          <p className="task-scaffold-badge">Simplified explanation</p>
        )}
        <p>{body}</p>
        {showExtension && s.extension && (
          <p className="task-extension">
            <strong>Dig deeper:</strong> {s.extension}
          </p>
        )}
        <button onClick={() => setSectionIdx(sectionIdx + 1)}>
          {sectionIdx === SECTIONS.length - 1 ? "Continue to questions" : "Next section"}
        </button>
      </div>
    );
  }

  const qIdx = Object.keys(answers).length;
  if (qIdx < QUESTIONS.length) {
    const q = QUESTIONS[qIdx];
    return (
      <div className="task-question" data-slow-pace={slow} data-refreshed={refreshed}>
        <p>{q.prompt}</p>
        {showScaffolding && <p className="task-hint">Hint: {q.hint}</p>}
        <ul className="task-choices">
          {q.choices.map((choice, i) => (
            <li key={i}>
              <button
                onClick={() => {
                  const correct = i === q.correctIndex;
                  logger.answerQuestion(q.id, correct);
                  setAnswers({ ...answers, [q.id]: i });
                }}
              >
                {choice}
              </button>
            </li>
          ))}
        </ul>
      </div>
    );
  }

  const score = QUESTIONS.filter((q) => answers[q.id] === q.correctIndex).length;
  logger.endTask(TASK_ID);
  onComplete(score, QUESTIONS.length);
  return (
    <div className="task-done">
      <p>
        Done — {score}/{QUESTIONS.length} correct. Completion time:{" "}
        {logger.completionTimeSec?.toFixed(1)}s
      </p>
    </div>
  );
}
