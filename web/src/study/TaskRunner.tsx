// Shared task UI for all three conditions. Content (SECTIONS/QUESTIONS) and
// scoring logic are identical across arms; only `uiConfig` (undefined => static,
// no adaptation) and the presence of an AR overlay differ between conditions.

import { useState } from "react";
import { SECTIONS, QUESTIONS, TASK_ID } from "./taskContent";
import type { MultiDimUIConfig } from "../multiDimRules";
import { StudyLogger } from "./studyLogger";

export function TaskRunner({
  uiConfig,
  logger,
  onComplete,
}: {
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

  const showExtension = (uiConfig?.density ?? 0) > 0.6;
  const showScaffolding = (uiConfig?.scaffolding ?? 0) > 0.5;
  const slow = (uiConfig?.pace ?? 0) > 0.6;

  if (sectionIdx < SECTIONS.length) {
    const s = SECTIONS[sectionIdx];
    const body = showScaffolding && s.simplifiedBody ? s.simplifiedBody : s.body;
    return (
      <div className="task-section" data-slow-pace={slow}>
        <h3>{s.heading}</h3>
        {showScaffolding && <p className="task-scaffold-badge">Simplified explanation</p>}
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
      <div className="task-question" data-slow-pace={slow}>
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
