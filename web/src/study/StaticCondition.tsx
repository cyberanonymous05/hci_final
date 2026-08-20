// Condition A: static interface, no affect sensing, no adaptation. The control
// arm every comparison in the study is measured against.

import { useRef } from "react";
import { TaskRunner } from "./TaskRunner";
import { StudyLogger } from "./studyLogger";
import { PASSAGES, type PassageId } from "./taskPassages";

export function StaticCondition({ participantId, passageId, onComplete }: {
  participantId: string;
  passageId: PassageId;
  onComplete: (result: Record<string, unknown>) => void;
}) {
  const logger = useRef(new StudyLogger("static", participantId));
  const { sections, questions, taskId } = PASSAGES[passageId];
  return (
    <div className="condition condition--static">
      <h2>Reading Task</h2>
      <TaskRunner
        sections={sections}
        questions={questions}
        taskId={taskId}
        uiConfig={null}
        logger={logger.current}
        onComplete={() => onComplete(logger.current.export())}
      />
    </div>
  );
}
