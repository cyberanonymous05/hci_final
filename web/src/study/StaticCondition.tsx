// Condition A: static interface, no affect sensing, no adaptation. The control
// arm every comparison in the study is measured against.

import { useRef } from "react";
import { TaskRunner } from "./TaskRunner";
import { StudyLogger } from "./studyLogger";

export function StaticCondition({ participantId, onComplete }: {
  participantId: string;
  onComplete: (result: Record<string, unknown>) => void;
}) {
  const logger = useRef(new StudyLogger("static", participantId));
  return (
    <div className="condition condition--static">
      <h2>Reading Task</h2>
      <TaskRunner
        uiConfig={null}
        logger={logger.current}
        onComplete={() => onComplete(logger.current.export())}
      />
    </div>
  );
}
