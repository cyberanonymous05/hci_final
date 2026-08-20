// Condition C: yoked control. The interface fires the same adaptations, in the
// same order, at the same times as a previous participant's Adaptive session --
// driven by their affect trace, not this participant's.
//
// Everything else is held identical to AdaptiveCondition on purpose: the camera
// runs, the permission prompt appears, the indicator light is on, the
// explanation panel is present. A participant who could tell the two apart would
// be responding to the difference rather than to the adaptation timing.
//
// Their own affect IS still logged (logAffect below). It drives nothing here,
// but the estimator-vs-self-report correlation is a question about the
// estimator, and this condition supplies a third of the observations.

import { useEffect, useRef, useState } from "react";
import { connectMultiTask, type MultiTaskMsg } from "../multitaskWs";
import { startWebcam } from "../webcam";
import { NEUTRAL, type MultiDimUIConfig } from "../multiDimRules";
import { TaskRunner } from "./TaskRunner";
import { StudyLogger } from "./studyLogger";
import { ExplanationPanel } from "./ExplanationPanel";
import { sampleAt, type YokedTrace } from "./yokedTrace";
import { PASSAGES, type PassageId } from "./taskPassages";
import { WS_URL } from "../apiConfig";

export function YokedCondition({ participantId, passageId, trace, onComplete }: {
  participantId: string;
  passageId: PassageId;
  trace: YokedTrace;
  onComplete: (result: Record<string, unknown>) => void;
}) {
  const { sections, questions, taskId } = PASSAGES[passageId];
  const videoRef = useRef<HTMLVideoElement>(null);
  const logger = useRef(new StudyLogger("yoked", participantId));
  const startedAt = useRef<number>(performance.now());
  const [msg, setMsg] = useState<MultiTaskMsg | null>(null);
  const [uiConfig, setUiConfig] = useState<MultiDimUIConfig>({ ...NEUTRAL });

  // Sensing: logged, never acted on.
  useEffect(() => {
    let ws: WebSocket | undefined;
    let stop: (() => void) | undefined;
    try {
      ws = connectMultiTask(WS_URL, (m) => {
        setMsg(m);
        logger.current.logAffect({
          Engagement: m.dimensions.Engagement?.p_high,
          Boredom: m.dimensions.Boredom?.p_high,
          Confusion: m.dimensions.Confusion?.p_high,
          Frustration: m.dimensions.Frustration?.p_high,
        });
      });
      const v = videoRef.current;
      if (v) {
        stop = startWebcam(v, (b64) => {
          if (ws && ws.readyState === WebSocket.OPEN) ws.send(b64);
        });
      }
    } catch { /* the replay does not depend on the socket */ }
    return () => { stop?.(); ws?.close(); };
  }, []);

  // Replay. Stepped at 4 Hz rather than per animation frame: the trace records
  // threshold crossings, so polling faster changes nothing but wakes the CPU.
  useEffect(() => {
    startedAt.current = performance.now();
    const id = window.setInterval(() => {
      const elapsed = performance.now() - startedAt.current;
      const next = sampleAt(trace, elapsed);
      if (next) {
        setUiConfig(next);
        logger.current.logAdaptationChange({ replayed: true, elapsed_ms: elapsed });
      }
    }, 250);
    return () => clearInterval(id);
  }, [trace]);

  return (
    <div
      className="condition condition--yoked"
      style={{
        "--scaffold": uiConfig.scaffolding,
        "--density": uiConfig.density,
      } as React.CSSProperties}
    >
      <video ref={videoRef} style={{ width: 120 }} muted />
      <h2>Reading Task (Adaptive)</h2>
      <TaskRunner
        sections={sections}
        questions={questions}
        taskId={taskId}
        uiConfig={uiConfig}
        logger={logger.current}
        onComplete={() => onComplete({
          ...logger.current.export(),
          yokedTo: trace.sourceParticipantId,
        })}
      />
      <ExplanationPanel msg={msg} ui={uiConfig} />
    </div>
  );
}
