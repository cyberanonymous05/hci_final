// Condition B: 2D adaptive dashboard, driven by real webcam affect sensing across
// all four dimensions (web/src/multiDimRules.ts), with the explainability panel
// visible so the participant can see why the interface changed.

import { useEffect, useRef, useState } from "react";
import { connectMultiTask, type MultiTaskMsg } from "../multitaskWs";
import { startWebcam } from "../webcam";
import { applyMultiDimRules } from "../multiDimRules";
import { TaskRunner } from "./TaskRunner";
import { StudyLogger } from "./studyLogger";
import { ExplanationPanel } from "./ExplanationPanel";
import { TraceRecorder, storeTrace, postTraceToServer } from "./yokedTrace";
import { PASSAGES, type PassageId } from "./taskPassages";
import { WS_URL, HEALTH_URL } from "../apiConfig";

export function AdaptiveCondition({ participantId, passageId, onComplete }: {
  participantId: string;
  passageId: PassageId;
  onComplete: (result: Record<string, unknown>) => void;
}) {
  const { sections, questions, taskId } = PASSAGES[passageId];
  const videoRef = useRef<HTMLVideoElement>(null);
  const logger = useRef(new StudyLogger("adaptive-2d", participantId));
  const [msg, setMsg] = useState<MultiTaskMsg | null>(null);
  // Captured so the next participant in the Latin square can be yoked to this
  // session: the Yoked condition needs a real trace, not a synthetic one.
  const recorder = useRef(new TraceRecorder());

  useEffect(() => {
    const ws = connectMultiTask(WS_URL, (m) => {
      setMsg(m);
      logger.current.logAdaptationChange({ state: m.state, confidence: m.confidence });
      logger.current.logAffect({
        Engagement: m.dimensions.Engagement?.p_high,
        Boredom: m.dimensions.Boredom?.p_high,
        Confusion: m.dimensions.Confusion?.p_high,
        Frustration: m.dimensions.Frustration?.p_high,
      });
    });
    const stop = startWebcam(videoRef.current!, (b64) => {
      if (ws.readyState === WebSocket.OPEN) ws.send(b64);
    });
    recorder.current.start(performance.now());
    return () => { stop(); ws.close(); };
  }, []);

  const uiConfig = applyMultiDimRules(msg);
  recorder.current.observe(uiConfig, performance.now());

  return (
    <div
      className="condition condition--adaptive-2d"
      style={{
        // continuous, not discrete: interpolates rather than snapping between states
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
        onComplete={async () => {
          const trace = recorder.current.build(participantId, "adaptive-2d");
          storeTrace(trace);
          await postTraceToServer(HEALTH_URL, trace);
          onComplete({ ...logger.current.export(), yokedTrace: trace });
        }}
      />
      <ExplanationPanel msg={msg} ui={uiConfig} />
    </div>
  );
}
