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

const WS_URL = "ws://localhost:8000/ws"; // server/multitask_app.py

export function AdaptiveCondition({ participantId, onComplete }: {
  participantId: string;
  onComplete: (result: Record<string, unknown>) => void;
}) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const logger = useRef(new StudyLogger("adaptive-2d", participantId));
  const [msg, setMsg] = useState<MultiTaskMsg | null>(null);

  useEffect(() => {
    const ws = connectMultiTask(WS_URL, (m) => {
      setMsg(m);
      logger.current.logAdaptationChange({ state: m.state, confidence: m.confidence });
    });
    const stop = startWebcam(videoRef.current!, (b64) => {
      if (ws.readyState === WebSocket.OPEN) ws.send(b64);
    });
    return () => { stop(); ws.close(); };
  }, []);

  const uiConfig = applyMultiDimRules(msg);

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
        uiConfig={uiConfig}
        logger={logger.current}
        onComplete={() => onComplete(logger.current.export())}
      />
      <ExplanationPanel msg={msg} />
    </div>
  );
}
