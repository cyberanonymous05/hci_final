// Condition C: adaptive AR interface. Uses the real AR runtime (web/src/ar/arSession.ts
// + arRuleEngine.ts) driven by live per-dimension predictions. Falls back to a 2D
// projection of the AR presentation (depth/opacity/panel count rendered as CSS) when
// no immersive-ar-capable device is available — most study setups won't have a
// headset, and the study still needs to run; the fallback path is itself part of
// what ar/run_real_closed_loop*.py already validated for safety.

import { useEffect, useRef, useState } from "react";
import { connectMultiTask, type MultiTaskMsg } from "../multitaskWs";
import { startWebcam } from "../webcam";
import { detectCapability, ARRuntime, type ARCapability } from "../ar/arSession";
import type { ARPresentation } from "../ar/arRuleEngine";
import { TaskRunner } from "./TaskRunner";
import { StudyLogger } from "./studyLogger";
import { ExplanationPanel } from "./ExplanationPanel";
import { applyMultiDimRules } from "../multiDimRules";
import { PASSAGES, type PassageId } from "./taskPassages";
import { WS_URL } from "../apiConfig";

export function AdaptiveARCondition({ participantId, passageId, onComplete }: {
  participantId: string;
  passageId: PassageId;
  onComplete: (result: Record<string, unknown>) => void;
}) {
  const { sections, questions, taskId } = PASSAGES[passageId];
  const videoRef = useRef<HTMLVideoElement>(null);
  const logger = useRef(new StudyLogger("adaptive-ar", participantId));
  const runtime = useRef(new ARRuntime({ minConfidence: 0.6 }));
  const [msg, setMsg] = useState<MultiTaskMsg | null>(null);
  const [presentation, setPresentation] = useState<ARPresentation | null>(null);
  const [capability, setCapability] = useState<ARCapability | null>(null);

  useEffect(() => {
    detectCapability().then((cap) => {
      setCapability(cap);
      logger.current.logAdaptationChange({ arCapability: cap });
    });
  }, []);

  useEffect(() => {
    const ws = connectMultiTask(WS_URL, (m) => {
      setMsg(m);
      const pres = runtime.current.frameFromMsg(
        { state: m.state, confidence: m.confidence, valence: 0, arousal: 0, latency_ms: m.latency_ms },
        performance.now(),
      );
      setPresentation(pres);
      logger.current.logAdaptationChange({ state: m.state, confidence: m.confidence, presentation: pres });
    });
    const stop = startWebcam(videoRef.current!, (b64) => {
      if (ws.readyState === WebSocket.OPEN) ws.send(b64);
    });
    return () => { stop(); ws.close(); };
  }, []);

  const uiConfig = applyMultiDimRules(msg);

  // 2D projection of the AR presentation: depth -> scale (closer = larger), opacity
  // -> opacity, lateral offset -> horizontal translate. Not a real AR render — a
  // faithful visual stand-in so the study runs on any laptop.
  const projectionStyle: React.CSSProperties = presentation
    ? {
        transform: `scale(${1.6 / Math.max(presentation.depth_m, 0.5)}) translateX(${presentation.lateral_offset_deg * 2}px)`,
        opacity: presentation.opacity,
        transition: "transform 200ms ease, opacity 200ms ease",
      }
    : {};

  return (
    <div className="condition condition--adaptive-ar">
      <video ref={videoRef} style={{ width: 120 }} muted />
      <h2>Reading Task (Adaptive AR)</h2>
      <p className="ar-capability-note">
        {capability?.mode === "immersive-ar" ? "Immersive AR active" : `2D projection fallback (${capability?.reason ?? "detecting…"})`}
      </p>
      <div className="ar-projection" style={projectionStyle}>
        <TaskRunner
          sections={sections}
          questions={questions}
          taskId={taskId}
          uiConfig={uiConfig}
          logger={logger.current}
          onComplete={() => onComplete(logger.current.export())}
        />
      </div>
      <ExplanationPanel msg={msg} ui={uiConfig} />
    </div>
  );
}
