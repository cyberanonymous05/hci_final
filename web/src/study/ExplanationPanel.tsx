// Explainability module: tells the user (or a study observer) why the interface
// adapted the way it did, using real per-instance SHAP attribution from the live
// server (server/multitask_infer.py), not a static/global feature-importance list.

import type { MultiTaskMsg } from "../multitaskWs";

const READABLE_FEATURE: Record<string, string> = {
  browDownLeft: "left eyebrow lowered", browDownRight: "right eyebrow lowered",
  browInnerUp: "inner eyebrows raised", eyeSquintLeft: "left eye squinting",
  eyeSquintRight: "right eye squinting", eyeWideLeft: "left eye widened",
  eyeWideRight: "right eye widened", mouthFrownLeft: "left mouth corner down",
  mouthFrownRight: "right mouth corner down", jawOpen: "jaw open",
  mouthPucker: "lips pursed", eyeBlinkLeft: "left eye blinking",
  eyeBlinkRight: "right eye blinking", ear: "blink rate", mar: "mouth openness",
  yaw: "head turn (left/right)", pitch: "head tilt (up/down)", roll: "head tilt (sideways)",
};

function readable(feature: string): string {
  return READABLE_FEATURE[feature] ?? feature;
}

export function ExplanationPanel({ msg }: { msg: MultiTaskMsg | null }) {
  if (!msg || !msg.leading_dimension) {
    return (
      <div className="explanation-panel explanation-panel--empty">
        <p>No adaptation active — confidence below threshold.</p>
      </div>
    );
  }

  const dimLabel = msg.leading_dimension;
  const pct = Math.round(msg.confidence * 100);
  const deferred = msg.gate === "defer";

  return (
    <div className="explanation-panel">
      <p className="explanation-panel__headline">
        {deferred
          ? `Interface unchanged — ${dimLabel} detected but below the confidence threshold (${pct}%).`
          : `Interface adapted for: ${dimLabel} (${pct}% confidence).`}
      </p>
      {msg.explanation.length > 0 && (
        <>
          <p className="explanation-panel__sub">Based on:</p>
          <ul className="explanation-panel__evidence">
            {msg.explanation.map((e) => (
              <li key={e.feature}>
                {readable(e.feature)}
                <span className={e.shap >= 0 ? "ev-pos" : "ev-neg"}>
                  {e.shap >= 0 ? " (increased confidence)" : " (decreased confidence)"}
                </span>
              </li>
            ))}
          </ul>
        </>
      )}
      <details className="explanation-panel__all">
        <summary>All dimension scores</summary>
        <ul>
          {Object.entries(msg.dimensions).map(([dim, score]) => (
            <li key={dim}>{dim}: {Math.round(score.p_high * 100)}%</li>
          ))}
        </ul>
      </details>
    </div>
  );
}
