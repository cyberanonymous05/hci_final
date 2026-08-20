// Explainability module: tells the user (or a study observer) why the interface
// adapted the way it did, using real per-instance SHAP attribution from the live
// server (server/multitask_infer.py), not a static/global feature-importance list.
//
// The panel answers three questions in order, because that is the order a user
// actually asks them: what changed on my screen, what state caused it, and what
// on my face the model read to get there. Naming only the winning dimension --
// which this panel used to do -- answers the second and leaves the other two to
// be guessed at.

import type { MultiTaskMsg } from "../multitaskWs";
import type { MultiDimUIConfig } from "../multiDimRules";
import { explainAdaptations, supportingEvidence, readableFeature } from "./adaptationRationale";

export function ExplanationPanel({ msg, ui }: {
  msg: MultiTaskMsg | null;
  ui?: MultiDimUIConfig;
}) {
  if (!msg) {
    return (
      <div className="explanation-panel explanation-panel--empty">
        <p>Waiting for a reading from the camera.</p>
      </div>
    );
  }

  const rationales = ui ? explainAdaptations(msg, ui) : [];
  const evidence = supportingEvidence(msg);
  const deferred = msg.gate === "defer";

  return (
    <div className="explanation-panel" data-deferred={deferred}>
      <p className="explanation-panel__sub">Why the interface looks like this</p>

      <ul className="explanation-panel__changes">
        {rationales.map((r) => (
          <li key={r.id} data-suppression={r.suppression ? "true" : undefined}>
            <strong>{r.change}</strong>
            <span className="explanation-panel__because"> — because {r.because}.</span>
          </li>
        ))}
      </ul>

      {!deferred && evidence.length > 0 && (
        <p className="explanation-panel__evidence-line">
          Read from: {evidence.join(", ")}.
        </p>
      )}

      <details className="explanation-panel__all">
        <summary>
          All dimension scores ({Math.round(msg.confidence * 100)}% confidence,
          {" "}{msg.latency_ms.toFixed(1)} ms)
        </summary>
        <ul>
          {Object.entries(msg.dimensions).map(([dim, score]) => (
            <li key={dim}>{dim}: {Math.round(score.p_high * 100)}%</li>
          ))}
        </ul>
        {msg.explanation.length > 0 && (
          <ul className="explanation-panel__evidence">
            {msg.explanation.map((e) => (
              <li key={e.feature}>
                {readableFeature(e.feature)}
                <span className={e.shap >= 0 ? "ev-pos" : "ev-neg"}>
                  {e.shap >= 0 ? " (supports)" : " (counts against)"}
                </span>
              </li>
            ))}
          </ul>
        )}
      </details>
    </div>
  );
}
