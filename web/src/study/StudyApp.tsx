// Top-level study shell: picks a condition (URL param ?condition=... and
// ?pid=... for now -- see docs/user_study_protocol.md for the counterbalancing
// scheme a real study run should use instead of manual URLs) and exports the
// logged results as downloadable JSON at the end of the task.

import { useState } from "react";
import "./study.css";
import { StaticCondition } from "./StaticCondition";
import { AdaptiveCondition } from "./AdaptiveCondition";
import { AdaptiveARCondition } from "./AdaptiveARCondition";
import type { StudyCondition } from "./studyLogger";

function paramOrDefault(name: string, fallback: string): string {
  const v = new URLSearchParams(window.location.search).get(name);
  return v ?? fallback;
}

function downloadJson(data: Record<string, unknown>, filename: string) {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export default function StudyApp() {
  const condition = paramOrDefault("condition", "static") as StudyCondition;
  const participantId = paramOrDefault("pid", "unassigned");
  const [result, setResult] = useState<Record<string, unknown> | null>(null);

  if (result) {
    return (
      <div className="study-done">
        <h2>Task complete</h2>
        <pre>{JSON.stringify(result, null, 2)}</pre>
        <button onClick={() => downloadJson(result, `${participantId}_${condition}.json`)}>
          Download results
        </button>
        <p>Next: complete the SUS, NASA-TLX, and trust/preference questionnaires (see study protocol).</p>
      </div>
    );
  }

  const props = { participantId, onComplete: setResult };
  return (
    <div className="study-app" data-condition={condition}>
      {condition === "static" && <StaticCondition {...props} />}
      {condition === "adaptive-2d" && <AdaptiveCondition {...props} />}
      {condition === "adaptive-ar" && <AdaptiveARCondition {...props} />}
    </div>
  );
}
