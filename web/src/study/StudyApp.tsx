// Top-level study shell: picks a condition (URL param ?condition=... and
// ?pid=... for now -- see docs/user_study_protocol.md for the counterbalancing
// scheme a real study run should use instead of manual URLs) and exports the
// logged results as downloadable JSON at the end of the task.

import { useEffect, useState } from "react";
import "./study.css";
import { StaticCondition } from "./StaticCondition";
import { AdaptiveCondition } from "./AdaptiveCondition";
import { AdaptiveARCondition } from "./AdaptiveARCondition";
import { YokedCondition } from "./YokedCondition";
import { SetupCheck } from "./SetupCheck";
import { fetchNextTrace, type YokedTrace } from "./yokedTrace";
import type { StudyCondition } from "./studyLogger";
import { resolvePassage } from "./taskPassages";
import { HEALTH_URL } from "../apiConfig";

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
  // Which of the 3 matched passages (protocol §3) this session reads --
  // assigned per participant/condition in the Latin-square order sheet, not
  // randomised here, so passage rotation stays independent of condition order.
  const passageId = resolvePassage(new URLSearchParams(window.location.search).get("passage"));
  const [result, setResult] = useState<Record<string, unknown> | null>(null);
  // The protocol's 2-minute face-tracking check runs first; ?skipcheck=1 is
  // for development, never for a session.
  const [ready, setReady] = useState(
    new URLSearchParams(window.location.search).has("skipcheck"));
  const [health, setHealth] = useState<Record<string, unknown> | null>(null);
  // "loading" while the yoked fetch is in flight, null once resolved as
  // genuinely unavailable. Fetched from the server (not just localStorage) so
  // a Yoked participant on a different device than the Adaptive one that fed
  // it still gets a real trace -- see yokedTrace.ts's fetchNextTrace.
  const [trace, setTrace] = useState<YokedTrace | null | "loading">(
    condition === "yoked" ? "loading" : null);

  useEffect(() => {
    if (condition !== "yoked" || !ready) return;
    let cancelled = false;
    fetchNextTrace(HEALTH_URL).then((t) => { if (!cancelled) setTrace(t); });
    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [condition, ready]);

  if (result) {
    return (
      <div className="study-done">
        <h2>Task complete</h2>
        <pre>{JSON.stringify(result, null, 2)}</pre>
        <button onClick={() => downloadJson(
          { ...result, serverHealthAtStart: health },
          `${participantId}_${condition}.json`)}>
          Download results
        </button>
        <p>Next: complete the SUS, NASA-TLX, and trust/preference questionnaires (see study protocol).</p>
      </div>
    );
  }

  if (!ready) {
    return (
      <SetupCheck
        participantId={participantId}
        onReady={(h) => { setHealth(h as Record<string, unknown> | null); setReady(true); }}
      />
    );
  }

  const props = { participantId, passageId, onComplete: setResult };
  return (
    <div className="study-app" data-condition={condition}>
      {condition === "static" && <StaticCondition {...props} />}
      {condition === "adaptive-2d" && <AdaptiveCondition {...props} />}
      {condition === "adaptive-ar" && <AdaptiveARCondition {...props} />}
      {condition === "yoked" && (
        trace === "loading" ? <p>Fetching this session's adaptation trace…</p> :
        trace ? <YokedCondition {...props} trace={trace} /> :
        <p className="study-error">
          No yoked trace available yet. An Adaptive session (on any device) must
          complete and submit its trace to the server before a Yoked session can
          run — the Yoked condition replays a real participant's trace and
          cannot be synthesised.
        </p>
      )}
    </div>
  );
}
