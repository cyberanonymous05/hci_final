// Pre-session check: segment 1 of the 15-minute protocol ("Consent, webcam
// setup, face-tracking check", 2:00).
//
// It exists because two things can silently invalidate a session and neither is
// visible once the task starts:
//
//   * The participant cannot be reliably face-tracked (glasses glare, backlight,
//     seating). The protocol screens these participants out, and this is the
//     screen that does it -- MediaPipe returning no face means the model emits
//     the unknown message and the interface simply never adapts, which looks
//     identical to "adaptation did not help".
//
//   * The deep arm did not load. Confusion and Frustration then drop out of
//     `adapting_dimensions` entirely, so a session recorded that way is a
//     different experiment and must not be pooled with the others. /health
//     reports it; this shows it to the researcher before anyone starts reading.

import { useEffect, useRef, useState } from "react";
import { connectMultiTask, type MultiTaskMsg } from "../multitaskWs";
import { startWebcam } from "../webcam";
import { DIMENSION_KEYS } from "./studyLogger";
import { WS_URL, HEALTH_URL } from "../apiConfig";

/** Consecutive tracked frames before the check passes. At 10 fps this is ~3
 *  seconds of continuous tracking -- long enough that a single lucky frame
 *  cannot pass someone the model will lose as soon as they settle. */
const REQUIRED_TRACKED_FRAMES = 30;

interface Health {
  deep_arm: boolean;
  deep_dimensions: string[];
  deep_thresholds: Record<string, number>;
  adapting_dimensions: string[];
}

export function SetupCheck({ participantId, onReady }: {
  participantId: string;
  onReady: (health: Health | null) => void;
}) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [msg, setMsg] = useState<MultiTaskMsg | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState(false);
  const [camera, setCamera] = useState<"waiting" | "on" | "denied">("waiting");
  const [tracked, setTracked] = useState(0);
  const streak = useRef(0);

  useEffect(() => {
    fetch(HEALTH_URL)
      .then((r) => r.json())
      .then(setHealth)
      .catch(() => setHealthError(true));
  }, []);

  useEffect(() => {
    let ws: WebSocket | undefined;
    let stop: (() => void) | undefined;
    try {
      ws = connectMultiTask(WS_URL, (m) => {
        setMsg(m);
        // leading_dimension is null exactly when no face was found.
        if (m.leading_dimension) {
          streak.current += 1;
          setTracked(streak.current);
        } else {
          streak.current = 0;
          setTracked(0);
        }
      });
      const v = videoRef.current;
      if (v) {
        stop = startWebcam(
          v,
          (b64) => {
            setCamera("on");
            if (ws && ws.readyState === WebSocket.OPEN) ws.send(b64);
          },
          10,
          () => setCamera("denied"),
        );
      }
    } catch {
      setCamera("denied");
    }
    return () => { stop?.(); ws?.close(); };
  }, []);

  const trackingOk = tracked >= REQUIRED_TRACKED_FRAMES;
  const serverOk = health !== null;

  return (
    <div className="setup-check">
      <h2>Setup check — participant {participantId}</h2>
      <p className="setup-check__lede">
        Sit as you normally would to read. The check passes after{" "}
        {REQUIRED_TRACKED_FRAMES / 10} seconds of continuous tracking.
      </p>

      <div className="setup-check__cam" data-ok={trackingOk}>
        <video ref={videoRef} muted playsInline />
      </div>

      <ul className="setup-check__list">
        <li data-state={camera === "on" ? "ok" : camera === "denied" ? "bad" : "wait"}>
          Camera: {camera === "on" ? "on" : camera === "denied"
            ? "blocked — grant permission and reload" : "waiting for permission"}
        </li>
        <li data-state={serverOk ? "ok" : healthError ? "bad" : "wait"}>
          Model server: {serverOk ? "connected" : healthError
            ? "unreachable — start server/multitask_app.py" : "checking"}
        </li>
        <li data-state={trackingOk ? "ok" : "wait"}>
          Face tracking: {trackingOk
            ? "stable"
            : `${tracked}/${REQUIRED_TRACKED_FRAMES} frames — hold still`}
        </li>
        <li data-state={health?.deep_arm ? "ok" : "bad"}>
          Deep arm: {health?.deep_arm
            ? `loaded (${health.deep_dimensions.join(", ")})`
            : "NOT loaded — Confusion and Frustration cannot adapt"}
        </li>
      </ul>

      {health && !health.deep_arm && (
        <p className="setup-check__warn">
          This session would run with only {health.adapting_dimensions.join(" and ")}{" "}
          able to adapt. Do not pool it with sessions that had the deep arm.
        </p>
      )}

      {msg && (
        <table className="setup-check__dims">
          <thead>
            <tr><th>dimension</th><th>reading</th><th>served by</th></tr>
          </thead>
          <tbody>
            {DIMENSION_KEYS.map((d) => {
              const s = msg.dimensions[d];
              return (
                <tr key={d}>
                  <td>{d}</td>
                  <td>{s ? Math.round((s.activation ?? s.p_high) * 100) : "--"}%</td>
                  <td>{s?.source ?? "--"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}

      <button
        className="setup-check__go"
        disabled={!trackingOk || !serverOk}
        onClick={() => onReady(health)}
      >
        {trackingOk && serverOk ? "Begin session" : "Waiting for checks"}
      </button>

      <p className="setup-check__note">
        If tracking will not stabilise, the protocol says to screen this
        participant out rather than proceed. An untracked participant produces a
        session where the interface never adapts, which is indistinguishable in
        the data from adaptation not helping.
      </p>
    </div>
  );
}
