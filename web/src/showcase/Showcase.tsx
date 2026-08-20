// Presentation-grade view of the running system: live affect estimates, the
// interface adapting to them, and the evidence behind each adaptation.
//
// This is deliberately NOT the study interface. The study arms (study/) are held
// visually identical on purpose -- if the adaptive arm looked better than the
// static one, a preference result would be measuring polish rather than
// adaptation. Everything expressive lives here instead, where nothing is being
// measured.

import { useEffect, useRef, useState } from "react";
import { connectMultiTask } from "../multitaskWs";
import { startWebcam } from "../webcam";
import { applyMultiDimRules } from "../multiDimRules";
import {
  DIMENSIONS, NEUTRAL_FRAME, frameFromMessage, simulatedFrame, smoothToward,
  type AffectFrame, type Dimension,
} from "./affectSource";
import { DlaField } from "./dlaField";
import "./showcase.css";
import { WS_URL } from "../apiConfig";

const ACCENT: Record<Dimension, string> = {
  Engagement: "168 74% 52%",
  Boredom: "38 92% 58%",
  Confusion: "265 84% 68%",
  Frustration: "6 84% 62%",
};

const HUE: Record<Dimension, number> = {
  Engagement: 168, Boredom: 38, Confusion: 265, Frustration: 6,
};

/** What the system does about each state, in the user's words rather than the
 *  config field's. */
const RESPONSE: Record<Dimension, string> = {
  Engagement: "Hold the course — full content, chrome recedes",
  Boredom: "Refresh the surface, offer new material",
  Confusion: "Add scaffolding, simplify the wording",
  Frustration: "Cut to the key point, slow the pace",
};

export function Showcase() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const frameRef = useRef<AffectFrame>(NEUTRAL_FRAME);
  const shownRef = useRef<Record<Dimension, number>>({
    Engagement: 0.5, Boredom: 0, Confusion: 0, Frustration: 0,
  });

  const [shown, setShown] = useState(shownRef.current);
  const [meta, setMeta] = useState({
    source: "simulated" as AffectFrame["source"],
    gate: "defer" as AffectFrame["gate"],
    confidence: 0,
    latencyMs: 0,
  });

  // --- affect input: real model if it is there, simulation if it is not ------
  useEffect(() => {
    let ws: WebSocket | undefined;
    let stopCam: (() => void) | undefined;
    try {
      ws = connectMultiTask(WS_URL, (m) => {
        frameRef.current = frameFromMessage(m);
      });
      ws.onerror = () => { /* stays on the simulated stream */ };
      const v = videoRef.current;
      if (v) {
        stopCam = startWebcam(v, (b64) => {
          if (ws && ws.readyState === WebSocket.OPEN) ws.send(b64);
        });
      }
    } catch {
      /* no server and/or no camera: simulation carries the demo */
    }
    return () => { stopCam?.(); ws?.close(); };
  }, []);

  // --- one rAF loop drives smoothing, the cluster, and the readouts ----------
  useEffect(() => {
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d")!;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const resize = () => {
      const r = canvas.getBoundingClientRect();
      canvas.width = Math.max(1, r.width * dpr);
      canvas.height = Math.max(1, r.height * dpr);
    };
    resize();
    window.addEventListener("resize", resize);

    let field = new DlaField(4, canvas.width, canvas.height);
    let sinceRebuild = 0;
    let last = performance.now();
    let raf = 0;

    const loop = (now: number) => {
      const dt = Math.min(80, now - last);
      last = now;

      const live = frameRef.current;
      // Hold the simulated stream until a live frame has actually arrived.
      const f = live.source === "live" ? live : simulatedFrame(now);

      const next = {} as Record<Dimension, number>;
      for (const d of DIMENSIONS) {
        next[d] = smoothToward(shownRef.current[d], f.scores[d], dt);
      }
      shownRef.current = next;

      const leading = DIMENSIONS.reduce((a, b) => (next[a] >= next[b] ? a : b));
      field.grow({
        vigour: next.Engagement,
        hue: HUE[leading],
        wander: next.Confusion,
        contraction: next.Frustration,
      });
      field.draw(ctx, {
        vigour: next.Engagement, hue: HUE[leading],
        wander: next.Confusion, contraction: next.Frustration,
      });

      // The cluster saturates its lattice eventually; restart it so the
      // background keeps breathing over a long presentation.
      if (field.size > 5200 && ++sinceRebuild > 60) {
        field = new DlaField(4, canvas.width, canvas.height);
        sinceRebuild = 0;
      }

      setShown({ ...next });
      setMeta({
        source: f.source, gate: f.gate,
        confidence: f.confidence, latencyMs: f.latencyMs,
      });
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => { cancelAnimationFrame(raf); window.removeEventListener("resize", resize); };
  }, []);

  const leading = DIMENSIONS.reduce((a, b) => (shown[a] >= shown[b] ? a : b));
  const ui = applyMultiDimRules({
    dimensions: Object.fromEntries(
      DIMENSIONS.map((d) => [d, { p_high: shown[d], p_low: 1 - shown[d] }]),
    ) as never,
    leading_dimension: leading,
    confidence: meta.confidence,
    gate: meta.gate,
    state: leading,
    explanation: [],
    latency_ms: meta.latencyMs,
  });

  return (
    <div className="sc" style={{ "--accent": ACCENT[leading] } as React.CSSProperties}>
      <canvas ref={canvasRef} className="sc__field" aria-hidden />
      <div className="sc__vignette" aria-hidden />

      <header className="sc__head">
        <div className="sc__brand">
          <span className="sc__dot" />
          <h1>Explainable Affect-Adaptive Interface</h1>
        </div>
        <div className="sc__chips">
          <span className={`sc__chip sc__chip--${meta.source}`}>
            {meta.source === "live" ? "live model" : "simulated stream"}
          </span>
          <span className={`sc__chip sc__chip--${meta.gate}`}>
            gate: {meta.gate}
          </span>
          <span className="sc__chip">{meta.latencyMs.toFixed(1)} ms</span>
        </div>
      </header>

      <section className="sc__gauges">
        {DIMENSIONS.map((d) => (
          <Gauge key={d} dim={d} value={shown[d]} leading={d === leading} />
        ))}
      </section>

      <section className="sc__panels">
        <article className="sc__card sc__card--response">
          <h2>Interface response</h2>
          <p className="sc__lead">{RESPONSE[leading]}</p>
          <div className="sc__axes">
            <Axis label="Scaffolding" v={ui.scaffolding} />
            <Axis label="Condense" v={ui.condense} />
            <Axis label="Density" v={ui.density} />
            <Axis label="Refresh" v={ui.refresh} />
            <Axis label="Pace" v={ui.pace} />
            <Axis label="Salience" v={ui.salience} />
          </div>
          {meta.gate === "defer" && (
            <p className="sc__defer">
              Confidence below threshold — interface held at its unadapted
              defaults rather than acting on an estimate the system does not
              trust.
            </p>
          )}
        </article>

        <article className="sc__card sc__card--preview" data-condensed={ui.condense > 0.6}>
          <h2>Live content preview</h2>
          <h3>Why the tips grow faster than the interior</h3>
          {ui.condense > 0.6 ? (
            <p className="sc__body">
              A branch slightly ahead of its neighbours is easier to hit, which
              pushes it further ahead. That feedback loop is what creates branches.
            </p>
          ) : (
            <p className="sc__body">
              A random walker approaching from far away is far more likely to
              contact a protruding branch tip than to thread between existing
              branches. Once a tip gets slightly ahead it screens its neighbours
              even more effectively, so the lead grows.
            </p>
          )}
          {ui.scaffolding > 0.5 && (
            <p className="sc__hint">Hint: think about what a wandering particle hits first.</p>
          )}
          {ui.density > 0.6 && (
            <p className="sc__extra">
              <strong>Dig deeper:</strong> the same screening effect drives
              viscous fingering and Lichtenberg figures.
            </p>
          )}
        </article>

        <article className="sc__card sc__card--camera">
          <h2>Sensing</h2>
          <div className="sc__cam">
            <video ref={videoRef} muted playsInline />
            <div className="sc__scan" aria-hidden />
          </div>
          <p className="sc__note">
            52 MediaPipe blendshapes + EAR/MAR/head pose, extracted on CPU.
            Frames are scored and discarded; no video is stored.
          </p>
        </article>
      </section>
    </div>
  );
}

function Gauge({ dim, value, leading }: { dim: Dimension; value: number; leading: boolean }) {
  const R = 42;
  const C = 2 * Math.PI * R;
  return (
    <div className={`sc__gauge${leading ? " is-leading" : ""}`}
         style={{ "--c": ACCENT[dim] } as React.CSSProperties}>
      <svg viewBox="0 0 100 100" role="img" aria-label={`${dim} ${(value * 100) | 0}%`}>
        <circle className="sc__track" cx="50" cy="50" r={R} />
        <circle
          className="sc__arc" cx="50" cy="50" r={R}
          strokeDasharray={C}
          strokeDashoffset={C * (1 - value)}
        />
        <text className="sc__val" x="50" y="50">{(value * 100) | 0}</text>
        <text className="sc__pct" x="50" y="63">%</text>
      </svg>
      <span className="sc__label">{dim}</span>
    </div>
  );
}

function Axis({ label, v }: { label: string; v: number }) {
  return (
    <div className="sc__axis">
      <span>{label}</span>
      <div className="sc__bar"><i style={{ width: `${Math.round(v * 100)}%` }} /></div>
    </div>
  );
}
