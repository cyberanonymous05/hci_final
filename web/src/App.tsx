import { useEffect, useRef, useState } from "react";
import { connect, type AffectMsg } from "./ws";
import { startWebcam } from "./webcam";
import { applyRules, Hysteresis } from "./ruleEngine";

const WS_URL = "ws://localhost:8000/ws";

export default function App() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [msg, setMsg] = useState<AffectMsg | null>(null);
  const [held, setHeld] = useState("unknown");
  const hyst = useRef(new Hysteresis(800));

  useEffect(() => {
    const ws = connect(WS_URL, (m) => {
      setMsg(m);
      setHeld(hyst.current.update(m.state, performance.now()));
    });
    const stop = startWebcam(videoRef.current!, (b64) => {
      if (ws.readyState === WebSocket.OPEN) ws.send(b64);
    });
    return () => { stop(); ws.close(); };
  }, []);

  const ui = applyRules(held);
  return (
    <div data-layout={ui.layout} data-palette={ui.palette} data-pace={ui.pace}>
      <video ref={videoRef} style={{ width: 160 }} muted />
      <h1>Affect-Adaptive Dashboard</h1>
      {ui.summarize ? <p>Summary view (simplified).</p> : <p>Full content view.</p>}
      <pre>
        state={held} valence={msg?.valence.toFixed(2)} arousal={msg?.arousal.toFixed(2)}
        {" "}conf={msg?.confidence.toFixed(2)} latency={msg?.latency_ms.toFixed(1)}ms
      </pre>
    </div>
  );
}
