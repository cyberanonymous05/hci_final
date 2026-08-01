// WebSocket client + message types for the rewired per-dimension pipeline
// (server/multitask_app.py), used by all three study conditions.

export interface DimensionScore {
  p_high: number;
  p_low: number;
}

export interface MultiTaskMsg {
  dimensions: Record<"Engagement" | "Boredom" | "Confusion" | "Frustration", DimensionScore>;
  leading_dimension: string | null;
  confidence: number;
  gate: "apply" | "defer";
  state: string;
  explanation: { feature: string; value: number; shap: number }[];
  latency_ms: number;
}

export function parseMultiTask(msg: string): MultiTaskMsg {
  return JSON.parse(msg) as MultiTaskMsg;
}

export function connectMultiTask(url: string, onMsg: (m: MultiTaskMsg) => void): WebSocket {
  const ws = new WebSocket(url);
  ws.onmessage = (e) => onMsg(parseMultiTask(e.data));
  return ws;
}
