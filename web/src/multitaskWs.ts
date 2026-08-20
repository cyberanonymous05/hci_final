// WebSocket client + message types for the rewired per-dimension pipeline
// (server/multitask_app.py), used by all three study conditions.

export interface DimensionScore {
  /** calibrated probability of the 'high' class -- the quantity ECE/Brier refer to */
  p_high: number;
  p_low: number;
  /** p_high rescaled so this dimension's decision boundary sits at 0.5.
   *  The UI compares against fixed activation thresholds, which only works if
   *  every dimension's boundary is in the same place -- and under the hybrid
   *  estimator it is not (deep Frustration decides at 0.20, blendshape
   *  Engagement at 0.50). Absent on older servers, hence optional. */
  activation?: number;
  /** which estimator served this dimension */
  source?: "blendshape" | "deep";
  threshold?: number;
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
