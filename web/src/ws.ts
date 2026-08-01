export interface AffectMsg {
  state: string; valence: number; arousal: number; confidence: number; latency_ms: number;
}

export function parseState(msg: string): AffectMsg {
  return JSON.parse(msg) as AffectMsg;
}

export function connect(url: string, onMsg: (m: AffectMsg) => void): WebSocket {
  const ws = new WebSocket(url);
  ws.onmessage = (e) => onMsg(parseState(e.data));
  return ws;
}
