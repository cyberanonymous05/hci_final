export interface EagerMsg {
  state: string;
  confidence: number;
  gate: "apply" | "defer";
  attribution: Record<string, number>;
  per_modality_u: Record<string, number>;
  latency_ms: number;
}

export function parseEager(msg: string): EagerMsg {
  return JSON.parse(msg) as EagerMsg;
}

export function topEvidence(m: EagerMsg, k: number): { modality: string; weight: number }[] {
  return Object.entries(m.attribution)
    .map(([modality, weight]) => ({ modality, weight }))
    .sort((a, b) => b.weight - a.weight)
    .slice(0, k);
}

export function explanation(m: EagerMsg, k = 3): string {
  const parts = topEvidence(m, k)
    .map((e) => `${e.modality} (${e.weight.toFixed(2)})`)
    .join(", ");
  const body = `${m.state} — because ${parts}`;
  return m.gate === "defer" ? `[needs confirmation] ${body}` : body;
}
