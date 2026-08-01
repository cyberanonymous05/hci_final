import rules from "./rules.json";

export interface UIConfig {
  layout: string; palette: string; pace: string; summarize: boolean;
}

export function applyRules(state: string): UIConfig {
  return (rules as Record<string, UIConfig>)[state] ?? (rules as any).unknown;
}

export class Hysteresis {
  private held = "unknown";
  private candidate = "unknown";
  private since = 0;
  private minDwellMs: number;
  constructor(minDwellMs: number) { this.minDwellMs = minDwellMs; }

  update(state: string, nowMs: number): string {
    if (this.held === "unknown") { this.held = state; this.candidate = state; this.since = nowMs; return this.held; }
    if (state !== this.candidate) { this.candidate = state; this.since = nowMs; }
    if (state !== this.held && nowMs - this.since >= this.minDwellMs) { this.held = state; }
    return this.held;
  }
}
