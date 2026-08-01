import { applyRules, Hysteresis } from "./ruleEngine";

export interface SimReport {
  transitions: number;
  dwellMsByState: Record<string, number>;
  ruleFires: Record<string, number>;
  distribution: Record<string, number>;
}

export function simulate(states: string[], minDwellMs: number, stepMs: number): SimReport {
  const h = new Hysteresis(minDwellMs);
  const report: SimReport = { transitions: 0, dwellMsByState: {}, ruleFires: {}, distribution: {} };
  let prev = "";
  states.forEach((s, i) => {
    const held = h.update(s, i * stepMs);
    report.distribution[held] = (report.distribution[held] ?? 0) + 1;
    report.dwellMsByState[held] = (report.dwellMsByState[held] ?? 0) + stepMs;
    if (held !== prev) {
      if (prev !== "") report.transitions += 1;
      const cfg = applyRules(held);
      report.ruleFires[cfg.layout] = (report.ruleFires[cfg.layout] ?? 0) + 1;
      prev = held;
    }
  });
  return report;
}
