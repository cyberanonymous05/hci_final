// Instrumented logging for the three-condition user study. Records exactly the
// events needed to compute the study's quantitative metrics (task completion time,
// error rate) after the session; SUS/NASA-TLX/trust/preference are separate
// post-task questionnaires (see docs/user_study_protocol.md), not logged here.

export type StudyCondition = "static" | "adaptive-2d" | "adaptive-ar" | "yoked";

export const DIMENSION_KEYS = ["Engagement", "Boredom", "Confusion", "Frustration"] as const;
export type DimensionKey = (typeof DIMENSION_KEYS)[number];

export interface StudyEvent {
  t_ms: number;
  type: "task_start" | "task_end" | "question_answered" | "adaptation_change" | "explanation_viewed";
  data: Record<string, unknown>;
}

export class StudyLogger {
  readonly condition: StudyCondition;
  readonly participantId: string;
  private events: StudyEvent[] = [];
  private answered: { questionId: string; correct: boolean }[] = [];
  // Running per-dimension sums, so the condition can be summarised without
  // keeping ~1,800 readings per participant per condition.
  private affectSum: Record<string, number> = {};
  private affectMax: Record<string, number> = {};
  private affectN = 0;

  constructor(condition: StudyCondition, participantId: string) {
    this.condition = condition;
    this.participantId = participantId;
  }

  private now(): number {
    return performance.now();
  }

  private log(type: StudyEvent["type"], data: Record<string, unknown> = {}) {
    this.events.push({ t_ms: this.now(), type, data });
  }

  startTask(taskId: string) {
    this.log("task_start", { taskId });
  }

  answerQuestion(questionId: string, correct: boolean) {
    this.answered.push({ questionId, correct });
    this.log("question_answered", { questionId, correct });
  }

  /** One model reading. Called per frame, not logged per frame.
   *
   *  The point is the self-report correlation: the micro-questionnaire asks
   *  "felt frustrated" after each condition, and the model was estimating
   *  frustration throughout that same condition. Every validation in this
   *  project is otherwise against DAiSEE's own annotator labels, so a
   *  correlation against what the participant says they felt is a different --
   *  and stronger -- kind of evidence. It costs nothing: both sides are already
   *  being collected.
   *
   *  Recorded even in the Yoked and Static conditions, where the readings drive
   *  nothing, because the correlation question is about the estimator, not the
   *  adaptation. */
  logAffect(dims: Partial<Record<DimensionKey, number>>) {
    let counted = false;
    for (const k of DIMENSION_KEYS) {
      const v = dims[k];
      if (typeof v !== "number" || !Number.isFinite(v)) continue;
      this.affectSum[k] = (this.affectSum[k] ?? 0) + v;
      this.affectMax[k] = Math.max(this.affectMax[k] ?? 0, v);
      counted = true;
    }
    if (counted) this.affectN += 1;
  }

  /** Mean and peak per dimension over the condition, for correlating against
   *  that condition's self-report items. */
  get affectSummary(): Record<string, { mean: number; max: number }> | null {
    if (this.affectN === 0) return null;
    const out: Record<string, { mean: number; max: number }> = {};
    for (const k of DIMENSION_KEYS) {
      if (this.affectSum[k] === undefined) continue;
      out[k] = { mean: this.affectSum[k] / this.affectN, max: this.affectMax[k] };
    }
    return out;
  }

  logAdaptationChange(detail: Record<string, unknown>) {
    this.log("adaptation_change", detail);
  }

  logExplanationViewed(detail: Record<string, unknown>) {
    this.log("explanation_viewed", detail);
  }

  endTask(taskId: string) {
    this.log("task_end", { taskId });
  }

  /** Task completion time in seconds, from startTask to endTask. */
  get completionTimeSec(): number | null {
    const start = this.events.find((e) => e.type === "task_start");
    const end = [...this.events].reverse().find((e) => e.type === "task_end");
    if (!start || !end) return null;
    return (end.t_ms - start.t_ms) / 1000;
  }

  /** Error rate: fraction of answered questions that were incorrect. */
  get errorRate(): number | null {
    if (this.answered.length === 0) return null;
    const wrong = this.answered.filter((a) => !a.correct).length;
    return wrong / this.answered.length;
  }

  /** Full event log + derived metrics, for export at the end of a session. */
  export(): Record<string, unknown> {
    return {
      condition: this.condition,
      participantId: this.participantId,
      completionTimeSec: this.completionTimeSec,
      errorRate: this.errorRate,
      nQuestions: this.answered.length,
      affect: this.affectSummary,
      affectSamples: this.affectN,
      events: this.events,
    };
  }
}
