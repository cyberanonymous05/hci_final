// Instrumented logging for the three-condition user study. Records exactly the
// events needed to compute the study's quantitative metrics (task completion time,
// error rate) after the session; SUS/NASA-TLX/trust/preference are separate
// post-task questionnaires (see docs/user_study_protocol.md), not logged here.

export type StudyCondition = "static" | "adaptive-2d" | "adaptive-ar";

export interface StudyEvent {
  t_ms: number;
  type: "task_start" | "task_end" | "question_answered" | "adaptation_change" | "explanation_viewed";
  data: Record<string, unknown>;
}

export class StudyLogger {
  readonly condition: StudyCondition;
  readonly participantId: string;
  private events: StudyEvent[] = [];
  private taskStartMs: number | null = null;
  private answered: { questionId: string; correct: boolean }[] = [];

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
    this.taskStartMs = this.now();
    this.log("task_start", { taskId });
  }

  answerQuestion(questionId: string, correct: boolean) {
    this.answered.push({ questionId, correct });
    this.log("question_answered", { questionId, correct });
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
      events: this.events,
    };
  }
}
