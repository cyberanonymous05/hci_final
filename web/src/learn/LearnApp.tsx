// The adaptive learning site: a real course that reads the learner's cognitive
// state from the webcam and changes what it shows in response, with the reason
// for every change stated on screen.
//
// The adaptation is not cosmetic. Each of the four estimated states changes what
// the learner actually reads:
//
//   Frustration -> the section collapses to its single load-bearing sentence
//   Confusion   -> plainer phrasing, plus a hint on the current question
//   Boredom     -> further material offered, and the surface refreshed
//   Engagement  -> nothing changes; the chrome recedes and gets out of the way
//
// Frustration attenuates Boredom's extra material (see multiDimRules): handing
// more reading to someone already stuck is the worst available response, and the
// two states co-occur often enough that the naive independent mapping does it.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { connectMultiTask } from "../multitaskWs";
import { startWebcam } from "../webcam";
import { applyMultiDimRules, type MultiDimUIConfig } from "../multiDimRules";
import { explainAdaptations, ACTIVATION, supportingEvidence } from "../study/adaptationRationale";
import {
  DIMENSIONS, NEUTRAL_FRAME, frameFromMessage, simulatedFrame, smoothToward,
  type AffectFrame, type Dimension,
} from "../showcase/affectSource";
import { COURSE_BLURB, COURSE_TITLE, LESSONS } from "./courseContent";
import {
  courseFraction, lessonStats, loadProgress, saveProgress, clearProgress,
  type Progress,
} from "./progress";
import "./learn.css";
import { WS_URL } from "../apiConfig";

const ACCENT: Record<Dimension, string> = {
  Engagement: "168 72% 46%",
  Boredom: "36 90% 52%",
  Confusion: "262 78% 62%",
  Frustration: "8 80% 58%",
};

export function LearnApp() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const frameRef = useRef<AffectFrame>(NEUTRAL_FRAME);
  const shownRef = useRef<Record<Dimension, number>>({
    Engagement: 0.55, Boredom: 0, Confusion: 0, Frustration: 0,
  });

  const [scores, setScores] = useState(shownRef.current);
  const [source, setSource] = useState<AffectFrame["source"]>("simulated");
  const [gate, setGate] = useState<AffectFrame["gate"]>("defer");
  const [sensing, setSensing] = useState<"starting" | "on" | "off">("starting");
  const [evidence, setEvidence] = useState<string[]>([]);

  const [progress, setProgress] = useState<Progress>(() => loadProgress());
  const [lessonIdx, setLessonIdx] = useState(0);
  const [view, setView] = useState<"overview" | "read" | "quiz">("overview");
  const [navOpen, setNavOpen] = useState(false);
  const [sectionIdx, setSectionIdx] = useState(0);
  const [qIdx, setQIdx] = useState(0);

  const lesson = LESSONS[lessonIdx];

  // --- sensing --------------------------------------------------------------
  useEffect(() => {
    let ws: WebSocket | undefined;
    let stopCam: (() => void) | undefined;
    try {
      ws = connectMultiTask(WS_URL, (m) => {
        frameRef.current = frameFromMessage(m);
        setEvidence(supportingEvidence(m));
      });
      ws.onerror = () => setSensing((s) => (s === "on" ? s : "off"));
      const v = videoRef.current;
      if (v) {
        stopCam = startWebcam(
          v,
          (b64) => {
            setSensing("on");
            if (ws && ws.readyState === WebSocket.OPEN) ws.send(b64);
          },
          10,
          () => setSensing("off"),
        );
      }
    } catch {
      setSensing("off");
    }
    return () => { stopCam?.(); ws?.close(); };
  }, []);

  useEffect(() => {
    let raf = 0;
    let last = performance.now();
    const loop = (now: number) => {
      const dt = Math.min(80, now - last);
      last = now;
      const live = frameRef.current;
      const f = live.source === "live" ? live : simulatedFrame(now);
      const next = {} as Record<Dimension, number>;
      for (const d of DIMENSIONS) {
        next[d] = smoothToward(shownRef.current[d], f.scores[d], dt);
      }
      shownRef.current = next;
      setScores({ ...next });
      setSource(f.source);
      setGate(f.gate);
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, []);

  const msg = useMemo(() => ({
    dimensions: Object.fromEntries(
      DIMENSIONS.map((d) => [d, { p_high: scores[d], p_low: 1 - scores[d] }]),
    ) as never,
    leading_dimension: null,
    confidence: gate === "apply" ? 0.86 : 0.4,
    gate,
    state: "",
    explanation: [],
    latency_ms: 10.4,
  }), [scores, gate]);

  const ui: MultiDimUIConfig = applyMultiDimRules(msg);
  const rationales = explainAdaptations(msg, ui);

  const condensed = ui.condense >= ACTIVATION.condense;
  const simplified = ui.scaffolding >= ACTIVATION.scaffolding;
  const extended = ui.density >= ACTIVATION.density;
  const refreshed = ui.refresh >= ACTIVATION.refresh;
  const eased = ui.pace >= ACTIVATION.pace;

  const leading = DIMENSIONS.reduce((a, b) => (scores[a] >= scores[b] ? a : b));
  const accent = gate === "apply" ? ACCENT[leading] : "215 16% 52%";

  const mark = useCallback((fn: (p: Progress) => Progress) => {
    setProgress((prev) => {
      const next = fn(prev);
      saveProgress(next);
      return next;
    });
  }, []);

  const openLesson = (i: number) => {
    setLessonIdx(i); setView("read"); setSectionIdx(0); setQIdx(0);
    setNavOpen(false);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const section = lesson.sections[sectionIdx];
  const stats = lessonStats(lesson, progress);
  const overall = courseFraction(LESSONS, progress);

  const bodyText = condensed
    ? section.summary
    : simplified ? section.simplified : section.body;

  return (
    <div
      className={`lx${navOpen ? " lx--nav-open" : ""}`}
      data-eased={eased}
      data-refreshed={refreshed}
      style={{ "--accent": accent } as React.CSSProperties}
    >
      <aside className="lx__rail">
        <button
          className="lx__brand"
          onClick={() => { setView("overview"); window.scrollTo({ top: 0 }); }}
          style={{ background: "none", border: 0, padding: 0, cursor: "pointer",
                   font: "inherit", color: "inherit", textAlign: "left" }}
        >
          <span className="lx__mark" aria-hidden />
          <div>
            <h1>{COURSE_TITLE}</h1>
            <p>{COURSE_BLURB}</p>
          </div>
        </button>

        <button className="lx__navtoggle" onClick={() => setNavOpen((o) => !o)}>
          {navOpen ? "Hide contents" : "Contents & sensing"}
        </button>

        <div className="lx__overall">
          <div className="lx__overall-head">
            <span>Course progress</span>
            <b>{Math.round(overall * 100)}%</b>
          </div>
          <div className="lx__meter"><i style={{ width: `${overall * 100}%` }} /></div>
        </div>

        <nav className="lx__nav" aria-label="Lessons">
          {LESSONS.map((l, i) => {
            const st = lessonStats(l, progress);
            return (
              <button
                key={l.id}
                className={`lx__lesson${i === lessonIdx ? " is-current" : ""}`}
                aria-current={i === lessonIdx ? "true" : undefined}
                onClick={() => openLesson(i)}
              >
                <span className="lx__lesson-top">
                  <span className="lx__lesson-title">{l.title}</span>
                  {st.complete
                    ? <span className="lx__done" aria-label="complete">✓</span>
                    : <span className="lx__mins">{l.minutes} min</span>}
                </span>
                <span className="lx__lesson-blurb">{l.blurb}</span>
                <span className="lx__meter lx__meter--sm">
                  <i style={{ width: `${st.fraction * 100}%` }} />
                </span>
              </button>
            );
          })}
        </nav>

        <SensingCard
          videoRef={videoRef}
          sensing={sensing}
          source={source}
          gate={gate}
          scores={scores}
          leading={leading}
        />

        <button className="lx__reset" onClick={() => { clearProgress(); setProgress(loadProgress()); }}>
          Reset progress
        </button>
      </aside>

      <main className="lx__main">
        <header className="lx__head">
          <p className="lx__eyebrow">
            {view === "overview"
              ? `${LESSONS.length} lessons · ${LESSONS.reduce((n, l) => n + l.minutes, 0)} minutes`
              : `Lesson ${lessonIdx + 1} of ${LESSONS.length}`}
          </p>
          <h2>{view === "overview" ? COURSE_TITLE : lesson.title}</h2>
        </header>

        <AdaptationBanner rationales={rationales} active={gate === "apply"} evidence={evidence} />

        {view === "overview" ? (
          <section className="lx__overview">
            <p className="lx__overview-lede">
              This course adapts as you read it. A camera estimate of your
              cognitive state changes what the page shows — and every change is
              explained above, including the ones it decides not to make.
            </p>
            <ul className="lx__toc">
              {LESSONS.map((l, i) => {
                const st = lessonStats(l, progress);
                return (
                  <li key={l.id}>
                    <button
                      className="lx__toc-item"
                      data-complete={st.complete ? "true" : undefined}
                      onClick={() => openLesson(i)}
                    >
                      <span className="lx__toc-n">{i + 1}</span>
                      <span>
                        <span className="lx__toc-title">{l.title}</span>
                        <span className="lx__toc-blurb">{l.blurb}</span>
                      </span>
                      <span className="lx__toc-meta">
                        {st.complete
                          ? "✓ done"
                          : st.fraction > 0
                            ? `${Math.round(st.fraction * 100)}%`
                            : `${l.minutes} min`}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
            <div className="lx__actions">
              <button className="lx__btn" onClick={() => openLesson(
                Math.max(0, LESSONS.findIndex((l) => !lessonStats(l, progress).complete))
              )}>
                {overall > 0 ? "Continue" : "Start the course"}
              </button>
            </div>
          </section>
        ) : view === "read" ? (
          <article className="lx__reader" key={`${section.id}-${condensed}-${simplified}`}>
            <div className="lx__section-head">
              <h3>{section.heading}</h3>
              <span className="lx__counter">
                {sectionIdx + 1} / {lesson.sections.length}
              </span>
            </div>

            {condensed && <p className="lx__tag lx__tag--condense">Key point only</p>}
            {!condensed && simplified && <p className="lx__tag lx__tag--simple">Plainer wording</p>}

            <p className="lx__body">{bodyText}</p>

            {extended && (
              <aside className="lx__extra">
                <h4>Go further</h4>
                <p>{section.extension}</p>
              </aside>
            )}

            <div className="lx__actions">
              <button
                className="lx__btn lx__btn--ghost"
                disabled={sectionIdx === 0}
                onClick={() => setSectionIdx((i) => Math.max(0, i - 1))}
              >
                Back
              </button>
              <button
                className="lx__btn"
                onClick={() => {
                  mark((p) => ({
                    ...p,
                    sectionsRead: { ...p.sectionsRead, [section.id]: true },
                  }));
                  if (sectionIdx + 1 < lesson.sections.length) setSectionIdx(sectionIdx + 1);
                  else { setView("quiz"); setQIdx(0); }
                }}
              >
                {sectionIdx + 1 < lesson.sections.length ? "Next section" : "Check understanding"}
              </button>
            </div>
          </article>
        ) : (
          <Quiz
            lesson={lesson}
            qIdx={qIdx}
            progress={progress}
            showHint={simplified}
            onAnswer={(qid, choice) =>
              mark((p) => ({ ...p, answers: { ...p.answers, [qid]: choice } }))}
            onNext={() => {
              if (qIdx + 1 < lesson.questions.length) setQIdx(qIdx + 1);
              else if (lessonIdx + 1 < LESSONS.length) openLesson(lessonIdx + 1);
              else setView("read");
            }}
            onBackToReading={() => { setView("read"); setSectionIdx(0); }}
            isLastLesson={lessonIdx + 1 >= LESSONS.length}
            stats={stats}
          />
        )}
      </main>
    </div>
  );
}

/* -------------------------------------------------------------------------- */

function AdaptationBanner({ rationales, active, evidence }: {
  rationales: ReturnType<typeof explainAdaptations>;
  active: boolean;
  evidence: string[];
}) {
  return (
    <section className={`lx__why${active ? "" : " is-idle"}`} aria-live="polite">
      <h4>
        {active ? "The page just changed" : "Page unchanged"}
        <span className="lx__why-sub">
          {active ? "here's why" : "nothing confident enough to act on"}
        </span>
      </h4>
      <ul>
        {rationales.map((r) => (
          <li key={r.id} data-suppression={r.suppression ? "true" : undefined}>
            <strong>{r.change}</strong>
            <span> — because {r.because}.</span>
          </li>
        ))}
      </ul>
      {active && evidence.length > 0 && (
        <p className="lx__why-evidence">Read from: {evidence.join(", ")}.</p>
      )}
    </section>
  );
}

function SensingCard({ videoRef, sensing, source, gate, scores, leading }: {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  sensing: "starting" | "on" | "off";
  source: AffectFrame["source"];
  gate: AffectFrame["gate"];
  scores: Record<Dimension, number>;
  leading: Dimension;
}) {
  return (
    <section className="lx__sense">
      <div className="lx__sense-head">
        <h4>How you're reading</h4>
        <span className={`lx__pill lx__pill--${source}`}>
          {source === "live" ? "live" : "demo data"}
        </span>
      </div>

      <div className="lx__cam" data-off={sensing === "off"}>
        <video ref={videoRef} muted playsInline />
        {sensing === "off" && <p>Camera off — running on demo data</p>}
      </div>

      <ul className="lx__dims">
        {DIMENSIONS.map((d) => (
          <li key={d} className={d === leading && gate === "apply" ? "is-leading" : ""}
              style={{ "--c": ACCENT[d] } as React.CSSProperties}>
            <span className="lx__dim-name">{d}</span>
            <span className="lx__dim-bar"><i style={{ width: `${scores[d] * 100}%` }} /></span>
            <span className="lx__dim-val">{Math.round(scores[d] * 100)}</span>
          </li>
        ))}
      </ul>

      <p className="lx__privacy">
        Frames are scored and discarded. No video is stored or sent anywhere but
        your own machine.
      </p>
    </section>
  );
}

function Quiz({
  lesson, qIdx, progress, showHint, onAnswer, onNext, onBackToReading,
  isLastLesson, stats,
}: {
  lesson: typeof LESSONS[number];
  qIdx: number;
  progress: Progress;
  showHint: boolean;
  onAnswer: (qid: string, choice: number) => void;
  onNext: () => void;
  onBackToReading: () => void;
  isLastLesson: boolean;
  stats: ReturnType<typeof lessonStats>;
}) {
  const q = lesson.questions[qIdx];
  const chosen = progress.answers[q.id];
  const answered = chosen !== undefined;
  const correct = chosen === q.correctIndex;

  return (
    <article className="lx__quiz">
      <div className="lx__section-head">
        <h3>Check understanding</h3>
        <span className="lx__counter">{qIdx + 1} / {lesson.questions.length}</span>
      </div>

      <p className="lx__prompt">{q.prompt}</p>
      {showHint && !answered && <p className="lx__tag lx__tag--simple">Hint: {q.hint}</p>}

      <ul className="lx__choices">
        {q.choices.map((c, i) => {
          const state = !answered ? "" : i === q.correctIndex ? "is-right"
            : i === chosen ? "is-wrong" : "is-dim";
          return (
            <li key={i}>
              <button
                className={`lx__choice ${state}`}
                disabled={answered}
                onClick={() => onAnswer(q.id, i)}
              >
                <span className="lx__choice-key">{String.fromCharCode(65 + i)}</span>
                {c}
              </button>
            </li>
          );
        })}
      </ul>

      {answered && (
        <div className={`lx__feedback ${correct ? "is-right" : "is-wrong"}`}>
          <strong>{correct ? "Correct." : "Not quite."}</strong> {q.explanation}
        </div>
      )}

      <div className="lx__actions">
        <button className="lx__btn lx__btn--ghost" onClick={onBackToReading}>
          Re-read lesson
        </button>
        <button className="lx__btn" disabled={!answered} onClick={onNext}>
          {qIdx + 1 < lesson.questions.length
            ? "Next question"
            : isLastLesson ? `Finish — ${stats.correct}/${stats.questionsTotal} correct`
              : "Next lesson"}
        </button>
      </div>
    </article>
  );
}
