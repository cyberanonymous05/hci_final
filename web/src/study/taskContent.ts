// Shared reading-comprehension task used by all three study conditions, so the
// content itself is held constant across arms and only the interface adapts.
// Matches DAiSEE's own e-learning framing (the task genre the underlying model
// was trained on affect signal from).

export interface Question {
  id: string;
  prompt: string;
  choices: string[];
  correctIndex: number;
  /** shown only in adaptive conditions when scaffolding is high */
  hint: string;
}

export interface TaskSection {
  id: string;
  heading: string;
  body: string;
  /** a shorter version substituted when scaffolding is high, per Confusion */
  simplifiedBody?: string;
  /** extra material shown when density is high, per Boredom */
  extension?: string;
  /** the single load-bearing sentence, substituted when condense is high, per
   *  Frustration. Distinct from simplifiedBody: that one re-words the whole
   *  passage in plainer language for a *confused* reader and is barely shorter,
   *  whereas this drops everything a *frustrated* reader does not need to answer
   *  the questions. Confusion and Frustration want different things. */
  summary?: string;
}

export const TASK_ID = "diffusion-limited-aggregation";

export const SECTIONS: TaskSection[] = [
  {
    id: "s1",
    heading: "How particles build fractal structures",
    body:
      "Diffusion-limited aggregation (DLA) describes how particles moving through a fluid by " +
      "random Brownian motion can cluster together to form intricate, branching structures. A " +
      "seed particle is fixed in place. Additional particles are released one at a time and " +
      "wander randomly until they touch the growing cluster, at which point they stick " +
      "permanently. Because particles are more likely to encounter — and stick to — the tips of " +
      "existing branches than to reach deep into the cluster's interior, the resulting shape is " +
      "fractal: sparse, self-similar branches rather than a solid disk.",
    simplifiedBody:
      "DLA is simple: particles wander randomly, and stick wherever they first touch the " +
      "growing cluster. Tips of branches get hit first, so branches grow outward instead of the " +
      "shape filling in solidly.",
    extension:
      "The fractal dimension of a 2D DLA cluster is approximately 1.71 — between a line (1) and " +
      "a filled plane (2) — a signature quantity that shows up in frost patterns, mineral " +
      "deposits, and electrodeposition as well as the idealized particle model.",
    summary:
      "Randomly wandering particles stick where they first touch a growing cluster. Tips are hit " +
      "first, so the result branches instead of filling in.",
  },
  {
    id: "s2",
    heading: "Why the tips grow faster than the interior",
    body:
      "This 'tip-preferred growth' happens because a random walker approaching the cluster from " +
      "far away is statistically far more likely to first contact a protruding branch tip than " +
      "to thread its way between existing branches into a concave region. Once a tip gets " +
      "slightly ahead of its neighbors, it screens them from incoming particles even more " +
      "effectively, so the lead grows — a positive feedback loop that produces the characteristic " +
      "branching, rather than smooth, compact growth.",
    simplifiedBody:
      "A branch that gets slightly ahead is easier for wandering particles to hit first. That " +
      "makes it grow even further ahead — a snowball effect that creates branches instead of a " +
      "solid blob.",
    extension:
      "This screening effect is mathematically related to the Laplacian growth family of models, " +
      "which also describes viscous fingering (when a low-viscosity fluid is injected into a " +
      "higher-viscosity one) and some patterns of electric discharge (Lichtenberg figures).",
    summary:
      "A branch slightly ahead of its neighbours is easier to hit, which pushes it further ahead. " +
      "That feedback loop is what creates branches.",
  },
];

export const QUESTIONS: Question[] = [
  {
    id: "q1",
    prompt: "In DLA, where do new particles preferentially stick to the cluster?",
    choices: ["Deep in the interior", "At branch tips", "Uniformly across the whole surface", "Only at the seed particle"],
    correctIndex: 1,
    hint: "Re-read the part about which regions a random walker reaches first.",
  },
  {
    id: "q2",
    prompt: "Why does a branch that gets slightly ahead keep growing further ahead?",
    choices: [
      "It has a stronger physical attraction",
      "It screens its neighbors from incoming particles",
      "The simulation slows down nearby branches",
      "It is closer to the seed particle",
    ],
    correctIndex: 1,
    hint: "This is described as a feedback loop — what causes it to reinforce itself?",
  },
  {
    id: "q3",
    prompt: "The resulting DLA cluster shape is best described as:",
    choices: ["A solid filled disk", "A perfect circle", "A sparse, self-similar branching (fractal) structure", "A straight line"],
    correctIndex: 2,
    hint: "Look at how the passage contrasts the result with a 'solid disk'.",
  },
];
