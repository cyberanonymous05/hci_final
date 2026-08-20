// Course material for the adaptive learning site.
//
// Every section carries four registers of the same idea, because the four
// cognitive states the model estimates want different things and conflating them
// produces adaptations that miss:
//
//   body        the full treatment (default)
//   simplified  same length, plainer language  -> Confusion
//   summary     the one load-bearing idea      -> Frustration
//   extension   further material               -> Boredom
//
// A confused reader is not helped by less text, and a frustrated one is not
// helped by the same length re-worded; keeping these separate is what lets the
// rule engine respond to both at once without the two cancelling out.
//
// Subject matter is deliberately continuous with the study task
// (study/taskContent.ts, diffusion-limited aggregation): the same material can
// then be used for a live demonstration and for a measured condition without
// re-authoring it.

export interface Section {
  id: string;
  heading: string;
  body: string;
  simplified: string;
  summary: string;
  extension: string;
}

export interface Question {
  id: string;
  prompt: string;
  choices: string[];
  correctIndex: number;
  hint: string;
  /** shown after answering, whether right or wrong: a quiz that only marks you
   *  wrong teaches nothing the second time round */
  explanation: string;
}

export interface Lesson {
  id: string;
  title: string;
  blurb: string;
  minutes: number;
  sections: Section[];
  questions: Question[];
}

export const COURSE_TITLE = "Patterns from Randomness";
export const COURSE_BLURB =
  "How simple local rules and pure chance produce the structure we see in " +
  "frost, coastlines, epidemics and markets.";

export const LESSONS: Lesson[] = [
  {
    id: "dla",
    title: "Growth by Accident",
    blurb: "Why random walkers build branches instead of blobs.",
    minutes: 6,
    sections: [
      {
        id: "dla-1",
        heading: "How particles build fractal structures",
        body:
          "Diffusion-limited aggregation describes how particles moving through a fluid by " +
          "random Brownian motion cluster into intricate, branching structures. A seed particle " +
          "is fixed in place, and further particles are released one at a time. Each wanders " +
          "randomly until it touches the growing cluster, and then it sticks there for good. A " +
          "wandering particle is far more likely to hit the tips of existing branches than to " +
          "reach deep into the cluster's interior, so the resulting shape is fractal: sparse, " +
          "self-similar branches rather than a solid disk.",
        simplified:
          "Imagine dropping sticky specks into water one at a time. Each drifts about at random " +
          "until it bumps into the clump that has already formed, and then it stops there for " +
          "good. Specks bump into the outer edges long before they ever reach the middle, so the " +
          "clump grows outward in spindly arms rather than filling in as a solid lump.",
        summary:
          "Random particles stick where they first touch a cluster. Tips get touched first, so " +
          "the shape branches instead of filling in.",
        extension:
          "The fractal dimension of a 2D DLA cluster is about 1.71 — between a line (1) and a " +
          "filled plane (2). The same value turns up in frost on glass, mineral dendrites and " +
          "electrodeposition, which is strong evidence that the mechanism, not the material, " +
          "sets the shape.",
      },
      {
        id: "dla-2",
        heading: "Why the tips grow faster than the interior",
        body:
          "Tips grow faster because an approaching walker is more likely to hit a branch tip " +
          "first, rarely threading its way between branches into a concave gap. Once a tip gets " +
          "slightly ahead of its neighbours, it screens them from incoming particles, and that " +
          "screening makes its lead grow even more. This feedback loop produces branching " +
          "instead of smooth, compact growth.",
        simplified:
          "A branch that pokes out slightly is simply easier to hit. Every particle it catches " +
          "is one that never reaches the branches behind it, so it gets further ahead, and being " +
          "further ahead makes it easier to hit still. Small early leads turn into big ones.",
        summary:
          "A branch slightly ahead is easier to hit, which pushes it further ahead. That " +
          "feedback loop creates branches.",
        extension:
          "This screening belongs to the Laplacian growth family, which also covers viscous " +
          "fingering — a runny fluid injected into a thick one — and Lichtenberg figures burned " +
          "by electrical discharge. All three solve the same equation with the same instability.",
      },
      {
        id: "dla-3",
        heading: "Reading a mechanism off a shape",
        body:
          "The branching follows from the mechanism, not from any property of the particles, " +
          "so a measured fractal dimension becomes diagnostic. A deposit near 1.71 shows growth " +
          "was diffusion-limited: each arriving unit stuck where it first made contact. A " +
          "denser, more compact deposit means arrivals could rearrange after landing — a " +
          "different physical regime.",
        simplified:
          "Since the branching comes from how the thing grew and not from what it is made of, " +
          "measuring the shape tells you about the process. Wispy and open means particles stuck " +
          "on contact. Dense and compact means they could shuffle around after landing.",
        summary:
          "The shape encodes the process: measure the fractal dimension and you can infer how " +
          "the structure grew.",
        extension:
          "This is the logic behind reading dendrite structure in metallurgy to infer cooling " +
          "rate, and behind inferring nutrient conditions from bacterial colony morphology. The " +
          "shape is the record of the conditions.",
      },
    ],
    questions: [
      {
        id: "dla-q1",
        prompt: "Why does a DLA cluster branch instead of filling in solidly?",
        choices: [
          "Particles repel each other electrostatically",
          "Wandering particles hit outer tips before reaching the interior",
          "The seed particle emits particles outward",
          "Branches are more thermodynamically stable",
        ],
        correctIndex: 1,
        hint: "Think about what a particle drifting in from far away meets first.",
        explanation:
          "It is purely geometric. A tip sticks out into the space walkers arrive from, so it " +
          "intercepts them first — no force between particles is needed.",
      },
      {
        id: "dla-q2",
        prompt: "What makes a branch's early lead grow rather than even out?",
        choices: [
          "Particles accelerate near branch tips",
          "Interior regions dissolve over time",
          "A leading tip screens its neighbours, so it catches still more particles",
          "The cluster rotates as it grows",
        ],
        correctIndex: 2,
        hint: "What happens to the branches behind a tip that is catching everything?",
        explanation:
          "Positive feedback: catching more particles means shadowing your neighbours more, " +
          "which means catching more particles. Small differences amplify.",
      },
      {
        id: "dla-q3",
        prompt: "A deposit measures a fractal dimension near 1.71. What does that suggest?",
        choices: [
          "It grew by diffusion-limited aggregation",
          "It is made of a specific mineral",
          "It formed at high temperature",
          "It grew from the inside outward",
        ],
        correctIndex: 0,
        hint: "Does that number depend on what the material is?",
        explanation:
          "1.71 is the signature of the mechanism, not the material — it indicates arrivals " +
          "stuck on first contact.",
      },
    ],
  },
  {
    id: "automata",
    title: "Rules Without a Designer",
    blurb: "One line of cells, one tiny rule, unlimited complexity.",
    minutes: 6,
    sections: [
      {
        id: "ca-1",
        heading: "A row of cells that updates itself",
        body:
          "A one-dimensional cellular automaton is a row of cells, each black or white. At every " +
          "step each cell looks at itself and its two neighbours and consults a fixed lookup " +
          "table to decide its next colour. There are eight possible neighbourhoods and two " +
          "possible outcomes for each, giving 256 distinct rules. Nothing is random, nothing is " +
          "centrally coordinated, and the entire specification fits in eight bits.",
        simplified:
          "Picture a row of squares, each either black or white. On every tick, a square looks " +
          "at itself and the squares either side, then a small fixed table says what colour it " +
          "becomes. There are only 256 possible tables. No randomness and no coordinator — just " +
          "the table, applied everywhere at once.",
        summary:
          "A row of black-and-white cells, each updated from its two neighbours by a fixed " +
          "8-bit rule. 256 rules exist in total.",
        extension:
          "The numbering is Wolfram's: write the outcome bit for each of the eight " +
          "neighbourhoods in order and read the result as a binary number. Rule 30 is 00011110.",
      },
      {
        id: "ca-2",
        heading: "Rule 30 and deterministic randomness",
        body:
          "Most of the 256 rules settle into something dull — uniform colour, or a repeating " +
          "stripe. Rule 30 does not. Started from a single black cell it produces a pattern with " +
          "no discernible period, whose centre column passes standard statistical tests for " +
          "randomness. The rule is fully deterministic and trivially short, yet the output is " +
          "not compressible into anything briefer than running it.",
        simplified:
          "Nearly all of these rules do something boring: everything goes one colour, or a " +
          "stripe pattern repeats forever. Rule 30 is the exception. Start it from one black " +
          "square and it never settles or repeats, and the middle column looks statistically " +
          "random — even though the rule is fixed and tiny.",
        summary:
          "Rule 30 is deterministic and tiny, yet produces output that passes tests for " +
          "randomness and cannot be predicted except by running it.",
        extension:
          "Mathematica used Rule 30's centre column as a random number generator for years. " +
          "Wolfram has a standing prize for proving whether that column is eventually periodic; " +
          "it remains unclaimed.",
      },
      {
        id: "ca-3",
        heading: "Why this matters beyond the toy",
        body:
          "The lesson is that complicated behaviour does not require a complicated cause. Faced " +
          "with an intricate pattern the instinct is to look for an intricate mechanism, or a " +
          "designer, or an external source of noise. Rule 30 shows all three can be absent. This " +
          "reframes questions across biology and physics: an elaborate structure is not by " +
          "itself evidence of an elaborate process.",
        simplified:
          "The point is that complicated results do not need complicated causes. When we see an " +
          "intricate pattern we tend to hunt for an intricate mechanism, or someone who designed " +
          "it, or some outside source of randomness. Rule 30 has none of those and still " +
          "produces intricacy.",
        summary:
          "Complex behaviour does not imply a complex cause. Intricacy is not evidence of an " +
          "intricate mechanism.",
        extension:
          "Conus textile sea snail shells carry pigmentation patterns closely resembling Rule 30 " +
          "output, apparently produced by neighbouring pigment cells inhibiting each other — the " +
          "same local rule, implemented in tissue.",
      },
    ],
    questions: [
      {
        id: "ca-q1",
        prompt: "How many distinct elementary cellular automaton rules exist?",
        choices: ["8", "30", "256", "Unlimited"],
        correctIndex: 2,
        hint: "Eight neighbourhoods, each mapped to one of two outcomes.",
        explanation: "2 outcomes for each of 8 neighbourhoods gives 2^8 = 256 rules.",
      },
      {
        id: "ca-q2",
        prompt: "What is surprising about Rule 30's output?",
        choices: [
          "It requires a random seed to work",
          "It is deterministic yet statistically random and non-repeating",
          "It always settles into stripes",
          "It needs many neighbours per cell",
        ],
        correctIndex: 1,
        hint: "Consider how much information the rule itself contains.",
        explanation:
          "Eight bits of rule, one black starting cell, and output that passes randomness tests " +
          "and cannot be shortcut.",
      },
      {
        id: "ca-q3",
        prompt: "What broader claim does Rule 30 undercut?",
        choices: [
          "That complex patterns require complex causes",
          "That computers can simulate physics",
          "That randomness exists in nature",
          "That simple rules are easy to find",
        ],
        correctIndex: 0,
        hint: "What do we usually assume when we see something intricate?",
        explanation:
          "Intricacy is not evidence of an intricate mechanism — a tiny deterministic rule " +
          "suffices.",
      },
    ],
  },
  {
    id: "percolation",
    title: "The Moment Everything Connects",
    blurb: "Add one more link and the whole system changes state.",
    minutes: 7,
    sections: [
      {
        id: "pc-1",
        heading: "Connection as a threshold, not a slope",
        body:
          "Take a large grid and fill each square independently with probability p. At low p you " +
          "get scattered islands. As p rises the islands grow and merge, and at a sharp critical " +
          "value — about 0.5927 for site percolation on a square lattice — a cluster suddenly " +
          "spans the entire grid. The transition is not gradual: an arbitrarily small increase " +
          "in p across that point changes the system from disconnected to spanning.",
        simplified:
          "Fill squares on a big grid at random, each with the same chance p. When p is small " +
          "you get separate patches. Raise p and the patches merge, and at one particular value " +
          "— just under 0.6 — a single patch abruptly reaches right across the grid. It does not " +
          "creep up on you; it flips.",
        summary:
          "Fill grid squares at random and connectivity appears abruptly at a critical density " +
          "(~0.5927), not gradually.",
        extension:
          "The threshold depends on the lattice: 0.5927 for a square lattice, exactly 1/2 for " +
          "triangular site percolation. The critical *exponents* governing behaviour near the " +
          "threshold are identical across all of them — a universality that is the subject's " +
          "central result.",
      },
      {
        id: "pc-2",
        heading: "What happens exactly at the threshold",
        body:
          "At the critical point the spanning cluster is a fractal, and quantities that were " +
          "finite on either side diverge. Cluster sizes follow a power law with no characteristic " +
          "scale, so there is no typical cluster to speak of. The correlation length — the " +
          "distance over which one square's state tells you anything about another's — becomes " +
          "infinite, which is why the system can respond as a whole to a purely local change.",
        simplified:
          "Right at the tipping point the connected cluster is fractal, and things that were " +
          "well behaved on either side blow up. There is no typical cluster size any more — you " +
          "find clusters at every scale. And distant squares stop being independent, which is " +
          "how a local change ends up mattering everywhere.",
        summary:
          "At the critical point there is no typical scale: clusters follow a power law and " +
          "distant regions become correlated.",
        extension:
          "This is why percolation is a workhorse model for forest fires, disease spread and " +
          "conductivity in composites. The vaccination threshold for herd immunity is the same " +
          "calculation on a contact network.",
      },
      {
        id: "pc-3",
        heading: "Universality",
        body:
          "The most consequential result is that systems with nothing physically in common " +
          "share critical exponents. Fluid through porous rock, a magnet losing magnetisation, " +
          "and an epidemic on a contact network are described near their thresholds by the same " +
          "numbers. What determines those numbers is not the constituents but the dimensionality " +
          "and symmetry of the system — which is what makes results transferable between fields.",
        simplified:
          "The big result is that systems with nothing in common behave identically near their " +
          "tipping points. Water through rock, a magnet warming past its critical temperature, " +
          "a disease moving through a population — same numbers. What matters is the " +
          "dimensionality and symmetry, not what the system is made of.",
        summary:
          "Near their thresholds, physically unrelated systems share the same critical " +
          "exponents, set by dimension and symmetry rather than material.",
        extension:
          "Universality is why a result proved for a lattice model can be applied to a real " +
          "epidemic. It is also why the renormalisation group — the machinery explaining why " +
          "universality holds — earned Kenneth Wilson the 1982 Nobel Prize in Physics.",
      },
    ],
    questions: [
      {
        id: "pc-q1",
        prompt: "How does connectivity appear as fill density rises?",
        choices: [
          "Smoothly and in proportion to density",
          "Abruptly, at a sharp critical threshold",
          "Only when every square is filled",
          "It depends on where you start filling",
        ],
        correctIndex: 1,
        hint: "Is this a slope or a step?",
        explanation:
          "It is a phase transition: below the threshold no spanning cluster, above it one " +
          "appears, with the change concentrated at a single critical density.",
      },
      {
        id: "pc-q2",
        prompt: "What is true of cluster sizes exactly at the critical point?",
        choices: [
          "They are all roughly equal",
          "They follow a power law with no typical scale",
          "They are normally distributed",
          "Only one cluster exists",
        ],
        correctIndex: 1,
        hint: "Is there a 'typical' cluster to point at?",
        explanation:
          "Scale-free: clusters occur at every size, so no characteristic scale exists to " +
          "summarise them.",
      },
      {
        id: "pc-q3",
        prompt: "What does universality claim?",
        choices: [
          "All systems have the same threshold value",
          "Physically unrelated systems share critical exponents near their thresholds",
          "Percolation applies only to liquids",
          "Every material behaves identically",
        ],
        correctIndex: 1,
        hint: "The thresholds differ; something else is shared.",
        explanation:
          "Thresholds are lattice-specific, but the exponents governing behaviour near them are " +
          "shared, set by dimension and symmetry.",
      },
    ],
  },
];
