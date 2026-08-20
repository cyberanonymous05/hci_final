// The showcase's background: a diffusion-limited aggregation cluster that grows
// in response to the live affect estimate.
//
// DLA is the subject of the reading task the study itself uses
// (study/taskContent.ts), so the ambient visual is the thing being read about
// rather than generic decoration -- and it is a genuinely apt picture of the
// system: a structure whose shape is decided by many small stochastic events.
//
// Canvas 2D on a fixed lattice, no WebGL and no 3D dependency. The cluster is a
// few thousand points; a library to draw them would be more bytes than the whole
// rest of the bundle.

export interface FieldParams {
  /** growth rate, from Engagement */
  vigour: number;
  /** hue rotation, from the leading dimension */
  hue: number;
  /** branch wander, from Confusion -- higher means less directed growth */
  wander: number;
  /** 0..1, from Frustration: pulls new growth back toward the seed, visibly
   *  tightening the structure rather than letting it sprawl */
  contraction: number;
}

export class DlaField {
  private occupied: Uint8Array;
  private readonly cell: number;
  private readonly cols: number;
  private readonly rows: number;
  private points: { x: number; y: number; age: number }[] = [];
  private tick = 0;

  constructor(cell = 4, width = 0, height = 0) {
    this.cell = cell;
    this.cols = Math.max(1, Math.ceil(width / cell));
    this.rows = Math.max(1, Math.ceil(height / cell));
    this.occupied = new Uint8Array(this.cols * this.rows);
    this.seed();
  }

  private seed() {
    const cx = (this.cols / 2) | 0;
    const cy = (this.rows / 2) | 0;
    this.set(cx, cy);
  }

  private idx(x: number, y: number) {
    return y * this.cols + x;
  }

  private set(x: number, y: number) {
    if (x < 0 || y < 0 || x >= this.cols || y >= this.rows) return;
    if (this.occupied[this.idx(x, y)]) return;
    this.occupied[this.idx(x, y)] = 1;
    this.points.push({ x, y, age: 0 });
  }

  private isOccupied(x: number, y: number) {
    if (x < 0 || y < 0 || x >= this.cols || y >= this.rows) return false;
    return this.occupied[this.idx(x, y)] === 1;
  }

  private touchesCluster(x: number, y: number) {
    return (
      this.isOccupied(x + 1, y) || this.isOccupied(x - 1, y) ||
      this.isOccupied(x, y + 1) || this.isOccupied(x, y - 1)
    );
  }

  /** Release a few walkers and let them stick. Walkers start on a circle just
   *  outside the current cluster radius rather than at the canvas edge: from the
   *  edge, almost every walk is wasted crossing empty space, and the visible
   *  growth rate collapses as the canvas grows. */
  grow(p: FieldParams, budget = 90) {
    this.tick++;
    const cx = (this.cols / 2) | 0;
    const cy = (this.rows / 2) | 0;
    const radius = Math.min(
      Math.max(8, Math.sqrt(this.points.length) * 1.9),
      Math.min(this.cols, this.rows) / 2 - 2,
    );
    const attempts = Math.round(budget * (0.35 + 0.65 * clamp01(p.vigour)));

    for (let i = 0; i < attempts; i++) {
      const a = Math.random() * Math.PI * 2;
      let x = Math.round(cx + Math.cos(a) * radius);
      let y = Math.round(cy + Math.sin(a) * radius);

      for (let step = 0; step < 220; step++) {
        if (this.touchesCluster(x, y)) {
          this.set(x, y);
          break;
        }
        // Bias toward the seed keeps the walker from escaping; Frustration
        // strengthens it, so the cluster visibly draws inward.
        const inward = 0.18 + 0.5 * clamp01(p.contraction);
        const wander = 0.5 + clamp01(p.wander);
        const dx = (Math.random() - 0.5) * 2 * wander + (cx - x) * 0.02 * inward;
        const dy = (Math.random() - 0.5) * 2 * wander + (cy - y) * 0.02 * inward;
        x += Math.sign(dx) * (Math.abs(dx) > 0.35 ? 1 : 0);
        y += Math.sign(dy) * (Math.abs(dy) > 0.35 ? 1 : 0);

        if (x < 0 || y < 0 || x >= this.cols || y >= this.rows) break;
      }
    }
    for (const pt of this.points) pt.age++;
  }

  draw(ctx: CanvasRenderingContext2D, p: FieldParams) {
    const { cell } = this;
    ctx.clearRect(0, 0, this.cols * cell, this.rows * cell);
    for (const pt of this.points) {
      // Newer growth is brighter, so the eye follows where the structure is
      // actively changing -- which is where the affect signal is being applied.
      const fresh = Math.max(0, 1 - pt.age / 260);
      const light = 26 + fresh * 46;
      const alpha = 0.20 + fresh * 0.7;
      ctx.fillStyle = `hsla(${p.hue + fresh * 40}, 82%, ${light}%, ${alpha})`;
      ctx.fillRect(pt.x * cell, pt.y * cell, cell - 1, cell - 1);
    }
  }

  get size() {
    return this.points.length;
  }
}

function clamp01(x: number) {
  return Math.min(1, Math.max(0, Number.isFinite(x) ? x : 0));
}
