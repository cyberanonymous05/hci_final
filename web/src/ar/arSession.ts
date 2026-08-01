/**
 * WebXR session lifecycle for the AR layer.
 *
 * Sits on the same WebSocket the 2D dashboard uses — AR is a fourth presentation
 * surface over the existing affect pipeline, not a parallel stack. It consumes
 * `AffectMsg` from `../ws` and reuses `Hysteresis` from `../ruleEngine` so state
 * settling behaves identically across surfaces.
 *
 * The fallback path is not a nicety: `immersive-ar` is absent on desktop browsers, so
 * the demo has to degrade to a projected 2D view or it can't be shown or screenshotted
 * for the paper.
 */

import { Hysteresis } from "../ruleEngine";
import type { AffectMsg } from "../ws";
import { ARController, normalizeState, type ARPresentation } from "./arRuleEngine";
import { FrameTimer, AnchorStability } from "./arMetrics";

export type ARMode = "immersive-ar" | "fallback-2d";

export interface ARCapability {
  mode: ARMode;
  /** why the fallback was chosen — recorded so the methods section can state it */
  reason: string;
}

/** Minimal structural type so this file doesn't require @types/webxr. */
interface XRLike {
  isSessionSupported(mode: string): Promise<boolean>;
}

/**
 * Probes for immersive AR without throwing on browsers lacking `navigator.xr`.
 * Split out from the session so it is testable without a headset.
 */
export async function detectCapability(
  nav: { xr?: XRLike } = navigator as unknown as { xr?: XRLike },
): Promise<ARCapability> {
  if (!nav || !nav.xr) {
    return { mode: "fallback-2d", reason: "navigator.xr unavailable" };
  }
  try {
    const supported = await nav.xr.isSessionSupported("immersive-ar");
    return supported
      ? { mode: "immersive-ar", reason: "immersive-ar supported" }
      : { mode: "fallback-2d", reason: "immersive-ar not supported by this device" };
  } catch (e) {
    return { mode: "fallback-2d", reason: `capability probe threw: ${String(e)}` };
  }
}

export interface ARRuntimeOptions {
  /** target refresh in Hz; sets the frame budget used by the timer */
  targetHz?: number;
  /** minimum ms a state must hold before it drives a spatial change */
  minDwellMs?: number;
  /** when false the controller is bypassed — the baseline arm for overhead measurement */
  controllerEnabled?: boolean;
  /** ignore model output below this confidence, mirroring EAGER's gate */
  minConfidence?: number;
}

/**
 * Drives the AR layer frame by frame.
 *
 * Deliberately owns neither the render loop nor the DOM: it takes an affect message and
 * a timestamp and returns what to draw. That keeps it unit-testable without a headset,
 * and keeps measured overhead attributable to the controller rather than to rendering.
 */
export class ARRuntime {
  readonly controller: ARController;
  readonly frameTimer: FrameTimer;
  readonly stability: AnchorStability;
  readonly controllerEnabled: boolean;
  private hyst: Hysteresis;
  private minConfidence: number;
  private lastState = "unknown";
  private heldState = "unknown";
  private gatedFrames = 0;

  constructor(opts: ARRuntimeOptions = {}) {
    const hz = opts.targetHz ?? 90;
    this.controller = new ARController("unknown");
    this.frameTimer = new FrameTimer(1000 / hz);
    this.stability = new AnchorStability();
    // Same hysteresis implementation the 2D dashboard uses — imported, not copied, so
    // the two surfaces cannot drift apart.
    this.hyst = new Hysteresis(opts.minDwellMs ?? 600);
    this.controllerEnabled = opts.controllerEnabled ?? true;
    this.minConfidence = opts.minConfidence ?? 0;
  }

  /**
   * One frame driven by a live message off the WebSocket.
   *
   * Low-confidence messages do not move the content. In 2D a wrong adaptation is a
   * mis-styled panel; in AR it physically relocates something in the user's field of
   * view, so the confidence gate matters more here.
   */
  frameFromMsg(msg: AffectMsg | null, timestampMs: number): ARPresentation {
    if (msg && msg.confidence >= this.minConfidence) {
      this.lastState = normalizeState(msg.state);
    } else if (msg) {
      this.gatedFrames += 1;
    }
    return this.frame(this.lastState, timestampMs);
  }

  /** One frame from an already-extracted state. Used by tests and offline replay. */
  frame(state: string, timestampMs: number): ARPresentation {
    this.frameTimer.tick(timestampMs);
    const settled = this.hyst.update(normalizeState(state), timestampMs);
    this.heldState = settled;
    if (!this.controllerEnabled) {
      // Baseline arm: no comfort envelope. Used only to measure what the controller
      // costs and what it prevents — never shipped to a user.
      return this.controller.presentation;
    }
    return this.controller.step(settled).presentation;
  }

  /** The settled state currently driving the presentation (read-only, no side effects). */
  get currentState(): string {
    return this.heldState;
  }

  report() {
    return {
      timing: this.frameTimer.summary(),
      stability: this.stability.summary(),
      comfortViolationRate: this.controller.comfortViolationRate,
      clampCounts: { ...this.controller.clampCounts },
      frames: this.controller.frameCount,
      gatedFrames: this.gatedFrames,
    };
  }
}
