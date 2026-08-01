"""Architecture diagram + per-layer flowcharts for the HCI assignment doc.

Fixes over the first version:
  * AR is no longer listed as an "interface axis" -- it is a separate presentation
    surface. It appeared twice before (once as an axis, once in the dashboard box).
  * The SHAP explainer now branches off Stage 2 (the classifiers it actually
    explains), not off the decision engine's interface axes.
  * The explanation panel is fed only by SHAP; the dashboard/AR surfaces are fed
    only by the decision engine. No cross-wiring.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BLUE, ORANGE, GREEN, PURPLE, RED, GREY = (
    "#cfe2f3", "#fce5cd", "#d9ead3", "#d9d2e9", "#f4cccc", "#efefef")


def box(ax, x, y, w, h, text, fc, fs=9.5, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
        boxstyle="round,pad=0.06,rounding_size=0.12",
        linewidth=1.5, edgecolor="#333333", facecolor=fc))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal", color="#1a1a1a")


def diamond(ax, cx, cy, w, h, text, fc, fs=8.5):
    ax.add_patch(plt.Polygon(
        [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)],
        closed=True, linewidth=1.5, edgecolor="#333333", facecolor=fc))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
            fontweight="bold", color="#1a1a1a")


def arrow(ax, x1, y1, x2, y2, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
        mutation_scale=15, linewidth=1.6, color="#333333", linestyle=ls))


def seg(ax, x1, y1, x2, y2, ls="-"):
    """Plain connector segment, no arrowhead -- used to build orthogonal routes."""
    ax.plot([x1, x2], [y1, y2], color="#333333", linewidth=1.6,
            linestyle=ls, solid_capstyle="projecting")


def label(ax, x, y, t, fs=7.5, style="normal"):
    ax.text(x, y, t, ha="center", fontsize=fs, color="#555", style=style)


def note(ax, x, y, t, fs=8.5):
    """Footnote about the whole figure -- deliberately unboxed so it is not
    mistaken for a disconnected flow node."""
    ax.text(x, y, t, ha="center", fontsize=fs, style="italic", color="#555")


def newfig(w, h, xmax, ymax):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    plt.tight_layout()
    fig.savefig(name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


# ============================================================
# Figure 1 -- overall architecture (corrected wiring)
# ============================================================
fig, ax = newfig(12, 8, 15, 10)
ax.text(7.5, 9.55, "SYSTEM ARCHITECTURE", ha="center", fontsize=15, fontweight="bold")
ax.text(7.5, 9.05, "Explainable Multimodal Affect-Adaptive Interface",
        ha="center", fontsize=11)

for x, lbl in [(1.7, "STAGE 1: SENSING"), (5.2, "STAGE 2: ESTIMATION"),
               (9.0, "STAGE 3: ADAPTATION"), (12.9, "STAGE 4: INTERFACE")]:
    ax.text(x, 8.35, lbl, ha="center", fontsize=8.5, fontweight="bold", color="#555")

# --- Stage 1
box(ax, 0.35, 6.9, 2.7, 0.95, "Consumer\nRGB Webcam", BLUE)
box(ax, 0.35, 4.9, 2.7, 1.35,
    "MediaPipe\nFace Landmarker\n52 blendshapes + 5 derived\n= 57-dim vector", BLUE, fs=8)
arrow(ax, 1.7, 6.9, 1.7, 6.25)
label(ax, 2.4, 6.55, "video frames")

# --- Stage 2
for y, name in [(7.05, "Engagement"), (6.05, "Boredom"),
                (5.05, "Confusion"), (4.05, "Frustration")]:
    box(ax, 3.85, y, 2.7, 0.8, f"{name} classifier", ORANGE, fs=8.5)
for yc in [7.45, 6.45, 5.45, 4.45]:
    arrow(ax, 3.05, 5.55, 3.85, yc)

# --- Stage 3
box(ax, 7.4, 5.45, 2.6, 1.5, "Deterministic\nRule-Based\nDecision Engine", GREEN, fs=9)
for yc in [7.45, 6.45, 5.45, 4.45]:
    arrow(ax, 6.55, yc, 7.4, 6.2)
label(ax, 7.35, 7.35, "4 probabilities", fs=7.5)

box(ax, 7.4, 3.35, 2.6, 1.5,
    "Interface Axes\ndensity | pace |\nsalience | hints", GREEN, fs=8.5)
arrow(ax, 8.7, 5.45, 8.7, 4.85)

# --- SHAP branches off Stage 2 (the models it explains), NOT off the axes
box(ax, 3.7, 1.5, 3.0, 1.1, "SHAP TreeExplainer\n(per-instance)", RED, fs=9)
ax.plot([5.2, 5.2], [4.05, 2.75], color="#333333", linewidth=1.6, linestyle="--")
arrow(ax, 5.2, 2.9, 5.2, 2.6, ls="--")
label(ax, 6.5, 3.35, "leading model +\nfeature vector", fs=7)
label(ax, 2.1, 3.3, "4 independent\ncalibrated LightGBM\nmodels  ->  P(high)", fs=7.5)

# --- Stage 4
box(ax, 11.4, 6.4, 3.2, 1.3, "Adaptive React\nDashboard (2D)", PURPLE, fs=9.5)
box(ax, 11.4, 4.6, 3.2, 1.3, "AR Overlay\n(WebXR / 2D fallback)", PURPLE, fs=9)
box(ax, 11.4, 1.5, 3.2, 1.1, "Explanation\nPanel", PURPLE, fs=9.5)

arrow(ax, 10.0, 6.4, 11.4, 7.0)           # engine -> dashboard
arrow(ax, 10.0, 5.9, 11.4, 5.2)           # engine -> AR overlay
label(ax, 10.7, 6.1, "leading state\n+ confidence gate", fs=6.5)
arrow(ax, 6.7, 2.05, 11.4, 2.05)          # SHAP -> explanation panel only
label(ax, 9.05, 2.25, "top-k attributions", fs=7.5)

label(ax, 13.0, 3.95, "FastAPI + WebSocket\n(streamed to client)", fs=7.5, style="italic")
save(fig, "hci_architecture_diagram.png")


# ============================================================
# Figure 2 -- decision engine flowchart
# ============================================================
fig, ax = newfig(8.5, 10, 10, 12)
ax.text(5, 11.5, "DETERMINISTIC RULE-BASED DECISION ENGINE",
        ha="center", fontsize=12.5, fontweight="bold")
ax.text(5, 11.05, "(Stage 3 internals)", ha="center", fontsize=10, style="italic")

box(ax, 2.6, 9.9, 4.8, 0.8,
    "Input: P(high) for Engagement,\nBoredom, Confusion, Frustration", BLUE, fs=9)
diamond(ax, 5, 8.75, 5.6, 1.3, "max P(high) >= confidence\nthreshold ?", GREY, fs=8.5)
arrow(ax, 5, 9.9, 5, 9.42)

# --- No branch: out of the left vertex, jog left, then straight down
box(ax, 0.4, 7.0, 2.6, 0.8, "leading state =\n'unknown'", RED, fs=9)
seg(ax, 2.2, 8.75, 1.7, 8.75)
arrow(ax, 1.7, 8.75, 1.7, 7.8)
label(ax, 1.95, 8.92, "No", fs=8.5)

# --- Yes branch: mirror of the above out of the right vertex
box(ax, 7.0, 7.0, 2.6, 0.8, "leading state =\nargmax dimension", GREEN, fs=9)
seg(ax, 7.8, 8.75, 8.3, 8.75)
arrow(ax, 8.3, 8.75, 8.3, 7.8)
label(ax, 8.05, 8.92, "Yes", fs=8.5)

# --- both branches merge onto one bus, then a single entry into hysteresis
box(ax, 2.2, 5.5, 5.6, 0.9,
    "Hysteresis (min-dwell timer)\nstate must hold before it takes effect", GREEN, fs=8.5)
seg(ax, 1.7, 7.0, 1.7, 6.75)
seg(ax, 8.3, 7.0, 8.3, 6.75)
seg(ax, 1.7, 6.75, 8.3, 6.75)
arrow(ax, 5, 6.75, 5, 6.4)
seg(ax, 7.85, 5.95, 8.65, 5.95, ls=":")   # leader to the side annotation
label(ax, 9.2, 5.95, "prevents\nflicker", fs=7.5, style="italic")

box(ax, 1.4, 3.6, 7.2, 1.3,
    "Independent axis modulation (all applied together)\n"
    "Boredom -> content density   |   Frustration -> interaction pace\n"
    "Confusion -> scaffolding / hints   |   inverse Engagement -> salience", GREEN, fs=8)
arrow(ax, 5, 5.5, 5, 4.9)

# --- single output splits onto one bus, then down into both surfaces
box(ax, 0.4, 1.7, 4.0, 1.0, "2D dashboard config\n(all four axes)", PURPLE, fs=8.5)
box(ax, 5.6, 1.7, 4.0, 1.0, "AR overlay request\n(single leading state)", PURPLE, fs=8.5)
seg(ax, 5, 3.6, 5, 3.15)
seg(ax, 2.4, 3.15, 7.6, 3.15)
arrow(ax, 2.4, 3.15, 2.4, 2.7)
arrow(ax, 7.6, 3.15, 7.6, 2.7)

note(ax, 5, 0.85, "Note: the engine is deterministic — the same input produces\n"
                  "bit-identical output (verified by the test suite).")
save(fig, "hci_flow_decision_engine.png")


# ============================================================
# Figure 3 -- interface axes flowchart
# ============================================================
fig, ax = newfig(9.5, 8, 12, 10)
ax.text(6, 9.5, "INTERFACE ADAPTATION AXES", ha="center", fontsize=12.5, fontweight="bold")
ax.text(6, 9.05, "Four largely-orthogonal axes, modulated simultaneously",
        ha="center", fontsize=9.5, style="italic")

rows = [
    ("Boredom high", "Content density", "more items / richer content\nto re-engage the user"),
    ("Frustration high", "Interaction pace", "slow pace, reduce steps,\nremove time pressure"),
    ("Confusion high", "Scaffolding & hints", "surface contextual hints,\nadd guidance panels"),
    ("Engagement low", "Visual salience", "raise salience of cues;\nlower it when engaged"),
]
label(ax, 1.6, 8.62, "estimated dimension", fs=8)
label(ax, 5.2, 8.62, "axis modulated", fs=8)
label(ax, 9.6, 8.62, "resulting interface behaviour", fs=8)

y = 7.35
for driver, axis, effect in rows:
    box(ax, 0.25, y, 2.7, 1.05, driver, BLUE, fs=9)
    box(ax, 3.65, y, 3.1, 1.05, axis, GREEN, fs=9.5)
    box(ax, 7.45, y, 4.3, 1.05, effect, ORANGE, fs=8)
    arrow(ax, 2.95, y + 0.52, 3.65, y + 0.52)
    arrow(ax, 6.75, y + 0.52, 7.45, y + 0.52)
    y -= 1.55

note(ax, 6, 0.85, "Note: AR presentation is a separate surface (Figure 5), not an interface axis;\n"
                  "it consumes only the single leading state.")
save(fig, "hci_flow_interface_axes.png")


# ============================================================
# Figure 4 -- SHAP explainer flowchart
# ============================================================
fig, ax = newfig(8, 9, 10, 11)
ax.text(5, 10.5, "SHAP EXPLAINER", ha="center", fontsize=12.5, fontweight="bold")
ax.text(5, 10.05, "Per-decision, instance-level attribution", ha="center",
        fontsize=9.5, style="italic")

box(ax, 2.3, 8.9, 5.4, 0.85,
    "Inputs: 57-dim feature vector +\nleading dimension's LightGBM model", BLUE, fs=8.5)
box(ax, 2.3, 7.35, 5.4, 0.85,
    "SHAP TreeExplainer\n(exact attribution for tree ensembles)", RED, fs=8.5)
arrow(ax, 5, 8.9, 5, 8.2)

box(ax, 2.3, 5.8, 5.4, 0.85,
    "Signed contribution per feature\n(all 57 features)", RED, fs=8.5)
arrow(ax, 5, 7.35, 5, 6.65)

box(ax, 2.3, 4.25, 5.4, 0.85, "Select top-k by |contribution|", GREEN, fs=9)
arrow(ax, 5, 5.8, 5, 5.1)

box(ax, 1.6, 2.6, 6.8, 1.1,
    "Map blendshape names to plain language\nbrowDownLeft -> \"eyebrow lowered\"", GREEN, fs=8.5)
arrow(ax, 5, 4.25, 5, 3.7)

box(ax, 0.6, 0.9, 8.8, 1.1,
    "Explanation Panel\n\"adapted for Confusion (78% confidence)\n"
    "- based on: eyebrow lowered, mouth corner down\"", PURPLE, fs=8.5)
arrow(ax, 5, 2.6, 5, 2.0)

label(ax, 8.75, 6.2, "~3.4 ms\nmean", fs=8, style="italic")
label(ax, 5, 0.35, "Attribution, not causation: describes the model's prediction,\n"
                   "not the user's actual mental state.", fs=8, style="italic")
save(fig, "hci_flow_shap.png")


# ============================================================
# Figure 5 -- AR presentation layer flowchart
# ============================================================
fig, ax = newfig(9, 8.5, 11, 10.5)
ax.text(5.5, 10.0, "AR PRESENTATION LAYER", ha="center", fontsize=12.5, fontweight="bold")
ax.text(5.5, 9.55, "Spatial placement driven by the single leading state",
        ha="center", fontsize=9.5, style="italic")

box(ax, 3.0, 8.4, 5.0, 0.8, "Leading state (or 'unknown')", BLUE, fs=9)
box(ax, 2.6, 6.9, 5.8, 0.9,
    "AR rule table (arRules.json)\nanchor | depth | angular size | offset\n| panels | opacity | damping", ORANGE, fs=8)
arrow(ax, 5.5, 8.4, 5.5, 7.8)

box(ax, 2.2, 5.3, 6.6, 1.0,
    "Comfort envelope: absolute clamp\ndepth 0.5-3.0 m,  size 1.2-18 deg", GREEN, fs=8.5)
arrow(ax, 5.5, 6.9, 5.5, 6.3)

box(ax, 1.9, 3.7, 7.2, 1.0,
    "Slew limit (per frame)\ndepth <= 0.015 m,  lateral <= 0.9 deg,  opacity <= 0.04", GREEN, fs=8)
arrow(ax, 5.5, 5.3, 5.5, 4.7)
seg(ax, 9.15, 4.2, 9.55, 4.2, ls=":")   # leader to the side annotation
label(ax, 10.15, 4.2, "clamp order:\nabsolute\nbefore slew", fs=7.5, style="italic")

box(ax, 0.5, 1.9, 4.4, 1.0, "immersive-ar\n(WebXR headset / phone)", PURPLE, fs=8.5)
box(ax, 6.1, 1.9, 4.4, 1.0, "fallback-2d\n(projected view, no AR device)", PURPLE, fs=8.5)
seg(ax, 5.5, 3.7, 5.5, 3.3)
seg(ax, 2.7, 3.3, 8.3, 3.3)
arrow(ax, 2.7, 3.3, 2.7, 2.9)
arrow(ax, 8.3, 3.3, 8.3, 2.9)
label(ax, 6.6, 3.42, "capability probe", fs=7.5)

note(ax, 5.5, 0.9, "Note: every clamp applied is counted in a ClampReport rather than being\n"
                   "silently swallowed, so persistent clamping is visible as a defect.")
save(fig, "hci_flow_ar_layer.png")
