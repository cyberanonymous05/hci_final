# -*- coding: utf-8 -*-
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

FONT = "Times New Roman"
doc = Document()

normal = doc.styles["Normal"]
normal.font.name = FONT
normal.font.size = Pt(12)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
pf = normal.paragraph_format
pf.line_spacing = 1.5
pf.space_after = Pt(10)


def set_font(run, size=12, bold=False, italic=False, underline=False):
    run.font.name = FONT
    r = run._element
    r.rPr.rFonts.set(qn("w:ascii"), FONT)
    r.rPr.rFonts.set(qn("w:hAnsi"), FONT)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.underline = underline


def heading(text, size=13):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(8)
    set_font(p.add_run(text), size=size, bold=True)
    return p


def sub_underline(text):
    p = doc.add_paragraph()
    set_font(p.add_run(text), size=12, bold=True, underline=True)
    return p


def body(text, justify=True):
    p = doc.add_paragraph()
    if justify:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    set_font(p.add_run(text), size=12)
    return p


def bullet(text):
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    set_font(p.add_run(text), size=12)
    return p


def bullet_lead(lead, rest):
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    set_font(p.add_run(lead), size=12, bold=True)
    set_font(p.add_run(rest), size=12)
    return p


def numbered(text):
    p = doc.add_paragraph(style="List Number")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    set_font(p.add_run(text), size=12)
    return p


def add_hyperlink(paragraph, url, text, size=12):
    """Append a real clickable w:hyperlink run to `paragraph`."""
    r_id = paragraph.part.relate_to(
        url,
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), r_id)

    run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    fonts = OxmlElement("w:rFonts")
    fonts.set(qn("w:ascii"), FONT)
    fonts.set(qn("w:hAnsi"), FONT)
    rPr.append(fonts)
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(int(size * 2)))
    rPr.append(sz)
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    rPr.append(color)
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rPr.append(u)
    run.append(rPr)

    t = OxmlElement("w:t")
    t.text = text
    t.set(qn("xml:space"), "preserve")
    run.append(t)
    link.append(run)
    paragraph._p.append(link)
    return paragraph


def figure(image, caption, width=6.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(4)
    p.add_run().add_picture(image, width=Inches(width))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(12)
    set_font(cap.add_run(caption), size=11, italic=True)


def title_line(text, size, bold=True, italic=False, sb=0, sa=18):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(sb)
    p.paragraph_format.space_after = Pt(sa)
    set_font(p.add_run(text), size=size, bold=bold, italic=italic)
    return p


# ---------- Title page ----------
title_line("DIGITAL ASSIGNMENT", 16, sb=36, sa=30)
title_line("An Explainable Multimodal Affect-Adaptive Interface", 15, sa=6)
title_line("(Webcam Micro-Expression → Cognitive State → Adaptive Dashboard)", 12, bold=False, italic=True, sa=30)
title_line("Bachelor of Technology in Computer Science and Engineering", 14, sa=18)
title_line("Human–Computer Interaction", 12, bold=False, italic=True, sa=30)
title_line("by", 12, bold=False, italic=True, sa=18)
title_line("[Student Name(s) and Registration Number(s)]", 12, sa=36)
title_line("SCHOOL OF COMPUTER SCIENCE AND ENGINEERING", 13, sb=24, sa=18)
title_line("Vellore Institute of Technology, Chennai", 12, bold=False, sa=6)
title_line("2025", 12, bold=False)

doc.add_page_break()

# ---------- 1. Review of Related Literature ----------
heading("1. Review of Related Literature")
body("This project builds an affect-adaptive human–computer interface that senses a user's "
     "cognitive-affective state from webcam video and adapts the interface in response, with every "
     "adaptation accompanied by a real-time, instance-level explanation. The literature reviewed "
     "below spans five areas that directly shaped the design: (a) engagement and affect recognition "
     "from facial video, (b) facial feature extraction and landmark models, (c) explainable AI for "
     "interactive systems, (d) adaptive and intelligent user interfaces, and (e) validated usability, "
     "workload, and trust instruments for evaluation.")

sub_underline("Engagement and affect recognition from video")
for t in [
    "Gupta et al. (2016) introduced DAiSEE, a dataset of roughly 9,000 webcam clips labelled along "
    "four non-exclusive ordinal dimensions — Engagement, Boredom, Confusion, and Frustration — "
    "collected in an e-learning setting. DAiSEE is the primary dataset used in this project, and its "
    "per-dimension protocol motivated modelling each affect dimension independently.",
    "Abedi and Khan (2021) reported a ResNet + Temporal Convolutional Network hybrid on DAiSEE, "
    "establishing the state-of-the-art accuracy band (approximately 59–78% across published DAiSEE "
    "studies) against which this project's per-dimension macro-F1 (0.48–0.61) is positioned.",
    "Booth, Ali, Narayanan, Bennett, and Farag (2017) demonstrated active and unobtrusive engagement "
    "assessment of distance learners, reinforcing the requirement that the sensing channel must not "
    "interrupt the task the user is performing.",
    "Zaletelj and Košir (2017) predicted classroom attention from Kinect facial and body features; "
    "their reliance on a depth sensor motivated this project's deliberately RGB-only, commodity-webcam "
    "sensing constraint.",
    "Kaur, Mustafa, Mehta, and Dhall (2018) proposed prediction of engagement intensity in the wild "
    "and highlighted the class-imbalance problem in engagement datasets, directly informing the "
    "class-balanced sample weighting used in this project.",
    "D'Mello and Graesser (2012) characterised the dynamics of learner affective states "
    "(boredom, confusion, engagement, frustration) and their transitions, providing the theoretical "
    "grounding for mapping these four dimensions onto interface behaviour.",
    "Dewan, Murshed, and Lin (2019) surveyed engagement detection in online learning and confirmed "
    "that facial-video methods dominate the field, supporting the choice of a webcam-only sensing "
    "channel over intrusive physiological sensors.",
]:
    bullet(t)

sub_underline("Facial feature extraction and expression models")
for t in [
    "Lugaresi et al. (2019) presented MediaPipe, a framework for building perception pipelines; its "
    "Face Landmarker task provides the 52 ARKit-style blendshape scores and 478 3D landmarks used as "
    "input features in this project.",
    "Kartynnik, Ablavatski, Grishchenko, and Grundmann (2019) described the real-time 3D face mesh "
    "underlying MediaPipe, enabling low-latency landmark extraction on consumer hardware without a GPU.",
    "Ekman and Friesen (1978) developed the Facial Action Coding System (FACS), the conceptual basis "
    "for blendshape/action-unit representations of facial expression used throughout affective computing.",
    "Baltrušaitis, Zadeh, Lim, and Morency (2018) released OpenFace 2.0, a widely-cited toolkit for "
    "facial behaviour analysis (landmarks, action units, gaze), representing the standard alternative "
    "feature-extraction approach considered during design.",
    "Ke, Meng, Finley, Wang, Chen, Ma, Ye, and Liu (2017) introduced LightGBM, the gradient-boosted "
    "decision-tree model used for each per-dimension classifier because of its speed and strong "
    "performance on tabular feature vectors.",
    "Guo, Pleiss, Sun, and Weinberger (2017) showed that modern classifiers are frequently "
    "miscalibrated and that temperature scaling restores calibration; this method is applied to each "
    "classifier before deployment in the system.",
    "Cao, Mirjalili, and Raschka (2020) proposed CORAL, a rank-consistent ordinal regression method "
    "used as the multi-task comparison model for DAiSEE's four-level ordinal labels.",
]:
    bullet(t)

sub_underline("Explainable AI in interactive systems")
for t in [
    "Lundberg and Lee (2017) introduced SHAP, a unified, game-theoretically grounded framework for "
    "instance-level feature attribution; its TreeExplainer variant provides the real-time explanations "
    "attached to every adaptation decision in this project.",
    "Ribeiro, Singh, and Guestrin (2016) proposed LIME, an earlier local-explanation method that "
    "motivated the need for per-instance, model-agnostic explanations in user-facing systems.",
    "Miller (2019) argued from social science that explanations must be contrastive and selective to "
    "be useful to humans, shaping how adaptation explanations are surfaced in the dashboard.",
    "Gunning and Aha (2019) surveyed DARPA's Explainable AI program, establishing the broader case "
    "that autonomous adaptive systems require human-understandable justifications.",
    "Wang, Yang, Abdul, and Lim (2019) presented a conceptual framework for building explainable "
    "intelligent systems grounded in human reasoning, informing the design of the explanation panel.",
]:
    bullet(t)

sub_underline("Adaptive and intelligent user interfaces")
for t in [
    "Picard (1997) founded affective computing, framing the goal of interfaces that recognise and "
    "respond to human emotion — the overarching motivation for this project.",
    "Norman (2013) articulated user-centred design principles (feedback, mapping, affordances) that "
    "constrain how an interface may safely and legibly change in response to detected state.",
    "Fischer (2001) surveyed user modelling in human–computer interaction, establishing the "
    "long-standing goal of interfaces that adapt to individual users.",
    "Gajos, Weld, and Wobbrock (2010) studied automatically generated adaptive interfaces and found "
    "that adaptation can help or harm depending on predictability — motivating this project's "
    "deterministic, rule-based decision engine.",
    "Vaswani et al. (2017) introduced the Transformer architecture, referenced by the project's "
    "sequence-modelling component for temporal aggregation of frame-level features.",
    "Bakker, van den Hoven, and Eggen (2015) reviewed peripheral and calm-technology interaction, "
    "informing the low-salience, non-disruptive presentation of adaptive cues.",
    "McDuff and Czerwinski (2018) discussed the design of emotionally sentient agents and the risks of "
    "systems that respond to inferred emotion without disclosing the inference — the argument that "
    "makes the explanation panel a required component rather than an optional extra.",
]:
    bullet(t)

sub_underline("Usability, workload, and trust instruments")
for t in [
    "Brooke (1996) developed the System Usability Scale (SUS), a validated 10-item usability "
    "questionnaire specified in this project's (future) human-subject evaluation protocol.",
    "Hart and Staveland (1988) developed the NASA Task Load Index (NASA-TLX) for subjective workload "
    "measurement, also specified in the evaluation protocol.",
    "Jian, Bisantz, and Drury (2000) produced an empirically-derived trust-in-automation scale used "
    "to measure user trust in the adaptive system.",
    "Hancock et al. (2011) meta-analysed factors affecting trust in human–robot/automation "
    "interaction, justifying trust as a primary outcome measure for an autonomous adaptive interface.",
]:
    bullet(t)

body("Taken together, the reviewed literature supports the project's architecture: extract facial "
     "features from webcam video (MediaPipe/FACS lineage), estimate four affect dimensions "
     "independently with calibrated tree-based classifiers (DAiSEE per-dimension protocol, LightGBM, "
     "temperature scaling), map those estimates onto interface changes through a deterministic engine "
     "(user-modelling and adaptive-UI work), explain each adaptation in real time (SHAP/LIME/XAI "
     "literature), and evaluate with validated instruments (SUS, NASA-TLX, trust scale). Full "
     "bibliographic details are listed in the References section in APA style.")

# ---------- 2. Required Hardware Components ----------
heading("2. Identifying the Required Hardware Components")
body("The system is deliberately built on commodity, non-intrusive hardware so that it can run on a "
     "standard personal computer without specialised sensors. The required hardware components are:")
for lead, rest in [
    ("Consumer RGB Webcam:", " The sole sensing device. It captures the user's face at real-time "
     "frame rates and supplies the video stream from which facial landmarks and blendshapes are "
     "extracted. A standard 720p/1080p webcam is sufficient; no depth or infrared camera is required."),
    ("Host Computer (Laptop / Desktop):", " Runs the full pipeline — MediaPipe feature "
     "extraction, the four LightGBM classifiers, the SHAP explainer, the FastAPI inference server, "
     "and the React dashboard. A modern multi-core CPU is adequate because inference is CPU-friendly."),
    ("GPU (optional, for training only):", " A CUDA-capable GPU (used with PyTorch) accelerates "
     "training of the Transformer/CORAL comparison models on the DAiSEE dataset. It is not required "
     "for live inference, which runs on CPU at interactive latency."),
    ("Display / Monitor:", " Renders the adaptive React dashboard and the explanation panel, showing "
     "the user the adapted interface and the reason for each adaptation."),
    ("AR-capable device (optional):", " A WebXR-capable headset or handset presents the AR overlay in "
     "immersive-ar mode. When no such device is detected, the system automatically falls back to a "
     "projected 2D view on the ordinary monitor, so AR hardware is never a hard requirement."),
    ("Sufficient Storage:", " Local disk to hold the DAiSEE video dataset and cached feature arrays "
     "during training, plus the trained model artifacts used at inference time."),
    ("Standard Input Devices (keyboard / mouse):", " Used by the participant to perform the tasks "
     "through which engagement, boredom, confusion, and frustration are elicited and measured."),
]:
    bullet_lead(lead, rest)

# ---------- 3. Required Software ----------
heading("3. Identifying the Required Software")
body("All software used is open-source and freely available. The stack spans a Python machine-"
     "learning backend, a real-time serving layer, and a TypeScript/React frontend.")
for lead, rest in [
    ("Python 3 & PyTorch:", " Core language and deep-learning framework (torch) used to build and "
     "train the temporal / CORAL ordinal comparison models on DAiSEE."),
    ("MediaPipe (Face Landmarker):", " Extracts 52 blendshape scores, 478 3D facial landmarks, and "
     "derived eye-aspect-ratio, mouth-aspect-ratio, and head-pose signals from each webcam frame."),
    ("scikit-learn & LightGBM:", " Train the four class-balanced, per-dimension gradient-boosted "
     "classifiers and provide evaluation metrics (macro-F1, calibration)."),
    ("SHAP:", " Computes real-time, instance-level feature attributions (TreeExplainer) that explain "
     "every adaptation decision to the user."),
    ("FastAPI + Uvicorn + WebSockets:", " Serve the live inference pipeline and stream cognitive-state "
     "estimates and explanations to the frontend with low latency."),
    ("NumPy & pandas:", " Numerical computing and data handling for feature preprocessing, "
     "time-mean pooling, and dataset management."),
    ("React + TypeScript + Vite:", " Build the adaptive dashboard frontend that modulates information "
     "density, interaction pace, visual salience, and contextual hints."),
    ("WebXR Device API (with 2D fallback):", " Presents the AR overlay in immersive-ar mode on "
     "capable hardware; a capability probe selects the projected 2D fallback otherwise. The overlay's "
     "spatial placement rules are declared in arRules.json and enforced server-side."),
    ("pytest & Vitest:", " Automated test suites (127+ tests across Python and TypeScript) that verify "
     "deterministic adaptation behaviour and system robustness."),
    ("OpenCV & PyYAML:", " Video/frame handling (opencv-python) and configuration management for the "
     "training and serving pipelines."),
]:
    bullet_lead(lead, rest)

# ---------- 4. Finalizing the Methodology ----------
heading("4. Finalizing the Methodology")
body("The finalized methodology defines the end-to-end pipeline from webcam capture to an explained "
     "interface adaptation. It integrates the hardware and software identified above into a single, "
     "real-time, repeatable loop.")

sub_underline("System Architecture")
figure("hci_architecture_diagram.png",
       "Figure 1: System Architecture of the Explainable Affect-Adaptive Interface")

body("As shown in Figure 1, the pipeline has four stages. (1) A consumer webcam feeds video to "
     "MediaPipe's Face Landmarker, which extracts a 57-dimensional feature vector per frame (52 "
     "blendshapes plus 5 derived signals). (2) Four independently-trained, temperature-calibrated "
     "LightGBM classifiers each estimate whether Engagement, Boredom, Confusion, or Frustration is "
     "currently high. (3) A deterministic, rule-based decision engine maps the four calibrated "
     "probabilities onto four largely-orthogonal interface axes and selects a single leading state. "
     "(4) The interface layer renders the adapted 2D dashboard, the AR overlay, and an explanation "
     "panel, the last of which is fed by a SHAP explainer attached to the Stage 2 classifiers.")

body("Three properties of the wiring in Figure 1 are worth stating explicitly, because they are the "
     "points at which affect-adaptive systems most often become incoherent. First, augmented reality "
     "is a presentation surface, not an adaptation axis: it appears exactly once in the architecture, "
     "in Stage 4, and it consumes only the single leading state. The four interface axes (density, "
     "pace, salience, hints) drive the 2D dashboard and are orthogonal to the question of which "
     "display surface is used. Second, the SHAP explainer branches off Stage 2, not off Stage 3, "
     "because SHAP explains the classifiers' probability outputs — the objects that actually have "
     "feature attributions — and not the rule table, which is a deterministic lookup with no learned "
     "parameters to attribute. Third, and consequently, the explanation panel is fed only by SHAP, "
     "and the dashboard and AR surfaces are fed only by the decision engine. There is no path from "
     "the decision engine into the explanation panel and none from SHAP into the adaptation surfaces; "
     "explanation and adaptation are parallel outputs of the same input, never a chain.")

sub_underline("Layer-by-Layer Breakdown")
body("The four boxes that carry the most internal logic are expanded below. Each figure shows the "
     "control flow inside one box of Figure 1.")

body("Stage 3: Deterministic Rule-Based Decision Engine. This layer converts four calibrated "
     "probabilities into an interface configuration without any learned component, so that the same "
     "input always produces a bit-identical output. As shown in Figure 2, the engine first checks "
     "whether the largest P(high) clears a confidence threshold; if it does not, the leading state is "
     "set to 'unknown' and the system declines to assert a state rather than guessing. If the "
     "threshold is cleared, the leading state is the argmax dimension. That candidate state then "
     "passes through a hysteresis stage — a minimum-dwell timer requiring the state to hold before it "
     "takes effect — which prevents the interface from flickering between states on frame-to-frame "
     "noise. The four axes are then modulated independently and simultaneously, and the result is "
     "split into two outputs: a full four-axis configuration for the 2D dashboard, and the single "
     "leading state for the AR overlay.")
figure("hci_flow_decision_engine.png",
       "Figure 2: Internal control flow of the deterministic rule-based decision engine (Stage 3)",
       width=5.2)

body("Interface Adaptation Axes. Figure 3 expands the axis-modulation block of Figure 2. Each "
     "estimated dimension drives one axis, and the four axes are largely orthogonal, so they are "
     "applied together rather than being resolved into a single winning adaptation. High boredom "
     "raises content density to re-engage the user; high frustration slows the interaction pace and "
     "removes time pressure; high confusion surfaces scaffolding and contextual hints; and low "
     "engagement raises visual salience, which is lowered again once engagement recovers. Note that "
     "AR is not listed among the axes: it is a separate surface, covered in Figure 5.")
figure("hci_flow_interface_axes.png",
       "Figure 3: The four interface adaptation axes and their resulting interface behaviour",
       width=5.8)

body("SHAP Explainer. Figure 4 shows how an explanation is produced for a single decision. The "
     "explainer takes the current 57-dimensional feature vector together with the LightGBM model for "
     "the leading dimension, and runs SHAP's TreeExplainer, which computes exact attributions for "
     "tree ensembles. This yields a signed contribution for each of the 57 features; the top-k by "
     "absolute contribution are selected and their blendshape names mapped to plain language (for "
     "example, browDownLeft becomes \"eyebrow lowered\") before being rendered in the explanation "
     "panel. Mean computation cost is approximately 3.4 ms, which is what makes per-decision "
     "explanation viable at interactive rates. The panel wording is deliberately attributional rather "
     "than causal: it describes what drove the model's prediction, not the user's actual mental state.")
figure("hci_flow_shap.png",
       "Figure 4: SHAP explainer pipeline, from feature vector to plain-language explanation",
       width=4.9)

body("AR Presentation Layer. Figure 5 expands the AR overlay box of Figure 1. This layer receives "
     "only the leading state (or 'unknown') and looks up spatial parameters — anchor, depth, angular "
     "size, lateral offset, panel count, opacity, and damping — in a declarative rule table "
     "(arRules.json), which is the single source of truth shared by the TypeScript runtime and the "
     "Python evaluation harness. Two "
     "safety stages follow, and their order matters: an absolute comfort envelope clamps depth to "
     "0.5–3.0 m and angular size to 1.2–18 degrees, and only then does a per-frame slew limit cap how "
     "fast those values may change (depth ≤ 0.015 m, lateral ≤ 0.9 degrees, opacity ≤ 0.04 per "
     "frame), so that the overlay never jumps when the state changes. A capability probe then selects "
     "immersive-ar on WebXR hardware or the projected 2D fallback otherwise. Every clamp applied is "
     "counted in a ClampReport rather than being silently swallowed, so a persistently clamped "
     "configuration is visible as a defect instead of hiding as smooth output.")
figure("hci_flow_ar_layer.png",
       "Figure 5: AR presentation layer — rule lookup, comfort clamping, slew limiting, and fallback",
       width=5.4)

sub_underline("Methodology Steps")
for s in [
    "Data preparation: obtain the DAiSEE dataset and preprocess each clip into time-mean-pooled "
    "57-dimensional feature vectors using MediaPipe, labelling each of the four affect dimensions on "
    "DAiSEE's 0–3 ordinal scale (binarised as high vs. low).",
    "Model training: train four independent, class-balanced LightGBM classifiers — one per "
    "affect dimension — avoiding the information loss of collapsing the four labels into a single "
    "dominant state.",
    "Calibration: apply temperature scaling to each classifier on a held-out validation split to "
    "reduce calibration error before deployment.",
    "Real-time feature extraction: at run time, capture webcam frames and extract the same 57-"
    "dimensional feature vector per frame (or short temporal window) via a single MediaPipe call.",
    "Cognitive-state estimation: run the four calibrated classifiers to obtain P(high) for "
    "Engagement, Boredom, Confusion, and Frustration.",
    "Adaptive decision: feed the four probabilities to the deterministic decision engine, which "
    "modulates content density (Boredom), interaction pace (Frustration), scaffolding/hints "
    "(Confusion), and interface salience (inverse Engagement), and selects a leading state (or "
    "'unknown' below a confidence threshold) for the AR overlay.",
    "Explanation: compute a SHAP attribution for the current decision, identifying which facial "
    "features drove the adaptation, and present it in the dashboard's explanation panel.",
    "Serving and display: stream the adapted interface and its explanation to the React frontend "
    "over WebSockets via the FastAPI server, updating continuously in real time.",
    "Evaluation: assess the system on axes available without human subjects — an ablation study, "
    "inference-latency and efficiency benchmarks, formal verification of deterministic behaviour, and "
    "a robustness suite — and specify a ready-to-execute human-subject protocol (SUS, NASA-TLX, "
    "trust scale, task time, error rate, preference) as future work.",
]:
    numbered(s)

body("This methodology was finalized because it is non-intrusive (webcam-only), runs in real time on "
     "commodity hardware, models the four affect dimensions honestly and independently, and makes "
     "every adaptation explainable — addressing the transparency gap identified in the literature "
     "review.")

# ---------- References ----------
doc.add_page_break()
heading("References")
refs = [
    ("Abedi, A., & Khan, S. S. (2021). Improving state-of-the-art in detecting student engagement with ResNet and TCN hybrid network. In Proceedings of the 18th Conference on Robots and Vision (CRV) (pp. 151–157). IEEE. ",
     "https://doi.org/10.1109/CRV52889.2021.00028"),
    ("Bakker, S., van den Hoven, E., & Eggen, B. (2015). Peripheral interaction: Characteristics and considerations. Personal and Ubiquitous Computing, 19(1), 239–254. ",
     "https://doi.org/10.1007/s00779-014-0775-2"),
    ("Baltrušaitis, T., Zadeh, A., Lim, Y. C., & Morency, L.-P. (2018). OpenFace 2.0: Facial behavior analysis toolkit. In Proceedings of the 13th IEEE International Conference on Automatic Face & Gesture Recognition (FG 2018) (pp. 59–66). IEEE. ",
     "https://doi.org/10.1109/FG.2018.00019"),
    ("Booth, B. M., Ali, A. M., Narayanan, S. S., Bennett, I., & Farag, A. A. (2017). Toward active and unobtrusive engagement assessment of distance learners. In Proceedings of the Seventh International Conference on Affective Computing and Intelligent Interaction (ACII) (pp. 470–476). IEEE. ",
     "https://doi.org/10.1109/ACII.2017.8273641"),
    ("Brooke, J. (1996). SUS: A “quick and dirty” usability scale. In P. W. Jordan, B. Thomas, B. A. Weerdmeester, & I. L. McClelland (Eds.), Usability evaluation in industry (pp. 189–194). Taylor & Francis. ",
     "https://doi.org/10.1201/9781498710411-35"),
    ("Cao, W., Mirjalili, V., & Raschka, S. (2020). Rank consistent ordinal regression for neural networks with application to age estimation. Pattern Recognition Letters, 140, 325–331. ",
     "https://doi.org/10.1016/j.patrec.2020.11.008"),
    ("Dewan, M. A. A., Murshed, M., & Lin, F. (2019). Engagement detection in online learning: A review. Smart Learning Environments, 6(1), 1–20. ",
     "https://doi.org/10.1186/s40561-018-0080-z"),
    ("D'Mello, S., & Graesser, A. (2012). Dynamics of affective states during complex learning. Learning and Instruction, 22(2), 145–157. ",
     "https://doi.org/10.1016/j.learninstruc.2011.10.001"),
    ("Ekman, P., & Friesen, W. V. (1978). Facial action coding system: A technique for the measurement of facial movement. Consulting Psychologists Press. ",
     "https://doi.org/10.1037/t27734-000"),
    ("Fischer, G. (2001). User modeling in human–computer interaction. User Modeling and User-Adapted Interaction, 11(1–2), 65–86. ",
     "https://doi.org/10.1023/A:1011145532042"),
    ("Gajos, K. Z., Weld, D. S., & Wobbrock, J. O. (2010). Automatically generating personalized user interfaces with SUPPLE. Artificial Intelligence, 174(12–13), 910–950. ",
     "https://doi.org/10.1016/j.artint.2010.05.005"),
    ("Gunning, D., & Aha, D. W. (2019). DARPA's Explainable Artificial Intelligence (XAI) program. AI Magazine, 40(2), 44–58. ",
     "https://doi.org/10.1609/aimag.v40i2.2850"),
    ("Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. In Proceedings of the 34th International Conference on Machine Learning (ICML) (pp. 1321–1330). PMLR. ",
     "https://doi.org/10.48550/arXiv.1706.04599"),
    ("Gupta, A., D'Cunha, A., Awasthi, K., & Balasubramanian, V. (2016). DAiSEE: Towards user engagement recognition in the wild. arXiv:1609.01885. ",
     "https://doi.org/10.48550/arXiv.1609.01885"),
    ("Hancock, P. A., Billings, D. R., Schaefer, K. E., Chen, J. Y. C., de Visser, E. J., & Parasuraman, R. (2011). A meta-analysis of factors affecting trust in human–robot interaction. Human Factors, 53(5), 517–527. ",
     "https://doi.org/10.1177/0018720811417254"),
    ("Hart, S. G., & Staveland, L. E. (1988). Development of NASA-TLX (Task Load Index): Results of empirical and theoretical research. Advances in Psychology, 52, 139–183. ",
     "https://doi.org/10.1016/S0166-4115(08)62386-9"),
    ("Jian, J.-Y., Bisantz, A. M., & Drury, C. G. (2000). Foundations for an empirically determined scale of trust in automated systems. International Journal of Cognitive Ergonomics, 4(1), 53–71. ",
     "https://doi.org/10.1207/S15327566IJCE0401_04"),
    ("Kartynnik, Y., Ablavatski, A., Grishchenko, I., & Grundmann, M. (2019). Real-time facial surface geometry from monocular video on mobile GPUs. arXiv:1907.06724. ",
     "https://doi.org/10.48550/arXiv.1907.06724"),
    ("Kaur, A., Mustafa, A., Mehta, L., & Dhall, A. (2018). Prediction and localization of student engagement in the wild. In Proceedings of the Digital Image Computing: Techniques and Applications (DICTA) (pp. 1–8). IEEE. ",
     "https://doi.org/10.1109/DICTA.2018.8615851"),
    ("Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. In Advances in Neural Information Processing Systems 30 (NeurIPS) (pp. 3146–3154). ",
     "https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html"),
    ("Lugaresi, C., Tang, J., Nash, H., McClanahan, C., Uboweja, E., Hays, M., Zhang, F., Chang, C.-L., Yong, M. G., Lee, J., Chang, W.-T., Hua, W., Georg, M., & Grundmann, M. (2019). MediaPipe: A framework for building perception pipelines. arXiv:1906.08172. ",
     "https://doi.org/10.48550/arXiv.1906.08172"),
    ("Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. In Advances in Neural Information Processing Systems 30 (NeurIPS) (pp. 4765–4774). ",
     "https://doi.org/10.48550/arXiv.1705.07874"),
    ("McDuff, D., & Czerwinski, M. (2018). Designing emotionally sentient agents. Communications of the ACM, 61(12), 74–83. ",
     "https://doi.org/10.1145/3186591"),
    ("Miller, T. (2019). Explanation in artificial intelligence: Insights from the social sciences. Artificial Intelligence, 267, 1–38. ",
     "https://doi.org/10.1016/j.artint.2018.07.007"),
    ("Norman, D. A. (2013). The design of everyday things (Revised and expanded ed.). Basic Books.", None),
    ("Picard, R. W. (1997). Affective computing. MIT Press. ",
     "https://doi.org/10.7551/mitpress/1140.001.0001"),
    ("Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). “Why should I trust you?”: Explaining the predictions of any classifier. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (pp. 1135–1144). ACM. ",
     "https://doi.org/10.1145/2939672.2939778"),
    ("Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. In Advances in Neural Information Processing Systems 30 (NeurIPS) (pp. 5998–6008). ",
     "https://doi.org/10.48550/arXiv.1706.03762"),
    ("Wang, D., Yang, Q., Abdul, A., & Lim, B. Y. (2019). Designing theory-driven user-centric explainable AI. In Proceedings of the 2019 CHI Conference on Human Factors in Computing Systems (pp. 1–15). ACM. ",
     "https://doi.org/10.1145/3290605.3300831"),
    ("Zaletelj, J., & Košir, A. (2017). Predicting students' attention in the classroom from Kinect facial and body features. EURASIP Journal on Image and Video Processing, 2017(1), 1–12. ",
     "https://doi.org/10.1186/s13640-017-0228-8"),
]
body("The following 30 sources are listed alphabetically by first author in APA style and numbered "
     "for reference. Each entry carries its DOI (or, where no DOI has been assigned, the canonical "
     "publisher link).")

for n, (text, url) in enumerate(refs, start=1):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Inches(0.45)
    p.paragraph_format.first_line_indent = Inches(-0.45)
    p.paragraph_format.space_after = Pt(10)
    p.paragraph_format.tab_stops.add_tab_stop(Inches(0.45))  # aligns text past "[nn]"
    set_font(p.add_run(f"[{n}]\t"), size=12, bold=True)
    set_font(p.add_run(text), size=12)
    if url:
        add_hyperlink(p, url, url, size=12)

doc.save("HCI_AffectAdaptive_Interface_Sections.docx")
print("saved HCI doc with", len(refs), "references")
