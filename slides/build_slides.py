"""Build slides/slides.pptx (9 slides, 16:9) with speaker notes.

Usage (from repository root, after installing requirements-build.txt):
    python slides/build_slides.py
    libreoffice --headless --convert-to pdf --outdir slides slides/slides.pptx
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "results" / "figures"
OUT = ROOT / "slides" / "slides.pptx"

# Navy academic palette (approved design preview): soft ink text,
# pale blue-grey cards, one steel accent. No harsh pure-black blocks.
NAVY = RGBColor(0x1B, 0x3A, 0x5C)
STEEL = RGBColor(0x4A, 0x7C, 0xA5)
LIGHT = RGBColor(0xE7, 0xEE, 0xF5)
LIGHT2 = RGBColor(0xDC, 0xE7, 0xF0)
INK = RGBColor(0x24, 0x31, 0x3D)
GREY = RGBColor(0x52, 0x61, 0x6E)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEAL = NAVY  # legacy alias used by card/table defaults

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = 13.333, 7.5
slide_no = 0


def bg(slide, color=WHITE):
    shape = slide.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
    shape.fill.solid(); shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape


def box(slide, x, y, w, h, text, size=20, bold=False, color=INK,
        align=PP_ALIGN.LEFT, font="Calibri"):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line; p.alignment = align
        p.font.size = Pt(size); p.font.bold = bold
        p.font.color.rgb = color; p.font.name = font
        p.space_after = Pt(4); p.line_spacing = 1.05
    return tb


def bullets(slide, x, y, w, h, items, size=19):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    for i, (text, level) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = ("•  " if level == 0 else "–  ") + text
        p.level = level
        p.font.size = Pt(size if level == 0 else size - 2)
        p.font.color.rgb = INK; p.font.name = "Calibri"
        p.space_after = Pt(9); p.line_spacing = 1.08
    return tb


def header(slide, title):
    """Assertion title, accent rule, navy footer bar with slide number."""
    global slide_no
    slide_no += 1
    bar = slide.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.14))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
    box(slide, 0.6, 0.32, 12.1, 0.75, title, size=27, bold=True, color=NAVY)
    rule = slide.shapes.add_shape(1, Inches(0.62), Inches(1.08),
                                  Inches(1.1), Inches(0.045))
    rule.fill.solid(); rule.fill.fore_color.rgb = STEEL
    rule.line.fill.background()
    foot = slide.shapes.add_shape(1, 0, Inches(7.08), prs.slide_width,
                                  Inches(0.42))
    foot.fill.solid(); foot.fill.fore_color.rgb = NAVY
    foot.line.fill.background()
    box(slide, 0.6, 7.16, 9, 0.3,
        "MSC 520 \u00b7 Mohammad Someli (202614035)", size=11, color=WHITE)
    box(slide, 12.35, 7.16, 0.6, 0.3, str(slide_no), size=11, bold=True,
        color=WHITE, align=PP_ALIGN.RIGHT)


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def card(slide, x, y, w, h, title, body, title_color=NAVY):
    shape = slide.shapes.add_shape(5, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.adjustments[0] = 0.06
    shape.fill.solid(); shape.fill.fore_color.rgb = LIGHT
    shape.line.color.rgb = LIGHT2; shape.line.width = Pt(1)
    box(slide, x + 0.25, y + 0.18, w - 0.5, 0.55, title, size=20, bold=True,
        color=title_color, align=PP_ALIGN.CENTER)
    box(slide, x + 0.25, y + 0.85, w - 0.5, h - 1.0, body, size=16.5,
        color=INK, align=PP_ALIGN.CENTER)


def add_table(slide, x, y, w, rows, col_widths, font=14.5, row_h=0.42):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y),
                                   Inches(w), Inches(row_h * len(rows)))
    table = shape.table
    for j, cw in enumerate(col_widths):
        table.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        table.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = table.cell(i, j)
            cell.text = str(val)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.CENTER if j else PP_ALIGN.LEFT
                p.font.size = Pt(font); p.font.name = "Calibri"
                p.font.bold = (i == 0 or "Random Forest" in str(rows[i][0]))
                p.font.color.rgb = WHITE if i == 0 else INK
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if i == 0 else (
                LIGHT2 if "Random Forest" in str(rows[i][0]) else WHITE)
    return shape


# 1 — Title
s = prs.slides.add_slide(BLANK); bg(s); slide_no = 1
panel = s.shapes.add_shape(1, 0, 0, Inches(3.9), prs.slide_height)
panel.fill.solid(); panel.fill.fore_color.rgb = NAVY
panel.line.fill.background()
edge = s.shapes.add_shape(1, Inches(3.9), 0, Inches(0.07), prs.slide_height)
edge.fill.solid(); edge.fill.fore_color.rgb = STEEL; edge.line.fill.background()
box(s, 0.55, 0.65, 3.0, 0.5, "MSC 520", size=24, bold=True, color=WHITE)
box(s, 0.55, 1.2, 3.0, 0.4, "Artificial Intelligence", size=15, color=LIGHT2)
box(s, 0.55, 5.55, 3.25, 1.5,
    "Mohammad Someli\nStudent ID: 202614035\nInstructor:\nMohammad A. Mezher",
    size=14, color=WHITE)
box(s, 4.55, 0.85, 8.2, 2.4,
    "Early Identification of\nAt-Risk Students Using\nMachine Learning",
    size=38, bold=True, color=NAVY)
rule = s.shapes.add_shape(1, Inches(4.58), Inches(3.55), Inches(1.1),
                          Inches(0.05))
rule.fill.solid(); rule.fill.fore_color.rgb = STEEL; rule.line.fill.background()
box(s, 4.55, 3.85, 8.1, 0.9,
    "A comparative study of Random Forest and neural networks,\n"
    "before period grades exist.",
    size=18, color=GREY)
for i, (value, label) in enumerate([
        ("649", "Portuguese students"),
        ("15.4%", "at-risk (G3 < 10)"),
        ("G1/G2", "excluded \u2014 no leakage")]):
    x = 4.55 + i * 2.78
    shape = s.shapes.add_shape(5, Inches(x), Inches(5.15), Inches(2.6),
                               Inches(1.35))
    shape.adjustments[0] = 0.08
    shape.fill.solid(); shape.fill.fore_color.rgb = LIGHT
    shape.line.color.rgb = LIGHT2; shape.line.width = Pt(1)
    box(s, x + 0.22, 5.32, 2.2, 0.55, value, size=25, bold=True, color=NAVY)
    box(s, x + 0.22, 5.95, 2.2, 0.5, label, size=13, color=GREY)
notes(s, "Opening (30s): I built an early-warning classifier that flags students "
         "at risk of failing BEFORE period grades are known, and compared Random "
         "Forest with an MLP neural network against a logistic-regression "
         "baseline. Headline: Random Forest performed best under a leakage-safe "
         "protocol, but uncertainty is large and transfer to a new subject is "
         "weak — both points matter as much as the headline score.")

# 2 — Problem and research questions
s = prs.slides.add_slide(BLANK); bg(s); header(s, "Early warning must work before period grades exist")
bullets(s, 0.6, 1.45, 7.3, 5.4, [
    ("Goal: flag students who may fail early enough to offer support — tutoring, mentoring, study-skills help.", 0),
    ("The trap: period grades G1/G2 predict the final grade G3 well, but by then intervention time is almost gone.", 0),
    ("So G1 and G2 are excluded. Prediction uses background, school-related, and lifestyle information only.", 0),
    ("Success ≠ accuracy: with 15.4% at-risk, predicting “not at-risk” for everyone scores ~85% and helps nobody.", 0),
    ("Primary criteria: at-risk recall and F1, supported by precision, AUROC, AUPRC.", 0),
], size=19)
card(s, 8.35, 1.45, 4.4, 5.25, "Research questions",
     "RQ1  How accurately can at-risk students be identified without period grades?\n\n"
     "RQ2  Does Random Forest or an MLP beat a logistic-regression baseline, and why?\n\n"
     "RQ3  What drives predictions, who is missed, and are errors uneven across groups?")
notes(s, "Key numbers: at-risk prevalence 15.4% in the primary data. Likely "
         "question: why classification, not grade regression? Answer: a support "
         "team needs a decision flag, and classification matches precision/"
         "recall/F1 evaluation; the cost is losing severity detail (9 vs 3 "
         "both at-risk), which I discuss as a limitation. Cortez & Silva and "
         "the UCI documentation warn G3 correlates strongly with G1/G2 and "
         "that predicting without them is harder but much more useful.")

# 3 — Data and at-risk definition
s = prs.slides.add_slide(BLANK); bg(s); header(s, "649 Portuguese students; 15.4% are at risk")
card(s, 0.6, 1.5, 3.95, 3.1, "Primary: Portuguese",
     "UCI Student Performance\n649 students\n15.4% at-risk (100 students)\nTrain 519 · Test 130")
card(s, 4.7, 1.5, 3.95, 3.1, "External: Mathematics",
     "395 students · 32.9% at-risk\nNever used for training,\ntuning, or model selection\nDomain-shift test only")
card(s, 8.8, 1.5, 3.95, 3.1, "Target definition",
     "at_risk = 1 if final grade\nG3 < 10 / 20 (pass mark)\n\nG1 and G2 excluded\nfrom all features")
bullets(s, 0.6, 4.95, 12.1, 1.9, [
    ("30 features: demographics, family background, school support, study time, absences, past failures, aspirations, lifestyle.", 0),
    ("Source: Cortez & Silva (2008), UCI Machine Learning Repository, DOI 10.24432/C5TG7T, CC BY 4.0. Raw data not redistributed; download script provided.", 0),
], size=18)
notes(s, "Data: two Portuguese secondary schools, school reports and "
         "questionnaires, circa 2008 — age and context limit transfer. "
         "Mathematics differs in subject AND prevalence (32.9% vs 15.4%), so "
         "it is a genuine domain-shift test. Likely question: is G3<10 the "
         "right threshold? It is the Portuguese pass mark, educationally "
         "meaningful, but binary labels discard severity — acknowledged.")

# 4 — Methodology / protocol
s = prs.slides.add_slide(BLANK); bg(s); header(s, "Leakage-safe protocol: the test set stays locked away")
steps = [
    ("1 · Split", "Stratified 80/20\n519 train / 130 test\nTest locked away"),
    ("2 · Cross-validate", "5-fold CV, training\nonly: tuning +\nthreshold choice"),
    ("3 · Pipelines", "Imputation, one-hot,\nscaling fitted inside\neach training fold"),
    ("4 · Imbalance", "Balanced weights\nNo SMOTE — no\nsynthetic students"),
    ("5 · Evaluate", "Recall, F1, precision,\nAUROC, AUPRC\nBootstrap 95% CIs"),
]
for i, (t, b) in enumerate(steps):
    card(s, 0.55 + i * 2.56, 1.7, 2.38, 3.0, t, b)
bullets(s, 0.6, 5.15, 12.1, 1.7, [
    ("Headline model selected by CV F1 before test results were examined; default 0.5 threshold always reported alongside the CV-tuned threshold.", 0),
    ("Fixed seed (42), pinned versions, recorded data hashes, generated tables/figures — full run reproduces every number.", 0),
], size=18)
notes(s, "Leakage controls: G1/G2 excluded; preprocessing refit per fold; "
         "threshold from out-of-fold training probabilities; Mathematics "
         "never touched during selection. Caveat to state honestly: using "
         "the same CV for hyperparameters and threshold carries mild "
         "optimism; the untouched test set limits it. Grids were kept small "
         "(RF/MLP 18 combinations each) to avoid overfitting 519 students.")

# 5 — Models
s = prs.slides.add_slide(BLANK); bg(s); header(s, "Three models, identical tuning budget")
card(s, 0.6, 1.6, 3.95, 4.3, "Logistic Regression",
     "Interpretable baseline\n\nLinear log-odds model\nScaling applied\n\nSelected: alpha = 100\n(strong regularisation)\nThreshold 0.51")
card(s, 4.7, 1.6, 3.95, 4.3, "Random Forest",
     "Tree ensemble\n\nNon-linear interactions\nNo scaling needed\n\nSelected: 500 trees,\ndepth 5, min. leaf 5\nThreshold 0.47")
card(s, 8.8, 1.6, 3.95, 4.3, "MLP Neural Network",
     "Feed-forward network\n\nFlexible, data-hungry\nScaling applied\n\nSelected: hidden (16,),\nalpha = 1.0, lr = 0.001\nThreshold 0.43")
box(s, 0.6, 6.15, 12.1, 0.7,
    "Identical protocol and tuning budget for all three — complexity must beat the baseline to justify itself.",
    size=18, bold=True, color=TEAL, align=PP_ALIGN.CENTER)
notes(s, "Selected hyperparameters all favour constrained models — variance "
         "control dominates at n=519 training students. Implementation "
         "notes if asked: sklearn MLP has no class_weight, so a wrapper "
         "passes balanced sample weights per fold; MLP early stopping was "
         "disabled because its tiny internal validation split halted "
         "training almost immediately; logistic regression tuned over alpha "
         "because sklearn 1.10 deprecates C (alpha = 1/C, grids equivalent).")

# 6 — Results
s = prs.slides.add_slide(BLANK); bg(s); header(s, "Random Forest finds 14 of 20 at-risk students")
rows = [
    ["Model", "CV F1", "CV AUROC", "Test recall", "Test F1", "Test AUROC", "Test AUPRC"],
    ["Logistic Regression", "0.508", "0.804", "0.450", "0.400", "0.790", "0.353"],
    ["Random Forest", "0.520", "0.839", "0.700", "0.571", "0.821", "0.416"],
    ["MLP Neural Network", "0.479", "0.797", "0.400", "0.410", "0.813", "0.380"],
]
for i, (value, label) in enumerate([
        ("0.571", "Random Forest F1"), ("0.700", "recall"),
        ("0.821", "AUROC"), ("15", "false alarms")]):
    x = 0.6 + i * 1.95
    shape = s.shapes.add_shape(5, Inches(x), Inches(1.38), Inches(1.82),
                               Inches(1.12))
    shape.adjustments[0] = 0.08
    shape.fill.solid()
    shape.fill.fore_color.rgb = NAVY if i == 0 else LIGHT
    shape.line.color.rgb = LIGHT2; shape.line.width = Pt(1)
    box(s, x + 0.16, 1.5, 1.55, 0.5, value, size=23, bold=True,
        color=WHITE if i == 0 else NAVY)
    box(s, x + 0.16, 2.05, 1.55, 0.4, label, size=11.5,
        color=LIGHT2 if i == 0 else GREY)
add_table(s, 0.6, 2.72, 7.6, rows, [2.1, 0.8, 0.95, 1.0, 0.8, 0.95, 1.0], font=14)
bullets(s, 0.6, 4.75, 7.6, 2.1, [
    ("Random Forest: 14 of 20 at-risk students caught, 6 missed, 15 false alarms (accuracy 0.838, precision 0.483).", 0),
    ("MLP ranks almost as well (AUROC 0.813) but converts ranking into correct flags poorly (recall 0.400).", 0),
    ("Bootstrap F1 intervals overlap heavily — RF [0.378, 0.730]. Best here, not proven superior in general.", 0),
], size=17.5)
s.shapes.add_picture(str(FIG / "roc_pr_curves.png"), Inches(8.55), Inches(1.55),
                     width=Inches(4.25))
box(s, 8.55, 3.55, 4.25, 0.6, "ROC and precision–recall curves (test set). "
    "PR baseline = prevalence 0.154.", size=12.5, align=PP_ALIGN.CENTER)
notes(s, "Test set: 130 students, only 20 at-risk — moving 2–3 students "
         "changes F1 markedly. Threshold tuning helped RF (0.545→0.571) and "
         "MLP (0.324→0.410) but hurt logistic regression (0.480→0.400) on "
         "test; report that honestly. Why RF wins here: small heterogeneous "
         "tabular data favours tree ensembles' inductive biases "
         "(Grinsztajn et al. 2022, though their regime is ~10k samples). "
         "False alarms ≈ 1 per true catch: acceptability is an institutional "
         "capacity judgement.")

# 7 — Interpretation, fairness, sensitivity
s = prs.slides.add_slide(BLANK); bg(s)
header(s, "Signal is contextual; errors are uneven")
s.shapes.add_picture(str(FIG / "permutation_importance.png"), Inches(0.55),
                     Inches(1.5), width=Inches(5.1))
box(s, 0.55, 4.85, 5.1, 0.6, "Permutation importance = model reliance, "
    "not causation.", size=12.5, align=PP_ALIGN.CENTER)
bullets(s, 6.05, 1.5, 6.75, 5.4, [
    ("Top drivers: school (0.161) and wants higher education (0.157), then guardian and past failures.", 0),
    ("Uneven errors: rural false-positive rate 0.333 vs urban 0.081; recall 0.286 (higher parental education) vs 0.923 (lower).", 0),
    ("Missed students were severely failing (mean G3 4.33) yet behaviourally quiet — invisible in these variables.", 0),
    ("Sensitivity: removing 12 background attributes kept CV F1 (0.520→0.524) but test recall fell 0.700→0.450; gaps did not uniformly improve.", 0),
    ("Deleting attributes does not solve fairness — retained proxies remain.", 0),
], size=17.5)
notes(s, "Subgroups are small (rural n=33; higher parental education has 7 "
         "at-risk students) — slices prompt scrutiny, not proof of "
         "unfairness. Sensitivity detail: CV AUROC fell for all models "
         "(RF 0.839→0.750); sex and parental-education recall gaps narrowed "
         "partly by levelling down; address recall gap widened "
         "(rural 0.333 vs urban 0.545). Retained proxies: paid classes, "
         "internet, nursery, family support, travel time, higher. Likely "
         "question: should school be a feature? It encodes institution/"
         "intake differences — governance decision, monitored either way.")

# 8 — Calibration, domain shift, ethics, limitations
s = prs.slides.add_slide(BLANK); bg(s)
header(s, "Probabilities and transfer need local recalibration")
s.shapes.add_picture(str(FIG / "calibration_reliability.png"), Inches(0.55),
                     Inches(1.55), width=Inches(5.6))
box(s, 0.55, 3.75, 5.6, 0.6, "Reliability diagrams: raw vs training-only "
    "Platt-recalibrated probabilities.", size=12.5, align=PP_ALIGN.CENTER)
bullets(s, 6.5, 1.5, 6.3, 5.4, [
    ("Raw RF probabilities overstate risk: mean 0.327 vs prevalence 0.154 (Brier 0.137, ECE 0.173). Never quote them as literal risk %.", 0),
    ("Training-only Platt recalibration: Brier 0.109, ECE 0.055 — promising, needs local validation.", 0),
    ("Domain shift: on Mathematics, AUROC falls to 0.625–0.656; RF recall collapses to 0.223. Retrain and recalibrate locally.", 0),
    ("Ethics: support, never punishment or labelling; human review; privacy; subgroup monitoring; prediction ≠ intervention.", 0),
    ("Limits: 20 at-risk test students, two schools circa 2008, binary target loses severity, no LMS/teacher signals.", 0),
], size=17)
notes(s, "Calibration: balanced weighting inflates probability scale. Raw "
         "MLP looked best overall (ECE 0.064) but its top bin is unstable "
         "(6 students, predicted 0.906, observed 0.167). Platt fitted only "
         "on out-of-fold training probabilities; recalibration requires "
         "re-deriving the operating threshold. Mathematics: prevalence "
         "shift explains part, but AUROC also falls, so ranking itself "
         "does not transfer. Ethics anchors: Slade & Prinsloo (2013) on "
         "labelling/privacy; Prinsloo & Slade (2017) obligation to act.")

# 9 — Conclusion
s = prs.slides.add_slide(BLANK); bg(s); header(s, "Conclusion: useful triage, not deployment-ready")
bullets(s, 0.6, 1.5, 12.1, 4.3, [
    ("RQ1: Early identification without period grades is feasible but moderate — AUROC 0.821, 70% of at-risk students caught.", 0),
    ("RQ2: Random Forest beat the MLP and the logistic baseline under this protocol; small tabular data favours constrained tree ensembles.", 0),
    ("RQ3: Signal is partly contextual/proxy-based, errors are uneven, and some severely failing students are missed.", 0),
    ("Not deployable as-is: local retraining, recalibration, fairness monitoring, and accountable human review are required first.", 0),
    ("Future work: larger current local data, richer behavioural signals, cost-aware thresholds, and prospective evaluation of alerts plus support.", 0),
], size=19)
box(s, 0.6, 6.05, 12.1, 0.75,
    "Such systems can help decide where to look first — provided a human being does the looking.",
    size=20, bold=True, color=TEAL, align=PP_ALIGN.CENTER)
notes(s, "Close with the modest claim. If asked about generative-AI use: "
         "assistance is declared in the report appendix and README; all "
         "results were "
         "generated by running the committed code and checked against "
         "outputs, and I am responsible for understanding and defending the "
         "work. Repository: private GitHub with instructor access; local Git "
         "history shows progressive development. Thank the instructor and "
         "invite questions.")

prs.core_properties.title = ("Early Identification of At-Risk Students Using "
                             "Machine Learning")
prs.core_properties.author = "Mohammad Someli"
prs.save(str(OUT))
print(f"Wrote {OUT} with {len(prs.slides.__iter__.__self__._sldIdLst)} slides")
