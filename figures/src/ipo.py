"""R4 IPO diagrams for the Home Credit default-risk project, drawn with matplotlib only.

Outputs (overwritten on every run):
  figures/ipo_overview.pdf / .png      10.0 x 5.625 in (16:9), box text 11.2 pt, title 13 pt: overview of
                                       Input -> Process -> Output, with statuses, C-tags, join keys and row counts
  figures/ipo_final_model.pdf / .png   8.0 in wide, all text >= 9 pt: the st7 view (inputs, encoders and
                                       blocks, the 11 members by family, the cross-fitted combiner c_lr, outputs)

Legibility rule (measured in check_layout): every text must print at >= 7 pt when the figure is scaled to
the report text width, 6.27 in (report/latex/main.tex line 38: A4, 2.54 cm margins), i.e.
font_pt x 6.27 / figure_width_in >= 7. The overview carries the structure in short labels; the detail is in
the final-model figure, in figures/src/ipo_facts.json and in the LaTeX captions.

Every box is defined once in BOXES. A box drawn in both figures has the same status and border; its
final-model text ("fm") may add detail. Every number, name and status comes from a repository file; the
sources are in figures/src/ipo_facts.json. verify_against_repo() re-reads the main sources before drawing
and stops if a number in a box or a suggested caption no longer matches, or if a phase status is stale.
check_layout() measures every rendered text and stops on small fonts, overlapping text, text outside its box,
boxes that overlap, arrows that cross a box, a label or another arrow, arrows that run along a box border
closer than 0.08 in, anything outside the figure, and a figure + caption that would not fit the A4 text
block (9.69 in tall). After a clean render, write_facts_snapshot() refreshes the "boxes", "figures" and
"suggested_captions" sections of ipo_facts.json from what was drawn.

Encoding: blue (#257de0) with a thick 2.0 pt border or arrow = implemented and evaluated part of the final
model st7; thin 0.9 pt light grey (#8a8a8a) solid = evaluated analysis, not a model component; thin light grey
dashed = Planned, or evaluated and dropped (the italic status line in the box says which). Thick-and-dark vs
thin-and-light is the cue that survives black-and-white print. C1/C2/C3 = challenge addressed by a process
step; (Cx) = indirect only.

Run from the repository root:  .venv/Scripts/python.exe figures/src/ipo.py
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Polygon  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures"
FACTS = ROOT / "figures" / "src" / "ipo_facts.json"
TEXT_WIDTH_IN = 6.27        # report/latex/main.tex line 38 (A4, 2.54 cm margins)
MIN_PRINT_PT = 7.0          # smallest allowed size after scaling a figure to TEXT_WIDTH_IN
SLIDE_W_IN = 13.333         # 16:9 slide width
TEXT_HEIGHT_IN = 9.69       # A4 297 mm - 2 x 25.4 mm = 246.2 mm (report/latex/main.tex line 38)
CAPTION_PT, CAPTION_LEAD_PT, CAPTION_SKIP_PT = 12.0, 14.5, 6.0   # 12pt class, normalsize caption, skip=6pt
                                                                  # (main.tex lines 31, 80, 82; floats single-spaced)
WORD_BUDGET = {"ipo_overview": 300, "ipo_final_model": 450}   # words inside boxes (chips not counted)

INK, INK2, ACCENT, STATUS_INK = "#191919", "#666666", "#257de0", "#333333"
STROKE = "#8a8a8a"          # borders and arrows of everything outside st7 (lighter than the blue in grayscale)
MIN_EDGE_GAP = 0.08         # an arrow may not run along a box border closer than this (in)
FILL = {"process": "#efefef", "io": "#ffffff", "family": "#efefef"}
FONT = "Arial"
DASH_BOX, DASH_EDGE = (0, (4.0, 2.4)), (0, (3.5, 2.2))

plt.rcParams.update({
    "font.family": FONT, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "text.color": INK, "figure.facecolor": "white",
})


@dataclass(frozen=True)
class Style:
    name: str
    W: float
    fs: float            # every box, label and legend text
    fs_fig: float        # figure title
    lead: float = 1.2
    lw_final: float = 2.0
    lw_other: float = 0.9
    lw_edge_final: float = 2.0
    lw_edge: float = 0.9

    @property
    def em(self):
        return self.fs / 72.0

    @property
    def pitch(self):
        return self.lead * self.em

    pad_x = property(lambda s: 0.50 * s.em)
    pad_top = property(lambda s: 0.40 * s.em)
    pad_bot = property(lambda s: 0.42 * s.em)
    title_gap = property(lambda s: 0.10 * s.em)
    asc = property(lambda s: 0.80 * s.em)
    desc = property(lambda s: 0.24 * s.em)
    indent = property(lambda s: 1.2 * s.em)
    head_l = property(lambda s: 0.52 * s.em)
    head_w = property(lambda s: 0.21 * s.em)


OV = Style("ipo_overview", W=10.0, fs=11.2, fs_fig=13.0)
OV_H = 5.625
FM = Style("ipo_final_model", W=8.0, fs=9.0, fs_fig=11.0)

# ----------------------------------------------------------------------------- boxes
# status: "final" = in st7 (thick blue border), "impl" = evaluated analysis outside st7 (thin solid grey),
#         "plan" = Planned, or evaluated and not in the final model (thin dashed grey; the status line says which).
# lines:  "text" | ("i", text) indented | ("row", left, right) | ("st", status text, italic) |
#         ("cols", (cell, ...)) member-table row laid out by the column offsets of the family boxes.
# "fm":   overrides for the final-model figure (title, lines, tag); missing keys fall back to the overview text.
# "facts": ids in ipo_facts.json verified_facts / current_status that back the box.
_MEMBER_HEAD = (("seeds", 3), ("OOF AUROC", 4), ("c_lr coef.", 5))   # header text, column index
FAMILIES = ("P_L_gbdt", "P_L_neural", "P_L_linear", "P_L_views")

BOXES: dict[str, dict] = {
    # ------------------------------------------------------------------ input
    "IN_app": dict(fill="io", status="final", title="Applications (key SK_ID_CURR)", lines=[
        "train 307,511 · test 48,744",
    ], fm=dict(title="Applications (key SK_ID_CURR)", lines=[
        "application_train: 307,511 rows",
        "8.07 % default (24,825 rows)",
        "application_test: 48,744",
    ]), facts=["inputs.IN_app"]),
    "IN_rel": dict(fill="io", status="final", title="6 tables (key SK_ID_CURR)", lines=[
        ("row", "bureau", "1,716,428"),
        ("row", "bureau_balance *", "27,299,925"),
        ("row", "previous_application", "1,670,214"),
        ("row", "POS_CASH_balance", "10,001,358"),
        ("row", "installments_payments", "13,605,401"),
        ("row", "credit_card_balance", "3,840,312"),
        "* joins via SK_ID_BUREAU",
    ], fm=dict(title="6 relational tables (key SK_ID_CURR)", lines=[
        ("row", "bureau", "1,716,428"),
        ("row", "bureau_balance", "27,299,925"),
        ("row", "previous_application", "1,670,214"),
        ("row", "POS_CASH_balance", "10,001,358"),
        ("row", "installments_payments", "13,605,401"),
        ("row", "credit_card_balance", "3,840,312"),
        "bureau_balance via SK_ID_BUREAU",
    ]), facts=["inputs.IN_rel"]),
    "IN_ext_legacy": dict(fill="io", status="final", title="Legacy external A–C (10 cols)", lines=[
        "A, C: key none",
        "B: key OCCUPATION_TYPE",
    ], fm=dict(title="Legacy external A–C (10 cols)", lines=[
        "A  World Bank CPI: 3 constants",
        ("i", "key: none"),
        "B  ILOSTAT earnings: 4 cols",
        ("i", "key: OCCUPATION_TYPE"),
        "C  OECD wage: 1 constant +",
        ("i", "2 internal transforms; key: none"),
        "audit: equivalent to internal-only",
    ]), facts=["inputs.IN_ext_legacy", "current_status.R1"]),
    "IN_ext_rebuilt": dict(fill="io", status="plan", title="Rebuilt external (ext2)", lines=[
        "key: OCCUPATION_TYPE, region",
        ("st", "Evaluated, not in final model"),
    ], facts=["inputs.IN_ext_rebuilt", "current_status.R1", "current_status.R2"]),
    "IN_macro": dict(fill="io", status="impl", title="Macro: World Bank WDI", lines=[
        "NPL, unemployment, inflation",
        "CZE + 5 · key: scenario only",
    ], facts=["current_status.R3"]),
    # ------------------------------------------------------------------ process (overview)
    "P_split": dict(fill="process", status="final", tag="C1", title="Fixed stratified 5-fold split",
                    inline="folds for every fold-local step", lines=[], facts=["process.P_split"]),
    "P_agg": dict(fill="process", status="final", tag="C2", title="Label-free aggregation", lines=[
        "recency windows, trends",
    ], fm=dict(lines=[
        "6 tables → 1 row per applicant:",
        "lifetime, recency windows, trends",
        "built once for train + test, no folds",
    ]), facts=["process.P_agg"]),
    "P_enc": dict(fill="process", status="final", tag="C1 C3", title="Fold-local encoding", lines=[
        "inner-OOF target encoding",
        "neighbour mean, scaling",
    ], fm=dict(lines=[
        "→ base block 696 cols, per fold",
        "inner-OOF target encoding (α 20)",
        "frequency enc. · neighbour mean (k 500)",
        "EXT_SOURCE OOF imputers",
        "winsorise 1/99 · observed-value scaling",
    ]), facts=["process.P_enc"]),
    "P_blocks": dict(fill="process", status="final", tag="C2", title="Feature blocks", lines=[
        "base 696 + v2 790 (raw)",
        "ll, lpd, ll2: raw loan rows",
    ], fm=dict(title="Feature blocks per fold", lines=[
        "base 696 | v2 790 | ll 12",
        "lpd 21 | ll2 12",
        "→ 1,519 cols (1,531 with ll2)",
        "ll, lpd, ll2: fold-local models",
        ("i", "on raw loan rows"),
    ]), facts=["process.P_blocks"]),
    "P_learners": dict(fill="process", status="final", tag="C1 C2 C3", title="11 learners", lines=[
        "4 GBDT · 3 neural · 1 LR",
        "3 views (SEQ-MIL: raw rows)",
    ], facts=["process.P_learners"]),
    "P_stack": dict(fill="process", status="final", tag="(C2)", title="Logistic stack st7", lines=[
        "cross-fitted c_lr, 11 logits",
    ], fm=dict(title="Cross-fitted logistic stack st7 (final model)", lines=[
        "c_lr: L2 logistic regression (C 1.0) on the 11 standardised OOF member logits, "
        "cross-fitted on the fixed folds",
        "pooled OOF AUROC: c_lr 0.80500 · d_nonneg 0.80483 · e_seg_lr 0.80442 · a_best_single 0.80359 · "
        "b_rank_avg 0.80107",
        "5 combiners, rule fixed in advance → c_lr: +0.00132 vs the best member (f5_v2lllpd_lr02), DeLong p 3.3e-13",
    ]), facts=["process.P_stack"]),
    # Box titles carry no revision-phase names (R1, R2.3, R3, N1, ...): the report uses R3, R4, R6 as names of
    # earlier experiment runs, so the phase names would clash. The LaTeX caption points to the report sections.
    "P_ext_audit": dict(fill="process", status="impl", tag="C2 C3", title="External audit", lines=[
        "TOST ±0.001: equivalent",
        ("st", "Evaluated"),
    ], facts=["process.P_ext_audit", "current_status.R1"]),
    # R2.3 result (R2 done 2026-12-26 22:42; post-run analyse fixes 2026-12-27): T - I on full data, LightGBM
    # default, 10 seeds, label 'equivalent' (results/revision/r2/summary.json full.te_prior; tables/
    # external_te_prior.csv). Evaluated and not in st7, so the box stays dashed ('plan' style, legend item 3).
    "P_te_prior": dict(fill="process", status="plan", tag="C1 C3", title="External TE prior", lines=[
        "Δ −0.000074: equivalent",
        ("st", "Evaluated, not in final model"),
    ], facts=["process.P_te_prior", "current_status.R2"]),
    "P_proto": dict(fill="process", status="plan", tag="C1 C3", title="Prototype branch", lines=[
        "st8 vs st7: pooled −0.00001",
        ("st", "Evaluated, not in final model"),
    ], facts=["process.P_proto", "current_status.prototype"]),
    "P_macro": dict(fill="process", status="impl", tag="(C1)", title="Macro overlay", lines=[
        "satellite → π′ → PD shift",
        ("st", "Implemented; not validated"),
    ], facts=["process.P_macro", "current_status.R3"]),
    # ------------------------------------------------------------------ process (final-model view only)
    "G_learners": dict(fill="io", status="final", tag="C1 C2 C3",
                       title="11 level-1 learners, fitted per outer fold of the fixed stratified 5-fold split "
                             "(folds.csv, seed 42)", lines=[], facts=["process.P_learners", "process.P_split"]),
    "P_L_gbdt": dict(fill="family", status="final", tag="C1 C3", title="GBDTs on the full fold-safe matrix (4)",
                     lines=[
        ("cols", ("f5_v3", "LightGBM, LR 0.02", "base+v2+ll+lpd+ll2: 1,531 †", "42", "0.80365", "+0.258")),
        ("cols", ("f5_v2lllpd_lr02", "LightGBM, LR 0.02", "base+v2+ll+lpd: 1,519 †", "42, 1, 2", "0.80368", "+0.126")),
        ("cols", ("f5m_xgb", "XGBoost", "base+v2+ll+lpd: 1,519 †", "42, 1, 2", "0.80308", "+0.166")),
        ("cols", ("f5m_cat", "CatBoost", "base+v2+ll+lpd: 1,519 †", "42, 1, 2", "0.80195", "+0.077")),
    ], facts=["process.P_L_gbdt"]),
    "P_L_neural": dict(fill="family", status="final", tag="C1 C3",
                       title="Neural members (3)", lines=[
        ("cols", ("f5m_tabm", "TabM (k 16)", "top-192 + indicators †", "42, 1, 2", "0.80199", "+0.319")),
        ("cols", ("f5m_mlp", "rank-Gauss MLP", "non-constant of 1,519 †", "42", "0.78220", "+0.044")),
        ("cols", ("f5m_dae", "swap-noise DAE + head", "top-400 of 1,519 †", "42", "0.78375", "−0.005")),
    ], facts=["process.P_L_neural"]),
    "P_L_linear": dict(fill="family", status="final", tag="C3",
                       title="Binned-scorecard LR (1): decile + missing bins, no WoE", lines=[
        ("cols", ("f5m_lin", "binned-scorecard LR", "top-300 of 1,519 †", "42", "0.78906", "−0.005")),
    ], facts=["process.P_L_linear"]),
    "P_L_views": dict(fill="family", status="final", tag="C2 C3", title="Input-diverse views (3)", lines=[
        ("cols", ("f5v_noext", "LightGBM, LR 0.05", "no EXT_SOURCE: 1,461 †", "42", "0.78242", "+0.080")),
        ("cols", ("f5v_hist", "LightGBM, LR 0.05", "v2 (no a2_) + ll: 785", "42", "0.74359", "−0.138")),
        ("cols", ("nn", "SEQ-MIL (3 inner nets)", "raw monthly loan sequences", "–", "0.73528", "+0.113")),
    ], facts=["process.P_L_views"]),
    # ------------------------------------------------------------------ output
    # st7 post-hoc analyses (N1) done 2026-12-27: results/revision/r6_n1/summary.json, tables/st7_posthoc_*.csv.
    # PR-AUC = average precision of the pooled st7 OOF PDs (tables/st7_posthoc_approve80.csv, model st7,
    # population all; re-checked by verify_against_repo).
    "O_pd": dict(fill="io", status="final", title="PD + ranking", lines=[
        "pooled OOF AUROC",
        "0.80500",
        "PR-AUC 0.30485",
    ], fm=dict(title="PD per applicant + ranking", lines=[
        "OOF PD: 307,511 rows",
        "test PD: 48,744 rows",
        "pooled OOF AUROC 0.80500",
        "+0.01444 vs U1 (tuned LightGBM)",
        "pooled OOF PR-AUC 0.30485",
    ]), facts=["outputs.O_pd", "current_status.st7_posthoc"]),
    "O_kaggle": dict(fill="io", status="final", title="Kaggle late submission", lines=[
        "public 0.80330",
        "private 0.80217",
    ], fm=dict(title="Kaggle late submission (st7)", lines=[
        "public 0.80330 · private 0.80217",
        "descriptive only, not used",
        "for model selection",
    ]), facts=["outputs.O_kaggle"]),
    "O_decision": dict(fill="io", status="impl", title="Approve / reject (80 %)", lines=[
        ("st", "Evaluated for st7"),
    ], facts=["outputs.O_decision", "current_status.st7_posthoc"]),
    "O_calib": dict(fill="io", status="impl", title="Calibration, subgroups", lines=[
        ("st", "Evaluated for st7"),
    ], facts=["outputs.O_calib", "outputs.O_subgroup", "current_status.st7_posthoc"]),
    "O_explain": dict(fill="io", status="plan", title="Explanations", lines=[
        "SHAP, medoid profiles",
        ("st", "Planned for st7"),
    ], facts=["outputs.O_explain", "current_status.st7_posthoc"]),
    "O_ecl": dict(fill="io", status="impl", title="Scenario ECL", lines=[
        ("st", "Evaluated: scenario only,"),
        ("st", "not validated on labels"),
    ], facts=["outputs.O_ecl", "current_status.R3"]),
    # final-model view: one box for the st7 post-hoc reports; evaluated analysis of st7 (thin solid grey), and the
    # italic lines give the status of each part. st7 explanations: the N2 distillation (an EBM and a LightGBM student
    # of st7) is evaluated (results/revision/r6_n2/summary.json, commit c365ea1): after the partial leak adjustment
    # neither student is equivalent to st7 (H2) or to U1 (H4), so no student is adopted and st7 stays final
    # (report Section 6.10, sec:res-distill). SHAP and medoid profiles of st7 itself stay Planned (overview box
    # O_explain). "run R6" = Checkpoint-C run R6 (not revision phase R6).
    "O_post": dict(fill="io", status="impl", title="st7 post-hoc reports", lines=[
        "approve / reject at 80 % approval",
        "calibration (ECE, I8 prior shift)",
        "subgroup / fairness report (H7)",
        ("st", "Evaluated on the st7 OOF PDs"),
        "SHAP: U1, run-R6 LightGBM; medoids: pilot",
        ("st", "distillation: evaluated, not adopted"),
    ], facts=["outputs.O_decision", "outputs.O_calib", "outputs.O_subgroup", "outputs.O_explain",
              "current_status.st7_posthoc"]),
}

LEGEND_FINAL = "Implemented + evaluated: st7"     # the same words in both legends (plan line 111)
CHALLENGES_SHORT = ("C1 class imbalance (91.9 % vs 8.1 %)  ·  C2 multi-table, temporal data  ·  "
                    "C3 missingness, scales, interpretability  ·  (Cx) indirect")
CHALLENGES_FULL = ("C1 severe class imbalance (91.9 % vs 8.1 %)  ·  C2 multi-table relational and temporal "
                   "complexity",
                   "C3 structural missingness, mixed feature scales, underwriting interpretability  ·  "
                   "(Cx) indirect only")

# Suggested LaTeX captions (copied into ipo_facts.json suggested_captions). verify_against_repo() checks their
# numbers; check_layout() checks that figure + caption fit the A4 text block at \textwidth.
CAPTIONS = {
    "ipo_overview": (
        r"Input--process--output overview of the default-risk pipeline. Left: inputs with row counts and join keys"
        r" (region = \texttt{REGION\_RATING\_CLIENT}, a scenario mapping, not a geographic join). Middle: the"
        r" fold-safe pipeline of the final model st7 (right lane) and the side branches (left lane; external-data"
        r" results in \cref{sec:res-external}). External audit: all six external ablation arms are equivalent to internal-only"
        r" within $\pm0.001$ AUROC (TOST). One learner, the WoE scorecard (b), is labelled helps ($+0.000918$); the"
        r" pre-registered reading of its exact controls is that the gain comes from internal information forced"
        r" into the scorecard's variable list, not from external content. External target-encoding prior:"
        r" $\Delta$AUROC $-0.000074$ vs internal-only (LightGBM, 10 seeds), equivalent within $\pm0.001$."
        r" Prototype branch: st8 = st7 plus \texttt{f5m\_proto} and \texttt{f5m\_ricl}, pooled AUROC $-0.00001$"
        r" vs st7 ($p = 0.847$). Macro overlay: World Bank macro series shift the st7 PDs per scenario; not"
        r" validated on Home Credit labels. Kaggle scores are descriptive only. Thick blue: implemented and"
        r" evaluated part of st7; thin solid grey: evaluated, not a model component; thin dashed grey: planned, or"
        r" evaluated and not in the final model (the italic line in each box says which). C1--C3: challenge"
        r" addressed; (Cx): indirect. Detail: Fig.~\ref{fig:ipo-final}; sources:"
        r" \texttt{figures/src/ipo\_facts.json}."),
    "ipo_final_model": (
        r"Final model st7: inputs, label-free aggregation, fold-local encoding and per-fold feature blocks feed"
        r" 11 level-1 learners and the cross-fitted logistic combiner \texttt{c\_lr}. Thick blue: implemented and"
        r" evaluated part of st7; thin solid grey: post-hoc reports on the st7 OOF PDs, not a model component"
        r" (italic lines: status). Distillation: LightGBM and EBM students trained on st7's OOF logits (evaluated,"
        r" not adopted; \cref{sec:res-distill}). U1 = tuned single LightGBM, 3-seed bag, the pre-registered CV pick (pooled OOF AUROC 0.79056). Sources:"
        r" \texttt{figures/src/ipo\_facts.json}."),
}


def spec_of(bid, variant):
    """Box spec for a figure variant ('ov' or 'fm'): fm overrides fall back to the overview text."""
    s = dict(BOXES[bid])
    if variant == "fm":
        s.update(s.get("fm", {}))
    return s


# ----------------------------------------------------------------------------- geometry helpers
@dataclass
class Box:
    x0: float
    y0: float
    x1: float
    y1: float

    w = property(lambda s: s.x1 - s.x0)
    h = property(lambda s: s.y1 - s.y0)
    xc = property(lambda s: 0.5 * (s.x0 + s.x1))
    yc = property(lambda s: 0.5 * (s.y0 + s.y1))


@dataclass
class Registry:
    st: Style
    boxes: dict = field(default_factory=dict)        # id -> Box
    texts: list = field(default_factory=list)        # (owner id or None, Text artist, kind)
    edges: list = field(default_factory=list)        # (points, src, dst, name, style)
    children: dict = field(default_factory=dict)     # container id -> [child ids]
    drawn: list = field(default_factory=list)        # box ids in drawing order (snapshot)
    patches: dict = field(default_factory=dict)      # id -> box patch
    variant: str = "ov"


_RENDER_FIG = None


def text_width(st, s, weight="normal", style="normal"):
    global _RENDER_FIG
    if _RENDER_FIG is None:
        _RENDER_FIG = plt.figure(figsize=(2, 2))
    fp = FontProperties(family=FONT, size=st.fs, weight=weight, style=style)
    r = _RENDER_FIG.canvas.get_renderer()
    return r.get_text_width_height_descent(s, fp, ismath=False)[0] / _RENDER_FIG.dpi


def box_height(st, spec):
    n = len(spec["lines"])
    return st.pad_top + st.asc + (st.title_gap + n * st.pitch if n else 0.0) + st.desc + st.pad_bot


def _text(ax, reg, owner, x, y, s, kind="text", **kw):
    kw.setdefault("fontsize", reg.st.fs)
    kw.setdefault("color", INK)
    kw.setdefault("va", "baseline")
    kw.setdefault("ha", "left")
    kw.setdefault("zorder", 4)
    t = ax.text(x, y, s, **kw)
    reg.texts.append((owner, t, kind))
    return t


def chip(ax, reg, owner, x, y, s, ha="left"):
    """C-tag chip on a title baseline."""
    return _text(ax, reg, owner, x, y, s, kind="chip", ha=ha, fontweight="bold", zorder=5,
                 bbox=dict(boxstyle="round,pad=0.15,rounding_size=0.45", fc="white", ec=INK2, lw=0.6))


def draw_box(ax, reg, bid, x, y_top, w, border=True):
    st = reg.st
    spec = spec_of(bid, reg.variant)
    h = box_height(st, spec)
    status = spec["status"]
    reg.patches[bid] = ax.add_patch(FancyBboxPatch(
        (x, y_top - h), w, h, boxstyle=f"round,pad=0,rounding_size={0.3 * st.em:.4f}",
        fc=FILL[spec["fill"]], ec=(ACCENT if status == "final" else STROKE) if border else "none",
        lw=(st.lw_final if status == "final" else st.lw_other) if border else 0,
        ls=DASH_BOX if status == "plan" else "solid", zorder=2))
    base = y_top - st.pad_top - st.asc
    _text(ax, reg, bid, x + st.pad_x, base, spec["title"], fontweight="bold")
    tw = text_width(st, spec["title"], weight="bold")
    if spec.get("inline"):
        _text(ax, reg, bid, x + st.pad_x + tw + 0.7 * st.em, base, spec["inline"])
    if spec.get("tag"):
        if reg.variant == "fm":       # chip follows the title: the right end stays free for arrows and headers
            chip(ax, reg, bid, x + st.pad_x + tw + 0.8 * st.em, base, spec["tag"])
        else:
            chip(ax, reg, bid, x + w - st.pad_x, base, spec["tag"], ha="right")
    cols = spec.get("cols")
    if cols and spec.get("head"):
        for text, ci in spec["head"]:
            off, ha = cols[ci]
            _text(ax, reg, bid, x + st.pad_x + off, base, text, color=INK2, ha=ha)
    for k, item in enumerate(spec["lines"]):
        base -= st.pitch + (st.title_gap if k == 0 else 0.0)
        if isinstance(item, str):
            _text(ax, reg, bid, x + st.pad_x, base, item)
        elif item[0] == "i":
            _text(ax, reg, bid, x + st.pad_x + st.indent, base, item[1])
        elif item[0] == "row":
            _text(ax, reg, bid, x + st.pad_x, base, item[1])
            _text(ax, reg, bid, x + w - st.pad_x, base, item[2], ha="right")
        elif item[0] == "st":
            _text(ax, reg, bid, x + st.pad_x, base, item[1], kind="status", color=STATUS_INK, fontstyle="italic")
        elif item[0] == "cols":
            for (off, ha), cell in zip(cols, item[1]):
                _text(ax, reg, bid, x + st.pad_x + off, base, cell, ha=ha)
        else:
            raise ValueError(item)
    b = Box(x, y_top - h, x + w, y_top)
    reg.boxes[bid] = b
    reg.drawn.append(bid)
    return b


def draw_edge(ax, reg, pts, style, src=None, dst=None, head=True, name=""):
    """Orthogonal polyline with a filled head. style: final | impl | plan."""
    st = reg.st
    color = ACCENT if style == "final" else STROKE
    lw = st.lw_edge_final if style == "final" else st.lw_edge
    ls = DASH_EDGE if style == "plan" else "solid"
    pts = [(float(a), float(b)) for a, b in pts]
    line = list(pts)
    if head:
        (xa, ya), (xb, yb) = pts[-2], pts[-1]
        d = math.hypot(xb - xa, yb - ya)
        if d < st.head_l * 1.3:
            raise SystemExit(f"arrow {name or (src, dst)}: last segment {d:.3f} in is shorter than its head")
        ux, uy = (xb - xa) / d, (yb - ya) / d
        bx, by = xb - ux * st.head_l, yb - uy * st.head_l
        ax.add_patch(Polygon([(xb, yb), (bx - uy * st.head_w, by + ux * st.head_w),
                              (bx + uy * st.head_w, by - ux * st.head_w)],
                             closed=True, fc=color, ec="none", zorder=3))
        line[-1] = (xb - ux * st.head_l * 0.7, yb - uy * st.head_l * 0.7)
    ax.add_line(Line2D([p[0] for p in line], [p[1] for p in line], color=color, lw=lw, ls=ls,
                       solid_capstyle="butt", dash_capstyle="butt", solid_joinstyle="miter", zorder=1.8))
    reg.edges.append((pts, src, dst, name or f"{src}->{dst}", style))


def dot(ax, reg, x, y, color):
    ax.add_patch(Circle((x, y), 0.17 * reg.st.em, fc=color, ec="none", zorder=3))


def label(ax, reg, x, y, s, **kw):
    kw.setdefault("color", INK2)
    return _text(ax, reg, None, x, y, s, kind="label", **kw)


def overlap_y(a: Box, b: Box, frac=0.5, min_overlap=0.12):
    lo, hi = max(a.y0, b.y0), min(a.y1, b.y1)
    if hi - lo < min_overlap:
        raise SystemExit(f"boxes do not overlap vertically enough: {a} {b}")
    return lo + frac * (hi - lo)


def legend_row(ax, reg, x, y, items, gap=0.32):
    st = reg.st
    sw, sh = 2.6 * st.em, 1.05 * st.em
    for status, text in items:
        ax.add_patch(FancyBboxPatch(
            (x, y - 0.25 * st.em), sw, sh, boxstyle=f"round,pad=0,rounding_size={0.2 * st.em:.4f}",
            fc="white", ec=ACCENT if status == "final" else STROKE,
            lw=st.lw_final if status == "final" else st.lw_other, ls=DASH_BOX if status == "plan" else "solid",
            zorder=2))
        reg.boxes[f"legend_{status}"] = Box(x, y - 0.25 * st.em, x + sw, y - 0.25 * st.em + sh)
        _text(ax, reg, None, x + sw + 0.6 * st.em, y, text, kind="legend")
        x += sw + 0.6 * st.em + text_width(st, text) + gap
    return x


def new_page(st, H):
    fig = plt.figure(figsize=(st.W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, st.W)
    ax.set_ylim(0, H)
    ax.axis("off")
    return fig, ax


# ----------------------------------------------------------------------------- figure 1: overview
def overview():
    st, H = OV, OV_H
    fig, ax = new_page(st, H)
    reg = Registry(st=st, variant="ov")
    M = 0.09
    xi, wi = M, 2.64                               # INPUT
    g_in = 0.30                                    # three routing lanes between INPUT and PROCESS
    xs, ws = xi + wi + g_in, 2.15                  # PROCESS left lane: external audit, TE prior, prototype, macro
    g_sm = 0.24                                    # one routing lane between the two process lanes
    xm, wm = xs + ws + g_sm, 2.24                  # PROCESS main lane: the st7 pipeline
    g_bus = 0.30                                   # blue st7 bus and dashed report bus
    xo = xm + wm + g_bus
    wo = st.W - M - xo                             # OUTPUT
    xin = xi + wi

    _text(ax, reg, None, M, H - 0.27, "Home Credit default risk: Input → Process → Output, final model st7",
          fontsize=st.fs_fig, fontweight="bold")
    for x0, name in ((xi, "INPUT"), (xs, "PROCESS"), (xo, "OUTPUT")):
        _text(ax, reg, None, x0, H - 0.555, name, fontweight="bold", color=INK2)
    TOP, BOTTOM = H - 0.665, 0.47

    b = {}
    D = lambda bid, x, y, w: b.__setitem__(bid, draw_box(ax, reg, bid, x, y, w))  # noqa: E731
    # main lane
    D("P_split", xs, TOP, xm + wm - xs)
    y = b["P_split"].y0 - 0.10      # P_agg starts high, so IN_app -> P_agg turns in the IN_app / IN_rel gap
    for bid in ("P_agg", "P_enc", "P_blocks", "P_learners", "P_stack"):
        D(bid, xm, y, wm)
        y = b[bid].y0 - 0.18
    # left lane (starts under the legacy-external arrow into P_enc)
    y_leg = b["P_enc"].y1 - 0.08
    y = y_leg - 0.15
    # gaps: 0.16 holds the audit -> TE prior arrow (head segment >= 1.3 x head_l); the TE prior box has two lines
    # since R2, so the other two gaps are 0.12 (as in the output column)
    for bid, gap in (("P_ext_audit", 0.16), ("P_te_prior", 0.12), ("P_proto", 0.12), ("P_macro", 0.0)):
        D(bid, xs, y, ws)
        y = b[bid].y0 - gap
    # input column
    y = TOP
    for bid in ("IN_app", "IN_rel", "IN_ext_legacy", "IN_ext_rebuilt", "IN_macro"):
        D(bid, xi, y, wi)
        y = b[bid].y0 - 0.07
    # output column: PD and Kaggle on top, the Planned reports under them, scenario ECL at the bottom
    y = TOP
    for bid in ("O_pd", "O_kaggle", "O_decision", "O_calib", "O_explain"):
        D(bid, xo, y, wo)
        y = b[bid].y0 - 0.12
    D("O_ecl", xo, BOTTOM + box_height(st, spec_of("O_ecl", "ov")), wo)
    if b["O_ecl"].y1 > b["O_explain"].y0 - 0.12 or min(v.y0 for v in b.values()) < BOTTOM - 1e-9:
        raise SystemExit("overview: boxes do not fit the content area")

    E = lambda pts, style, s, d, **k: draw_edge(ax, reg, pts, style, s, d, **k)  # noqa: E731
    # lanes between INPUT and PROCESS: >= MIN_EDGE_GAP from the input borders, so a lane does not read as a
    # doubled border of the box it passes (review 2); the l3 head segment is still >= 1.3 x head_l
    l1, l2, l3 = xin + 0.09, xin + 0.14, xin + 0.19
    xg = xs + ws + 0.5 * g_sm                                  # lane between the process lanes
    # --- input -> process
    y_sp = overlap_y(b["IN_app"], b["P_split"])
    E([(xin, y_sp), (xs, y_sp)], "final", "IN_app", "P_split")
    ya1 = b["IN_app"].y0 + 0.10
    ya2 = min(b["P_agg"].y1 - 0.11, 0.5 * (b["IN_app"].y0 + b["IN_rel"].y1))   # not at IN_rel's corner
    E([(xin, ya1), (l1, ya1), (l1, ya2), (xm, ya2)], "final", "IN_app", "P_agg")
    y_rel = b["P_agg"].y0 + 0.12
    E([(xin, y_rel), (xm, y_rel)], "final", "IN_rel", "P_agg")
    y_l0 = b["IN_ext_legacy"].y1 - 0.14
    E([(xin, y_l0), (l1, y_l0), (l1, y_leg), (xm, y_leg)], "final", "IN_ext_legacy", "P_enc")
    # both external sets -> R1 audit (solid grey: evaluated); the rebuilt stub merges into the legacy trunk
    y_l1 = b["IN_ext_legacy"].y0 + 0.17
    y_au = b["P_ext_audit"].y0 + 0.24
    E([(xin, y_l1), (l2, y_l1), (l2, y_au), (xs, y_au)], "impl", "IN_ext_legacy", "P_ext_audit")
    y_r1 = b["IN_ext_rebuilt"].y1 - 0.15
    E([(xin, y_r1), (l2, y_r1), (l2, y_l1)], "impl", "IN_ext_rebuilt", "P_ext_audit", head=False,
      name="IN_ext_rebuilt->P_ext_audit (merges)")
    dot(ax, reg, l2, y_l1, STROKE)
    # rebuilt -> external TE prior (dashed: evaluated, not in the final model)
    y_r2 = b["IN_ext_rebuilt"].y0 + 0.17
    y_tp = b["P_te_prior"].y0 + 0.30
    E([(xin, y_r2), (l3, y_r2), (l3, y_tp), (xs, y_tp)], "plan", "IN_ext_rebuilt", "P_te_prior")
    y_mc = overlap_y(b["IN_macro"], b["P_macro"], 0.45)
    E([(xin, y_mc), (xs, y_mc)], "impl", "IN_macro", "P_macro")
    # --- left lane
    xa = xs + 0.55
    E([(xa, b["P_ext_audit"].y0), (xa, b["P_te_prior"].y1)], "plan", "P_ext_audit", "P_te_prior")
    y_t0 = b["P_te_prior"].y1 - 0.13
    y_t1 = b["P_enc"].y0 + 0.13
    E([(xs + ws, y_t0), (xg, y_t0), (xg, y_t1), (xm, y_t1)], "plan", "P_te_prior", "P_enc")
    y_q0 = b["P_blocks"].y0 + 0.10
    y_q1 = b["P_proto"].y1 - 0.15
    E([(xm, y_q0), (xg, y_q0), (xg, y_q1), (xs + ws, y_q1)], "plan", "P_blocks", "P_proto")
    y_q2 = b["P_proto"].y0 + 0.13
    y_q3 = b["P_stack"].y1 - 0.11
    E([(xs + ws, y_q2), (xg, y_q2), (xg, y_q3), (xm, y_q3)], "plan", "P_proto", "P_stack")
    y_sm = overlap_y(b["P_stack"], b["P_macro"], 0.40)
    E([(xm, y_sm), (xs + ws, y_sm)], "impl", "P_stack", "P_macro")
    y_ecl = b["P_macro"].y0 + 0.07
    if not (y_ecl < b["P_stack"].y0 - 0.08 and b["O_ecl"].y0 + 0.08 < y_ecl < b["O_ecl"].y1 - 0.08):
        raise SystemExit("overview: no room for the R3 arrow under the st7 box")
    E([(xs + ws, y_ecl), (xo, y_ecl)], "impl", "P_macro", "O_ecl")
    # --- main lane
    xv = xm + 0.55
    for s, d in (("P_agg", "P_enc"), ("P_enc", "P_blocks"), ("P_blocks", "P_learners"),
                 ("P_learners", "P_stack")):
        E([(xv, b[s].y0), (xv, b[d].y1)], "final", s, d)
    # --- outputs: blue bus from st7 to PD and Kaggle; a report bus from it, solid grey to the evaluated st7
    #     post-hoc reports, dashed on to the Planned explanations (each segment takes the style of its box)
    x_bus, x_dbus = xm + wm + 0.09, xm + wm + 0.18
    y_s1 = b["P_stack"].yc + 0.02
    E([(xm + wm, y_s1), (x_bus, y_s1), (x_bus, b["O_pd"].yc), (xo, b["O_pd"].yc)], "final", "P_stack", "O_pd")
    E([(x_bus, b["O_kaggle"].yc), (xo, b["O_kaggle"].yc)], "final", "P_stack", "O_kaggle")
    dot(ax, reg, x_bus, b["O_kaggle"].yc, ACCENT)
    y_db = 0.5 * (b["O_kaggle"].y0 + b["O_decision"].y1)
    reports = ("O_decision", "O_calib", "O_explain")
    if [BOXES[k]["status"] for k in reports] != ["impl", "impl", "plan"]:
        raise SystemExit("overview: the report bus assumes O_decision, O_calib evaluated and O_explain Planned")
    E([(x_bus, y_db), (x_dbus, y_db), (x_dbus, b["O_calib"].yc)], "impl", "P_stack", None, head=False,
      name="report bus")
    E([(x_dbus, b["O_calib"].yc), (x_dbus, b["O_explain"].yc)], "plan", "P_stack", None, head=False,
      name="report bus (Planned part)")
    dot(ax, reg, x_bus, y_db, ACCENT)
    for k in reports:
        E([(x_dbus, b[k].yc), (xo, b[k].yc)], BOXES[k]["status"], None, k, name=f"report bus->{k}")

    legend_row(ax, reg, M, 0.265, (("final", LEGEND_FINAL),
                                   ("impl", "Evaluated, not a model component"),
                                   ("plan", "Planned; evaluated, not in final model")))
    _text(ax, reg, None, M, 0.075, CHALLENGES_SHORT, kind="legend", color=INK2)
    return fig, reg


# ----------------------------------------------------------------------------- figure 2: final model
def member_columns(st, inner_w):
    """Column offsets of the member table: widest cell per column, slack spread evenly."""
    rows = [item[1] for k in FAMILIES for item in BOXES[k]["lines"]]
    widths = [max(text_width(st, r[i]) for r in rows) for i in range(6)]
    for text, ci in _MEMBER_HEAD:
        widths[ci] = max(widths[ci], text_width(st, text))
    gap = (inner_w - 2 * st.pad_x - 0.05 - sum(widths)) / 5
    if gap < 0.12:
        raise SystemExit(f"member table too wide (gap {gap:.3f} in)")
    cols, x = [], 0.0
    for i, w in enumerate(widths):
        if i < 4:
            cols.append((x, "left"))
            x += w + gap
        else:
            x += w
            cols.append((x, "right"))
            x += gap
    for k in FAMILIES:
        BOXES[k]["cols"] = tuple(cols)
    BOXES["P_L_gbdt"]["head"] = _MEMBER_HEAD


FM_FOOT = ("OOF AUROC: pooled out-of-fold, 307,511 rows  ·  c_lr coef.: raw, per unit of member logit, "
           "all-row refit",
           "† pool includes the 10 legacy external cols (kept: f5v_noext 9, f5m_mlp 6, f5m_dae 4; f5m_tabm, f5m_lin: "
           "not logged)")


def final_model():
    st = FM
    em, M = st.em, 0.08
    x0, x1 = 0.40, st.W - M                      # content; the band labels sit in the left margin
    CW = x1 - x0
    g_row = 0.42                                 # vertical gap between rows that carry labelled arrows
    hb = lambda bid: box_height(st, spec_of(bid, "fm"))  # noqa: E731
    # ---- vertical plan (depth from the top edge), then the page height
    d_title = 0.27
    d_in = 0.42
    h_in = max(hb(k) for k in ("IN_app", "IN_rel", "IN_ext_legacy"))
    d_r2 = d_in + h_in + g_row
    h_r2 = max(hb(k) for k in ("P_agg", "P_enc", "P_blocks"))
    d_fr = d_r2 + h_r2 + g_row + 0.06
    fr_head = st.pad_top + st.asc + st.desc + 0.07
    fam_gap = 0.055
    h_fams = sum(hb(k) for k in FAMILIES) + fam_gap * (len(FAMILIES) - 1)
    h_foot = len(FM_FOOT) * st.pitch + 0.05
    h_fr = fr_head + h_fams + h_foot + st.pad_bot + 0.02
    d_st = d_fr + h_fr + 0.32
    h_st = hb("P_stack")
    d_out = d_st + h_st + 0.28
    h_out = max(hb(k) for k in ("O_pd", "O_kaggle", "O_post"))
    d_leg = d_out + h_out + 0.24
    H = round(d_leg + 2 * st.pitch + 0.10 + 0.02, 3)
    fig, ax = new_page(st, H)
    reg = Registry(st=st, variant="fm")
    Y = lambda d: H - d  # noqa: E731

    _text(ax, reg, None, M, Y(d_title),
          "Final model st7: inputs, 11 level-1 learners and the cross-fitted logistic combiner c_lr",
          fontsize=st.fs_fig, fontweight="bold")
    b = {}
    D = lambda bid, x, d, w, **k: b.__setitem__(bid, draw_box(ax, reg, bid, x, Y(d), w, **k))  # noqa: E731
    # ---- input row
    w_app, w_rel = 2.08, 2.57
    w_leg = CW - w_app - w_rel - 2 * 0.14
    D("IN_app", x0, d_in, w_app)
    D("IN_rel", x0 + w_app + 0.14, d_in, w_rel)
    D("IN_ext_legacy", x1 - w_leg, d_in, w_leg)
    # ---- row 2: aggregation -> encodings -> blocks
    w_agg, w_enc = 2.30, 2.70
    w_blk = CW - w_agg - w_enc - 2 * 0.26
    D("P_agg", x0, d_r2, w_agg)
    D("P_enc", x0 + w_agg + 0.26, d_r2, w_enc)
    D("P_blocks", x1 - w_blk, d_r2, w_blk)
    # ---- learner frame with the four families
    member_columns(st, CW - 2 * 0.10)
    D("G_learners", x0, d_fr, CW)
    reg.children["G_learners"] = list(FAMILIES)
    d = d_fr + fr_head
    for k in FAMILIES:
        D(k, x0 + 0.10, d, CW - 0.20, border=False)
        d += hb(k) + fam_gap
    yb = b["P_L_views"].y0 - 0.05
    for line in FM_FOOT:
        yb -= st.pitch
        _text(ax, reg, "G_learners", x0 + 0.10 + st.pad_x, yb + st.desc, line, color=INK2)
    gb = b["G_learners"]
    gb.y0 = min(gb.y0, yb - st.pad_bot)
    # resize the frame patch to hold the footnotes (the patch was drawn with the title-only height)
    reg.patches["G_learners"].set_bounds(gb.x0, gb.y0, gb.w, gb.h)
    # ---- st7 and outputs
    D("P_stack", x0, d_st, CW)
    w_pd, w_kg = 2.20, 2.20
    w_post = CW - w_pd - w_kg - 2 * 0.18
    D("O_pd", x0, d_out, w_pd)
    D("O_kaggle", x0 + w_pd + 0.18, d_out, w_kg)
    D("O_post", x1 - w_post, d_out, w_post)

    E = lambda pts, style, s, d, **k: draw_edge(ax, reg, pts, style, s, d, **k)  # noqa: E731
    yi0 = b["IN_rel"].y0                          # lowest input bottom
    y_mid = 0.5 * (yi0 + b["P_agg"].y1)
    # inputs -> row 2
    xa = b["IN_app"].xc
    E([(xa, b["IN_app"].y0), (xa, b["P_agg"].y1)], "final", "IN_app", "P_agg")
    xr0, xr1 = b["IN_rel"].x0 + 0.45, b["P_agg"].x1 - 0.30
    E([(xr0, b["IN_rel"].y0), (xr0, y_mid), (xr1, y_mid), (xr1, b["P_agg"].y1)], "final", "IN_rel", "P_agg")
    label(ax, reg, xr0 + 0.08, y_mid + 0.06, "6 tables, aggregated without labels")
    xl = 0.5 * (max(b["P_enc"].x0, b["IN_ext_legacy"].x0) + min(b["P_enc"].x1, b["IN_ext_legacy"].x1))
    E([(xl, b["IN_ext_legacy"].y0), (xl, b["P_enc"].y1)], "final", "IN_ext_legacy", "P_enc")
    label(ax, reg, xl + 0.08, y_mid - 0.03, "10 cols appended before encoding")
    # row 2 flows
    y_ae = b["P_agg"].y1 - 0.30
    E([(b["P_agg"].x1, y_ae), (b["P_enc"].x0, y_ae)], "final", "P_agg", "P_enc")
    y_eb = b["P_blocks"].y1 - 0.30
    E([(b["P_enc"].x1, y_eb), (b["P_blocks"].x0, y_eb)], "final", "P_enc", "P_blocks")
    y_byp = b["P_enc"].y0 - 0.13
    xb0, xb1 = b["P_agg"].x1 - 0.45, b["P_blocks"].x0 + 0.40
    E([(xb0, b["P_agg"].y0), (xb0, y_byp), (xb1, y_byp), (xb1, b["P_blocks"].y0)], "final", "P_agg", "P_blocks")
    label(ax, reg, xb0 + 0.10, y_byp - 0.17, "v2 block (790 cols) joined unencoded")
    xd = b["P_blocks"].x1 - 0.55
    E([(xd, b["P_blocks"].y0), (xd, gb.y1)], "final", "P_blocks", "G_learners")
    label(ax, reg, xd - 0.08, gb.y1 + 0.10, "fold blocks", ha="right")
    # frame -> st7 -> outputs
    xs7 = x0 + 0.9
    E([(xs7, gb.y0), (xs7, b["P_stack"].y1)], "final", "G_learners", "P_stack")
    label(ax, reg, xs7 + 0.08, 0.5 * (gb.y0 + b["P_stack"].y1) - 0.04, "11 OOF member logits")
    for k in ("O_pd", "O_kaggle", "O_post"):           # each arrow takes the style of its output box
        xk = b[k].x0 + 0.6
        E([(xk, b["P_stack"].y0), (xk, b[k].y1)], BOXES[k]["status"], "P_stack", k)
    # band labels in the left margin
    for name, top, bot in (("INPUT", b["IN_app"].y1, yi0), ("PROCESS", b["P_agg"].y1, b["P_stack"].y0),
                           ("OUTPUT", b["O_pd"].y1, min(b[k].y0 for k in ("O_pd", "O_kaggle", "O_post")))):
        ax.add_line(Line2D([0.31, 0.31], [bot, top], color=INK2, lw=0.8, zorder=1.5))
        _text(ax, reg, None, 0.17, 0.5 * (top + bot), name, kind="band", fontweight="bold", color=INK2,
              rotation=90, va="center", ha="center")
    yl = Y(d_leg)
    # legend: only the styles drawn in this figure (O_post is an evaluated report box; its italic lines carry the
    # one Planned part, st7 explanations)
    used = [st_ for st_ in ("final", "impl", "plan") if any(BOXES[k]["status"] == st_ for k in reg.drawn)]
    words = {"final": LEGEND_FINAL, "impl": "Evaluated, not a model component",
             "plan": "Planned for st7 (italic status line)"}
    legend_row(ax, reg, M, yl, [(s_, words[s_]) for s_ in used])
    for k, line in enumerate(CHALLENGES_FULL):
        _text(ax, reg, None, M, yl - (k + 1) * st.pitch - 0.02, line, kind="legend", color=INK2)
    return fig, reg


# ----------------------------------------------------------------------------- checks
def _rect_hits_segment(r, p, q, eps=0.004):
    """Liang-Barsky: does segment p-q pass through the interior of rect r=(x0,y0,x1,y1)?"""
    x0, y0, x1, y1 = r[0] + eps, r[1] + eps, r[2] - eps, r[3] - eps
    dx, dy = q[0] - p[0], q[1] - p[1]
    t0, t1 = 0.0, 1.0
    for pp, qq in ((-dx, p[0] - x0), (dx, x1 - p[0]), (-dy, p[1] - y0), (dy, y1 - p[1])):
        if abs(pp) < 1e-12:
            if qq < 0:
                return False
        else:
            t = qq / pp
            if pp < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
            if t0 > t1:
                return False
    return True


def _segments_cross(p1, p2, p3, p4, eps=1e-6):
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    d1, d2 = orient(p3, p4, p1), orient(p3, p4, p2)
    d3, d4 = orient(p1, p2, p3), orient(p1, p2, p4)
    return (d1 * d2 < -eps) and (d3 * d4 < -eps)


def _latex_plain(tex):
    """Caption text as printed: (text, mono) pieces; \\texttt is mono, math and escapes are simplified."""
    tex = re.sub(r"\\cref\{[^}]*\}", "Section 6.10", tex)        # cleveref prints "Section <n>" (main.tex)
    tex = re.sub(r"\\ref\{[^}]*\}", "3.2", tex).replace("~", "\u00a0").replace("--", "–")
    tex = re.sub(r"\$([^$]*)\$", lambda m: m.group(1).replace(r"\pm", "±").replace(r"\times", "×")
                 .replace(r"\Delta", "Δ").replace("^{", "").replace("}", "").replace("{", ""), tex)
    tex = tex.replace(r"\_", "_").replace(r"\%", "%").replace(r"\,", "\u2009")
    out, pos = [], 0
    for m in re.finditer(r"\\texttt\{([^}]*)\}", tex):
        out.append((tex[pos:m.start()], False))
        out.append((m.group(1), True))
        pos = m.end()
    out.append((tex[pos:], False))
    return out


def caption_lines(tex, label="Figure 3.2: "):
    """Lines of a 12 pt Times caption at TEXT_WIDTH_IN (greedy, no hyphenation, so it errs high).
    \\texttt is the fontspec default mono (Latin Modern Mono, 0.525 em per character)."""
    global _RENDER_FIG
    if _RENDER_FIG is None:
        _RENDER_FIG = plt.figure(figsize=(2, 2))
    r = _RENDER_FIG.canvas.get_renderer()
    fps = {w: FontProperties(family="Times New Roman", size=CAPTION_PT, weight=w) for w in ("normal", "bold")}

    def w_pt(s, weight="normal"):
        return r.get_text_width_height_descent(s, fps[weight], ismath=False)[0] / _RENDER_FIG.dpi * 72.0

    words, cur = [], []                              # each word: list of (text, mono)
    for text, mono in _latex_plain(tex):
        parts = text.split(" ")
        for k, part in enumerate(parts):
            if k > 0:
                words.append(cur)
                cur = []
            if part:
                cur.append((part, mono))
    words.append(cur)
    widths = [sum(len(t) * 0.525 * CAPTION_PT if m else w_pt(t) for t, m in wd) for wd in words if wd]
    space, line_w, n, x = 0.25 * CAPTION_PT, TEXT_WIDTH_IN * 72.0, 1, w_pt(label, "bold")
    for k, wd in enumerate(widths):
        add = wd if k == 0 else space + wd
        if x + add > line_w:
            n, x = n + 1, wd
        else:
            x += add
    return n


def page_fit(name, W, H):
    """Height of figure + caption at \\textwidth (in), its caption lines, and the A4 text-block height."""
    n = caption_lines(CAPTIONS[name])
    return H * TEXT_WIDTH_IN / W + (CAPTION_SKIP_PT + n * CAPTION_LEAD_PT) / 72.0, n


def words_in_boxes(reg):
    n = 0
    for o, t, kind in reg.texts:
        if o is not None and o in BOXES and kind != "chip":
            n += sum(1 for w in t.get_text().split() if re.search(r"[A-Za-z0-9]", w))
    return n


def check_layout(fig, reg, name, H):
    st = reg.st
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.dpi_scale_trans.inverted()
    probs = []
    parent = {c: p for p, cs in reg.children.items() for c in cs}

    def ext(a):
        bb = a.get_window_extent(r).transformed(inv)
        e = [bb.x0, bb.y0, bb.x1, bb.y1]
        patch = a.get_bbox_patch() if hasattr(a, "get_bbox_patch") else None
        if patch is not None:
            pb = patch.get_window_extent(r).transformed(inv)
            e = [min(e[0], pb.x0), min(e[1], pb.y0), max(e[2], pb.x1), max(e[3], pb.y1)]
        return e

    def inter(a, c, tol=0.0):
        return a[0] < c[2] - tol and c[0] < a[2] - tol and a[1] < c[3] - tol and c[1] < a[3] - tol

    texts = [(o, t.get_text(), ext(t), t, kind) for o, t, kind in reg.texts]
    boxes = {k: (v.x0, v.y0, v.x1, v.y1) for k, v in reg.boxes.items()}
    for o, s, e, t, kind in texts:
        if t.get_fontsize() * TEXT_WIDTH_IN / st.W < MIN_PRINT_PT - 1e-9:
            probs.append(f"font {t.get_fontsize()} pt prints below {MIN_PRINT_PT} pt at {TEXT_WIDTH_IN} in: {s!r}")
        if not (0.03 <= e[0] and e[2] <= st.W - 0.03 and 0.03 <= e[1] and e[3] <= H - 0.03):
            probs.append(f"outside figure: {s!r} {e}")
        if o is not None:
            bx = boxes[o]
            if not (e[0] >= bx[0] + 0.04 and e[2] <= bx[2] - 0.04 and e[1] >= bx[1] + 0.01 and e[3] <= bx[3] - 0.01):
                probs.append(f"text leaves box {o}: {s!r} text {['%.3f' % v for v in e]} box {bx}")
            for c in reg.children.get(o, []):
                if inter(e, boxes[c], -0.01):
                    probs.append(f"frame text on child box {c}: {s!r}")
        else:
            for k, bx in boxes.items():
                if inter(e, bx, -0.02):
                    probs.append(f"free text on box {k}: {s!r}")
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if inter(texts[i][2], texts[j][2], -0.006):
                probs.append(f"texts overlap: {texts[i][1]!r} / {texts[j][1]!r}")
    keys = list(boxes)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, c = keys[i], keys[j]
            if parent.get(a) == c or parent.get(c) == a:
                continue
            if inter(boxes[a], boxes[c], -0.05):
                probs.append(f"boxes overlap or touch: {a} / {c}")
    segs = []
    for pts, src, dst, nm, _style in reg.edges:
        ends = {src, dst, parent.get(src), parent.get(dst)} - {None}
        for p, q in zip(pts[:-1], pts[1:]):
            segs.append((nm, p, q))
            for k, bx in boxes.items():
                if k in ends:
                    continue
                if _rect_hits_segment(bx, p, q):
                    probs.append(f"edge {nm} crosses box {k}")
            for o, s, e, t, kind in texts:
                if o in (src, dst) and o is not None and kind != "chip":
                    continue
                if _rect_hits_segment((e[0] - 0.015, e[1] - 0.015, e[2] + 0.015, e[3] + 0.015), p, q, eps=0.0):
                    probs.append(f"edge {nm} touches text {s!r}")
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            if segs[i][0] == segs[j][0]:
                continue
            if _segments_cross(segs[i][1], segs[i][2], segs[j][1], segs[j][2]):
                probs.append(f"edges cross: {segs[i][0]} / {segs[j][0]}")
    # an arrow running along the outside of a box border, closer than MIN_EDGE_GAP, reads as a doubled border
    ends_of = {nm: {src, dst, parent.get(src), parent.get(dst)} - {None} for _, src, dst, nm, _ in reg.edges}
    for nm, p, q in segs:
        vertical = abs(p[0] - q[0]) < 1e-9
        if not vertical and abs(p[1] - q[1]) > 1e-9:
            continue
        for k, bx in boxes.items():
            if k in ends_of[nm] or k.startswith("legend_"):
                continue
            if vertical:
                along = min(max(p[1], q[1]), bx[3]) - max(min(p[1], q[1]), bx[1])
                gap = bx[0] - p[0] if p[0] <= bx[0] else p[0] - bx[2] if p[0] >= bx[2] else -1
            else:
                along = min(max(p[0], q[0]), bx[2]) - max(min(p[0], q[0]), bx[0])
                gap = bx[1] - p[1] if p[1] <= bx[1] else p[1] - bx[3] if p[1] >= bx[3] else -1
            if along > 0.02 and 0 <= gap < MIN_EDGE_GAP - 1e-9:
                probs.append(f"edge {nm} runs {along:.2f} in along box {k} only {gap:.3f} in from its border")
    # page fit: figure at \textwidth + caption (one spare line for the line-count estimate) <= A4 text block
    tot, n_cap = page_fit(name, st.W, H)
    if tot + CAPTION_LEAD_PT / 72.0 > TEXT_HEIGHT_IN:
        probs.append(f"figure + {n_cap}-line caption = {tot:.2f} in (+1 spare line) exceeds the {TEXT_HEIGHT_IN}-in "
                     "text block")
    if words_in_boxes(reg) > WORD_BUDGET[name]:
        probs.append(f"{words_in_boxes(reg)} words in boxes, budget {WORD_BUDGET[name]}")
    for p in probs:
        print(f"[{name}] {p}")
    sizes = sorted({t.get_fontsize() for _, t, _ in reg.texts})
    print(f"[{name}] canvas {st.W} x {H} in; font sizes {sizes} pt; at {TEXT_WIDTH_IN} in the smallest prints at "
          f"{min(sizes) * TEXT_WIDTH_IN / st.W:.2f} pt, on a {SLIDE_W_IN}-in slide at "
          f"{min(sizes) * SLIDE_W_IN / st.W:.1f} pt; {words_in_boxes(reg)} words in boxes; {len(reg.drawn)} boxes")
    print(f"[{name}] page fit: {H * TEXT_WIDTH_IN / st.W:.2f} in figure + {n_cap}-line caption = {tot:.2f} in of "
          f"{TEXT_HEIGHT_IN} in ({len(CAPTIONS[name].split())} caption words)")
    return probs


# ----------------------------------------------------------------------------- source check
def _box_text(bid, variant):
    s = spec_of(bid, variant)
    parts = [s["title"], s.get("inline", "")]
    for item in s["lines"]:
        if isinstance(item, str):
            parts.append(item)
        elif item[0] == "cols":
            parts.append(" | ".join(item[1]))
        else:
            parts.append(" ".join(item[1:]))
    return "\n".join(parts)


def verify_against_repo():
    """Stop if a number drawn in a box no longer matches its repository source."""
    bad, warn, done = [], [], 0

    def need(cond, msg):
        nonlocal done
        done += 1
        if not cond:
            bad.append(msg)

    def jload(rel):
        p = ROOT / rel
        if not p.exists():
            bad.append(f"{rel} not found")
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    um = lambda s: s.replace("-", "−")  # noqa: E731  (the boxes print a true minus sign)
    s = jload("results/push/stack/st7/summary.json")
    if s:
        members = {c[0]: c for k in FAMILIES for _, c in BOXES[k]["lines"]}
        need(sorted(s["members"]) == sorted(members), "st7 members differ from the family boxes")
        for m, cells in members.items():
            need(f"{s['member_auroc'][m]:.5f}" == cells[4], f"{m} AUROC {s['member_auroc'][m]:.5f} vs {cells[4]}")
            need(um(f"{s['c_lr_coefficients'][m]:+.3f}") == cells[5],
                 f"{m} c_lr coef {s['c_lr_coefficients'][m]:+.3f} vs {cells[5]}")
            seeds = s["member_folds"][m]["1"]
            want = "–" if m == "nn" else ", ".join(str(v) for v in sorted(seeds, key=lambda v: (v != 42, v)))
            need(want == cells[3], f"{m} seeds {want} vs {cells[3]}")
        fit = s["all_rows_fit"]["c_lr"]
        raw = dict(zip(s["members"], fit["coef_raw"])) if "coef_raw" in fit else None
        if raw:
            need(all(abs(raw[m] - s["c_lr_coefficients"][m]) < 1e-12 for m in raw),
                 "c_lr_coefficients are not the raw all-row coefficients")
        txt = _box_text("P_stack", "fm")
        for k, v in s["combiners"].items():
            need(f"{k} {v['auroc']:.5f}" in txt, f"combiner {k} {v['auroc']:.5f} not in the st7 box")
        cl = s["combiners"]["c_lr"]
        vb, vu = cl["vs_best_member"], cl["vs_u1"]
        need(f"{vb['delta']:+.5f} vs the best member ({s['best_member']}), DeLong p {vb['p']:.1e}" in txt,
             "c_lr vs best member changed")
        need(f"{vu['delta']:+.5f} vs U1" in _box_text("O_pd", "fm"), "c_lr vs U1 changed")
        need(f"pooled OOF AUROC {vu['auc2']:.5f}" in CAPTIONS["ipo_final_model"]
             and abs(vu["auc2"] - s["u1_auroc_same_rows"]) < 1e-12, "U1 pooled OOF AUROC in the caption changed")
        for v in ("ov", "fm"):
            need(f"pooled OOF AUROC{chr(10) if v == 'ov' else ' '}{cl['auroc']:.5f}" in _box_text("O_pd", v),
                 "st7 pooled AUROC changed")
        need(s["chosen"] == "c_lr" and s["C"] == 1.0 and "(C 1.0)" in txt, "chosen combiner or C changed")
        need(s["n_rows"] == 307511 and s["n_pos"] == 24825 and s["test"]["rows"] == 48744, "row counts changed")
        s8 = jload("results/push/stack/st8/summary.json")
        if s8:
            need(sorted(s8["members"]) == sorted(s["members"] + ["f5m_proto", "f5m_ricl"]),
                 "st8 is no longer st7 + f5m_proto + f5m_ricl")
            d8 = s8["combiners"]["c_lr"]["auroc"] - cl["auroc"]
            need(um(f"pooled {d8:+.5f}") in _box_text("P_proto", "ov")
                 and f"pooled AUROC ${d8:+.5f}$" in CAPTIONS["ipo_overview"], f"st8 - st7 pooled {d8:+.6f} not drawn")
        p = ROOT / "results/push_queue12.log"
        lines = p.read_text(encoding="utf-8").splitlines() if p.exists() else []
        hit = [ln for ln in lines if ln.startswith("st8 - st7 [pooled]")]
        need(len(hit) == 1 and hit[0].endswith("p=0.847") and "-0.00001" in hit[0]
             and "$p = 0.847$" in CAPTIONS["ipo_overview"],
             "results/push_queue12.log no longer reports st8 - st7 pooled -0.00001, p=0.847")
    p = ROOT / "tables/kaggle_submissions.csv"
    if p.exists():
        rows = [r for r in csv.DictReader(p.open(encoding="utf-8")) if r["model"] == "st7"]
        need(len(rows) == 1 and f"public {rows[0]['public_lb']}" in _box_text("O_kaggle", "fm")
             and f"private {rows[0]['private_lb']}" in _box_text("O_kaggle", "ov"), "st7 Kaggle scores changed")
    else:
        bad.append("tables/kaggle_submissions.csv not found")
    p = ROOT / "tables/external_tost.csv"
    if p.exists():
        rows = list(csv.DictReader(p.open(encoding="utf-8")))
        arms = [r for r in rows if r["holm_family"] == "arms (LightGBM default)"]
        need(len(arms) == 6 and all(r["label"] == "equivalent" for r in arms), "R1 arm labels changed")
        need(all(float(r["delta_margin"]) == 0.001 for r in arms)
             and "TOST ±0.001" in _box_text("P_ext_audit", "ov")
             and r"$\pm0.001$ AUROC (TOST)" in CAPTIONS["ipo_overview"],
             "R1 margin is no longer 0.001")
        helps = [r for r in rows if r["label"] == "helps"]
        need(len(helps) == 1 and helps[0]["learner"].startswith("WoE scorecard (b)")
             and f"helps (${float(helps[0]['delong_delta']):+.6f}$)" in CAPTIONS["ipo_overview"],
             "R1.4 'helps' row (WoE scorecard (b), delong_delta) changed or not in the overview caption")
    else:
        bad.append("tables/external_tost.csv not found")
    names = jload("results/push/cache/fold1_names.json")
    if names:
        legacy = ["ext_cpi_mean", "ext_cpi_volatility", "ext_macro_stress_index", "ext_occ_wage_index",
                  "ext_occ_wage_volatility", "applicant_income_to_ext_occ_ratio", "ext_oecd_annual_wage_benchmark",
                  "net_disposable_income_after_col", "ext_source_mean_x_occ_wage_ratio",
                  "annuity_to_net_disposable_income"]
        need(len(names) == 696 and names[313:323] == legacy, "base block size or legacy columns changed")
        need(not any("ext2" in n for n in names), "an ext2_ column is now in the base block")
    for tag, nf in (("f5_v3", 1531), ("f5_v2lllpd_lr02", 1519), ("f5v_noext", 1461), ("f5v_hist", 785)):
        info = jload(f"results/push/runs/{tag}/info.json")
        if info:
            need(info["folds"]["1"]["n_features"] == nf, f"{tag} n_features changed")
    info = jload("results/push/runs/f5v_hist/info.json")
    if info:
        a = info.get("args", {})
        need("v2" in str(a.get("blocks")) and "ll" in str(a.get("blocks")) and "a2_" in str(a.get("drop")),
             "f5v_hist is no longer v2 (without a2_) + ll")
    p = ROOT / "results/eda/eda_summary_stats.csv"
    if p.exists():
        rows = {r["table"]: int(r["rows"]) for r in csv.DictReader(p.open(encoding="utf-8"))}
        for v in ("ov", "fm"):
            for it in spec_of("IN_rel", v)["lines"]:
                if isinstance(it, tuple) and it[0] == "row":
                    nm = it[1].rstrip(" *")
                    nm = {"installments": "installments_payments"}.get(nm, nm)
                    need(f"{rows.get(nm, -1):,}" == it[2], f"{nm} rows changed ({v})")
        need(rows.get("application_train") == 307511, "application_train row count changed")
    else:
        bad.append("results/eda/eda_summary_stats.csv not found")
    # R3 (Evaluated as a scenario overlay): pre-specification, inputs and the four outputs
    p = ROOT / "configs/macro_overlay.yaml"
    pre = p.read_text(encoding="utf-8") if p.exists() else ""
    need(all(c in pre for c in ("npl: FB.AST.NPER.ZS", "unemployment: SL.UEM.TOTL.ZS", "inflation: FP.CPI.TOTL.ZG",
                                "baseline: CZE", "sensitivity: [USA, RUS, KAZ, SVK, POL]")),
         "configs/macro_overlay.yaml: series codes or countries changed")
    raw = ROOT / "data/external/macro_r3/raw"
    need(raw.is_dir() and len(list(raw.glob("worldbank_*_*.json"))) == 18, "R3 series: expected 18 World Bank files")
    for rel in ("src/macro_overlay.py", "tables/macro_scenarios.csv", "figures/macro_scenario_ecl.pdf",
                "results/revision/r3_macro/summary.json"):
        need((ROOT / rel).exists(), f"R3 output {rel} missing, but R3 is drawn as Evaluated")
    try:
        r3 = json.loads((ROOT / "results/revision/r3_macro/summary.json").read_text(encoding="utf-8"))
        need("not validated" in r3.get("label", "") and "NOT a model feature" in r3.get("label", ""),
             "R3 summary label no longer says 'NOT a model feature; not validated'")
    except (OSError, ValueError) as exc:          # the R3 files are being edited by a parallel session
        warn.append(f"R3 summary.json unreadable now ({exc}); status not re-checked")
    # both R3 process/output boxes and the caption carry the 'not validated' caveat
    def status_of(bid):
        return " ".join(it[1] for it in BOXES[bid]["lines"] if isinstance(it, tuple) and it[0] == "st")
    need("not validated" in status_of("P_macro") and "not validated" in status_of("O_ecl")
         and "not validated on Home Credit labels" in CAPTIONS["ipo_overview"],
         "an R3 box or the overview caption lost the 'not validated' caveat")
    # R2 (done 2026-12-26 22:42; post-run analyse fixes 2026-12-27, summary.json post_run_changes). The external
    # TE prior box and the overview caption carry the R2.3 full-data result (T - I, LightGBM default, 10 seeds) and
    # the caption the pre-registered reading of the WoE scorecard (b) controls (amendment 1).
    need(status_of("P_te_prior") == "Evaluated, not in final model" and BOXES["P_te_prior"]["status"] == "plan",
         "P_te_prior must read 'Evaluated, not in final model' and be drawn dashed (R2.3 done, not in st7)")
    r2 = jload("results/revision/r2/summary.json")
    if r2:
        tp = r2["full"]["te_prior"]
        d, lab, nse = tp["delta"], tp["label"], len(tp["seeds"])
        need(lab == "equivalent" and tp["delta_margin"] == 0.001 and tp["seed_check"] == "ok" and nse == 10
             and tp["arm_I_source"] == "r1", "R2.3 te_prior label, margin, seed check or seeds changed")
        need(um(f"Δ {d:+.6f}: {lab}") in _box_text("P_te_prior", "ov"),
             f"R2.3 delta {d:+.6f} / label {lab} not in the P_te_prior box")
        need(f"$\\Delta$AUROC ${d:+.6f}$ vs internal-only (LightGBM, {nse} seeds), {lab} within "
             f"$\\pm{tp['delta_margin']:g}$" in CAPTIONS["ipo_overview"],
             "R2.3 delta, seeds or label not in the overview caption")
        p = ROOT / "tables/external_te_prior.csv"
        rows = list(csv.DictReader(p.open(encoding="utf-8"))) if p.exists() else []
        need(len(rows) == 1 and abs(float(rows[0]["delong_delta"]) - d) < 1e-15 and rows[0]["label"] == lab
             and rows[0]["arm"] == "T" and rows[0]["reference"] == "I" and rows[0]["n_seeds"] == "10"
             and rows[0]["learner"].startswith("LightGBM default"),
             "tables/external_te_prior.csv no longer matches results/revision/r2/summary.json full.te_prior")
        w = r2["woe_b_controls"]
        need(w["reading"] == "The WoE (b) gain comes from internal information forced into the list, not from "
             "external content" and w["reading_basis"]["rule_met"] == "internal information"
             and w["primary"]["H1"]["label"] == "equivalent" and w["primary"]["H2"]["label"] == "helps, < delta",
             "R2 woe_b_controls reading or H1 / H2 labels changed")
        need("the pre-registered reading of its exact controls is that the gain comes from internal information"
             " forced into the scorecard's variable list, not from external content" in CAPTIONS["ipo_overview"],
             "the WoE (b) control reading is not in the overview caption")
        tost = ROOT / "tables/external_tost.csv"
        if tost.exists():
            hr = [r for r in csv.DictReader(tost.open(encoding="utf-8")) if r["label"] == "helps"]
            need(len(hr) == 1 and abs(w["r1_woe_b_minus_woe_I"] - float(hr[0]["delong_delta"])) < 1e-12,
                 "R2 woe_b_controls.r1_woe_b_minus_woe_I differs from the R1 'helps' row")
    # N1 st7 post-hoc analyses (done 2026-12-27): the overview report boxes say 'Evaluated for st7' and O_pd draws
    # the st7 PR-AUC only while the N1 summary is a reported full run with passing checks and parity
    n1 = jload("results/revision/r6_n1/summary.json")
    if n1:
        need(n1.get("reported_result") is True and n1.get("smoke") is False and n1["checks"]["all_pass"]
             and n1["alignment"]["all_pass"] and n1["parity"]["n_fail"] == 0,
             "results/revision/r6_n1/summary.json is not a reported full run with passing checks")
        for rel in ("tables/st7_posthoc_approve80.csv", "tables/st7_posthoc_calibration.csv",
                    "tables/st7_posthoc_h7_subgroups.csv", "tables/st7_posthoc_i8_calibration.csv"):
            need((ROOT / rel).exists(), f"N1 output {rel} missing, but the st7 reports are drawn as Evaluated")
        p = ROOT / "tables/st7_posthoc_approve80.csv"
        rows = [r for r in csv.DictReader(p.open(encoding="utf-8")) if r["model"] == "st7"
                and r["population"] == "all"] if p.exists() else []
        prs = {f"{float(r['PR-AUC']):.5f}" for r in rows}
        aus = {f"{float(r['AUROC']):.5f}" for r in rows}
        need(len(prs) == 1 and aus == {"0.80500"}, "st7 PR-AUC / AUROC rows in tables/st7_posthoc_approve80.csv changed")
        if len(prs) == 1:
            pr = prs.pop()
            need(f"PR-AUC {pr}" in _box_text("O_pd", "ov") and f"pooled OOF PR-AUC {pr}" in _box_text("O_pd", "fm"),
                 f"st7 PR-AUC {pr} not in the O_pd boxes")
    need(bool(n1) and status_of("O_decision") == "Evaluated for st7" and status_of("O_calib") == "Evaluated for st7"
         and BOXES["O_decision"]["status"] == BOXES["O_calib"]["status"] == BOXES["O_post"]["status"] == "impl",
         "O_decision / O_calib / O_post must be drawn as evaluated st7 reports (N1 done)")
    # st7 explanations. SHAP and medoid profiles of st7 itself: Planned (overview O_explain, dashed). N2 distillation
    # (configs/st7_distill.yaml, runner commit 3c3f2e8; fold-1 time gate stopped it on 2026-12-27, resumed with
    # --accept-gate after the team's go-ahead, results/revision/r6_n2/gate.json) finished at 16:00 (results commit
    # c365ea1). Its leak-adjusted H2 (L_soft - st7) and H4 (E_soft - U1) are both 'not equivalent', so no student
    # is adopted and the final-model O_post line says 'distillation: evaluated, not adopted'.
    need(status_of("O_explain") == "Planned for st7" and BOXES["O_explain"]["status"] == "plan",
         "O_explain (SHAP, medoid profiles of st7) must stay 'Planned for st7' and dashed")
    gate = jload("results/revision/r6_n2/gate.json")
    if gate:
        need(gate.get("smoke") is False and gate.get("checks_ok") is True and gate.get("accept_gate_flag") is True
             and gate.get("decision") == "passed", "results/revision/r6_n2/gate.json: N2 is no longer a full run "
             "resumed with --accept-gate after a passed check (review the O_post 'result pending' line)")
    n2 = jload("results/revision/r6_n2/summary.json")
    need(bool(n2), "results/revision/r6_n2/summary.json missing, but O_post draws N2 as evaluated")
    if n2:
        lat = n2.get("leak_adjusted_tests", {})
        need(n2.get("smoke") is False and str(n2.get("finished_at", "")).startswith("2026-12-27"),
             "results/revision/r6_n2/summary.json is no longer the full N2 run of 2026-12-27")
        need(lat.get("H2", {}).get("tost_label") == "not equivalent"
             and lat.get("H4", {}).get("tost_label") == "not equivalent",
             "N2 leak-adjusted H2 / H4 labels changed: review O_post 'distillation: evaluated, not adopted'")
    need(status_of("O_post").endswith("distillation: evaluated, not adopted"),
         "N2 has a result: O_post must say 'distillation: evaluated, not adopted'")
    # vocabulary: all three status words are visible in the overview (legend + status lines)
    ov_words = LEGEND_FINAL + " " + " ".join(status_of(b) for b in BOXES)
    need(all(w in ov_words for w in ("Implemented", "Evaluated", "Planned")), "a status word is missing")
    # explanations: SHAP for U1 (FE6) and the R6 LightGBM, medoid pilot only
    fe6 = jload("results/findings/fe6_shap_stability_full/20261206T015106Z/summary.json")
    if fe6:
        need(fe6.get("n_cells") == 15, "FE6 no longer has 15 U1 pipelines")
    meta = jload("results/runs/20261205T164039Z_posthoc_full/run_meta.json")
    if meta:
        a = meta["args"]
        need(a.get("medoid_folds") == [1] and a.get("feature_sample_frac") == 0.05
             and "065127Z_predict_kaggle/pipelines" in str(a.get("pipelines_dir")), "posthoc_full settings changed")
        med = ROOT / "results/runs/20261205T164039Z_posthoc_full/medoid_profiles.csv"
        need(med.exists() and sum(1 for _ in med.open(encoding="utf-8")) == 31, "medoid pilot is no longer 30 rows")
    # the report's two IPO captions must equal CAPTIONS (= ipo_facts.json suggested_captions); a warning, not a stop,
    # because report/latex/ is edited by other sessions
    tex = ROOT / "report/latex/sections/03_problem_setting.tex"
    if tex.exists():
        body = tex.read_text(encoding="utf-8")
        for stem, cap in CAPTIONS.items():
            if "\\caption{" + cap + "}" not in body:
                warn.append(f"the {stem} caption in report/latex/sections/03_problem_setting.tex differs from "
                            f"CAPTIONS['{stem}'] (update both)")
    for w in warn:
        print("verify WARNING:", w)
    if bad:
        raise SystemExit("verify_against_repo failed:\n  " + "\n  ".join(bad))
    print(f"verify_against_repo: {done} checks passed")


# ----------------------------------------------------------------------------- facts snapshot
DRAWN_AS = {
    "final": "thick (2.0 pt) solid blue #257de0 border: part of the final model st7",
    "impl": "thin (0.9 pt) solid light grey #8a8a8a border: evaluated analysis, not a model component",
    "plan": "thin (0.9 pt) dashed light grey #8a8a8a border: Planned, or evaluated and not in the final model "
            "(the italic status line says which)",
}


def _lines_for_json(spec):
    out = []
    for item in spec["lines"]:
        if isinstance(item, str):
            out.append(item)
        elif item[0] == "st":
            out.append(f"[status line] {item[1]}")
        elif item[0] == "cols":
            out.append(" | ".join(item[1]))
        elif item[0] == "row":
            out.append(f"{item[1]}: {item[2]}")
        else:
            out.append(item[1])
    return out


def write_facts_snapshot(runs):
    facts = json.loads(FACTS.read_text(encoding="utf-8"))
    used = {}
    for stem, reg, H in runs:
        for bid in reg.drawn:
            used.setdefault(bid, []).append((stem, reg.variant))
    boxes = {}
    for bid, figs in used.items():
        base = BOXES[bid]
        entry = {"figures": [f for f, _ in figs], "status": base["status"],
                 "drawn_as": DRAWN_AS[base["status"]] if base["fill"] != "family"
                 else "borderless sub-panel inside the thick blue learner frame (part of st7)",
                 "fill": {"process": "#efefef (process)", "io": "#ffffff (input/output)",
                          "family": "#efefef (member family)"}[base["fill"]],
                 "challenge_tag": base.get("tag"), "facts": base.get("facts", [])}
        for stem, variant in figs:
            s = spec_of(bid, variant)
            key = "overview" if variant == "ov" else "final_model"
            entry[key] = {"title": s["title"] + (f" · {s['inline']}" if s.get("inline") else ""),
                          "tag": s.get("tag"), "lines": _lines_for_json(s)}
        if bid in FAMILIES:
            entry["table_columns"] = ["member", "model", "inputs", "seeds", "OOF AUROC (pooled, 307,511 rows)",
                                      "c_lr coef. (raw, per unit of member logit, all-row refit)"]
        boxes[bid] = entry
    figures = {}
    for stem, reg, H in runs:
        sizes = sorted({t.get_fontsize() for _, t, _ in reg.texts})
        tot, n_cap = page_fit(stem, reg.st.W, H)
        figures[stem] = {
            "file": f"figures/{stem}.pdf and .png (png at 200 dpi)",
            "size_in": [reg.st.W, H],
            "font_sizes_pt": sizes,
            "smallest_text_at_report_width_pt": round(min(sizes) * TEXT_WIDTH_IN / reg.st.W, 2),
            "smallest_text_on_13.333in_slide_pt": round(min(sizes) * SLIDE_W_IN / reg.st.W, 1),
            "words_in_boxes": words_in_boxes(reg),
            "page_fit_at_textwidth_in": {
                "figure": round(H * TEXT_WIDTH_IN / reg.st.W, 2), "caption_lines_estimate": n_cap,
                "figure_plus_caption": round(tot, 2), "text_block": TEXT_HEIGHT_IN,
                "rule": "H x 6.27 / W + (6 pt skip + caption lines x 14.5 pt) + 1 spare line <= 9.69 in; caption "
                        "lines estimated for 12 pt Times New Roman at 6.27 in (greedy, no hyphenation)"},
            "boxes": list(reg.drawn),
            "edges": [{"from": s, "to": d, "name": nm, "style": style} for _, s, d, nm, style in reg.edges],
        }
    facts["boxes"] = boxes
    facts["figures"] = figures
    facts["suggested_captions"] = dict(CAPTIONS)
    FACTS.write_text(json.dumps(facts, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("updated figures/src/ipo_facts.json (boxes, figures, suggested_captions)")


# ----------------------------------------------------------------------------- main
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    verify_against_repo()
    problems, runs = 0, []
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        for build, stem in ((overview, "ipo_overview"), (final_model, "ipo_final_model")):
            fig, reg = build()
            H = fig.get_size_inches()[1]
            problems += len(check_layout(fig, reg, stem, H))
            fig.savefig(OUT / f"{stem}.pdf", metadata={"CreationDate": None})   # no date: same drawing, same bytes
            fig.savefig(OUT / f"{stem}.png", dpi=200)
            plt.close(fig)
            runs.append((stem, reg, round(float(H), 3)))
            print(f"wrote figures/{stem}.pdf and .png")
        caught = [str(w.message) for w in wlist if "Glyph" in str(w.message) or "font" in str(w.message).lower()]
    for m in caught:
        print("font warning:", m)
    if problems or caught:
        sys.exit(f"{problems} layout problem(s), {len(caught)} font warning(s); ipo_facts.json not updated")
    write_facts_snapshot(runs)


if __name__ == "__main__":
    main()
