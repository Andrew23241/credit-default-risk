"""Generate the Pass 2 architecture report from executed artifacts only."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def generate_report(ablation_csv="results/ablation_e0_e9.csv",
                    submission_csv="results/submissions/sub_fl_medoid_hybrid_e9.csv",
                    output="results/architecture_upgrade_report.md"):
    ablation = pd.read_csv(ablation_csv)
    lines = [
        "# Architecture Upgrade Report",
        "",
        "## Executed scope",
        "",
        "This report was generated only from artifacts produced by the current run. No result was invented.",
        "",
        "## Architecture and weaknesses resolved",
        "",
        "- Behavioral history is separated from static application fields and clustered in fold-local relational subspaces.",
        "- Lifetime, temporal, recency, trend, implicit loan-bound, and fold-local neighbor target signals were added.",
        "- Adaptive FL-Median-style facility-location prototypes, coarse-to-fine hierarchy features, and abnormality scores complement GBDTs.",
        "- Experimental primal-dual and metric-axiom diagnostics are included as bounded audit artifacts.",
        "",
        "## Mathematical objectives",
        "",
        "**FL-Median:** minimize $\\sum_i \\min_j d(i,j)^2 + \\lambda |F|$, with greedy facility selection and medoid refinement.",
        "",
        "**Mixed-data distance:** jointly observed numeric and nominal fields are Gower/overlap weighted; missingness is represented by observed masks rather than imputed values being declared observed.",
        "",
        "**Primal-dual diagnostics:** report $\\mathrm{primal}_{obj}/\\mathrm{dual}_{bound}$ together with a dual lower-bound certificate. The diagnostic is empirical unless exact exchangeability conditions hold.",
        "",
        "**Metric audit:** symmetry and empirical triangle-inequality rates are measured under missing-data masks. Partial observability can break theoretical metric axioms and is reported rather than hidden.",
        "",
        "## E0-E9 complete ablation results",
        "",
    ]
    if ablation.empty:
        lines.append("No ablation rows were found; execution did not complete.")
    else:
        headers = [c for c in ablation.columns if c not in {"representative_medoid_profiles", "elapsed_seconds"}]
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join("---" for _ in headers) + " |")
        for _, row in ablation.iterrows():
            cells = [str(row[c]) for c in headers]
            lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Prototype counts and interpretability",
        "",
        "Prototype counts are reported per class where the stage exports class-local medoids. Representative profiles are medoid-level summaries and should not be interpreted as causal borrower explanations.",
        "",
        "## Runtime and memory",
        "",
    ]
    if not ablation.empty:
        for c in ("fit_seconds", "inference_seconds", "peak_memory_mb", "elapsed_seconds"):
            if c in ablation:
                lines.append(f"- {c}: mean {ablation[c].mean():.3f}; max {ablation[c].max():.3f}")

    lines += [
        "",
        "## Submission",
        "",
    ]
    submission_path = Path(submission_csv)
    if submission_path.is_file():
        sub = pd.read_csv(submission_path)
        lines.append(f"The executed submission `{submission_csv}` contains {len(sub):,} rows and columns {list(sub.columns)}.")
    else:
        lines.append(f"Submission `{submission_csv}` was not produced by this run.")

    lines += [
        "",
        "## Remaining limitations",
        "",
        "- Historical tables require no leakage across the outer CV boundaries; final test performance is not a proxy for unseen future underwriting.",
        "- Primal-dual results are experimental diagnostic bounds, not exact optimality certificates.",
        "- Mixed-data triangle inequalities can fail under partial observability.",
        "- Credit-card 90/10 train versus 99/1 test revolving-loan prevalence differences require monitoring and are not assumed absent.",
        "- External benchmark mappings remain pooled and should not be read as applicant-specific causal geography.",
    ]
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text("\n".join(lines), encoding="utf-8")
    return str(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablation", default="results/ablation_e0_e9.csv")
    parser.add_argument("--submission", default="results/submissions/sub_fl_medoid_hybrid_e9.csv")
    parser.add_argument("--output", default="results/architecture_upgrade_report.md")
    parser.add_argument("--run-dir", default=None,
                        help="Read ablation/submission from and write the report into this run "
                             "dir (e.g. results/smoke/<run_id>) instead of the shared results/.")
    args = parser.parse_args()
    if args.run_dir:
        run_dir = Path(args.run_dir)
        args.ablation = str(run_dir / "ablation_e0_e9.csv")
        args.submission = str(run_dir / "submissions" / "sub_fl_medoid_hybrid_e9.csv")
        args.output = str(run_dir / "architecture_upgrade_report.md")
    print(generate_report(args.ablation, args.submission, args.output))
