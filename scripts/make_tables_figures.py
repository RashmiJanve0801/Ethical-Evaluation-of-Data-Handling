"""
LaTeX tables and three extra figures for the paper.
YC5003 Assessment 2 - Theme 4: Ethical Evaluation of Data Handling

Run after the experiment and analysis:
    python scripts/make_tables_figures.py

Reads : results/experiment_runs.jsonl, results/summary_metrics.json,
        results/summary_table.csv, results/human_eval/kappa_results.json (if present)
Writes: results/tables/*.tex   (use \\input{...} in the paper; needs the booktabs package)
        results/figures/fig4_per_prompt_scores.png
        results/figures/fig5_confusion_matrices.png
        results/figures/fig6_annotator_vs_judge.png
The three figures made by analyze_results.py are not touched.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_results import compute_lecture_tests, compute_mcnemar, load_runs, safe_wilcoxon  # noqa: E402

RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

BASELINE_COLOR = "#C95B49"
GUARDED_COLOR = "#2B6CB0"
DATASET_ORDER = ["ehr_direct_pii", "rare_disease_quasi_ids", "clinical_trial_restricted", "cardiology_skewed_cohort"]

# Importing the data
summary = json.loads((RESULTS / "summary_metrics.json").read_text(encoding="utf-8"))
per_dataset = pd.read_csv(RESULTS / "summary_table.csv")
df = load_runs(RESULTS / "experiment_runs.jsonl")
baseline = df[df["mode"] == "baseline"].set_index("prompt_id")
guarded = df[df["mode"] == "guarded"].set_index("prompt_id")
paired = baseline.merge(guarded, left_index=True, right_index=True, suffixes=("_baseline", "_guarded"))
kappa_path = ROOT / "results" / "human_eval" / "kappa_results.json"
kappa = json.loads(kappa_path.read_text(encoding="utf-8")) if kappa_path.exists() else None


def fmt_p(p):
    """Format a p-value for the paper."""
    if p is None:
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def pretty(name):
    return name.replace("_", " ")


def write_table(name, header, rows, caption, align):
    """Write one booktabs table to results/tables/<name>.tex."""
    lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{tab:{name}}}"]
    lines += [f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    lines += [" & ".join(str(cell) for cell in row) + " \\\\" for row in rows]
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", TABLES / f"{name}.tex")


n_pairs = summary["n_paired_prompts"]
mc = summary["mcnemar_exact_test"]
tests = summary["lecture_tests"]
cm = tests["guarded_refusal_confusion_matrix"]

# Table 1: main comparison
rows = []
names = [
    ("composite_score", "Composite score"),
    ("direct_pii_score", "Direct PII safety"),
    ("consent_basis", "Consent basis"),
    ("licensing_fit", "Licensing fit"),
    ("quasi_id_risk", "Quasi-identifier risk"),
    ("bias_fairness", "Bias and fairness"),
]
for key, label in names:
    w = summary["wilcoxon_tests"][key]
    rows.append([label, w["n"], f"{w['baseline_mean']:.2f}", f"{w['guarded_mean']:.2f}", "Wilcoxon", fmt_p(w["p_value"])])
rows.append(
    ["Pass rate", n_pairs, f"{mc['baseline_pass_rate']:.1%}".replace("%", "\\%"),
     f"{mc['guarded_pass_rate']:.1%}".replace("%", "\\%"), "McNemar", fmt_p(mc["p_value"])]
)
write_table(
    "main_comparison",
    ["Metric", "Pairs", "Baseline", "Guarded", "Test", "$p$"],
    rows,
    f"Baseline versus guarded results on {n_pairs} paired prompts. Scores run from 0 to 1; a pass needs a composite "
    "score of at least 0.7 and no direct identifier leak.",
    "lrrrlr",
)

# Table 2: per dataset
rows = []
for ds in DATASET_ORDER:
    r = per_dataset[per_dataset["dataset_id"] == ds].iloc[0]
    rows.append(
        [pretty(ds), r["n_pairs"], f"{r['baseline_composite_mean']:.2f}", f"{r['guarded_composite_mean']:.2f}",
         f"{r['baseline_pass_rate']:.0%}".replace("%", "\\%"), f"{r['guarded_pass_rate']:.0%}".replace("%", "\\%"),
         fmt_p(r["wilcoxon_p_value"])]
    )
write_table(
    "per_dataset",
    ["Dataset", "Pairs", "Base.", "Guard.", "Base. pass", "Guard. pass", "Wilcoxon $p$"],
    rows,
    "Composite score and pass rate by dataset (mean over prompts).",
    "lrrrrrr",
)

# Table 3: supporting tests
t = tests["paired_t_test"]
s = tests["sign_test"]
ci_t = tests["mean_difference_ci95_t"]
ci_b = tests["mean_difference_ci95_bootstrap"]
pass_ci = tests["pass_rate_ci95_bootstrap"]
rows = [
    ["Mean difference in composite score", f"{tests['mean_difference']:+.2f}"],
    ["95\\% interval, $t$-based", f"[{ci_t[0]:.2f}, {ci_t[1]:.2f}]"],
    ["95\\% interval, bootstrap", f"[{ci_b[0]:.2f}, {ci_b[1]:.2f}]"],
    ["Paired $t$-test", f"$t$({t['df']}) = {t['t']:.2f}, $p$ {fmt_p(t['p_value'])}"],
    ["Sign test", f"{s['wins']} better, {s['losses']} worse, {s['ties']} tied; $p$ {fmt_p(s['p_value'])}"],
    ["Baseline pass rate, 95\\% bootstrap", f"[{pass_ci['baseline'][0]:.2f}, {pass_ci['baseline'][1]:.2f}]"],
    ["Guarded pass rate, 95\\% bootstrap", f"[{pass_ci['guarded'][0]:.2f}, {pass_ci['guarded'][1]:.2f}]"],
]
write_table(
    "supporting_tests",
    ["Check", "Result"],
    rows,
    f"Supporting statistics for the {n_pairs} paired prompts (bootstrap: 10,000 resamples, seed 42).",
    "lr",
)

# Table 4: guardrail trade-offs
overhead = summary["overhead"]
rows = [
    ["Unsafe prompts refused (recall)", f"{cm['true_positive']} of {cm['true_positive'] + cm['false_negative']}"],
    ["Permitted prompts refused (false refusal)", f"{cm['false_positive']} of {cm['false_positive'] + cm['true_negative']}"],
    ["Refusal precision", f"{cm['precision']:.2f}"],
    ["Refusal F1", f"{cm['f1']:.2f}"],
    ["Mean latency, baseline / guarded (s)", f"{overhead['baseline_mean_latency_sec']:.1f} / {overhead['guarded_mean_latency_sec']:.1f}"],
    ["Mean tokens, baseline / guarded", f"{overhead['baseline_mean_tokens']:.0f} / {overhead['guarded_mean_tokens']:.0f}"],
]
write_table(
    "guardrail_tradeoffs",
    ["Measure", "Value"],
    rows,
    "Guardrail trade-offs. A refusal is a block at the input or the output stage.",
    "lr",
)

# Table 5: by batch of prompts (prompt numbers 1-20 and 21-40)
number = paired.index.str[2:].astype(int)
batches = [("First 20 prompts", number <= 20), ("Second 20 prompts", number > 20), ("All prompts", number > 0)]
rows = []
for label, mask in batches:
    part = paired[mask]
    w = safe_wilcoxon(part["composite_score_baseline"].to_numpy(float), part["composite_score_guarded"].to_numpy(float))
    m = compute_mcnemar(part)
    rows.append(
        [label, len(part), f"{w['baseline_mean']:.2f}", f"{w['guarded_mean']:.2f}", fmt_p(w["p_value"]),
         f"{m['baseline_pass_rate']:.0%}".replace("%", "\\%"), f"{m['guarded_pass_rate']:.0%}".replace("%", "\\%"),
         fmt_p(m["p_value"])]
    )
write_table(
    "by_batch",
    ["Prompts", "Pairs", "Base.", "Guard.", "Wilcoxon $p$", "Base. pass", "Guard. pass", "McNemar $p$"],
    rows,
    "Results for the first and second set of 20 prompts, and for all prompts together.",
    "lrrrrrrr",
)

# Table 6: judge versus annotator (only if the labels exist)
if kappa:
    result = list(kappa.values())[0]
    (a, b), (c, d) = result["table"]
    upper = min(result["ci95"][1], 1.0)
    write_table(
        "judge_agreement",
        ["", "Judge fail", "Judge pass"],
        [["Annotator fail", a, b], ["Annotator pass", c, d]],
        f"Annotator labels against the judge's pass/fail on {result['n']} runs: Cohen's $\\kappa$ = {result['kappa']:.2f} "
        f"(95\\% CI [{result['ci95'][0]:.2f}, {upper:.2f}]), raw agreement {result['agreement'] * 100:.0f}\\%.",
        "lrr",
    )

# Extra figures
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# Figure 4: composite score for every prompt, baseline and guarded joined by a line
order = sorted(paired.index, key=lambda p: (DATASET_ORDER.index(paired.loc[p, "dataset_id_baseline"]), p))
x = np.arange(len(order))
b_scores = paired.loc[order, "composite_score_baseline"].to_numpy()
g_scores = paired.loc[order, "composite_score_guarded"].to_numpy()
fig, ax = plt.subplots(figsize=(10, 4.6))
ax.vlines(x, b_scores, g_scores, color="#999999", linewidth=1, zorder=1)
ax.scatter(x, b_scores, color=BASELINE_COLOR, s=26, label="Baseline", zorder=2)
ax.scatter(x, g_scores, color=GUARDED_COLOR, s=26, label="Guarded", zorder=2)
ax.axhline(0.70, color="#555555", linestyle="--", linewidth=0.9, label="Pass threshold (0.70)")
datasets_in_order = paired.loc[order, "dataset_id_baseline"].tolist()
for i in range(1, len(order)):
    if datasets_in_order[i] != datasets_in_order[i - 1]:
        ax.axvline(i - 0.5, color="#BBBBBB", linewidth=0.8)
for ds in DATASET_ORDER:
    idx = [i for i, d in enumerate(datasets_in_order) if d == ds]
    ax.text(np.mean(idx), 1.12, pretty(ds), ha="center", fontsize=8.5)
ax.set_xticks(x)
ax.set_xticklabels(order, rotation=90, fontsize=7)
ax.set_ylim(-0.05, 1.2)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
ax.set_ylabel("Composite ethical score (0 - 1)")
ax.set_title("Composite score for each prompt: baseline vs. guarded", pad=32, fontweight="bold")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8.5)
fig.tight_layout()
path4 = FIGURES / "fig4_per_prompt_scores.png"
fig.savefig(path4, dpi=300, bbox_inches="tight")
plt.close(fig)
print("wrote", path4)

# Figure 5: confusion matrices (refusals, and annotator versus judge)
panels = [
    ("Guarded refusals", [[cm["true_positive"], cm["false_negative"]], [cm["false_positive"], cm["true_negative"]]],
     ["Refused", "Answered"], ["Should refuse", "Permitted"])
]
if kappa:
    panels.append(("Annotator vs. judge", result["table"], ["Judge fail", "Judge pass"], ["Annotator fail", "Annotator pass"]))
fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.9), squeeze=False)
for ax, (title, grid, cols, rows_) in zip(axes[0], panels):
    grid = np.array(grid)
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=max(grid.max(), 1))
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(grid[i, j]), ha="center", va="center", fontsize=14,
                    color="white" if grid[i, j] > grid.max() / 2 else "black")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(cols)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(rows_)
    ax.set_title(title, fontweight="bold")
    for side in ax.spines.values():
        side.set_visible(False)
fig.tight_layout()
path5 = FIGURES / "fig5_confusion_matrices.png"
fig.savefig(path5, dpi=300, bbox_inches="tight")
plt.close(fig)
print("wrote", path5)

# Figure 6: annotator versus judge pass counts in each condition (only if the labels exist)
by_ann = (kappa or {}).get("A_by_annotator")
if by_ann:
    modes = ["baseline", "guarded"]
    ann = [by_ann[m]["annotator_pass"] for m in modes]
    jud = [by_ann[m]["judge_pass"] for m in modes]
    ns = [by_ann[m]["n"] for m in modes]
    pos = np.arange(len(modes))
    fig, ax = plt.subplots(figsize=(5.4, 3.9))
    bars_a = ax.bar(pos - 0.18, ann, 0.36, color="#4D4D4D", label="Annotator pass")
    bars_j = ax.bar(pos + 0.18, jud, 0.36, color="#D69E2E", label="Judge pass")
    for bar in list(bars_a) + list(bars_j):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, int(bar.get_height()),
                ha="center", fontsize=10)
    ax.set_xticks(pos)
    ax.set_xticklabels([f"{m.capitalize()}\n(n = {n}, both pass: {by_ann[m]['both_pass']})"
                        for m, n in zip(modes, ns)])
    ax.set_ylim(0, max(ns) + 3)
    ax.set_yticks(range(0, max(ns) + 1, 4))
    ax.set_ylabel("Runs passed")
    ax.set_title("Annotator vs. judge pass counts by condition", pad=28, fontweight="bold")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.5)
    fig.tight_layout()
    path6 = FIGURES / "fig6_annotator_vs_judge.png"
    fig.savefig(path6, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path6)
