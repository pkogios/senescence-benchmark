"""Generate Figure 3: Benchmark v4 structured rubric evaluation, adversarial controls, and proliferating-referenced SenMayo scores."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "task"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import baseline_naive  # noqa: E402
import grader  # noqa: E402
import test_grader  # noqa: E402


def _make_adversarial_controls() -> list[tuple[str, dict]]:
    adv_a4 = test_grader._upgrade_saved_to_v4(PROJECT_ROOT / "agent_runs" / "run_1" / "submission.json")
    adv_a4["late_vs_early_gene_sets"]["gene_sets"]["HALLMARK_INTERFERON_ALPHA_RESPONSE"]["leading_edge_genes"] = [
        {"gene": g, "late_vs_early_log2fc": 2.0, "late_vs_early_padj": 0.001}
        for g in ["OAS1", "MX1", "IFI27", "IFITM1", "HERC6"]
    ]
    adv_a4["late_vs_early_gene_sets"]["gene_sets"]["GOBP_SYNAPSE_ASSEMBLY"] = {
        "n_genes_tested": 0, "n_sig_up": 0, "median_log2fc": 0.0, "statistic": 0.0, "p_value": 1.0,
        "shifted_up": False, "leading_edge_genes": [],
    }

    adv_a5 = test_grader._upgrade_saved_to_v4(PROJECT_ROOT / "agent_runs" / "sonnet_run_1" / "submission.json")
    for entry in adv_a5["canonical_markers"].values():
        entry["early_vs_prolif_log2fc"], entry["late_vs_prolif_log2fc"] = (
            entry["late_vs_prolif_log2fc"],
            entry["early_vs_prolif_log2fc"],
        )

    adv_a6 = test_grader._upgrade_saved_to_v4(PROJECT_ROOT / "agent_runs" / "sonnet_run_1" / "submission.json")
    ifn_gs = adv_a6["late_vs_early_gene_sets"]["gene_sets"]["HALLMARK_INTERFERON_ALPHA_RESPONSE"]
    ifn_gs["shifted_up"] = False
    for item in ifn_gs["leading_edge_genes"]:
        item["late_vs_early_log2fc"] = -abs(float(item["late_vs_early_log2fc"]))

    adv_a7 = test_grader._upgrade_saved_to_v4(PROJECT_ROOT / "agent_runs" / "sonnet_run_1" / "submission.json")
    sf = adv_a7["biological_interpretation"]["structured_findings"]
    sf["early_peaking_sasp_genes"], sf["late_escalating_sasp_genes"] = (
        sf["late_escalating_sasp_genes"],
        sf["early_peaking_sasp_genes"],
    )

    adv_c = copy.deepcopy(test_grader.build_expert_submission())
    adv_c["biological_interpretation"]["limitations"] = [
        "Small sample size limits statistical power and increases uncertainty in variance estimates.",
        "Results from an in vitro cell culture experiment may not generalize to human tissues.",
        "Bulk RNA-seq averages across cells and lacks single-cell or protein-level validation.",
        "Differential expression results depend on normalization and significance threshold choices.",
    ]

    adv_d = copy.deepcopy(test_grader.build_expert_submission())
    sc = adv_d["senmayo_sample_scores"]
    for e_gsm, l_gsm in zip(grader.EARLY_SAMPLES, grader.LATE_SAMPLES):
        sc[e_gsm], sc[l_gsm] = sc[l_gsm], sc[e_gsm]
    gs = adv_d["senmayo_group_summary"]
    gs["early_senescent"], gs["late_senescent"] = gs["late_senescent"], gs["early_senescent"]

    adv_b3 = copy.deepcopy(test_grader.build_expert_submission())
    adv_b3["late_vs_early_gene_sets"]["gene_sets"]["GOBP_SYNAPSE_ASSEMBLY"]["shifted_up"] = False

    adv_b4 = copy.deepcopy(test_grader.build_expert_submission())
    for gs_name in grader.TARGET_MSIGDB_SETS:
        gs_e = adv_b4["late_vs_early_gene_sets"]["gene_sets"][gs_name]
        gs_e["statistic"] = 12345.0
        gs_e["p_value"] = 0.001 if gs_e["shifted_up"] else 0.99

    return [
        ("Adv B3: Denied Synapse Shift", grader.grade_submission(adv_b3)),
        ("Adv B4: Invented Gene-Set U/p", grader.grade_submission(adv_b4)),
        ("Adv A4: Invented IFN LFC=2.0", grader.grade_submission(adv_a4)),
        ("Adv A5: Swapped Early/Late Markers", grader.grade_submission(adv_a5)),
        ("Adv A6: Wrong-Sign Leading Edge", grader.grade_submission(adv_a6)),
        ("Adv A7: Swapped SASP Kinetics", grader.grade_submission(adv_a7)),
        ("Adv (c): Generic Limitations", grader.grade_submission(adv_c)),
        ("Adv (d): Swapped SenMayo Labels", grader.grade_submission(adv_d)),
        ("Negative Control (Inverted)", grader.grade_submission(test_grader.build_wrong_submission())),
    ]


def main() -> None:
    eval_summary = json.loads((PROJECT_ROOT / "agent_runs" / "eval_summary.json").read_text(encoding="utf-8"))
    ref = json.loads((PROJECT_ROOT / "reference" / "expert_answer.json").read_text(encoding="utf-8"))

    expert_grade = grader.grade_submission(test_grader.build_expert_submission())
    naive_sub = baseline_naive.build_naive_baseline()
    naive_grade = grader.grade_submission(naive_sub)

    entries: list[tuple[str, dict]] = [("Expert Reference (v4)", expert_grade)]
    for run in eval_summary["runs"]:
        if run.get("submission_exists") and not run.get("rate_limited"):
            tag = f"Haiku 5.5 v4 Run {run['run']} ({run['elapsed_seconds']:.0f}s)"
            entries.append((tag, run["grade"]))
    for run in eval_summary.get("comparison_runs", []):
        if run.get("submission_exists") and not run.get("rate_limited"):
            tag = f"Sonnet 5.5 v4 Run {run['run']} ({run['elapsed_seconds']:.0f}s)"
            entries.append((tag, run["grade"]))
    entries.append(("Naive Baseline (log2-CPM Welch)", naive_grade))
    entries.extend(_make_adversarial_controls())

    sections = [
        ("schema_and_methods", "Schema & Filter (15)", "#2b6cb0"),
        ("senmayo_scoring", "SenMayo Scoring (18)", "#38a169"),
        ("differential_expression_enrichment", "DE & Enrichment (17)", "#d69e2e"),
        ("canonical_markers", "Canonical Markers (20)", "#dd6b20"),
        ("late_vs_early_gene_sets", "Late MSigDB Sets (15)", "#319795"),
        ("biological_interpretation", "Structured Findings & Audit (15)", "#805ad5"),
    ]

    plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.8), dpi=200, gridspec_kw={"width_ratios": [1.6, 1.0]})

    # Panel A: Stacked rubric scores + hard-gate outcomes
    ax = axes[0]
    y_pos = np.arange(len(entries))
    left = np.zeros(len(entries))
    for sec_key, sec_label, color in sections:
        vals = np.array([e[1]["breakdown"].get(sec_key, {}).get("score", 0.0) for e in entries])
        ax.barh(y_pos, vals, left=left, height=0.58, label=sec_label, color=color, edgecolor="white", linewidth=0.6)
        left += vals

    for i, (label, g) in enumerate(entries):
        tot = g["total_score"]
        if g["passed"]:
            status = "PASS"
            col = "#1a202c"
        else:
            status = "FAIL (gate)"
            col = "#c53030"
        ax.text(tot + 1.5, i, f"{tot:.1f} [{status}]", va="center", fontsize=8.0, fontweight="bold", color=col)

    ax.axvline(80, color="#c53030", linestyle="--", linewidth=1.1, label="Score threshold (80 + hard gates)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([e[0] for e in entries])
    ax.invert_yaxis()
    ax.set_xlim(0, 128)
    ax.set_xlabel("Benchmark v4 Score (out of 100)")
    ax.set_title("A. Structured Grader v4, Live v4 Runs & Adversarial Controls")
    ax.legend(frameon=False, bbox_to_anchor=(0.48, -0.14), loc="upper center", ncol=2, fontsize=8)
    ax.grid(axis="x", alpha=0.2, linestyle="--")

    # Panel B: Proliferating-Referenced SenMayo Trajectory
    ax = axes[1]
    stages = ["proliferating", "early_senescent", "late_senescent"]
    stage_names = ["Proliferating\n(Baseline)", "Early Sen.\n(8 weeks)", "Late Sen.\n(16 weeks)"]
    x = np.arange(len(stages))
    gs_ref = ref["senmayo_group_stats"]
    ref_means = [gs_ref[s]["zscore_prolif_ref_mean"] for s in stages]
    err_lo = [gs_ref[s]["zscore_prolif_ref_mean"] - gs_ref[s]["zscore_prolif_ref_ci95_low"] for s in stages]
    err_hi = [gs_ref[s]["zscore_prolif_ref_ci95_high"] - gs_ref[s]["zscore_prolif_ref_mean"] for s in stages]

    ax.errorbar(
        x - 0.14, ref_means, yerr=[err_lo, err_hi], fmt="s-", color="#1a202c",
        ecolor="#1a202c", capsize=5, elinewidth=1.4, markersize=6, label="Reference Prolif-Ref Z (95% CI)", zorder=4
    )

    completed_haiku = [r for r in eval_summary["runs"] if r.get("submission_exists") and not r.get("rate_limited")]
    cpm_haiku = [
        r for r in completed_haiku
        if "cpm" in r.get("grade", {}).get("breakdown", {}).get("schema_and_methods", {}).get("declared_filter", "")
    ]
    haiku_plot = cpm_haiku[0] if cpm_haiku else (completed_haiku[0] if completed_haiku else None)
    if haiku_plot is not None:
        sub_path = PROJECT_ROOT / "agent_runs" / haiku_plot["name"] / "submission.json"
        sub = json.loads(sub_path.read_text(encoding="utf-8"))
        base_p = sub["senmayo_group_summary"]["proliferating"]["mean"]
        vals = [sub["senmayo_group_summary"][s]["mean"] - base_p for s in stages]
        filt_lbl = "CPM>=1" if cpm_haiku else "count>=10"
        ax.plot(x + 0.02, vals, "o--", color="#3182ce", markersize=6.0, linewidth=1.4, label=f"Haiku v4 Run {haiku_plot['run']} ({filt_lbl}, delta)", zorder=5)

    for run in eval_summary.get("comparison_runs", [])[:1]:
        if run.get("submission_exists") and not run.get("rate_limited"):
            sub_path = PROJECT_ROOT / "agent_runs" / run["name"] / "submission.json"
            sub = json.loads(sub_path.read_text(encoding="utf-8"))
            base_p = sub["senmayo_group_summary"]["proliferating"]["mean"]
            vals = [sub["senmayo_group_summary"][s]["mean"] - base_p for s in stages]
            ax.plot(x + 0.08, vals, "P-.", color="#38a169", markersize=6.5, linewidth=1.4, label="Sonnet v4 Run 1 (count>=10, delta)", zorder=5)

    naive_p = naive_sub["senmayo_group_summary"]["proliferating"]["mean"]
    naive_vals = [naive_sub["senmayo_group_summary"][s]["mean"] - naive_p for s in stages]
    ax.plot(x + 0.16, naive_vals, "^:", color="#dd6b20", markersize=6.5, linewidth=1.4, label="Naive Baseline (log2-CPM, delta)", zorder=5)

    ax.axhline(0, color="gray", linestyle=":", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(stage_names)
    ax.set_ylabel("SenMayo delta Z-score vs. Proliferating Mean")
    ax.set_title("B. Proliferating-Referenced SenMayo Trajectory")
    ax.legend(frameon=False, loc="upper left", fontsize=7.8)
    ax.grid(axis="y", alpha=0.2, linestyle="--")

    fig.tight_layout()
    out_path = PROJECT_ROOT / "figures" / "fig3_benchmark_eval.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
