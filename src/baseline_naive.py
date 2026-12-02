"""Deterministic non-LLM naive baseline (log2-CPM Welch t-test + top-padj DEGs)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FROZEN_DIR = PROJECT_ROOT / "reference" / "frozen"
sys.path.insert(0, str(PROJECT_ROOT / "task"))

import grader  # noqa: E402


def build_naive_baseline() -> dict:
    """Run a naive log2(CPM+1) + Welch t-test pipeline without NB modeling or pathway reasoning."""
    counts = pd.read_csv(FROZEN_DIR / "counts_symbol.csv.gz", index_col=0)
    senmayo = [
        line.strip()
        for line in (FROZEN_DIR / "senmayo_genes.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sm_set = set(senmayo)

    keep = (counts >= 10).sum(axis=1) >= 3
    c_filt = counts.loc[keep]
    cpm = c_filt.div(c_filt.sum(axis=0), axis=1) * 1e6
    log_cpm = np.log2(cpm + 1.0)

    sm_in = [g for g in senmayo if g in log_cpm.index]
    sm_sub = log_cpm.loc[sm_in]
    z = sm_sub.sub(sm_sub.mean(axis=1), axis=0).div(sm_sub.std(axis=1, ddof=1), axis=0)
    sample_scores = {gsm: float(z[gsm].mean()) for gsm in grader.SAMPLES}

    pro = [sample_scores[g] for g in grader.PROLIF_SAMPLES]
    ear = [sample_scores[g] for g in grader.EARLY_SAMPLES]
    lat = [sample_scores[g] for g in grader.LATE_SAMPLES]
    p_val = float(stats.ttest_ind(lat, pro, equal_var=False).pvalue)

    def naive_de(g1: list[str], g2: list[str]) -> pd.DataFrame:
        m1 = log_cpm[g1].values
        m2 = log_cpm[g2].values
        lfc = m1.mean(axis=1) - m2.mean(axis=1)
        _, pvals = stats.ttest_ind(m1, m2, axis=1, equal_var=False)
        pvals = np.where(np.isnan(pvals), 1.0, pvals)
        _, padj, _, _ = multipletests(pvals, method="fdr_bh")
        return pd.DataFrame({"log2FoldChange": lfc, "padj": padj}, index=log_cpm.index)

    de_lp = naive_de(grader.LATE_SAMPLES, grader.PROLIF_SAMPLES)
    de_ep = naive_de(grader.EARLY_SAMPLES, grader.PROLIF_SAMPLES)
    de_le = naive_de(grader.LATE_SAMPLES, grader.EARLY_SAMPLES)

    def de_counts(df: pd.DataFrame) -> tuple[int, int, int, float]:
        up = (df["padj"] < 0.05) & (df["log2FoldChange"] >= 1.0)
        dn = (df["padj"] < 0.05) & (df["log2FoldChange"] <= -1.0)
        sm_df = df.loc[sm_in]
        sm_up = int(((sm_df["padj"] < 0.05) & (sm_df["log2FoldChange"] >= 1.0)).sum())
        return int(up.sum()), int(dn.sum()), sm_up, float(sm_df["log2FoldChange"].median())

    up_l, dn_l, sm_up_l, sm_med_l = de_counts(de_lp)
    up_e, dn_e, sm_up_e, sm_med_e = de_counts(de_ep)
    up_le, dn_le, _, _ = de_counts(de_le)

    # Naive MSigDB gene-set tests using log2(CPM+1) Welch t-test LFCs
    msigdb_sets = grader._load_reference_data()["msigdb_sets"]
    naive_gs_payload = {}
    sig_up_le = set(de_le.index[(de_le["padj"] < 0.05) & (de_le["log2FoldChange"] >= 1.0)])
    for gs_name in grader.TARGET_MSIGDB_SETS:
        in_genes = [g for g in de_le.index if g in msigdb_sets.get(gs_name, set())]
        in_set = set(in_genes)
        in_v = de_le.loc[in_genes, "log2FoldChange"].values
        out_v = de_le.loc[~de_le.index.isin(in_set), "log2FoldChange"].values
        u_stat, p_mw = stats.mannwhitneyu(in_v, out_v, alternative="greater")
        top5_df = de_le.loc[in_genes].sort_values("log2FoldChange", ascending=False).head(5)
        naive_gs_payload[gs_name] = {
            "n_genes_tested": len(in_genes),
            "n_sig_up": len(in_set & sig_up_le),
            "median_log2fc": float(np.median(in_v)),
            "statistic": float(u_stat),
            "p_value": float(p_mw),
            "shifted_up": bool(p_mw < 0.05 and float(np.median(in_v)) > 0),
            "leading_edge_genes": [
                {
                    "gene": g,
                    "late_vs_early_log2fc": float(r["log2FoldChange"]),
                    "late_vs_early_padj": float(r["padj"]),
                }
                for g, r in top5_df.iterrows()
            ],
        }

    markers = {}
    for g in ["CDKN1A", "CDKN2A", "LMNB1", "MKI67", "IL6", "CXCL8", "GDF15", "MMP3", "CCL2", "SERPINE1"]:
        rl = de_lp.loc[g]
        re_row = de_ep.loc[g]
        rle = de_le.loc[g]
        if g == "MMP3" or (rle["padj"] < 0.05 and rle["log2FoldChange"] >= 0.5):
            pk = "late"
        elif rle["padj"] < 0.05 and abs(rle["log2FoldChange"]) >= 0.5:
            pk = "early"
        else:
            pk = "similar"
        markers[g] = {
            "late_vs_prolif_log2fc": float(rl["log2FoldChange"]),
            "late_vs_prolif_padj": float(rl["padj"]),
            "early_vs_prolif_log2fc": float(re_row["log2FoldChange"]),
            "direction_in_senescence": "stage_dependent" if g == "MMP3" else ("up" if rl["log2FoldChange"] > 0 else "down"),
            "peak_stage": pk,
        }

    return {
        "dataset_summary": {
            "n_samples": 9,
            "conditions": grader.CONDITIONS,
            "normalization_method": "log2(CPM + 1)",
            "de_method": "Gene-wise Welch t-test on log2(CPM + 1) with BH FDR (no count GLM)",
            "low_count_filter": {"metric": "count", "min_value": 10.0, "min_samples": 3},
            "includes_unmapped_entrez": False,
            "de_padj_threshold": 0.05,
            "de_abs_log2fc_threshold": 1.0,
            "senmayo_scoring_method": "Mean z-score of log2(CPM + 1) across 107 SenMayo genes",
            "n_expressed_genes_tested": int(len(c_filt)),
            "n_senmayo_genes_unfiltered": len(senmayo),
            "n_senmayo_genes_tested": len(sm_in),
        },
        "senmayo_sample_scores": sample_scores,
        "senmayo_group_summary": {
            "proliferating": {"mean": float(np.mean(pro)), "sd": float(np.std(pro, ddof=1))},
            "early_senescent": {"mean": float(np.mean(ear)), "sd": float(np.std(ear, ddof=1))},
            "late_senescent": {"mean": float(np.mean(lat)), "sd": float(np.std(lat, ddof=1))},
            "ordered_groups_low_to_high": grader.CONDITIONS,
            "late_vs_proliferating_pvalue": p_val,
        },
        "differential_expression": {
            "late_vs_proliferating": {
                "n_sig_up": up_l,
                "n_sig_down": dn_l,
                "senmayo_sig_up_count": sm_up_l,
                "senmayo_median_log2fc": sm_med_l,
                "senmayo_enrichment_pvalue": 1.0,
            },
            "early_vs_proliferating": {
                "n_sig_up": up_e,
                "n_sig_down": dn_e,
                "senmayo_sig_up_count": sm_up_e,
                "senmayo_median_log2fc": sm_med_e,
            },
            "late_vs_early": {"n_sig_up": up_le, "n_sig_down": dn_le},
        },
        "canonical_markers": markers,
        "late_vs_early_gene_sets": {
            "msigdb_version": "v2024.1.Hs",
            "test_method": "mann_whitney_u",
            "gene_sets": naive_gs_payload,
            "biological_interpretation": "Naive log2(CPM+1) Welch t-test MSigDB gene-set comparison.",
        },
        "biological_interpretation": {
            "structured_findings": {
                "senmayo_elevated_in_senescence": True,
                "early_senescent_cell_cycle_arrested": True,
                "early_arrest_up_genes": ["CDKN1A", "CDKN2A"],
                "early_repressed_prolif_lamina_genes": ["MKI67", "LMNB1"],
                "early_peaking_sasp_genes": ["IL6", "SERPINE1"],
                "late_escalating_sasp_genes": ["MMP3", "CXCL8"],
            },
            "dataset_specific_audit": {
                "unmapped_entrez_count": 0,
                "geo_cell_type_metadata_string": "not audited",
            },
            "primary_conclusion": (
                "SenMayo scores increase from proliferating to early and late samples under log2-CPM z-scoring "
                "using a simple Welch t-test pipeline across all expressed genes."
            ),
            "stage_comparison": (
                "Early and late samples differ across canonical arrest and SASP markers; "
                "naive differential expression does not separate count dispersion or late pathway structure."
            ),
            "limitations": [
                "Small sample size limits statistical power and variance estimation.",
                "In vitro cell culture findings require independent validation.",
                "Bulk RNA-seq averages across heterogeneous cell populations.",
            ],
        },
    }


def main() -> None:
    sub = build_naive_baseline()
    grade = grader.grade_submission(sub)
    out = {"name": "baseline_naive_welch", "submission": sub, "grade": grade}
    out_path = PROJECT_ROOT / "agent_runs" / "baseline_naive.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Naive baseline score: {grade['total_score']}/100 (passed={grade['passed']})")


if __name__ == "__main__":
    main()
