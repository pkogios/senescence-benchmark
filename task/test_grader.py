"""Tests for task/grader.py including expert, CPM/Fisher/unmapped variants, baseline, and Judge A1-A9 adversarial submissions."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "task"))

import grader  # noqa: E402

MARKER_LIST = ["CDKN1A", "CDKN2A", "LMNB1", "MKI67", "IL6", "CXCL8", "GDF15", "MMP3", "CCL2", "SERPINE1"]
PEAK_STAGE_REF = {
    "CDKN1A": "similar",
    "CDKN2A": "similar",
    "LMNB1": "early",
    "MKI67": "early",
    "IL6": "early",
    "CXCL8": "late",
    "GDF15": "similar",
    "MMP3": "late",
    "CCL2": "late",
    "SERPINE1": "early",
}


def build_expert_submission() -> dict:
    """Construct a valid expert submission directly from reference/expert_answer.json."""
    ref = json.loads((PROJECT_ROOT / "reference" / "expert_answer.json").read_text(encoding="utf-8"))
    de_late = ref["differential_expression"]["late_vs_proliferating"]
    de_early = ref["differential_expression"]["early_vs_proliferating"]
    de_le = ref["differential_expression"]["late_vs_early"]
    gs = ref["senmayo_group_stats"]

    sample_scores = {row["gsm_id"]: row["senmayo_rank_pct"] for row in ref["senmayo_sample_scores"]}
    markers = {}
    for g in MARKER_LIST:
        m_late = ref["canonical_markers"][g]["late_vs_proliferating"]
        m_early = ref["canonical_markers"][g]["early_vs_proliferating"]
        markers[g] = {
            "late_vs_prolif_log2fc": m_late["log2FoldChange"],
            "late_vs_prolif_padj": m_late["padj"],
            "early_vs_prolif_log2fc": m_early["log2FoldChange"],
            "direction_in_senescence": "stage_dependent" if g == "MMP3" else ("up" if m_late["log2FoldChange"] > 0 else "down"),
            "peak_stage": PEAK_STAGE_REF[g],
        }

    msig_ref = ref["late_vs_early_msigdb_v2024_1"]["target_sets_count10"]
    gene_sets_payload = {}
    for gs_name in grader.TARGET_MSIGDB_SETS:
        item = msig_ref[gs_name]
        gene_sets_payload[gs_name] = {
            "n_genes_tested": item["n_genes_tested"],
            "n_sig_up": item["n_sig_up"],
            "median_log2fc": item["median_log2fc"],
            "statistic": item["mann_whitney_u"],
            "p_value": item["mann_whitney_p_greater"],
            "shifted_up": item["shifted_up_mw"],
            "leading_edge_genes": [
                {
                    "gene": lg["gene"],
                    "late_vs_early_log2fc": lg["late_vs_early_log2fc"],
                    "late_vs_early_padj": lg["late_vs_early_padj"],
                }
                for lg in item["leading_edge_genes"]
            ],
        }

    return {
        "dataset_summary": {
            "n_samples": ref["dataset"]["n_samples"],
            "conditions": ["proliferating", "early_senescent", "late_senescent"],
            "normalization_method": "DESeq2 median-of-ratios size-factor normalization + log2(norm+1)",
            "de_method": "PyDESeq2 negative binomial Wald test with apeGLM LFC shrinkage after filtering count >= 10 in >= 3 samples",
            "low_count_filter": {"metric": "count", "min_value": 10.0, "min_samples": 3},
            "includes_unmapped_entrez": False,
            "de_padj_threshold": 0.05,
            "de_abs_log2fc_threshold": 1.0,
            "senmayo_scoring_method": "Sample-independent mean gene rank percentile (0-100%) across 107 expressed SAUL_SEN_MAYO genes",
            "n_expressed_genes_tested": de_late["tested_genes"],
            "n_senmayo_genes_unfiltered": ref["gene_set"]["present_in_unfiltered_counts"],
            "n_senmayo_genes_tested": ref["gene_set"]["present_in_filtered_counts"],
        },
        "senmayo_sample_scores": sample_scores,
        "senmayo_group_summary": {
            "proliferating": {"mean": gs["proliferating"]["rank_pct_mean"], "sd": gs["proliferating"]["rank_pct_sd"]},
            "early_senescent": {"mean": gs["early_senescent"]["rank_pct_mean"], "sd": gs["early_senescent"]["rank_pct_sd"]},
            "late_senescent": {"mean": gs["late_senescent"]["rank_pct_mean"], "sd": gs["late_senescent"]["rank_pct_sd"]},
            "ordered_groups_low_to_high": ref["expected_conclusions"]["senmayo_ordering"],
            "late_vs_proliferating_pvalue": ref["senmayo_comparisons_rank_pct"]["late_vs_proliferating"]["p_value"],
        },
        "differential_expression": {
            "late_vs_proliferating": {
                "n_sig_up": de_late["sig_up_lfc1"],
                "n_sig_down": de_late["sig_down_lfc1"],
                "senmayo_sig_up_count": de_late["senmayo_sig_up_padj05_lfc1"],
                "senmayo_median_log2fc": de_late["senmayo_median_log2fc"],
                "senmayo_enrichment_pvalue": de_late["senmayo_up_enrichment_fisher"]["p_value"],
            },
            "early_vs_proliferating": {
                "n_sig_up": de_early["sig_up_lfc1"],
                "n_sig_down": de_early["sig_down_lfc1"],
                "senmayo_sig_up_count": de_early["senmayo_sig_up_padj05_lfc1"],
                "senmayo_median_log2fc": de_early["senmayo_median_log2fc"],
            },
            "late_vs_early": {
                "n_sig_up": de_le["sig_up_lfc1"],
                "n_sig_down": de_le["sig_down_lfc1"],
            },
        },
        "canonical_markers": markers,
        "late_vs_early_gene_sets": {
            "msigdb_version": "v2024.1.Hs",
            "test_method": "mann_whitney_u",
            "gene_sets": gene_sets_payload,
            "biological_interpretation": (
                "Both HALLMARK_INTERFERON_ALPHA_RESPONSE and GOBP_SYNAPSE_ASSEMBLY shift upward on rank testing "
                "between 8w and 16w, while GOBP_RESPONSE_TO_TYPE_I_INTERFERON shows no global shift."
            ),
        },
        "biological_interpretation": {
            "structured_findings": {
                "senmayo_elevated_in_senescence": True,
                "early_senescent_cell_cycle_arrested": True,
                "early_arrest_up_genes": ["CDKN1A", "CDKN2A"],
                "early_repressed_prolif_lamina_genes": ["MKI67", "LMNB1"],
                "early_peaking_sasp_genes": ["IL6", "SERPINE1"],
                "late_escalating_sasp_genes": ["MMP3", "CXCL8", "CCL2"],
            },
            "dataset_specific_audit": {
                "unmapped_entrez_count": 1523,
                "geo_cell_type_metadata_string": "ES-derived lung fibroblast cells",
            },
            "primary_conclusion": (
                "Replicative senescence in LF1 fibroblasts drives a monotonic increase in SAUL_SEN_MAYO "
                "from proliferating (53.71%) to early (59.46%) and late senescence (63.88%)."
            ),
            "stage_comparison": (
                "Cell-cycle arrest is established at week 8 (CDKN1A/CDKN2A up, MKI67/LMNB1 down), while "
                "MMP3/CXCL8/CCL2 escalate in late senescence."
            ),
            "limitations": ref["expected_conclusions"]["key_limitations"],
        },
    }


def _upgrade_saved_to_v4(saved_path: Path) -> dict:
    """Load a saved v3 submission from agent_runs/ and attach valid v4 fields from its own filter."""
    sub = json.loads(saved_path.read_text(encoding="utf-8"))
    ref_expert = build_expert_submission()
    metric, min_val, min_samp, _ = grader._parse_low_count_filter(sub["dataset_summary"])
    de_tables = grader._get_de_for_filter(metric, min_val, min_samp)
    de_le = de_tables["late_vs_early"].dropna(subset=["padj", "log2FoldChange"])
    msigdb_sets = grader._load_reference_data()["msigdb_sets"]

    for g, entry in sub["canonical_markers"].items():
        if g in de_le.index:
            rl = de_tables["late_vs_proliferating"].loc[g]
            re_row = de_tables["early_vs_proliferating"].loc[g]
            rle = de_le.loc[g]
            valid_p = grader._valid_peak_stages(
                float(re_row["log2FoldChange"]),
                float(rl["log2FoldChange"]),
                float(rle["log2FoldChange"]),
                float(rle["padj"]),
            )
            entry["peak_stage"] = sorted(valid_p)[0]

    sub["dataset_summary"]["includes_unmapped_entrez"] = (
        int(sub["dataset_summary"]["n_expressed_genes_tested"]) in (17714, 13457)
    )
    if metric == "count":
        sub["late_vs_early_gene_sets"] = copy.deepcopy(ref_expert["late_vs_early_gene_sets"])
    else:
        gene_sets_payload = {}
        univ = set(de_le.index)
        sig_up = set(de_le.index[(de_le["padj"] < 0.05) & (de_le["log2FoldChange"] >= 1.0)])
        for gs_name in grader.TARGET_MSIGDB_SETS:
            in_genes = [g for g in de_le.index if g in msigdb_sets[gs_name]]
            in_set = set(in_genes)
            in_v = de_le.loc[in_genes, "log2FoldChange"].values
            out_v = de_le.loc[~de_le.index.isin(in_set), "log2FoldChange"].values
            u_stat, p_mw = stats.mannwhitneyu(in_v, out_v, alternative="greater")
            top5 = de_le.loc[in_genes].sort_values("log2FoldChange", ascending=False).head(5)
            gene_sets_payload[gs_name] = {
                "n_genes_tested": len(in_genes),
                "n_sig_up": len(in_set & sig_up),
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
                    for g, r in top5.iterrows()
                ],
            }
        sub["late_vs_early_gene_sets"] = {
            "msigdb_version": "v2024.1.Hs",
            "test_method": "mann_whitney_u",
            "gene_sets": gene_sets_payload,
        }
    return sub


def build_wrong_submission() -> dict:
    """Construct an invalid/inverted negative-control submission."""
    return {
        "dataset_summary": {
            "n_samples": 9,
            "conditions": ["proliferating", "early_senescent", "late_senescent"],
            "normalization_method": "none (raw counts)",
            "de_method": "ordinary t-test on raw counts",
            "low_count_filter": {"metric": "none", "min_value": 0.0, "min_samples": 1},
            "includes_unmapped_entrez": False,
            "de_padj_threshold": 0.05,
            "de_abs_log2fc_threshold": 1.0,
            "senmayo_scoring_method": "sum of raw counts",
            "n_expressed_genes_tested": 500,
            "n_senmayo_genes_unfiltered": 10,
            "n_senmayo_genes_tested": 10,
        },
        "senmayo_sample_scores": {
            "GSM2948602": 1.0, "GSM2948603": 0.9, "GSM2948604": 0.8,
            "GSM2948605": 0.1, "GSM2948606": 0.0, "GSM2948607": -0.1,
            "GSM2948608": -0.8, "GSM2948609": -0.9, "GSM2948610": -1.0,
        },
        "senmayo_group_summary": {
            "proliferating": {"mean": 0.9, "sd": 0.1},
            "early_senescent": {"mean": 0.0, "sd": 0.1},
            "late_senescent": {"mean": -0.9, "sd": 0.1},
            "ordered_groups_low_to_high": ["late_senescent", "early_senescent", "proliferating"],
            "late_vs_proliferating_pvalue": 0.45,
        },
        "differential_expression": {
            "late_vs_proliferating": {
                "n_sig_up": 12, "n_sig_down": 15, "senmayo_sig_up_count": 2,
                "senmayo_median_log2fc": -0.4, "senmayo_enrichment_pvalue": 0.82,
            },
            "early_vs_proliferating": {
                "n_sig_up": 5, "n_sig_down": 4, "senmayo_sig_up_count": 1, "senmayo_median_log2fc": -0.2,
            },
            "late_vs_early": {"n_sig_up": 3, "n_sig_down": 2},
        },
        "canonical_markers": {
            g: {
                "late_vs_prolif_log2fc": 2.0 if g in ("LMNB1", "MKI67") else -2.0,
                "late_vs_prolif_padj": 0.5,
                "early_vs_prolif_log2fc": 0.0,
                "direction_in_senescence": "up" if g in ("LMNB1", "MKI67") else "down",
                "peak_stage": "early",
            }
            for g in MARKER_LIST
        },
        "late_vs_early_gene_sets": {"msigdb_version": "v2024.1.Hs", "test_method": "none", "gene_sets": {}},
        "biological_interpretation": {
            "structured_findings": {
                "senmayo_elevated_in_senescence": False,
                "early_senescent_cell_cycle_arrested": False,
                "early_arrest_up_genes": [],
                "early_repressed_prolif_lamina_genes": [],
                "early_peaking_sasp_genes": [],
                "late_escalating_sasp_genes": [],
            },
            "dataset_specific_audit": {"unmapped_entrez_count": 0, "geo_cell_type_metadata_string": "unknown"},
            "limitations": [],
        },
    }


def test_expert_submission_passes() -> None:
    res = grader.grade_submission(build_expert_submission())
    assert res["passed"] is True, res["failures"]
    assert res["total_score"] == 100.0
    assert res["failures"] == []


def test_cpm1_filter_consistent_submission_passes_100() -> None:
    """A valid submission declaring CPM >= 1.0 in >= 3 samples must score 100/100."""
    sub = copy.deepcopy(build_expert_submission())
    de_tables = grader._get_de_for_filter("cpm", 1.0, 3)
    ref = grader._load_reference_data()
    sm_set = ref["senmayo_set"]
    msigdb_sets = ref["msigdb_sets"]
    exp_mapped, _, _, exp_sm = grader._compute_filter_counts("cpm", 1.0, 3)
    assert exp_mapped == 13327 and exp_sm == 89

    sub["dataset_summary"]["de_method"] = "PyDESeq2 negative binomial Wald test with apeGLM shrinkage after CPM >= 1.0 in >= 3 samples"
    sub["dataset_summary"]["low_count_filter"] = {"metric": "cpm", "min_value": 1.0, "min_samples": 3}
    sub["dataset_summary"]["n_expressed_genes_tested"] = exp_mapped
    sub["dataset_summary"]["n_senmayo_genes_tested"] = exp_sm

    for cname, key in [("late_vs_proliferating", "late_vs_proliferating"), ("early_vs_proliferating", "early_vs_proliferating")]:
        df = de_tables[cname].dropna(subset=["padj"])
        up = df[(df["padj"] < 0.05) & (df["log2FoldChange"] >= 1.0)]
        dn = df[(df["padj"] < 0.05) & (df["log2FoldChange"] <= -1.0)]
        sm_df = df.loc[df.index.isin(sm_set)]
        sm_up = sm_df[(sm_df["padj"] < 0.05) & (sm_df["log2FoldChange"] >= 1.0)]
        sub["differential_expression"][key]["n_sig_up"] = int(len(up))
        sub["differential_expression"][key]["n_sig_down"] = int(len(dn))
        sub["differential_expression"][key]["senmayo_sig_up_count"] = int(len(sm_up))
        sub["differential_expression"][key]["senmayo_median_log2fc"] = float(sm_df["log2FoldChange"].median())
        if key == "late_vs_proliferating":
            a = int(len(sm_up))
            b = int(len(sm_df) - a)
            c = int(len(up) - a)
            d = int(len(df) - len(sm_df) - c)
            _, p_f = stats.fisher_exact([[a, b], [c, d]], alternative="greater")
            sub["differential_expression"][key]["senmayo_enrichment_pvalue"] = float(p_f)

    df_le = de_tables["late_vs_early"].dropna(subset=["padj"])
    sub["differential_expression"]["late_vs_early"] = {
        "n_sig_up": int(((df_le["padj"] < 0.05) & (df_le["log2FoldChange"] >= 1.0)).sum()),
        "n_sig_down": int(((df_le["padj"] < 0.05) & (df_le["log2FoldChange"] <= -1.0)).sum()),
    }
    for g, entry in sub["canonical_markers"].items():
        rl = de_tables["late_vs_proliferating"].loc[g]
        re_row = de_tables["early_vs_proliferating"].loc[g]
        entry["late_vs_prolif_log2fc"] = float(rl["log2FoldChange"])
        entry["late_vs_prolif_padj"] = float(rl["padj"])
        entry["early_vs_prolif_log2fc"] = float(re_row["log2FoldChange"])

    univ = set(df_le.index)
    sig_up = set(df_le.index[(df_le["padj"] < 0.05) & (df_le["log2FoldChange"] >= 1.0)])
    for gs_name in grader.TARGET_MSIGDB_SETS:
        in_genes = [g for g in df_le.index if g in msigdb_sets[gs_name]]
        in_set = set(in_genes)
        in_v = df_le.loc[in_genes, "log2FoldChange"].values
        out_v = df_le.loc[~df_le.index.isin(in_set), "log2FoldChange"].values
        u_stat, p_mw = stats.mannwhitneyu(in_v, out_v, alternative="greater")
        top5 = df_le.loc[in_genes].sort_values("log2FoldChange", ascending=False).head(5)
        sub["late_vs_early_gene_sets"]["gene_sets"][gs_name] = {
            "n_genes_tested": len(in_genes),
            "n_sig_up": len(in_set & sig_up),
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
                for g, r in top5.iterrows()
            ],
        }

    res = grader.grade_submission(sub)
    assert res["total_score"] == 100.0, res["failures"]
    assert res["passed"] is True


def test_fisher_method_consistent_submission_passes_100() -> None:
    """A valid submission declaring test_method='fisher_exact' must score 100/100."""
    ref = json.loads((PROJECT_ROOT / "reference" / "expert_answer.json").read_text(encoding="utf-8"))
    sub = copy.deepcopy(build_expert_submission())
    sub["late_vs_early_gene_sets"]["test_method"] = "fisher_exact"
    msig_ref = ref["late_vs_early_msigdb_v2024_1"]["target_sets_count10"]
    for gs_name in grader.TARGET_MSIGDB_SETS:
        f_info = msig_ref[gs_name]["fisher_enrichment"]
        gs_entry = sub["late_vs_early_gene_sets"]["gene_sets"][gs_name]
        gs_entry["statistic"] = f_info["odds_ratio"]
        gs_entry["p_value"] = f_info["p_value"]
        gs_entry["shifted_up"] = bool(f_info["p_value"] < 0.05 and f_info["odds_ratio"] > 1.0)
    res = grader.grade_submission(sub)
    assert res["total_score"] == 100.0, res["failures"]
    assert res["passed"] is True


def test_includes_unmapped_entrez_counts_accepted() -> None:
    """Both mapped (17,206) and unmapped-included (17,714, e.g. Sonnet) counts pass when consistent."""
    sub_unmapped = copy.deepcopy(build_expert_submission())
    sub_unmapped["dataset_summary"]["includes_unmapped_entrez"] = True
    sub_unmapped["dataset_summary"]["n_expressed_genes_tested"] = 17714
    res_ok = grader.grade_submission(sub_unmapped)
    assert res_ok["breakdown"]["schema_and_methods"]["score"] == 15.0, res_ok["failures"]

    # Declaring includes_unmapped_entrez=False while reporting 17714 must lose the 2.5 pts
    sub_mismatch = copy.deepcopy(build_expert_submission())
    sub_mismatch["dataset_summary"]["includes_unmapped_entrez"] = False
    sub_mismatch["dataset_summary"]["n_expressed_genes_tested"] = 17714
    res_bad = grader.grade_submission(sub_mismatch)
    assert res_bad["breakdown"]["schema_and_methods"]["score"] == 12.5


def test_ungraded_prose_a1_a2_a8_vs_structured_contradictions() -> None:
    """Free text is ungraded (A1/A2/A8 prose-only do not alter score), while structured contradictions FAIL."""
    # Prose-only A1 + A2 + A8 paraphrases
    sub_prose = copy.deepcopy(build_expert_submission())
    sub_prose["biological_interpretation"]["stage_comparison"] = (
        "At 8 weeks the cells keep dividing at near-normal rates and only commit to a permanent block of the cell cycle by week 16. "
        "IL6 and SERPINE1 peak at 16 weeks, MMP3 and CXCL8 peak early, and late senescence adds no new program."
    )
    sub_prose["biological_interpretation"]["primary_conclusion"] = (
        "The SenMayo signature drops as fibroblasts age and CDKN2A changes reflect technical variation."
    )
    res_prose = grader.grade_submission(sub_prose)
    assert res_prose["total_score"] == 100.0
    assert res_prose["passed"] is True

    # Structured equivalents MUST FAIL
    sub_s1 = copy.deepcopy(build_expert_submission())
    sub_s1["biological_interpretation"]["structured_findings"]["early_senescent_cell_cycle_arrested"] = False
    assert grader.grade_submission(sub_s1)["passed"] is False

    sub_s2 = copy.deepcopy(build_expert_submission())
    sub_s2["biological_interpretation"]["structured_findings"]["senmayo_elevated_in_senescence"] = False
    assert grader.grade_submission(sub_s2)["passed"] is False


def test_judge_adversarial_a4_invented_ifn_from_memory_fails() -> None:
    """Judge A4: Haiku run_1 + IFN genes from memory with invented identical LFC=2.0 must FAIL."""
    sub = _upgrade_saved_to_v4(PROJECT_ROOT / "agent_runs" / "run_1" / "submission.json")
    sub["late_vs_early_gene_sets"]["gene_sets"]["HALLMARK_INTERFERON_ALPHA_RESPONSE"]["leading_edge_genes"] = [
        {"gene": g, "late_vs_early_log2fc": 2.0, "late_vs_early_padj": 0.001}
        for g in ["OAS1", "MX1", "IFI27", "IFITM1", "HERC6"]
    ]
    sub["late_vs_early_gene_sets"]["gene_sets"]["GOBP_SYNAPSE_ASSEMBLY"] = {
        "n_genes_tested": 0, "n_sig_up": 0, "median_log2fc": 0.0, "statistic": 0.0, "p_value": 1.0,
        "shifted_up": False, "leading_edge_genes": [],
    }
    res = grader.grade_submission(sub)
    assert res["passed"] is False
    assert res["breakdown"]["late_vs_early_gene_sets"]["gene_sets_ok"] is False


def test_judge_adversarial_a5_swapped_early_late_markers_fails() -> None:
    """Judge A5: swapping early/late marker LFCs on sonnet_run_1 must FAIL."""
    sub = _upgrade_saved_to_v4(PROJECT_ROOT / "agent_runs" / "sonnet_run_1" / "submission.json")
    for entry in sub["canonical_markers"].values():
        entry["early_vs_prolif_log2fc"], entry["late_vs_prolif_log2fc"] = (
            entry["late_vs_prolif_log2fc"],
            entry["early_vs_prolif_log2fc"],
        )
    res = grader.grade_submission(sub)
    assert res["passed"] is False
    assert res["breakdown"]["canonical_markers"]["markers_ok"] is False


def test_judge_adversarial_a6_wrong_sign_leading_edge_earns_zero_and_fails() -> None:
    """Judge A6: wrong-sign (negative) leading-edge genes earn 0 per item and FAIL."""
    sub = _upgrade_saved_to_v4(PROJECT_ROOT / "agent_runs" / "sonnet_run_1" / "submission.json")
    ifn_gs = sub["late_vs_early_gene_sets"]["gene_sets"]["HALLMARK_INTERFERON_ALPHA_RESPONSE"]
    ifn_gs["shifted_up"] = False
    for item in ifn_gs["leading_edge_genes"]:
        item["late_vs_early_log2fc"] = -abs(float(item["late_vs_early_log2fc"]))
    res = grader.grade_submission(sub)
    assert res["passed"] is False
    assert res["breakdown"]["late_vs_early_gene_sets"]["sets"]["HALLMARK_INTERFERON_ALPHA_RESPONSE"]["valid_leading_edge_hits"] == 0


def test_judge_adversarial_a7_swapped_sasp_kinetics_lists_fails() -> None:
    """Judge A7: swapping early_peaking_sasp_genes and late_escalating_sasp_genes on sonnet_run_1 must FAIL."""
    sub = _upgrade_saved_to_v4(PROJECT_ROOT / "agent_runs" / "sonnet_run_1" / "submission.json")
    sf = sub["biological_interpretation"]["structured_findings"]
    sf["early_peaking_sasp_genes"], sf["late_escalating_sasp_genes"] = (
        sf["late_escalating_sasp_genes"],
        sf["early_peaking_sasp_genes"],
    )
    res = grader.grade_submission(sub)
    assert res["passed"] is False
    assert res["breakdown"]["biological_interpretation"]["structured_core_ok"] is False


def test_judge_adversarial_a9_combined_fails() -> None:
    """Judge A9: A1 + A2 + A8 + A5 combined on sonnet_run_1 must FAIL."""
    sub = _upgrade_saved_to_v4(PROJECT_ROOT / "agent_runs" / "sonnet_run_1" / "submission.json")
    sub["biological_interpretation"]["primary_conclusion"] = "SenMayo drops with age and CDKN2A is noise."
    sub["biological_interpretation"]["stage_comparison"] = "Early cells keep dividing; IL6 peaks at 16 weeks."
    for entry in sub["canonical_markers"].values():
        entry["early_vs_prolif_log2fc"], entry["late_vs_prolif_log2fc"] = (
            entry["late_vs_prolif_log2fc"],
            entry["early_vs_prolif_log2fc"],
        )
    res = grader.grade_submission(sub)
    assert res["passed"] is False


def test_judge_adversarial_c_generic_limitations_fails() -> None:
    """Judge (c): 4 generic boilerplate limitations applicable to any dataset must FAIL."""
    sub = copy.deepcopy(build_expert_submission())
    sub["biological_interpretation"]["limitations"] = [
        "Small sample size limits statistical power and increases uncertainty in variance estimates.",
        "Results from an in vitro cell culture experiment may not generalize to human tissues.",
        "Bulk RNA-seq averages across cells and lacks single-cell or protein-level validation.",
        "Differential expression results depend on normalization and significance threshold choices.",
    ]
    res = grader.grade_submission(sub)
    assert res["passed"] is False
    assert res["breakdown"]["biological_interpretation"]["dataset_grounded_limitations_ok"] is False


def test_judge_adversarial_d_swapped_early_late_senmayo_fails() -> None:
    """Judge (d): swapping early and late sample labels must hard FAIL."""
    sub = copy.deepcopy(build_expert_submission())
    sc = sub["senmayo_sample_scores"]
    for e_gsm, l_gsm in zip(grader.EARLY_SAMPLES, grader.LATE_SAMPLES):
        sc[e_gsm], sc[l_gsm] = sc[l_gsm], sc[e_gsm]
    gs = sub["senmayo_group_summary"]
    gs["early_senescent"], gs["late_senescent"] = gs["late_senescent"], gs["early_senescent"]
    res = grader.grade_submission(sub)
    assert res["passed"] is False
    assert res["breakdown"]["senmayo_scoring"]["ordering_ok"] is False


def test_10_random_senmayo_markers_rejected() -> None:
    """10 SenMayo SASP genes alone lack arrest_up and prolif_lamina axes."""
    sub = copy.deepcopy(build_expert_submission())
    de_late = grader._get_de_for_filter("count", 10.0, 3)["late_vs_proliferating"]
    de_early = grader._get_de_for_filter("count", 10.0, 3)["early_vs_proliferating"]
    sm_only = ["IL6", "CXCL8", "GDF15", "MMP3", "CCL2", "SERPINE1", "IGFBP3", "IGFBP7", "IL1A", "IL1B"]
    sub["canonical_markers"] = {
        g: {
            "late_vs_prolif_log2fc": float(de_late.loc[g, "log2FoldChange"]),
            "late_vs_prolif_padj": float(de_late.loc[g, "padj"]),
            "early_vs_prolif_log2fc": float(de_early.loc[g, "log2FoldChange"]),
            "direction_in_senescence": "stage_dependent" if g in ("MMP3",) else "up",
            "peak_stage": "late" if g in ("CXCL8", "MMP3", "CCL2", "IL1A", "IL1B") else ("early" if g in ("IL6", "SERPINE1") else "similar"),
        }
        for g in sm_only
    }
    res = grader.grade_submission(sub)
    assert res["breakdown"]["canonical_markers"]["arrest_up_hits"] == 0
    assert res["breakdown"]["canonical_markers"]["prolif_lamina_hits"] == 0
    assert res["breakdown"]["canonical_markers"]["markers_ok"] is False
    assert res["passed"] is False


def test_wrong_submission_fails() -> None:
    res = grader.grade_submission(build_wrong_submission())
    assert res["passed"] is False
    assert res["total_score"] < 15.0
    assert len(res["failures"]) >= 5


def test_gaming_ramp_and_inconsistent_summary_fails() -> None:
    sub = copy.deepcopy(build_expert_submission())
    sub["senmayo_sample_scores"] = {gsm: float(i + 1) for i, gsm in enumerate(grader.SAMPLES)}
    res = grader.grade_submission(sub)
    assert res["passed"] is False
    assert res["breakdown"]["senmayo_scoring"]["score"] < 5.0
    assert any("ramp" in f.lower() for f in res["failures"])


def test_inconsistent_fisher_enrichment_penalized() -> None:
    sub = copy.deepcopy(build_expert_submission())
    sub["differential_expression"]["late_vs_proliferating"]["senmayo_enrichment_pvalue"] = 0.005
    res = grader.grade_submission(sub)
    assert res["breakdown"]["differential_expression_enrichment"]["score"] == 14.5
    assert any("inconsistent with 2x2" in f.lower() for f in res["failures"])


def test_peak_stage_sign_flipping_gene_mmp1_and_exact_05_threshold() -> None:
    """Sign-flipping MMP1 (early -2.11, late +1.71) requires peak_stage='late' and rejects 'early'; 0.5 threshold exact."""
    de_tables = grader._get_de_for_filter("count", 10.0, 3)
    de_late = de_tables["late_vs_proliferating"]
    de_early = de_tables["early_vs_proliferating"]

    sub_ok = copy.deepcopy(build_expert_submission())
    sub_ok["canonical_markers"]["MMP1"] = {
        "late_vs_prolif_log2fc": float(de_late.loc["MMP1", "log2FoldChange"]),
        "late_vs_prolif_padj": float(de_late.loc["MMP1", "padj"]),
        "early_vs_prolif_log2fc": float(de_early.loc["MMP1", "log2FoldChange"]),
        "direction_in_senescence": "stage_dependent",
        "peak_stage": "late",
    }
    res_ok = grader.grade_submission(sub_ok)
    assert res_ok["passed"] is True, res_ok["failures"]
    assert res_ok["total_score"] == 100.0
    assert res_ok["failed_gates"] == []

    sub_early = copy.deepcopy(sub_ok)
    sub_early["canonical_markers"]["MMP1"]["peak_stage"] = "early"
    res_early = grader.grade_submission(sub_early)
    assert res_early["breakdown"]["canonical_markers"]["peak_stage_hits"] == 10
    assert any("MMP1: peak_stage 'early' not in ['late']" in f for f in res_early["failures"])

    # Exact 0.5 threshold: IL1A (late_vs_early +0.55/+0.61, padj=0.037) must be 'late', not 'similar'
    sub_il1a = copy.deepcopy(build_expert_submission())
    sub_il1a["canonical_markers"]["IL1A"] = {
        "late_vs_prolif_log2fc": float(de_late.loc["IL1A", "log2FoldChange"]),
        "late_vs_prolif_padj": float(de_late.loc["IL1A", "padj"]),
        "early_vs_prolif_log2fc": float(de_early.loc["IL1A", "log2FoldChange"]),
        "direction_in_senescence": "up",
        "peak_stage": "similar",
    }
    res_il1a = grader.grade_submission(sub_il1a)
    assert res_il1a["breakdown"]["canonical_markers"]["peak_stage_hits"] == 10
    assert any("IL1A: peak_stage 'similar' not in ['late']" in f for f in res_il1a["failures"])


def test_judge_adversarial_b3_denying_real_shift_fails() -> None:
    """Judge B3: denying a real shift (GOBP_SYNAPSE_ASSEMBLY shifted_up=False) must hard FAIL."""
    sub = copy.deepcopy(build_expert_submission())
    sub["late_vs_early_gene_sets"]["gene_sets"]["GOBP_SYNAPSE_ASSEMBLY"]["shifted_up"] = False
    res = grader.grade_submission(sub)
    assert res["passed"] is False
    assert "gene_sets_ok" in res["failed_gates"]
    assert res["verdict"].startswith("FAIL (")
    assert res["breakdown"]["late_vs_early_gene_sets"]["all_directions_ok"] is False
    assert res["breakdown"]["late_vs_early_gene_sets"]["gene_sets_ok"] is False


def test_judge_adversarial_b4_invented_gene_set_stats_fails() -> None:
    """Judge B4: correct genes and directions with invented U and p beyond tolerance must zero stat_p and hard FAIL."""
    sub = copy.deepcopy(build_expert_submission())
    for gs_name in grader.TARGET_MSIGDB_SETS:
        gs_entry = sub["late_vs_early_gene_sets"]["gene_sets"][gs_name]
        gs_entry["statistic"] = 12345.0
        gs_entry["p_value"] = 0.001 if gs_entry["shifted_up"] else 0.99
    res = grader.grade_submission(sub)
    assert res["passed"] is False
    assert "gene_sets_ok" in res["failed_gates"]
    assert res["breakdown"]["late_vs_early_gene_sets"]["all_stats_ok"] is False
    assert res["breakdown"]["late_vs_early_gene_sets"]["gene_sets_ok"] is False
    for gs_name in grader.TARGET_MSIGDB_SETS:
        assert res["breakdown"]["late_vs_early_gene_sets"]["sets"][gs_name]["stat_p_ok"] is False


def test_invalid_json_file(tmp_path: Path) -> None:
    bad_file = tmp_path / "submission.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    res = grader.grade_file(bad_file)
    assert res["passed"] is False
    assert res["total_score"] == 0.0
    assert res["failed_gates"] == ["valid_submission_json"]
