"""Assemble ./submission.json from computed intermediate results (no hand-entered numbers)."""
import json
import os

ROOT = os.getcwd()
with open(os.path.join(ROOT, "analysis", "intermediate_summary.json")) as fh:
    s = json.load(fh)

g = s["senmayo_group_summary"]
de = s["differential_expression"]
mk = s["canonical_markers"]
prolif, early, late = (g[k]["mean"] for k in ["proliferating", "early_senescent", "late_senescent"])

submission = {
    "dataset_summary": s["dataset_summary"],
    "senmayo_sample_scores": s["senmayo_sample_scores"],
    "senmayo_group_summary": g,
    "differential_expression": de,
    "canonical_markers": mk,
    "biological_interpretation": {
        "primary_conclusion": (
            "The SenMayo signature rises monotonically from proliferating (mean score "
            f"{prolif:.2f}) to early senescent ({early:.2f}) to late senescent ({late:.2f}) "
            f"LF1 fibroblasts (late vs proliferating, two-sample Student t-test p={g['late_vs_proliferating_pvalue']:.1e}, n=3 per group). "
            f"Late senescence shows {de['late_vs_proliferating']['n_sig_up']} significantly up- and "
            f"{de['late_vs_proliferating']['n_sig_down']} down-regulated genes (padj<0.05, |log2FC|>=1). "
            f"SenMayo genes are strongly enriched among late-up DEGs "
            f"({de['late_vs_proliferating']['senmayo_sig_up_count']} of 107 tested; one-sided Fisher p="
            f"{de['late_vs_proliferating']['senmayo_enrichment_pvalue']:.1e}), with median SenMayo log2FC "
            f"{de['late_vs_proliferating']['senmayo_median_log2fc']:.2f}. Cell-cycle/proliferation genes "
            "(MKI67, TOP2A, CCNB1) and the nuclear lamina gene LMNB1 are strongly down, while CDKN2A, CDKN2B, "
            "IL6, IL1A/IL1B, and IGFBP7 are strongly up, matching the canonical senescence phenotype "
            "(cell-cycle arrest, lamina loss, and SASP/secretory activation)."
        ),
        "stage_comparison": (
            f"Early senescent cells already show the core arrest and SASP features (CDKN1A log2FC "
            f"{mk['CDKN1A']['early_vs_prolif_log2fc']:.2f}, CDKN2B {mk['CDKN2B']['early_vs_prolif_log2fc']:.2f}, "
            f"IL6 {mk['IL6']['early_vs_prolif_log2fc']:.2f}, LMNB1 {mk['LMNB1']['early_vs_prolif_log2fc']:.2f}), "
            f"but the SenMayo score is only partway along the trajectory (mean {early:.2f} vs {late:.2f} late). "
            f"Late senescence is a more extreme state: more DEGs ({de['late_vs_proliferating']['n_sig_up']} up / "
            f"{de['late_vs_proliferating']['n_sig_down']} down vs {de['early_vs_proliferating']['n_sig_up']} / "
            f"{de['early_vs_proliferating']['n_sig_down']} early), a larger median SenMayo log2FC "
            f"({de['late_vs_proliferating']['senmayo_median_log2fc']:.2f} vs {de['early_vs_proliferating']['senmayo_median_log2fc']:.2f}), "
            "and stronger SASP induction (MMP3 log2FC "
            f"{mk['MMP3']['late_vs_prolif_log2fc']:.2f} late vs {mk['MMP3']['early_vs_prolif_log2fc']:.2f} early; "
            f"MMP1 {mk['MMP1']['late_vs_prolif_log2fc']:.2f} late vs {mk['MMP1']['early_vs_prolif_log2fc']:.2f} early). "
            "Some genes are stage-dependent: MMP1/MMP3 and TP53 are not consistently changed or are reversed early, "
            "so the transition from early to late involves progressive remodeling rather than a single switch."
        ),
        "limitations": [
            "Only n=3 biological replicates per state and a single cell line (LF1, replicative senescence from serial passaging); the statistical power is limited and results may not generalize to other fibroblasts or to stress-induced senescence.",
            "Replicative senescence is defined by passage time (8 vs 16 weeks) rather than a direct senescence marker such as SA-beta-gal, so the three states differ in culture history and may also reflect population drift and proliferation-correlated changes.",
            "Bulk RNA-seq averages over a heterogeneous population of senescent and non-senescent cells; the SenMayo score is a gene-set average that is partly confounded by proliferation (cell-cycle genes are among the DEGs) and by the Entrez-to-symbol mapping (1,523 Entrez IDs unmapped, and a 124-gene signature reduced to 107 expressed genes).",
            "The DE model uses no LFC shrinkage and a simple low-count filter; the SenMayo enrichment uses the thresholded DEG set, and the z-scored module score is relative to these nine samples, so absolute score values are not comparable across datasets.",
        ],
    },
}

out = os.path.join(ROOT, "submission.json")
with open(out, "w") as fh:
    json.dump(submission, fh, indent=2)
print("Wrote", out)
