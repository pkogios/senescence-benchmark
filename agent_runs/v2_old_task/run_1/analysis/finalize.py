import json

PATH = "submission.json"
with open(PATH) as fh:
    sub = json.load(fh)

sub["biological_interpretation"] = {
    "primary_conclusion": (
        "SenMayo score rises monotonically across replicative states of LF1 fibroblasts "
        "(proliferating mean -0.42, early_senescent 0.02, late_senescent 0.39; late vs proliferating Welch t-test p=1.8e-4). "
        "Late senescence (16 wk) is a strong transcriptional program: 3866 up and 2359 down genes vs proliferating "
        "(padj<0.05, |log2FC|>=1). SenMayo genes are enriched among late-up genes (57 of 107 tested, hypergeometric p=3.6e-12; "
        "median SenMayo log2FC 1.30). Canonical markers CDKN1A, CDKN2A, CDKN2B, IL6, CXCL8, GDF15, SERPINE1 and IGFBP3 are "
        "up, while LMNB1 is down (log2FC -5.7) and proliferation genes MKI67 and CCNB1 are strongly down."
    ),
    "stage_comparison": (
        "Early senescence (8 wk) already shows the core arrest and proliferation-loss program: CDKN2A, CDKN2B, CDKN1A, IL6 "
        "and GDF15 are induced at similar or larger magnitude than in late cells, and MKI67, CCNB1 and LMNB1 are strongly "
        "repressed (MKI67 log2FC -8.8 early vs -5.1 late). The SenMayo score, however, is still near the proliferating-to-late "
        "midpoint (0.02, below late 0.39), so the signature is a late-stage amplification. Selected secretory/ECM genes diverge by stage: "
        "MMP1 (-2.1 early, +1.7 late), MMP3 (-1.4 early, +4.0 late) and TP53 (not significant late) are stage-dependent. "
        "Early cells are a senescence-like arrest state with an emerging secretome; late cells add a strong, ECM-remodelling "
        "and SASP-associated program."
    ),
    "limitations": [
        "Only n=3 biological replicates per state from a single donor-derived cell line (LF1); the 3-vs-3 SenMayo test and the "
        "DE model have limited power and generalisability across donors or cell types.",
        "Stages are defined by culture duration (8 vs 16 weeks of serial passaging) rather than matched experimental perturbations, so "
        "time-in-culture, passage-associated drift and population composition are confounded with senescence.",
        "Bulk RNA-seq of mixed populations cannot resolve cell-to-cell heterogeneity or the fraction of truly senescent cells; there is no "
        "orthogonal validation (e.g. SA-beta-gal, EdU/Ki-67 protein, p16 protein) in this dataset.",
        "Gene-level analysis depends on Entrez-to-HGNC mapping (1,523 featureCounts IDs had no symbol and were dropped), and the SenMayo "
        "z-score score is relative to these nine samples rather than an absolute, externally calibrated metric.",
    ],
}

with open(PATH, "w") as fh:
    json.dump(sub, fh, indent=2)

# Final sanity check: no placeholder text, NaN or Infinity
raw = open(PATH).read()
assert "PLACEHOLDER" not in raw and "NaN" not in raw and "Infinity" not in raw
print("submission.json finalized and validated")
