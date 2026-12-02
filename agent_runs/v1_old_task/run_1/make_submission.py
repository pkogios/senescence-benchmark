import json

with open("./submission_numbers.json") as f:
    sub = json.load(f)

sub["biological_interpretation"] = {
    "primary_conclusion": (
        "Replicative senescence in LF1 fibroblasts is accompanied by a strong, monotonic rise in the "
        "SenMayo score (proliferating -0.42 < early -0.02 < late 0.39; late vs proliferating Welch p = 1.8e-4). "
        "Late senescence shows broad transcriptional remodelling (3,866 up / 2,359 down DEGs vs proliferating), "
        "with SenMayo genes strongly enriched among late-upregulated DEGs (57 of 3,866; Fisher one-sided "
        "p = 3.6e-12; median SenMayo log2FC 1.30). Cell-cycle markers (MKI67, LMNB1) are strongly down and "
        "CDKN1A/CDKN2A and the SASP-related genes IL6, CXCL8, GDF15, CCL2, MMP3 and SERPINE1 are up."
    ),
    "early_vs_late_dynamics": (
        "Cell-cycle arrest is established early: at the early_senescent stage MKI67 (log2FC -8.8 vs -5.1 late) "
        "and LMNB1 (-6.9 vs -5.7) are already more strongly down than in late cells, and CDKN1A/CDKN2A are "
        "already strongly up (+3.5 and +5.2). The SASP program is not fully engaged early: IL6 (+7.0 vs +5.5), "
        "GDF15 and SERPINE1 are high early, but MMP3 is down early (-1.4) and rises to +4.0 late, CXCL8 rises "
        "from +2.3 to +5.2, and CCL2 from +1.8 to +3.1. Consistent with this, the SenMayo score is near baseline "
        "in early cells (0.02) and reaches its highest level late (0.39), and late cells have more SenMayo "
        "DEGs and a higher median SenMayo log2FC (1.30 vs 0.73). Growth arrest therefore precedes, and is "
        "partly independent of, the full SASP secretory program."
    ),
    "limitations": [
        "Only n = 3 biological replicates per state, from a single cell line (LF1); effect sizes and the "
        "SenMayo-score differences are not generalisable beyond this model, and inference is limited by small n.",
        "Sampling is cross-sectional at two replicative stages: condition is confounded with population "
        "doublings, passage history and culture time, and no time course or intervention (e.g. induced "
        "senescence, senolytic treatment) is available, so causal ordering cannot be established.",
        "Bulk RNA-seq averages over a heterogeneous population, so cell-cycle loss and SASP changes may reflect "
        "shifts in subpopulation composition; the sample metadata labels the cell type as 'ES-derived' and "
        "the data do not resolve this, and the SenMayo signature was itself derived from related senescence "
        "datasets, so the SenMayo enrichment is not fully independent validation.",
    ],
}

with open("./submission.json", "w") as f:
    json.dump(sub, f, indent=2)
print("written")
