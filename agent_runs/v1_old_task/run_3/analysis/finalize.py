import json
import os

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

with open(os.path.join(BASE, "analysis", "results_intermediate.json")) as fh:
    sub = json.load(fh)

sub["biological_interpretation"] = {
    "primary_conclusion": (
        "Replicative senescence in LF1 fibroblasts is accompanied by a strong, monotonic rise in the SenMayo "
        "signature (proliferating < early < late; late vs proliferating p = 1.8e-4, Welch t-test on n = 3 per group). "
        "Late senescence shows 3,866 up and 2,359 down DEGs vs proliferating (padj < 0.05, |log2FC| >= 1), and SenMayo "
        "genes are strongly enriched among the up-regulated genes (57 of 3,866 vs 107 SenMayo genes among 17,206 tested; "
        "hypergeometric p = 3.6e-12; median SenMayo log2FC = 1.30). Canonical cell-cycle arrest markers (CDKN1A, CDKN2A) "
        "and proliferation/lamina markers (MKI67 down, LMNB1 down) move in the expected direction, and SASP-associated "
        "transcripts (IL6, CXCL8, GDF15, MMP3, CCL2, SERPINE1) are up in late senescence."
    ),
    "early_vs_late_dynamics": (
        "Cell-cycle arrest is established early: CDKN1A (log2FC 3.5 early vs 3.3 late), CDKN2A (5.2 vs 5.1), and IL6 "
        "(7.0 vs 5.5) are already maximal or near-maximal at early senescence, and MKI67 is at its most strongly "
        "suppressed early (log2FC -8.8 vs -5.1 late), consistent with proliferative arrest preceding the SASP. The SASP "
        "program is amplified later: MMP3 is down early (log2FC -1.4) but strongly up late (+4.0), CXCL8 rises from 2.3 "
        "early to 5.2 late, and CCL2 from 1.8 to 3.1. The SenMayo score reflects this kinetics: it is near baseline early "
        "(mean 0.02 vs -0.42 proliferating) and increases further late (mean 0.39), with 47 SenMayo genes up early vs 57 "
        "late and median SenMayo log2FC of 0.73 early vs 1.30 late. Early senescence thus shows arrest with partial "
        "signature induction, and late senescence shows the full SASP/secretory program."
    ),
    "limitations": [
        "Small sample size: n = 3 replicates per condition from a single fibroblast line (LF1); group-level inference and "
        "the SenMayo p-value rest on very few samples and do not capture inter-donor or inter-line variability.",
        "Cross-sectional design: the three states are distinct culture populations at different population-doubling "
        "stages, not a time course of the same cells, so 'early' vs 'late' kinetics are inferred from snapshots and may "
        "reflect differences in culture history or cell selection rather than a within-cell trajectory.",
        "Confounding of the senescence signature with proliferation and cell-state composition in bulk RNA-seq: SenMayo "
        "genes overlap with cell-cycle and ECM/SASP programs, the very large log2FC values (|log2FC| > 5 for several "
        "markers) partly reflect low-count shrinkage effects in arrested cells, and no cell-type deconvolution or "
        "replicate-level batch covariates were available. Metadata cell_type labelling ('ES-derived') is also ambiguous "
        "and was not used.",
    ],
}

out = os.path.join(BASE, "submission.json")
with open(out, "w") as fh:
    json.dump(sub, fh, indent=2, allow_nan=False)
print("wrote", out)
