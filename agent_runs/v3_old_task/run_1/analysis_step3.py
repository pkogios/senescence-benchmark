"""Step 3: add narrative fields to the computed draft and write ./submission.json (strict JSON)."""
import json, math

with open("results/submission_draft.json") as f:
    sub = json.load(f)

bi = sub["biological_interpretation"]
bi["primary_conclusion"] = (
    "SenMayo score increases monotonically from proliferating (mean -0.48) to early senescent (0.04) to late "
    "senescent (0.44); late vs proliferating Welch t-test p = 9.1e-5 (n = 3 per group). SenMayo genes are "
    "strongly enriched among late-up genes (49 of 89 significantly up; hypergeometric p = 2.0e-13). Cell-cycle "
    "arrest genes (CDKN1A, CDKN2A, CDKN2B, GDF15) are induced already in early senescence and remain high late. "
    "Proliferation/lamina genes (LMNB1, MKI67, TOP2A, MCM2, CCNB1) are repressed in both stages, with MKI67 and "
    "TOP2A partially rebounding late. Inflammatory/secretory genes split by stage: IL6 and SERPINE1 peak early, "
    "whereas IL1A, IL1B, CXCL8, CCL2, CXCL1, MMP1, MMP3 escalate late. Late senescence is also marked by a large "
    "neuronal/synaptic-like non-SASP program (1314 up vs 349 down late vs early).")
bi["stage_comparison"] = (
    "Early senescence (8 weeks) is characterised by cell-cycle arrest with the strongest proliferation shutdown "
    "(MKI67 log2FC -8.8, TOP2A -7.7 vs proliferating) and an early SASP peak (IL6 +7.0, SERPINE1 +3.4). Late "
    "senescence (16 weeks) retains the arrest program and shows a rise of the SASP toward inflammatory and "
    "matrix-remodelling genes (IL1B +7.0, IL1A +7.2, CXCL8 +5.3, MMP3 +4.1 vs proliferating), while SenMayo "
    "median log2FC rises from 0.80 (early) to 1.38 (late). Relative to early, late cells show partial "
    "proliferation-gene rebound (MKI67 +3.8, TOP2A +2.9, CCNB1 +1.1 log2FC) and a non-SASP program dominated by "
    "neuronal/synaptic and axon-guidance genes (STMN2 +9.8, CADPS +8.9, NCAM1 +5.5, UNC13A +5.3 log2FC).")
bi["limitations"] = [
    "Single fibroblast strain (LF1) with n = 3 per state; the three states are replicative-senescence time points "
    "(8 and 16 weeks of serial passaging), so stage is confounded with passage number, time in culture and any "
    "culture-drift effects; no independent senescence induction or second donor is available.",
    "Differential expression uses unshrunken pydeseq2 log2 fold changes after a lenient CPM >= 1 in >= 3 samples "
    "filter; many large fold changes (e.g. STMN2, CADPS, PYHIN1) arise from low-count or near-zero baselines in "
    "one state, so the magnitude of the late-specific neuronal/synaptic program is likely inflated and its "
    "interpretation requires validation (e.g. independent cohort or shrinkage-based LFCs).",
    "SenMayo scoring uses 89 of the 124 signature genes that pass the expression filter (35 dropped), averages "
    "per-gene z-scores across only nine samples, so scores are relative within this dataset and not comparable "
    "across studies; the late-vs-proliferating p-value rests on a 3-vs-3 Welch t-test.",
    "1523 of 28395 featureCounts Entrez IDs (5.4%) have no HGNC symbol in the supplied mapping and were excluded; "
    "the supplied geo_cell_type string ('ES-derived lung fibroblast cells') is inconsistent with the primary "
    "fibroblast growth protocol and was reported verbatim but not relied upon.",
    "The neuronal/synaptic program was named by manual review of the top-ranked non-SenMayo, non-cell-cycle "
    "late-vs-early genes rather than a formal gene-set enrichment test, so its label is descriptive.",
]

def check(x, path="root"):
    if isinstance(x, float):
        assert math.isfinite(x), path
    elif isinstance(x, dict):
        for k, v in x.items(): check(v, f"{path}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x): check(v, f"{path}[{i}]")
check(sub)
with open("submission.json", "w") as f:
    json.dump(sub, f, indent=2, allow_nan=False)
print("wrote submission.json")
