"""SenMayo / senescence analysis for GSE109700 LF1 (run from the task directory)."""
import json, warnings
import numpy as np, pandas as pd
from scipy import stats
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
warnings.filterwarnings("ignore")

PADJ_T, LFC_T = 0.05, 1.0
LOW_CPM, LOW_MIN_SAMPLES = 1.0, 3
ORDER = ["proliferating", "early_senescent", "late_senescent"]

# ---- 1. Load & align ----
raw = pd.read_csv("data/GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz", sep="\t", skiprows=1, dtype={"Geneid": str})
# Header row 1 gives BAM names: pro1-3, early_sen1-3, deep_sen1-3 -> GSM order (metadata sorted by GSM)
bam_to_cond = {"pro": "proliferating", "early_sen": "early_senescent", "deep_sen": "late_senescent"}
meta = pd.read_csv("data/sample_metadata.csv")
meta = meta.sort_values("gsm_id").reset_index(drop=True)
import gzip
header_line = gzip.open("data/GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz", "rt").readline().rstrip("\n")
bams = [x.replace(".bam", "") for x in header_line.split("\t")[1:]]
expected = []
for b in bams:
    pref = b.rstrip("0123456789"); rep = int(b[len(pref):])
    expected.append((bam_to_cond[pref], rep))
gsm_for_col = []
for cond, rep in expected:
    row = meta[(meta.condition == cond) & (meta.replicate == rep)]
    assert len(row) == 1, (cond, rep)
    gsm_for_col.append(row.gsm_id.iloc[0])
counts = raw.set_index("Geneid")
counts.columns = gsm_for_col
counts = counts[sorted(counts.columns)]
assert counts.shape[1] == 9 and counts.index.is_unique
assert (counts.values >= 0).all()
sample_cond = meta.set_index("gsm_id").loc[counts.columns, "condition"]
print("Column->GSM mapping:", list(zip(bams, counts.columns, sample_cond)))

# ---- 2. Entrez -> HGNC ----
hgnc = pd.read_csv("data/hgnc_entrez_to_symbol.tsv", sep="\t", dtype=str)
hgnc_map = dict(zip(hgnc.entrez_id, hgnc.symbol))
ids = counts.index
unmapped_entrez = int(sum(1 for i in ids if i not in hgnc_map))
print("Raw Entrez IDs:", len(ids), "unmapped to HGNC:", unmapped_entrez)

# ---- 3. Low-expression filter: CPM >= 1 in >= 3 samples ----
lib = counts.sum(axis=0)
cpm = counts.div(lib, axis=1) * 1e6
keep = (cpm >= LOW_CPM).sum(axis=1) >= LOW_MIN_SAMPLES
cts = counts[keep]
print("Genes kept by filter:", cts.shape[0])

# ---- 4. Normalization (DESeq2 median-of-ratios via pydeseq2) ----
samples = list(cts.columns)
meta_df = pd.DataFrame({"condition": pd.Categorical(sample_cond.loc[samples].values, categories=ORDER)}, index=samples)
dds = DeseqDataSet(counts=cts.T.astype(int), metadata=meta_df, design="~condition", quiet=True, n_cpus=4)
dds.deseq2()
size_factors = pd.Series(dds.obs["size_factors"].values, index=samples)
norm = cts.div(size_factors, axis=1)
log2norm = np.log2(norm + 1)

def de(contrast):
    st = DeseqStats(dds, contrast=["condition", contrast[0], contrast[1]], quiet=True, n_cpus=4)
    st.summary()
    r = st.results_df.copy()
    r.index = r.index.astype(str)
    return r

res_lp = de(("late_senescent", "proliferating"))
res_ep = de(("early_senescent", "proliferating"))
res_le = de(("late_senescent", "early_senescent"))

# ---- 5. Symbols ----
def add_sym(r):
    r = r.copy()
    r["symbol"] = [hgnc_map.get(i, None) for i in r.index]
    return r
res_lp, res_ep, res_le = map(add_sym, (res_lp, res_ep, res_le))

senmayo = [l.strip() for l in open("data/senmayo_genes.txt") if l.strip()]
sym_to_entrez = {v: k for k, v in hgnc_map.items()}
sm_all_entrez = {g: sym_to_entrez[g] for g in senmayo if g in sym_to_entrez}
sm_in_tested = [g for g in senmayo if g in sym_to_entrez and sym_to_entrez[g] in cts.index]
n_sm_unfiltered = len([g for g in senmayo if g in sym_to_entrez and sym_to_entrez[g] in counts.index])
print("SenMayo symbols:", len(senmayo), "mapped to Entrez in matrix:", n_sm_unfiltered, "tested:", len(sm_in_tested))
print("SenMayo not mapped:", [g for g in senmayo if g not in sym_to_entrez])

# ---- 6. SenMayo score: mean of per-gene z-scores of log2(DESeq2-normalized+1) ----
sm_ids = [sym_to_entrez[g] for g in sm_in_tested]
mat = log2norm.loc[sm_ids]
z = mat.sub(mat.mean(axis=1), axis=0).div(mat.std(axis=1, ddof=1), axis=0)
sm_score = z.mean(axis=0)
group_stats = {}
for c in ORDER:
    v = sm_score[sample_cond.loc[sm_score.index] == c]
    group_stats[c] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1))}
ordered = sorted(ORDER, key=lambda c: group_stats[c]["mean"])
p_lp = stats.ttest_ind(sm_score[sample_cond.loc[sm_score.index] == "late_senescent"],
                       sm_score[sample_cond.loc[sm_score.index] == "proliferating"], equal_var=False).pvalue
print("SenMayo score:", sm_score.round(3).to_dict())
print("Group stats:", group_stats, "order:", ordered, "Welch p:", p_lp)

# ---- 7. DE summaries ----
def sig(r):
    return r[(r.padj < PADJ_T) & (r.log2FoldChange.abs() >= LFC_T)]

sig_lp, sig_ep, sig_le = sig(res_lp), sig(res_ep), sig(res_le)
sm_set = set(sm_in_tested)
universe_syms = set(res_lp.symbol.dropna()) # tested genes with HGNC symbol
for name, r, s in [("late_vs_prolif", res_lp, sig_lp), ("early_vs_prolif", res_ep, sig_ep), ("late_vs_early", res_le, sig_le)]:
    print(name, "up", (s.log2FoldChange > 0).sum(), "down", (s.log2FoldChange < 0).sum())

sm_rows_lp = res_lp[res_lp.symbol.isin(sm_set)]
sm_up_lp = sig_lp[sig_lp.symbol.isin(sm_set) & (sig_lp.log2FoldChange > 0)]
sm_med_lp = float(sm_rows_lp.log2FoldChange.median())
sm_rows_ep = res_ep[res_ep.symbol.isin(sm_set)]
sm_up_ep = sig_ep[sig_ep.symbol.isin(sm_set) & (sig_ep.log2FoldChange > 0)]
sm_med_ep = float(sm_rows_ep.log2FoldChange.median())

# Enrichment: hypergeometric among tested, symbol-mapped genes; up in late vs prolif
tested_syms = set(res_lp.symbol.dropna())
N = len(tested_syms)
K = len(sm_set & tested_syms)
up_syms = set(sig_lp[sig_lp.log2FoldChange > 0].symbol.dropna())
n_up = len(up_syms & tested_syms)
k = len(sm_set & up_syms & tested_syms)
p_enrich = stats.hypergeom.sf(k - 1, N, K, n_up)
print(f"Enrichment: N={N} K={K} n_up={n_up} k={k} p={p_enrich}")

# Save intermediates
res_lp.to_csv("de_late_vs_prolif.tsv", sep="\t")
res_ep.to_csv("de_early_vs_prolif.tsv", sep="\t")
res_le.to_csv("de_late_vs_early.tsv", sep="\t")
sm_score.to_csv("senmayo_sample_scores.tsv", sep="\t", header=["senmayo_score"])

# ---- 8. Biology tables & submission ----
def row(r_table, gene):
    m = r_table[r_table.symbol == gene]
    assert len(m) == 1, gene
    return m.iloc[0]

MARKERS = ["CDKN1A", "CDKN2A", "CDKN2B", "TP53", "GDF15", "MKI67", "TOP2A", "CCNB1",
           "LMNB1", "LMNB2", "HMGB2", "IL6", "IL1A", "IL1B", "CXCL8", "MMP1", "MMP3",
           "SERPINE1", "IGFBP7", "ICAM1"]
canon = {}
for g in MARKERS:
    a, b = row(res_lp, g), row(res_ep, g)
    lp_l, ep_l = float(a.log2FoldChange), float(b.log2FoldChange)
    sig_l, sig_e = a.padj < PADJ_T, b.padj < PADJ_T
    if sig_l and sig_e and lp_l > 0 and ep_l > 0:
        direction = "up"
    elif sig_l and sig_e and lp_l < 0 and ep_l < 0:
        direction = "down"
    else:
        direction = "stage_dependent"
    canon[g] = {"late_vs_prolif_log2fc": lp_l, "late_vs_prolif_padj": float(a.padj),
                "early_vs_prolif_log2fc": ep_l, "direction_in_senescence": direction}

REP = ["STMN2", "CADPS", "CHL1", "SCG2", "CADPS2", "NCAM1", "SCN2B", "RELN", "NTNG1", "SYNDIG1"]
rep_genes = []
for g in REP:
    r = row(res_le, g)
    rep_genes.append({"gene": g, "late_vs_early_log2fc": float(r.log2FoldChange),
                      "late_vs_early_padj": float(r.padj),
                      "early_vs_prolif_log2fc": float(row(res_ep, g).log2FoldChange)})

def nsig(r, up):
    s = sig(r)
    return int((s.log2FoldChange > 0).sum()) if up else int((s.log2FoldChange < 0).sum())

gs = group_stats
submission = {
    "dataset_summary": {
        "n_samples": 9,
        "conditions": ORDER,
        "normalization_method": "DESeq2 median-of-ratios size factors (pydeseq2 0.7.0) on raw featureCounts; log2(normalized+1) for scoring",
        "de_method": "pydeseq2 0.7.0 DESeq2-style negative-binomial GLM, design ~condition, Wald test, Benjamini-Hochberg padj; no LFC shrinkage (unshrunk log2FC reported); low-count filter CPM>=1 in >=3 samples",
        "low_count_filter": {"metric": "cpm", "min_value": LOW_CPM, "min_samples": LOW_MIN_SAMPLES},
        "de_padj_threshold": PADJ_T,
        "de_abs_log2fc_threshold": LFC_T,
        "senmayo_scoring_method": "Per-gene z-score across the 9 samples of log2(size-factor-normalized counts+1) for SenMayo genes passing the expression filter; sample score = mean z-score across those genes",
        "n_expressed_genes_tested": int(cts.shape[0]),
        "n_senmayo_genes_unfiltered": int(n_sm_unfiltered),
        "n_senmayo_genes_tested": int(len(sm_in_tested)),
    },
    "senmayo_sample_scores": {k: float(v) for k, v in sm_score.sort_index().items()},
    "senmayo_group_summary": {
        "proliferating": gs["proliferating"],
        "early_senescent": gs["early_senescent"],
        "late_senescent": gs["late_senescent"],
        "ordered_groups_low_to_high": ordered,
        "late_vs_proliferating_pvalue": float(p_lp),
    },
    "differential_expression": {
        "late_vs_proliferating": {
            "n_sig_up": nsig(res_lp, True), "n_sig_down": nsig(res_lp, False),
            "senmayo_sig_up_count": int(len(sm_up_lp)),
            "senmayo_median_log2fc": sm_med_lp,
            "senmayo_enrichment_pvalue": float(p_enrich),
        },
        "early_vs_proliferating": {
            "n_sig_up": nsig(res_ep, True), "n_sig_down": nsig(res_ep, False),
            "senmayo_sig_up_count": int(len(sm_up_ep)),
            "senmayo_median_log2fc": sm_med_ep,
        },
        "late_vs_early": {"n_sig_up": nsig(res_le, True), "n_sig_down": nsig(res_le, False)},
    },
    "canonical_markers": canon,
    "late_vs_early_non_senmayo_program": {
        "dominant_program_name": "Neuronal / synaptic-vesicle and axon-guidance gene de-repression",
        "biological_interpretation": "Beyond SenMayo and cell-cycle genes, late (16-week) senescent fibroblasts specifically up-regulate a large neuronal/synaptic gene set (STMN2, CADPS/CADPS2, SCG2, NCAM1, CHL1, SCN2B, RELN, NTNG1, SYNDIG1) relative to early (8-week) senescence, where these genes are flat or repressed. This is a late, progressive transcriptional state change consistent with chromatin de-repression and loss of fibroblast identity, rather than a SASP program; SASP re-escalation (IL1B, CXCL8, MMP1, MMP3, SPP1) occurs in parallel and is captured by the SASP markers.",
        "representative_genes": rep_genes,
    },
    "biological_interpretation": {
        "structured_findings": {
            "senmayo_elevated_in_senescence": bool(gs["early_senescent"]["mean"] > gs["proliferating"]["mean"] and gs["late_senescent"]["mean"] > gs["proliferating"]["mean"]),
            "early_senescent_cell_cycle_arrested": bool(row(res_ep, "MKI67").log2FoldChange < 0 and row(res_ep, "CDKN1A").log2FoldChange > 0),
            "early_arrest_up_genes": ["CDKN1A", "CDKN2A", "CDKN2B", "TP53"],
            "early_repressed_prolif_lamina_genes": ["MKI67", "TOP2A", "CCNB1", "LMNB1", "LMNB2", "HMGB2"],
            "early_peaking_sasp_genes": ["IL6", "SERPINE1", "IGFBP7", "ICAM1"],
            "late_escalating_sasp_genes": ["IL1B", "CXCL8", "MMP1", "MMP3", "SPP1"],
        },
        "dataset_specific_audit": {
            "unmapped_entrez_count": unmapped_entrez,
            "geo_cell_type_metadata_string": str(meta.geo_cell_type.iloc[0]),
        },
        "primary_conclusion": (
            f"SenMayo score rises from proliferating (mean {gs['proliferating']['mean']:.2f}) to early senescent "
            f"({gs['early_senescent']['mean']:.2f}) to late senescent ({gs['late_senescent']['mean']:.2f}; Welch p={p_lp:.1e} "
            f"late vs proliferating), and SenMayo genes are over-represented among late-up genes (hypergeometric p={p_enrich:.1e}). "
            "Early senescence is marked by p21/p16/p15 induction and repression of proliferation and lamina genes with a transient "
            "IL6/SERPINE1/ICAM1 SASP peak; late senescence shows re-escalation of inflammatory and MMP SASP genes (IL1B, CXCL8, MMP1, MMP3) "
            "plus a neuronal/synaptic gene de-repression program not seen early."),
        "stage_comparison": "Early senescence (8 wk) is dominated by cell-cycle arrest and a strong, transient SASP peak (IL6, SERPINE1, ICAM1, IGFBP7 maximal early and reduced late). Late senescence (16 wk) retains arrest (CDKN2A/CDKN1A stable) but shows a second wave of inflammatory and MMP SASP genes (IL1B, CXCL8, MMP1, MMP3, SPP1) and a neuronal/synaptic gene program, with cell-cycle and lamina genes (LMNB1, HMGB2, MKI67) partially rebounding relative to early but still below proliferating levels.",
        "limitations": [
            "Only n=3 biological replicates per state from a single fibroblast line (LF1); power for DE and per-gene inference is limited and LFC estimates are unshrunk.",
            "Early and late states are defined by culture duration (8 vs 16 weeks of serial passaging), so time-in-culture, passage number and cumulative population doublings are confounded with senescence stage; no time-matched or stimulus-induced controls are available.",
            "1523 of 28395 featureCounts Entrez IDs have no HGNC symbol, and only 89 of the 124 SenMayo genes pass the CPM filter; gene-level calls depend on the Entrez-to-symbol mapping and the low-count filter.",
            "Sample-level SenMayo scores are mean within-dataset z-scores over 9 samples, so they are relative rather than absolute and depend on gene-set composition; the group test is a Welch t-test on n=3 vs n=3 scores.",
            "Bulk RNA-seq averages heterogeneous senescent subpopulations and cannot separate cell-autonomous SASP from paracrine or compositional effects; the neuronal-gene signal may reflect chromatin de-repression but is not validated here.",
        ],
    },
}

def _walk(o):
    if isinstance(o, dict):
        for v in o.values():
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)
    else:
        yield o
for v in _walk(submission):
    if isinstance(v, float):
        assert np.isfinite(v), v

with open("submission.json", "w") as f:
    json.dump(submission, f, indent=2)
print("Wrote submission.json")
