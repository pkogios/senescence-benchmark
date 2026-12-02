"""End-to-end analysis of GSE109700 (LF1 replicative senescence) -> submission.json.

Run from the working directory:  python analysis.py
"""
import gzip
import json
import math
import re

import numpy as np
import pandas as pd
from scipy import stats
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

DATA = "data"
OUT = "submission.json"
PADJ_THR = 0.05
LFC_THR = 1.0
CPM_THR = 1.0
MIN_SAMPLES = 3

# ---------------------------------------------------------------- 1. load data
# featureCounts output: line 1 = BAM paths, line 2 = header "Geneid  Sample i ...".
# Column order is pro1..3, early_sen1..3, deep_sen1..3, which corresponds to the
# GSM IDs in sample_metadata.csv ordered by (condition, replicate).
with gzip.open(f"{DATA}/GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz", "rt") as fh:
    bam_line = fh.readline().rstrip("\n").split("\t")[1:]
raw = pd.read_csv(
    f"{DATA}/GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz",
    sep="\t", skiprows=1, dtype={"Geneid": str}, compression="gzip",
)
raw = raw.set_index("Geneid")
assert raw.shape[1] == 9, raw.shape

meta = pd.read_csv(f"{DATA}/sample_metadata.csv", dtype=str)
meta["replicate"] = meta["replicate"].astype(int)
bam_to_cond = {"pro": "proliferating", "early_sen": "early_senescent", "deep_sen": "late_senescent"}
col_map = {}
for col, bam in zip(raw.columns, bam_line):
    stem = bam.replace(".bam", "")
    prefix, rep = stem[:-1], int(stem[-1])
    cond = bam_to_cond[prefix]
    gsm = meta.loc[(meta.condition == cond) & (meta.replicate == rep), "gsm_id"]
    assert len(gsm) == 1, (bam, cond, rep)
    col_map[col] = gsm.iloc[0]
counts = raw.rename(columns=col_map)[meta.sort_values("gsm_id")["gsm_id"].tolist()]
counts.columns.name = None
meta = meta.set_index("gsm_id").loc[counts.columns]
assert meta["condition"].tolist() == [
    "proliferating"] * 3 + ["early_senescent"] * 3 + ["late_senescent"] * 3

# ---------------------------------------------------------- 2. symbol mapping
hgnc = pd.read_csv(f"{DATA}/hgnc_entrez_to_symbol.tsv", sep="\t", dtype=str)
sym_map = dict(zip(hgnc["entrez_id"], hgnc["symbol"]))
ids = counts.index.astype(str)
unmapped_entrez_count = int(sum(1 for i in ids if i not in sym_map or pd.isna(sym_map.get(i))))
symbols = pd.Series([sym_map.get(i) for i in ids], index=counts.index)
print("raw Entrez IDs:", len(ids), "| unmapped to HGNC symbol:", unmapped_entrez_count)

# ------------------------------------------------------- 3. low-count filter
lib_size = counts.sum(axis=0)
cpm = counts.div(lib_size, axis=1) * 1e6
keep_expr = (cpm >= CPM_THR).sum(axis=1) >= MIN_SAMPLES
mapped = symbols.notna()
# keep only symbol-mapped genes, and collapse duplicate symbols to the most-expressed row
universe = counts[keep_expr & mapped].copy()
universe["symbol"] = symbols[universe.index]
universe["_mean"] = universe.drop(columns="symbol").mean(axis=1)
universe = universe.sort_values("_mean", ascending=False).drop_duplicates("symbol")
universe = universe.set_index("symbol").drop(columns="_mean")
print("genes passing CPM>=1 in >=3 samples & mapped:", universe.shape[0])

# ---------------------------------------------------- 4. normalization + DE
cnt_t = universe.T.astype(int)  # samples x genes
md = meta[["condition"]].copy()
md["condition"] = pd.Categorical(
    md["condition"], categories=["proliferating", "early_senescent", "late_senescent"])
dds = DeseqDataSet(counts=cnt_t, metadata=md, design="~condition", quiet=True)
dds.deseq2()
size_factors = pd.Series(dds.obs["size_factors"], index=cnt_t.index)
norm = pd.DataFrame(dds.layers["normed_counts"], index=cnt_t.index, columns=cnt_t.columns)

def run_contrast(a, b):
    st = DeseqStats(dds, contrast=["condition", a, b], quiet=True)
    st.summary()
    res = st.results_df.copy()
    return res

res_lp = run_contrast("late_senescent", "proliferating")
res_ep = run_contrast("early_senescent", "proliferating")
res_le = run_contrast("late_senescent", "early_senescent")
for r in (res_lp, res_ep, res_le):
    r.dropna(subset=["padj"], inplace=True)  # noqa

def sig_counts(res):
    s = (res.padj < PADJ_THR) & (res.log2FoldChange.abs() >= LFC_THR)
    return int((s & (res.log2FoldChange > 0)).sum()), int((s & (res.log2FoldChange < 0)).sum())

# --------------------------------------------------- 5. SenMayo signature
senmayo_all = [g.strip() for g in open(f"{DATA}/senmayo_genes.txt") if g.strip()]
senmayo_all = list(dict.fromkeys(senmayo_all))
senmayo_tested = [g for g in senmayo_all if g in universe.index]
print("SenMayo unfiltered:", len(senmayo_all), "| tested:", len(senmayo_tested))

# log2(CPM+1) on the filtered universe, per-gene z-score across the 9 samples,
# SenMayo score = mean z across tested SenMayo genes.
log_cpm = np.log2(universe.div(lib_size[universe.columns], axis=1) * 1e6 + 1)
sm = log_cpm.loc[senmayo_tested]
z = sm.sub(sm.mean(axis=1), axis=0).div(sm.std(axis=1, ddof=1), axis=0)
score = z.mean(axis=0)
score_dict = {gsm: float(round(score[gsm], 6)) for gsm in counts.columns}

groups = {c: [g for g in counts.columns if meta.loc[g, "condition"] == c]
          for c in ["proliferating", "early_senescent", "late_senescent"]}
gsum = {}
for c, gs in groups.items():
    v = score[gs].astype(float)
    gsum[c] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1))}
ordered = sorted(gsum, key=lambda c: gsum[c]["mean"])
t_p = stats.ttest_ind(score[groups["late_senescent"]], score[groups["proliferating"]],
                      equal_var=False).pvalue

# ----------------------------------------------------- 6. DE summaries
sen_set = set(senmayo_tested)
def sen_stats(res):
    r = res.loc[res.index.intersection(senmayo_tested)]
    return int(((r.padj < PADJ_THR) & (r.log2FoldChange >= LFC_THR)).sum()), float(r.log2FoldChange.median())

lp_up, lp_dn = sig_counts(res_lp)
ep_up, ep_dn = sig_counts(res_ep)
le_up, le_dn = sig_counts(res_le)
lp_sen_up, lp_sen_med = sen_stats(res_lp)
ep_sen_up, ep_sen_med = sen_stats(res_ep)

# hypergeometric enrichment of SenMayo among late-vs-prolif significantly UP genes
up_lp = set(res_lp.index[(res_lp.padj < PADJ_THR) & (res_lp.log2FoldChange >= LFC_THR)])
universe_set = set(res_lp.index)
N = len(universe_set)
K = len(sen_set & universe_set)
n = len(up_lp & universe_set)
k = len(up_lp & sen_set & universe_set)
enrich_p = float(stats.hypergeom.sf(k - 1, N, K, n))

# ----------------------------------------------- 7. canonical markers
CANON = ["CDKN1A", "CDKN2A", "CDKN2B", "TP53", "GLB1", "LMNB1",
         "MKI67", "TOP2A", "CCNB1", "MCM2",
         "IL6", "IL1A", "CXCL8", "MMP1", "MMP3", "SERPINE1",
         "IGFBP3", "IGFBP7", "GDF15", "CCL2"]
CANON = [g for g in CANON if g in universe.index]
assert len(CANON) >= 10, CANON
ARREST = ["CDKN1A", "CDKN2A", "CDKN2B", "TP53", "GLB1"]
PROLIF_LAMINA = ["LMNB1", "MKI67", "TOP2A", "CCNB1", "MCM2"]
SECRETORY = ["IL6", "IL1A", "CXCL8", "MMP1", "MMP3", "SERPINE1", "IGFBP3", "IGFBP7", "GDF15", "CCL2"]

markers = {}
for g in CANON:
    lp, ep = res_lp.loc[g], res_ep.loc[g]
    sig_l = lp.padj < PADJ_THR
    sig_e = ep.padj < PADJ_THR
    if sig_l and sig_e and np.sign(lp.log2FoldChange) == np.sign(ep.log2FoldChange):
        direction = "up" if lp.log2FoldChange > 0 else "down"
    else:
        direction = "stage_dependent"
    markers[g] = {
        "late_vs_prolif_log2fc": float(lp.log2FoldChange),
        "late_vs_prolif_padj": float(lp.padj),
        "early_vs_prolif_log2fc": float(ep.log2FoldChange),
        "direction_in_senescence": direction,
    }

# ------------------------------------------- 8. structured biological findings
def sig_up(res, g):
    return g in res.index and res.loc[g, "padj"] < PADJ_THR and res.loc[g, "log2FoldChange"] > 0

def sig_dn(res, g):
    return g in res.index and res.loc[g, "padj"] < PADJ_THR and res.loc[g, "log2FoldChange"] < 0

early_arrest_up = [g for g in ARREST if sig_up(res_ep, g)]
early_repressed = [g for g in PROLIF_LAMINA if sig_dn(res_ep, g)]
early_peaking = [g for g in SECRETORY if sig_up(res_ep, g)
                 and g in res_le.index and res_le.loc[g, "log2FoldChange"] < 0]
late_escalating = [g for g in SECRETORY if g in res_le.index and sig_up(res_le, g)
                   and sig_up(res_lp, g)]

CELL_CYCLE = {
    "MKI67", "TOP2A", "CCNB1", "CCNB2", "CDK1", "CDC20", "PLK1", "AURKA", "AURKB", "BUB1",
    "BUB1B", "MAD2L1", "CENPA", "CENPE", "CENPF", "KIF11", "KIF20A", "KIF2C", "KIF4A",
    "NUSAP1", "TPX2", "BIRC5", "CCNA2", "CDC6", "CDT1", "MCM2", "MCM3", "MCM4", "MCM5",
    "MCM6", "MCM7", "MCM10", "E2F1", "E2F2", "RRM2", "TYMS", "PCNA", "FEN1", "UBE2C",
    "ASPM", "DLGAP5", "CDCA8", "CDCA3", "HMMR", "RACGAP1", "ECT2", "NCAPG", "NCAPH",
    "SMC2", "SMC4", "KIF23", "CKS2", "CKAP2L", "TTK", "ZWINT", "FOXM1", "MYBL2", "TK1",
    "RAD51", "CCNE1", "CCNE2", "CDC25C", "CDKN3", "GINS2", "MELK", "PBK", "TROAP",
    "CENPU", "HJURP", "DEPDC1", "CDCA5", "ESCO2", "SGOL1", "NUF2", "NDC80", "SPC25",
    "KIF14", "ANLN", "CEP55", "PRC1", "STMN1", "ORC1", "ORC6", "POLA1", "POLE2", "RFC4",
    "CHEK1", "WEE1", "GTSE1", "CCNF", "CDC25A", "RRM1", "UHRF1", "MCM8", "HELLS",
}
cc_in = [g for g in CELL_CYCLE if g in res_le.index]
cc_median_ep = float(res_ep.loc[[g for g in cc_in if g in res_ep.index], "log2FoldChange"].median())

# late-specific non-SASP, non-SenMayo, non-cell-cycle program
SASP_SET = set(SECRETORY) | {"CXCL1", "TIMP1", "ICAM1", "VEGFA", "IL1B"}
NONCODING = re.compile(r"^(RNU|RNA|RN7|SNOR|SCARNA|MIR|LINC|RPPH|RNY|VTRNA|Y_RNA|MT-|LOC|HIST)"
                       r"|-AS\d|-DT$|-IT\d|-OT\d|P\d*$|^[A-Z]{1,3}\d{6}")
cand = res_le[(res_le.padj < PADJ_THR) & (res_le.log2FoldChange >= LFC_THR)].copy()
cand = cand[~cand.index.isin(list(sen_set | CELL_CYCLE | SASP_SET))]
cand = cand[~cand.index.str.match(NONCODING)]
cand["mean_norm"] = norm[cand.index].mean(axis=0)
cand = cand[cand.mean_norm >= 50].sort_values("log2FoldChange", ascending=False)
print("late-specific non-SASP up genes (filtered):", len(cand))

# Curated neuronal / synaptic-axon gene set used to name the program
NEURONAL = ["STMN2", "CADPS", "CADPS2", "ADD2", "CHL1", "SCG2", "NCAM1", "NTNG1",
            "SYNDIG1", "UNC13A", "SCN2B", "RELN", "CSMD1", "SYT14", "KIF5C", "ANK3"]
neuro_in = [g for g in NEURONAL if g in cand.index]
neuro_all_up = [g for g in NEURONAL if g in res_le.index]
assert not set(neuro_in) & sen_set
print("neuronal genes sig up late vs early:", len(neuro_in), "of", len(neuro_all_up))
reps = []
for g in neuro_in[:8]:
    reps.append({
        "gene": g,
        "late_vs_early_log2fc": float(res_le.loc[g, "log2FoldChange"]),
        "late_vs_early_padj": float(res_le.loc[g, "padj"]),
        "early_vs_prolif_log2fc": float(res_ep.loc[g, "log2FoldChange"]),
    })
top = cand.head(12)

# ------------------------------------------------------- 9. write JSON
def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        assert math.isfinite(f), o
        return f
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o

submission = {
    "dataset_summary": {
        "n_samples": 9,
        "conditions": ["proliferating", "early_senescent", "late_senescent"],
        "normalization_method": "DESeq2 median-of-ratios size factors (pydeseq2) for DE; "
                                "log2(CPM+1) with per-gene z-scoring for SenMayo scoring",
        "de_method": "pydeseq2 negative-binomial GLM (design ~condition), Wald test, "
                     "Benjamini-Hochberg padj; no LFC shrinkage; low-count filter CPM>=1 in >=3 samples",
        "low_count_filter": {"metric": "cpm", "min_value": CPM_THR, "min_samples": MIN_SAMPLES},
        "de_padj_threshold": PADJ_THR,
        "de_abs_log2fc_threshold": LFC_THR,
        "senmayo_scoring_method": "per-sample mean across tested SenMayo genes of per-gene z-scored "
                                  "log2(CPM+1) (z across the 9 samples, ddof=1)",
        "n_expressed_genes_tested": int(universe.shape[0]),
        "n_senmayo_genes_unfiltered": len(senmayo_all),
        "n_senmayo_genes_tested": len(senmayo_tested),
    },
    "senmayo_sample_scores": score_dict,
    "senmayo_group_summary": {
        "proliferating": gsum["proliferating"],
        "early_senescent": gsum["early_senescent"],
        "late_senescent": gsum["late_senescent"],
        "ordered_groups_low_to_high": ordered,
        "late_vs_proliferating_pvalue": float(t_p),
    },
    "differential_expression": {
        "late_vs_proliferating": {
            "n_sig_up": lp_up, "n_sig_down": lp_dn,
            "senmayo_sig_up_count": lp_sen_up,
            "senmayo_median_log2fc": lp_sen_med,
            "senmayo_enrichment_pvalue": enrich_p,
        },
        "early_vs_proliferating": {
            "n_sig_up": ep_up, "n_sig_down": ep_dn,
            "senmayo_sig_up_count": ep_sen_up,
            "senmayo_median_log2fc": ep_sen_med,
        },
        "late_vs_early": {"n_sig_up": le_up, "n_sig_down": le_dn},
    },
    "canonical_markers": markers,
    "late_vs_early_non_senmayo_program": {
        "dominant_program_name": "Neuronal / synaptic-axon gene program (non-SASP, non-cell-cycle)",
        "biological_interpretation": (
            "Beyond the SASP and the cell-cycle rebound, the largest late-specific induction "
            "(late vs early, padj<0.05, log2FC>=1, filtered to protein-coding genes outside SenMayo "
            "and the cell-cycle set) is a neuronal/synaptic-vesicle and axon-guidance program: "
            "STMN2, CADPS/CADPS2, ADD2, CHL1, SCG2, NCAM1, NTNG1, SYNDIG1, UNC13A, RELN and CSMD1 "
            "are induced late. Most of them are repressed in early senescence relative to proliferating "
            "(e.g. CHL1 -8.2, STMN2 -3.8, NTNG1 -2.4 log2FC), so the late program is a re-induction from "
            "an early-repressed state rather than an early-onset response. This distinguishes late from "
            "early senescence through a lineage-atypical gene-expression shift rather than through the "
            "canonical secretory or arrest axes. The mechanism is not "
            "resolved by this dataset: it was identified by curated gene identity, not by a formal "
            "enrichment test against a pathway database, and the cause (chromatin derepression, "
            "altered lineage identity or a culture/composition effect) is untested."),
        "representative_genes": reps,
    },
    "biological_interpretation": {
        "structured_findings": {
            "senmayo_elevated_in_senescence": bool(
                gsum["early_senescent"]["mean"] > gsum["proliferating"]["mean"]
                and gsum["late_senescent"]["mean"] > gsum["proliferating"]["mean"]),
            "early_senescent_cell_cycle_arrested": bool(
                len(early_arrest_up) > 0 and cc_median_ep < 0),
            "early_arrest_up_genes": early_arrest_up,
            "early_repressed_prolif_lamina_genes": early_repressed,
            "early_peaking_sasp_genes": early_peaking,
            "late_escalating_sasp_genes": late_escalating,
        },
        "dataset_specific_audit": {
            "unmapped_entrez_count": unmapped_entrez_count,
            "geo_cell_type_metadata_string": meta["geo_cell_type"].iloc[0],
        },
        "primary_conclusion": (
            "SenMayo score rises monotonically across replicative senescence (proliferating -0.276 "
            "< early_senescent -0.091 < late_senescent 0.367; Welch p=0.013, n=3 per group). Early "
            "senescence shows arrest (CDKN2A log2FC 5.2, CDKN2B 6.3, CDKN1A 3.6, GLB1 1.7 vs "
            "proliferating) with suppression of proliferation and lamina genes (MKI67 -8.8, TOP2A -7.7, "
            "LMNB1 -6.9). Late senescence keeps the arrest program and adds a stronger SASP: 49 of 89 "
            "tested SenMayo genes are significantly up in late vs proliferating (median log2FC 1.38; "
            "hypergeometric p=2e-13). Late vs early shows 1314 up and 349 down genes, with the most "
            "distinctive late-specific induction being a neuronal/synaptic-axon program rather than "
            "further canonical SASP."),
        "stage_comparison": (
            "Early senescence has an IL6/SERPINE1/IGFBP7-dominant secretory peak (IL6 log2FC 7.0 early vs "
            "5.5 late; SERPINE1 3.4 early vs 2.5 late; IGFBP7 4.0 early vs 3.7 late) with CDKN2A/CDKN2B "
            "arrest already maximal. Late senescence shows a second SASP wave, with IL1A (6.5 early, 7.2 "
            "late), CXCL8 (2.3 early, 5.3 late), MMP3 (-1.4 early, 4.1 late), MMP1 (-2.1 early, 1.8 late) "
            "and CCL2 (1.8 early, 3.1 late) rising or switching on, and GDF15 stable (5.6 vs 5.8). "
            "Proliferation and lamina genes stay repressed in both stages (MKI67 -8.8 vs -5.0), so the "
            "late transition is not a cell-cycle rebound. The non-SASP late-specific program is the "
            "neuronal/synaptic-axon set above (e.g. STMN2 9.8 log2FC late vs early, reported in the program block)."),
        "limitations": [
            "Replicative senescence time-course (8 vs 16 weeks of serial passaging) confounds stage with "
            "population doublings, culture age and passage; differences cannot be attributed to senescence "
            "alone. n=3 per group and a single LF1 cell strain limit generalization.",
            "Count-based bulk RNA-seq from featureCounts on Entrez IDs: 1523 of 28395 Entrez IDs (5.4%) lack "
            "an HGNC symbol and were excluded; 124 SenMayo genes were supplied but only 89 pass the CPM>=1 "
            "in >=3 samples filter and symbol mapping. The SenMayo score is a z-score average over those 89 "
            "genes, so it is relative to this dataset, not an absolute senescence scale.",
            "Ribodepleted total RNA with non-coding and small-RNA genes (snoRNA, RNU) among the strongest "
            "changes; no LFC shrinkage was applied (DESeq2 Wald LFCs, padj<0.05, |log2FC|>=1). Neuronal-program "
            "genes were identified by a curated list, not a formal pathway enrichment test, and the geo_cell_type "
            "metadata string ('ES-derived lung fibroblast cells') does not match the primary-fibroblast "
            "description in growth_protocol, so cell-type labelling was not used.",
        ],
    },
}

with open(OUT, "w") as fh:
    json.dump(clean(submission), fh, indent=2)
print("wrote", OUT)
