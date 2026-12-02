import json
import math
import numpy as np
import pandas as pd
from scipy import stats
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

BASE = "data"
OUT = "submission.json"

# ---- 1. Load counts and align columns to GSM IDs -------------------------
import gzip
with gzip.open(f"{BASE}/GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz", "rt") as fh:
    lines = fh.read().splitlines()
# Line 1: BAM names (pro1.bam..deep_sen3.bam); line 2: "Geneid" + "Sample N"; data follows
bam_names = lines[0].split("\t")[1:]
data_rows = [l.split("\t") for l in lines[2:] if l.strip()]
counts = pd.DataFrame([r[1:] for r in data_rows],
                      index=[r[0] for r in data_rows],
                      columns=bam_names).astype(np.int64)
counts.index = counts.index.astype(int)

# BAM order -> sample order -> GSM (pro1-3, early_sen1-3, deep_sen1-3)
meta = pd.read_csv(f"{BASE}/sample_metadata.csv", dtype={"gsm_id": str})
bam_to_gsm = {
    "pro1.bam": "GSM2948602", "pro2.bam": "GSM2948603", "pro3.bam": "GSM2948604",
    "early_sen1.bam": "GSM2948605", "early_sen2.bam": "GSM2948606", "early_sen3.bam": "GSM2948607",
    "deep_sen1.bam": "GSM2948608", "deep_sen2.bam": "GSM2948609", "deep_sen3.bam": "GSM2948610",
}
counts = counts[list(bam_to_gsm.keys())]
counts.columns = [bam_to_gsm[c] for c in counts.columns]
meta = meta.set_index("gsm_id").loc[counts.columns]
cond = meta["condition"]
assert list(cond.unique()) == ["proliferating", "early_senescent", "late_senescent"]

# ---- 2. Map Entrez -> HGNC symbol ----------------------------------------
sym = pd.read_csv(f"{BASE}/hgnc_entrez_to_symbol.tsv", sep="\t", dtype=str)
sym["entrez_id"] = sym["entrez_id"].astype(int)
e2s = dict(zip(sym.entrez_id, sym.symbol))
counts["symbol"] = [e2s.get(i) for i in counts.index]
n_unmapped = int(counts["symbol"].isna().sum())
counts = counts.dropna(subset=["symbol"])
# collapse duplicate symbols by summing (none expected)
counts = counts.groupby("symbol").sum()
print("mapped genes:", counts.shape, "unmapped entrez rows dropped:", n_unmapped)

# ---- 3. Low-expression filter --------------------------------------------
# keep genes with >=10 counts in at least 3 samples (smallest group size)
keep = (counts >= 10).sum(axis=1) >= 3
cts = counts[keep]
n_expr = int(cts.shape[0])
print("expressed genes tested:", n_expr)

# ---- 4. Size-factor normalization (DESeq2 median-of-ratios) ----------------
# Done inside pydeseq2; for scoring use normalized counts -> log2(x+1)
senmayo = [g.strip() for g in open(f"{BASE}/senmayo_genes.txt") if g.strip()]
sen_in_counts = sorted(set(senmayo) & set(counts.index))
sen_tested = sorted(set(senmayo) & set(cts.index))
print("SenMayo: total", len(senmayo), "in matrix", len(sen_in_counts), "tested", len(sen_tested))

# ---- 5. DE with PyDESeq2 ---------------------------------------------------
dds_counts = cts.T.copy()
dds_meta = pd.DataFrame({"condition": cond.values}, index=dds_counts.index)
dds_meta["condition"] = pd.Categorical(dds_meta["condition"],
                                       categories=["proliferating", "early_senescent", "late_senescent"])
dds = DeseqDataSet(counts=dds_counts, metadata=dds_meta, design="~condition",
                   refit_cooks=True, quiet=True)
dds.deseq2()
norm = pd.DataFrame(dds.layers["normed_counts"], index=dds.obs_names, columns=dds.var_names).T
size_factors = dds.obs["size_factors"].values
print("size factors:", dict(zip(dds.obs_names, np.round(size_factors, 3))))

def run_contrast(num, den):
    st = DeseqStats(dds, contrast=["condition", num, den], quiet=True)
    st.summary()
    res = st.results_df.copy()
    return res

res_late = run_contrast("late_senescent", "proliferating")
res_early = run_contrast("early_senescent", "proliferating")

PADJ = 0.05
LFC = 1.0

def sig_counts(res):
    r = res.dropna(subset=["padj"])
    up = int(((r.padj < PADJ) & (r.log2FoldChange >= LFC)).sum())
    down = int(((r.padj < PADJ) & (r.log2FoldChange <= -LFC)).sum())
    return up, down

n_up_late, n_down_late = sig_counts(res_late)
n_up_early, n_down_early = sig_counts(res_early)
print("late: up", n_up_late, "down", n_down_late, "| early: up", n_up_early, "down", n_down_early)

# SenMayo stats in DE
def sen_stats(res):
    r = res.loc[res.index.intersection(sen_tested)].dropna(subset=["log2FoldChange"])
    sig_up = int(((r.padj < PADJ) & (r.log2FoldChange >= LFC)).sum())
    med = float(np.median(r.log2FoldChange))
    return r, sig_up, med

sen_late_df, sen_up_late, sen_med_late = sen_stats(res_late)
sen_early_df, sen_up_early, sen_med_early = sen_stats(res_early)

# Enrichment of SenMayo among significantly up genes in late vs prolif
# Universe = tested expressed genes with a valid padj; hypergeometric test
univ = res_late.dropna(subset=["padj"]).index
sen_univ = set(sen_tested) & set(univ)
up_late = set(res_late.dropna(subset=["padj"]).query("padj < @PADJ and log2FoldChange >= @LFC").index)
k = len(up_late & sen_univ)
M = len(univ)
n = len(sen_univ)
N = len(up_late)
enrich_p = float(stats.hypergeom.sf(k - 1, M, n, N))
print(f"SenMayo enrichment: k={k} M={M} n={n} N={N} p={enrich_p:.3g}")

# ---- 6. SenMayo score per sample -------------------------------------------
# log2(normalized count + 1) for SenMayo genes tested; z-score each gene across
# the 9 samples; score = mean of z-scores over genes (per sample).
logn = np.log2(norm.loc[sen_tested] + 1)
z = logn.sub(logn.mean(axis=1), axis=0).div(logn.std(axis=1, ddof=1), axis=0)
score = z.mean(axis=0)
sample_scores = {g: float(score[g]) for g in counts.columns}

groups = ["proliferating", "early_senescent", "late_senescent"]
gsum = {}
for g in groups:
    vals = np.array([sample_scores[s] for s in counts.columns if cond[s] == g])
    gsum[g] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1))}
ordered = sorted(groups, key=lambda g: gsum[g]["mean"])

ps = np.array([sample_scores[s] for s in counts.columns if cond[s] == "late_senescent"])
pr = np.array([sample_scores[s] for s in counts.columns if cond[s] == "proliferating"])
t_p = float(stats.ttest_ind(ps, pr, equal_var=False).pvalue)

# ---- 7. Canonical markers ---------------------------------------------------
markers = ["CDKN1A", "CDKN2A", "CDKN2B", "LMNB1", "IL6", "CXCL8", "MMP1", "MMP3",
           "SERPINE1", "IGFBP3", "GDF15", "MKI67", "CCNB1", "TP53"]
marker_out = {}
for g in markers:
    if g not in res_late.index or g not in res_early.index:
        continue
    lL = res_late.loc[g]
    lE = res_early.loc[g]
    if pd.isna(lL.log2FoldChange) or pd.isna(lE.log2FoldChange) or pd.isna(lL.padj):
        continue
    sig_late = lL.padj < PADJ
    if sig_late and lL.log2FoldChange > 0 and lE.log2FoldChange > 0:
        direction = "up"
    elif sig_late and lL.log2FoldChange < 0 and lE.log2FoldChange < 0:
        direction = "down"
    else:
        direction = "stage_dependent"
    marker_out[g] = {
        "late_vs_prolif_log2fc": float(lL.log2FoldChange),
        "late_vs_prolif_padj": float(lL.padj),
        "early_vs_prolif_log2fc": float(lE.log2FoldChange),
        "direction_in_senescence": direction,
    }
print("markers evaluated:", len(marker_out))
for g, v in marker_out.items():
    print(g, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()})

# ---- 8. Assemble submission ---------------------------------------------------
def fin(x):
    x = float(x)
    assert math.isfinite(x), x
    return x

submission = {
    "dataset_summary": {
        "n_samples": 9,
        "conditions": groups,
        "normalization_method": "DESeq2 median-of-ratios size factors on raw featureCounts (PyDESeq2); log2(normalized count + 1) for scoring",
        "de_method": "PyDESeq2 negative-binomial GLM (~condition), Wald test, Benjamini-Hochberg padj; no LFC shrinkage; low-count filter: genes with >=10 raw counts in >=3 samples",
        "de_padj_threshold": PADJ,
        "de_abs_log2fc_threshold": LFC,
        "senmayo_scoring_method": "Per gene z-score of log2(normalized count+1) across the 9 samples (ddof=1); per-sample score = mean z-score over expressed SenMayo genes",
        "n_expressed_genes_tested": n_expr,
        "n_senmayo_genes_unfiltered": len(sen_in_counts),
        "n_senmayo_genes_tested": len(sen_tested),
    },
    "senmayo_sample_scores": {s: fin(sample_scores[s]) for s in counts.columns},
    "senmayo_group_summary": {
        "proliferating": {"mean": fin(gsum["proliferating"]["mean"]), "sd": fin(gsum["proliferating"]["sd"])},
        "early_senescent": {"mean": fin(gsum["early_senescent"]["mean"]), "sd": fin(gsum["early_senescent"]["sd"])},
        "late_senescent": {"mean": fin(gsum["late_senescent"]["mean"]), "sd": fin(gsum["late_senescent"]["sd"])},
        "ordered_groups_low_to_high": ordered,
        "late_vs_proliferating_pvalue": fin(t_p),
    },
    "differential_expression": {
        "late_vs_proliferating": {
            "n_sig_up": n_up_late,
            "n_sig_down": n_down_late,
            "senmayo_sig_up_count": sen_up_late,
            "senmayo_median_log2fc": fin(sen_med_late),
            "senmayo_enrichment_pvalue": fin(enrich_p),
        },
        "early_vs_proliferating": {
            "n_sig_up": n_up_early,
            "n_sig_down": n_down_early,
            "senmayo_sig_up_count": sen_up_early,
            "senmayo_median_log2fc": fin(sen_med_early),
        },
    },
    "canonical_markers": marker_out,
    "biological_interpretation": {
        "primary_conclusion": "PLACEHOLDER",
        "stage_comparison": "PLACEHOLDER",
        "limitations": ["PLACEHOLDER", "PLACEHOLDER", "PLACEHOLDER"],
    },
}

with open(OUT, "w") as fh:
    json.dump(submission, fh, indent=2)
print("wrote", OUT)
