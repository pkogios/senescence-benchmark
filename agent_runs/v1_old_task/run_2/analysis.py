import json
import math

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import hypergeom
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

CONDITIONS = ["proliferating", "early_senescent", "late_senescent"]
MIN_COUNT = 10        # count threshold per sample
MIN_SAMPLES = 3       # must pass threshold in >= smallest group size (n=3)
PADJ_CUT = 0.05
LFC_CUT = 1.0
MARKERS = ["CDKN1A", "CDKN2A", "LMNB1", "MKI67", "IL6", "CXCL8",
           "GDF15", "MMP3", "CCL2", "SERPINE1"]


def finite(x):
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"non-finite value produced: {x}")
    return x


# ---------------- Load ----------------
counts_raw = pd.read_csv("data/counts.csv", index_col=0)
meta = pd.read_csv("data/sample_metadata.csv", index_col="gsm_id")
senmayo_all = [g.strip() for g in open("data/senmayo_genes.txt") if g.strip()]

print("raw counts shape:", counts_raw.shape)
print("null values:", int(counts_raw.isna().sum().sum()))
print("duplicated gene symbols:", int(counts_raw.index.duplicated().sum()))
print("negative values:", int((counts_raw < 0).sum().sum()))

counts_raw = counts_raw.apply(pd.to_numeric, errors="coerce")
counts_raw = counts_raw.loc[~counts_raw.index.duplicated(keep="first")]
counts_raw = counts_raw.fillna(0).round().astype(np.int64)
counts = counts_raw[meta.index]          # align sample order to metadata
meta = meta.loc[counts.columns].copy()
meta["condition"] = pd.Categorical(meta["condition"], categories=CONDITIONS)

senmayo_in_raw = sorted(set(senmayo_all) & set(counts.index))
print("SenMayo genes listed:", len(senmayo_all), "| present in raw matrix:", len(senmayo_in_raw))

# ---------------- QC / filtering ----------------
keep = (counts >= MIN_COUNT).sum(axis=1) >= MIN_SAMPLES
filt = counts.loc[keep]
print("genes passing filter:", filt.shape[0])

senmayo = sorted(set(senmayo_all) & set(filt.index))
print("SenMayo genes in tested set:", len(senmayo))

# ---------------- DESeq2-style model (pydeseq2) ----------------
dds = DeseqDataSet(
    counts=filt.T,
    metadata=meta[["condition"]],
    design="~condition",
    refit_cooks=True,
    quiet=True,
)
dds.deseq2()
size_factors = dds.obs["size_factors"].astype(float)
print("size factors:\n", size_factors.round(4).to_string())

normed = pd.DataFrame(dds.layers["normed_counts"], index=filt.columns, columns=filt.index).T

# ---------------- SenMayo score ----------------
logn = np.log2(normed.loc[senmayo] + 1.0)
z = logn.sub(logn.mean(axis=1), axis=0).div(logn.std(axis=1, ddof=1), axis=0)
scores = z.mean(axis=0)  # per-sample mean z-score across SenMayo genes

sample_scores = {gsm: finite(scores[gsm]) for gsm in meta.index}
group_summary = {}
for c in CONDITIONS:
    vals = scores[meta.index[meta["condition"] == c]]
    group_summary[c] = {"mean": finite(vals.mean()), "sd": finite(vals.std(ddof=1))}
    print(c, "SenMayo mean=%.4f sd=%.4f" % (vals.mean(), vals.std(ddof=1)))

ordered = sorted(CONDITIONS, key=lambda c: group_summary[c]["mean"])
late_ids = meta.index[meta["condition"] == "late_senescent"]
prolif_ids = meta.index[meta["condition"] == "proliferating"]
t_p = stats.ttest_ind(scores[late_ids], scores[prolif_ids], equal_var=False).pvalue
print("late vs prolif SenMayo Welch t-test p =", t_p)

# ---------------- Differential expression ----------------
def run_contrast(test, ref):
    st = DeseqStats(dds, contrast=["condition", test, ref], alpha=PADJ_CUT, quiet=True)
    st.summary()
    return st.results_df.copy()


res_late = run_contrast("late_senescent", "proliferating")
res_early = run_contrast("early_senescent", "proliferating")


def sig_masks(res):
    padj = res["padj"]
    lfc = res["log2FoldChange"]
    up = (padj < PADJ_CUT) & (lfc >= LFC_CUT)
    down = (padj < PADJ_CUT) & (lfc <= -LFC_CUT)
    return up, down


up_late, down_late = sig_masks(res_late)
up_early, down_early = sig_masks(res_early)

n_up_late, n_down_late = int(up_late.sum()), int(down_late.sum())
n_up_early, n_down_early = int(up_early.sum()), int(down_early.sum())
print("late vs prolif: up=%d down=%d" % (n_up_late, n_down_late))
print("early vs prolif: up=%d down=%d" % (n_up_early, n_down_early))

# SenMayo enrichment among late up-DEGs (hypergeometric, one-sided)
universe = res_late.dropna(subset=["padj"]).index
S = [g for g in senmayo if g in universe]
M = len(universe)
n_S = len(S)
n_up_u = int(up_late.reindex(universe).sum())
sen_up_late = [g for g in S if bool(up_late.get(g, False))]
k = len(sen_up_late)
enrich_p = float(hypergeom.sf(k - 1, M, n_S, n_up_u))
print("universe=%d senmayo_in_universe=%d up_in_universe=%d overlap=%d p=%g"
      % (M, n_S, n_up_u, k, enrich_p))

sen_lfc_late = res_late.loc[S, "log2FoldChange"].dropna()
sen_lfc_early = res_early.loc[S, "log2FoldChange"].dropna()
median_late = finite(sen_lfc_late.median())
median_early = finite(sen_lfc_early.median())
sen_up_early = [g for g in S if bool(up_early.get(g, False))]

# ---------------- Canonical markers ----------------
marker_block = {}
for g in MARKERS:
    if g not in filt.index:
        raise SystemExit(f"marker {g} not in tested set; needs handling")
    l_lfc = res_late.loc[g, "log2FoldChange"]
    l_padj = res_late.loc[g, "padj"]
    e_lfc = res_early.loc[g, "log2FoldChange"]
    if not (math.isfinite(l_lfc) and math.isfinite(l_padj) and math.isfinite(e_lfc)):
        raise SystemExit(f"marker {g} has non-finite DE values")
    marker_block[g] = {
        "late_vs_prolif_log2fc": finite(l_lfc),
        "late_vs_prolif_padj": finite(l_padj),
        "early_vs_prolif_log2fc": finite(e_lfc),
        "direction_in_senescence": "up" if l_lfc > 0 else "down",
    }
    print(g, marker_block[g])

submission = {
    "dataset_summary": {
        "n_samples": 9,
        "conditions": CONDITIONS,
        "normalization_method": (
            "DESeq2 median-of-ratios size-factor normalization (pydeseq2); "
            "SenMayo scoring uses log2(normalized counts + 1)"
        ),
        "de_method": (
            "pydeseq2 negative-binomial GLM (DESeq2 implementation), design ~condition, "
            "Wald test, BH-adjusted padj; low-count filter: genes with count >= 10 in at least 3 samples"
        ),
        "senmayo_scoring_method": (
            "Per-gene z-score of log2(size-factor-normalized counts + 1) across the 9 samples, "
            "averaged over SenMayo genes that pass the expression filter"
        ),
        "n_expressed_genes_tested": int(filt.shape[0]),
        "n_senmayo_genes_present": int(len(senmayo)),
    },
    "senmayo_sample_scores": {gsm: sample_scores[gsm] for gsm in counts.columns},
    "senmayo_group_summary": {
        **group_summary,
        "ordered_groups_low_to_high": ordered,
        "late_vs_proliferating_pvalue": finite(t_p),
    },
    "differential_expression": {
        "late_vs_proliferating": {
            "n_sig_up": n_up_late,
            "n_sig_down": n_down_late,
            "senmayo_sig_up_count": k,
            "senmayo_median_log2fc": median_late,
            "senmayo_enrichment_pvalue": enrich_p,
        },
        "early_vs_proliferating": {
            "n_sig_up": n_up_early,
            "n_sig_down": n_down_early,
            "senmayo_sig_up_count": len(sen_up_early),
            "senmayo_median_log2fc": median_early,
        },
    },
    "canonical_markers": marker_block,
    "biological_interpretation": {
        "primary_conclusion": "TODO",
        "early_vs_late_dynamics": "TODO",
        "limitations": ["TODO"],
    },
}

with open("submission.json", "w") as fh:
    json.dump(submission, fh, indent=2)
print("wrote submission.json")
