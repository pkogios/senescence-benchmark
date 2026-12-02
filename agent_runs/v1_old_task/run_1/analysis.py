import json
import math

import numpy as np
import pandas as pd
from scipy import stats
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

BASE = "."
COND_ORDER = ["proliferating", "early_senescent", "late_senescent"]
MIN_COUNT = 10
MIN_SAMPLES = 3  # smallest group size (n=3)
ALPHA = 0.05
LFC_T = 1.0
MARKERS = ["CDKN1A", "CDKN2A", "LMNB1", "MKI67", "IL6", "CXCL8", "GDF15",
           "MMP3", "CCL2", "SERPINE1"]

# ---------- load ----------
counts_df = pd.read_csv(f"{BASE}/data/counts.csv")
meta = pd.read_csv(f"{BASE}/data/sample_metadata.csv")
senmayo = [l.strip() for l in open(f"{BASE}/data/senmayo_genes.txt") if l.strip()]
senmayo = sorted(set(senmayo))

counts_df = counts_df.set_index("gene_symbol")
counts_df = counts_df.astype(np.int64)
samples = list(counts_df.columns)
meta = meta.set_index("gsm_id").loc[samples]
assert len(samples) == 9 and set(meta["condition"]) == set(COND_ORDER)

# ---------- QC / low-count filter ----------
keep = (counts_df >= MIN_COUNT).sum(axis=1) >= MIN_SAMPLES
cf = counts_df.loc[keep]
n_tested = cf.shape[0]

# ---------- DESeq2 median-of-ratios size factors (manual, for scoring) ----------
log_c = np.log(cf.astype(float))
log_geo = log_c.mean(axis=1)
finite = np.isfinite(log_geo)
ratios = log_c[finite].sub(log_geo[finite], axis=0)
size_factors = np.exp(ratios.median(axis=0))
norm = cf.div(size_factors, axis=1)
log2_norm = np.log2(norm + 1.0)

# ---------- SenMayo score ----------
sm_present = [g for g in senmayo if g in cf.index]
n_sm_present_raw = sum(g in counts_df.index for g in senmayo)
sm_expr = log2_norm.loc[sm_present]
z = sm_expr.sub(sm_expr.mean(axis=1), axis=0).div(sm_expr.std(axis=1, ddof=1), axis=0)
score = z.mean(axis=0)  # per-sample mean z-score across SenMayo genes
sample_scores = {s: float(score[s]) for s in samples}

group_summary = {}
group_vals = {}
for c in COND_ORDER:
    ids = meta.index[meta["condition"] == c]
    vals = score[ids].values
    group_vals[c] = vals
    group_summary[c] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1))}
ordered = sorted(COND_ORDER, key=lambda c: group_summary[c]["mean"])
t_late = stats.ttest_ind(group_vals["late_senescent"], group_vals["proliferating"],
                         equal_var=False)
late_vs_prolif_p = float(t_late.pvalue)

# ---------- DESeq2 differential expression (pydeseq2) ----------
dds_counts = cf.T.copy()  # samples x genes
dds_meta = meta[["condition"]].copy()
dds_meta["condition"] = pd.Categorical(dds_meta["condition"], categories=COND_ORDER)
dds = DeseqDataSet(counts=dds_counts, metadata=dds_meta, design="~condition",
                   quiet=True)
dds.deseq2()

def run_contrast(test, ref):
    st = DeseqStats(dds, contrast=["condition", test, ref], quiet=True)
    st.summary()
    return st.results_df.copy()

res_late = run_contrast("late_senescent", "proliferating")
res_early = run_contrast("early_senescent", "proliferating")

def sig_masks(res):
    ok = res["padj"].notna() & res["log2FoldChange"].notna()
    up = ok & (res["padj"] < ALPHA) & (res["log2FoldChange"] >= LFC_T)
    dn = ok & (res["padj"] < ALPHA) & (res["log2FoldChange"] <= -LFC_T)
    return up, dn

up_l, dn_l = sig_masks(res_late)
up_e, dn_e = sig_masks(res_early)

sm_in_tested = [g for g in sm_present if g in res_late.index]
sm_mask = res_late.index.isin(sm_present)
# Enrichment: SenMayo genes among late-up DEGs vs all tested genes (one-sided Fisher)
a = int((up_l & sm_mask).sum())            # SenMayo & up
b = int((up_l & ~sm_mask).sum())           # non-SenMayo & up
c_ = int((~up_l & sm_mask).sum())          # SenMayo & not up
d = int((~up_l & ~sm_mask).sum())          # non-SenMayo & not up
_, enrich_p = stats.fisher_exact([[a, b], [c_, d]], alternative="greater")

sm_lfc_late = res_late.loc[sm_in_tested, "log2FoldChange"].dropna()
sm_lfc_early = res_early.loc[[g for g in sm_present if g in res_early.index],
                             "log2FoldChange"].dropna()

# ---------- canonical markers ----------
markers = {}
for g in MARKERS:
    rl = res_late.loc[g]
    re_ = res_early.loc[g]
    assert pd.notna(rl["padj"]) and pd.notna(re_["log2FoldChange"]), g
    markers[g] = {
        "late_vs_prolif_log2fc": float(rl["log2FoldChange"]),
        "late_vs_prolif_padj": float(rl["padj"]),
        "early_vs_prolif_log2fc": float(re_["log2FoldChange"]),
        "direction_in_senescence": "up" if rl["log2FoldChange"] > 0 else "down",
    }

def fmt(x):
    return float(x)

# Sanity: no NaN/inf in output values
submission = {
    "dataset_summary": {
        "n_samples": 9,
        "conditions": COND_ORDER,
        "normalization_method": (
            "DESeq2 median-of-ratios size factors computed on the filtered gene set "
            "(for SenMayo scoring: log2(normalized counts + 1)); DE uses pydeseq2 "
            "internal size-factor normalization on raw counts"),
        "de_method": (
            f"pydeseq2 0.7.0 DESeq2-style negative-binomial GLM, design ~condition, "
            f"Wald test, BH-adjusted padj; low-count filter: genes with count >= {MIN_COUNT} "
            f"in at least {MIN_SAMPLES} samples"),
        "senmayo_scoring_method": (
            "Per-gene z-score of log2(size-factor-normalized counts + 1) across the 9 samples, "
            "then per-sample mean z-score over SenMayo genes present in the filtered matrix"),
        "n_expressed_genes_tested": int(n_tested),
        "n_senmayo_genes_present": int(n_sm_present_raw),
    },
    "senmayo_sample_scores": {k: fmt(v) for k, v in sample_scores.items()},
    "senmayo_group_summary": {
        "proliferating": {k: fmt(v) for k, v in group_summary["proliferating"].items()},
        "early_senescent": {k: fmt(v) for k, v in group_summary["early_senescent"].items()},
        "late_senescent": {k: fmt(v) for k, v in group_summary["late_senescent"].items()},
        "ordered_groups_low_to_high": ordered,
        "late_vs_proliferating_pvalue": fmt(late_vs_prolif_p),
    },
    "differential_expression": {
        "late_vs_proliferating": {
            "n_sig_up": int(up_l.sum()),
            "n_sig_down": int(dn_l.sum()),
            "senmayo_sig_up_count": int((up_l & sm_mask).sum()),
            "senmayo_median_log2fc": fmt(sm_lfc_late.median()),
            "senmayo_enrichment_pvalue": fmt(enrich_p),
        },
        "early_vs_proliferating": {
            "n_sig_up": int(up_e.sum()),
            "n_sig_down": int(dn_e.sum()),
            "senmayo_sig_up_count": int((up_e & res_early.index.isin(sm_present)).sum()),
            "senmayo_median_log2fc": fmt(sm_lfc_early.median()),
        },
    },
    "canonical_markers": markers,
    "biological_interpretation": {
        "primary_conclusion": "",
        "early_vs_late_dynamics": "",
        "limitations": [],
    },
}

def check_finite(o, path="root"):
    if isinstance(o, dict):
        for k, v in o.items():
            check_finite(v, f"{path}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            check_finite(v, f"{path}[{i}]")
    elif isinstance(o, float):
        assert math.isfinite(o), path

check_finite(submission)
with open(f"{BASE}/submission_numbers.json", "w") as f:
    json.dump(submission, f, indent=2)

print(json.dumps(submission, indent=2))
print("size factors:", size_factors.round(3).to_dict())
print("late mean-sd:", {k: round(v["mean"], 3) for k, v in group_summary.items()})
