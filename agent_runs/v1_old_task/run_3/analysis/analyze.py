import json
import math
import os

import numpy as np
import pandas as pd
from scipy import stats
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "submission.json")

CONDITIONS = ["proliferating", "early_senescent", "late_senescent"]
MIN_COUNT = 10          # count threshold per gene
MIN_SAMPLES = 3         # must meet MIN_COUNT in at least this many samples (smallest group size)
PADJ_CUT = 0.05
LFC_CUT = 1.0
MARKERS = ["CDKN1A", "CDKN2A", "LMNB1", "MKI67", "IL6", "CXCL8", "GDF15", "MMP3", "CCL2", "SERPINE1"]


def clean(x):
    if x is None:
        return None
    if isinstance(x, (float, np.floating)):
        if math.isnan(x) or math.isinf(x):
            raise ValueError("non-finite value encountered")
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


# ---------------- Load ----------------
counts_df = pd.read_csv(os.path.join(DATA, "counts.csv"))
counts_df = counts_df.set_index("gene_symbol")
meta = pd.read_csv(os.path.join(DATA, "sample_metadata.csv")).set_index("gsm_id")
senmayo = [l.strip() for l in open(os.path.join(DATA, "senmayo_genes.txt")) if l.strip()]
senmayo = sorted(set(senmayo))

counts_df = counts_df[meta.index]  # align columns to metadata order
assert counts_df.shape[1] == 9
assert not counts_df.index.duplicated().any()

n_senmayo_present = sum(g in counts_df.index for g in senmayo)

# ---------------- QC / filter ----------------
keep = (counts_df >= MIN_COUNT).sum(axis=1) >= MIN_SAMPLES
counts_f = counts_df.loc[keep]
n_tested = counts_f.shape[0]
print("genes total:", counts_df.shape[0], "kept:", n_tested)
print("SenMayo present in matrix:", n_senmayo_present, "of", len(senmayo))

# ---------------- DESeq2 (pydeseq2) ----------------
# Use the 3-level condition factor so both contrasts share one fitted model.
count_mat = counts_f.T.astype(int)  # samples x genes
sample_meta = pd.DataFrame({"condition": pd.Categorical(meta.loc[count_mat.index, "condition"], categories=CONDITIONS)},
                           index=count_mat.index)

dds = DeseqDataSet(counts=count_mat, metadata=sample_meta, design="~condition", refit_cooks=True, quiet=True)
dds.deseq2()

size_factors = pd.Series(dds.obs["size_factors"].values, index=count_mat.index)
print("size factors:", size_factors.round(3).to_dict())
norm_counts = dds.layers["normed_counts"]  # samples x genes
norm_df = pd.DataFrame(norm_counts, index=count_mat.index, columns=count_mat.columns).T  # genes x samples
log2_norm = np.log2(norm_df + 1.0)


def run_contrast(level):
    st = DeseqStats(dds, contrast=["condition", level, "proliferating"], quiet=True)
    st.summary()
    res = st.results_df.copy()
    return res


res_late = run_contrast("late_senescent")
res_early = run_contrast("early_senescent")

for name, res in [("late", res_late), ("early", res_early)]:
    assert res["padj"].notna().sum() > 0


def sig_masks(res):
    ok = res["padj"].notna() & res["log2FoldChange"].notna()
    up = ok & (res["padj"] < PADJ_CUT) & (res["log2FoldChange"] >= LFC_CUT)
    down = ok & (res["padj"] < PADJ_CUT) & (res["log2FoldChange"] <= -LFC_CUT)
    return up, down


up_late, down_late = sig_masks(res_late)
up_early, down_early = sig_masks(res_early)

senmayo_in = [g for g in senmayo if g in res_late.index]
print("SenMayo genes in DE universe:", len(senmayo_in))

# ---------------- SenMayo sample scores ----------------
# Score = mean over SenMayo genes (present, expressed) of the gene-wise z-scored log2(size-factor-normalized counts + 1).
senmayo_expr = [g for g in senmayo if g in log2_norm.index]
L = log2_norm.loc[senmayo_expr]
Z = L.sub(L.mean(axis=1), axis=0).div(L.std(axis=1, ddof=1), axis=0)
scores = Z.mean(axis=0)  # per sample
scores = scores.reindex(meta.index)

group_summary = {}
for cond in CONDITIONS:
    s = scores[meta.loc[meta["condition"] == cond].index]
    group_summary[cond] = {"mean": float(s.mean()), "sd": float(s.std(ddof=1))}

ordered = sorted(CONDITIONS, key=lambda c: group_summary[c]["mean"])

# Welch t-test late vs proliferating on sample scores
a = scores[meta.index[meta["condition"] == "late_senescent"]]
b = scores[meta.index[meta["condition"] == "proliferating"]]
t_res = stats.ttest_ind(a.values, b.values, equal_var=False)
late_vs_prolif_p = float(t_res.pvalue)

# ---------------- SenMayo enrichment among late up-DEGs ----------------
universe = list(res_late.index)  # tested genes
sm_set = set(senmayo_in)
up_set = set(res_late.index[up_late])
k = len(up_set & sm_set)        # SenMayo genes in up DEGs
M = len(universe)               # universe size
n = len(sm_set)                 # SenMayo genes in universe
N_up = len(up_set)
# one-sided hypergeometric: P(X >= k)
enr_p = float(stats.hypergeom.sf(k - 1, M, n, N_up))

med_late = float(res_late.loc[senmayo_in, "log2FoldChange"].median())
med_early = float(res_early.loc[senmayo_in, "log2FoldChange"].median())

# ---------------- Canonical markers ----------------
canon = {}
for g in MARKERS:
    if g not in res_late.index:
        raise RuntimeError(f"marker {g} not in tested set")
    lfc_l = float(res_late.loc[g, "log2FoldChange"])
    padj_l = float(res_late.loc[g, "padj"])
    lfc_e = float(res_early.loc[g, "log2FoldChange"])
    canon[g] = {
        "late_vs_prolif_log2fc": lfc_l,
        "late_vs_prolif_padj": padj_l,
        "early_vs_prolif_log2fc": lfc_e,
        "direction_in_senescence": "up" if lfc_l > 0 else "down",
    }

# ---------------- Assemble ----------------
summary = {
    "n_samples": 9,
    "conditions": CONDITIONS,
    "normalization_method": "DESeq2 median-of-ratios size factors (pydeseq2); SenMayo scoring uses log2(normalized counts + 1)",
    "de_method": (f"pydeseq2 negative-binomial GLM (DESeq2 port), design ~condition, Wald test, BH-adjusted padj; "
                  f"low-count filter: genes with count >= {MIN_COUNT} in >= {MIN_SAMPLES} samples"),
    "senmayo_scoring_method": ("Per-sample score = mean across SenMayo genes present in the expressed set of gene-wise "
                               "z-scores of log2(DESeq2 size-factor-normalized counts + 1)"),
    "n_expressed_genes_tested": int(n_tested),
    "n_senmayo_genes_present": int(n_senmayo_present),
}

sample_scores = {gsm: clean(float(scores[gsm])) for gsm in meta.index}

group_out = {c: {"mean": clean(group_summary[c]["mean"]), "sd": clean(group_summary[c]["sd"])} for c in CONDITIONS}
group_out["ordered_groups_low_to_high"] = ordered
group_out["late_vs_proliferating_pvalue"] = clean(late_vs_prolif_p)

de_out = {
    "late_vs_proliferating": {
        "n_sig_up": int(up_late.sum()),
        "n_sig_down": int(down_late.sum()),
        "senmayo_sig_up_count": int(k),
        "senmayo_median_log2fc": clean(med_late),
        "senmayo_enrichment_pvalue": clean(enr_p),
    },
    "early_vs_proliferating": {
        "n_sig_up": int(up_early.sum()),
        "n_sig_down": int(down_early.sum()),
        "senmayo_sig_up_count": int(len(set(res_early.index[up_early]) & sm_set)),
        "senmayo_median_log2fc": clean(med_early),
    },
}

canon_out = {g: {k2: (clean(v) if isinstance(v, float) else v) for k2, v in d.items()} for g, d in canon.items()}

# Interpretation text is filled in after reviewing the numbers (see values printed below).
submission = {
    "dataset_summary": summary,
    "senmayo_sample_scores": sample_scores,
    "senmayo_group_summary": group_out,
    "differential_expression": de_out,
    "canonical_markers": canon_out,
    "biological_interpretation": {},
}

with open(os.path.join(BASE, "analysis", "results_intermediate.json"), "w") as fh:
    json.dump(submission, fh, indent=2)

print(json.dumps(submission, indent=2))
