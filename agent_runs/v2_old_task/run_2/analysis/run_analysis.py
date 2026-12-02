"""SenMayo / senescence benchmark analysis for GSE109700 LF1 (run from run_2 directory)."""
import gzip
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

ROOT = os.getcwd()
DATA = os.path.join(ROOT, "data")

PADJ_T = 0.05
LFC_T = 1.0
MIN_COUNT = 10        # count threshold
MIN_SAMPLES = 3       # must reach MIN_COUNT in at least this many samples (= smallest group size)

# ---------------------------------------------------------------- 1. load counts
counts_path = os.path.join(DATA, "GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz")
with gzip.open(counts_path, "rt") as fh:
    bam_header = fh.readline().rstrip("\n").split("\t")[1:]   # line 1: BAM names
raw = pd.read_csv(counts_path, sep="\t", skiprows=1, index_col=0)
print("Raw matrix shape:", raw.shape)
print("BAM header:", bam_header)
print("Column names:", list(raw.columns))

# Column i (1-based) in the featureCounts header corresponds to bam_header[i-1].
# Bam order: pro1-3, early_sen1-3, deep_sen1-3 -> align to metadata via condition + replicate.
meta = pd.read_csv(os.path.join(DATA, "sample_metadata.csv"))
bam_to_cond = {
    "pro": "proliferating",
    "early_sen": "early_senescent",
    "deep_sen": "late_senescent",
}
bam_map = {}
for i, bam in enumerate(bam_header):
    name = bam.replace(".bam", "")
    prefix, rep = name.rstrip("0123456789"), int(name[len(name.rstrip("0123456789")):])
    cond = bam_to_cond[prefix]
    m = meta[(meta.condition == cond) & (meta.replicate == rep)]
    assert len(m) == 1, (bam, cond, rep)
    bam_map[raw.columns[i]] = m.gsm_id.iloc[0]
counts = raw.rename(columns=bam_map)
counts = counts[meta.gsm_id.tolist()]          # reorder to metadata order
counts.index = counts.index.astype(str)
print("Samples mapped:", list(counts.columns))

# ---------------------------------------------------------------- 2. map Entrez -> HGNC
sym = pd.read_csv(os.path.join(DATA, "hgnc_entrez_to_symbol.tsv"), sep="\t", dtype=str)
sym = sym.dropna(subset=["entrez_id", "symbol"]).drop_duplicates("entrez_id")
e2s = dict(zip(sym.entrez_id, sym.symbol))
counts_idx_mapped = counts.index.map(lambda x: e2s.get(x))
n_unmapped = counts_idx_mapped.isna().sum()
print("Entrez IDs:", len(counts), "unmapped:", n_unmapped)
counts = counts[counts_idx_mapped.notna()].copy()
counts.index = counts_idx_mapped[counts_idx_mapped.notna()]
n_dup_sym = counts.index.duplicated().sum()
print("Duplicate symbols after mapping:", n_dup_sym)
counts = counts.groupby(level=0).sum()        # collapse any duplicate symbols by summing
counts = counts.astype(int)
print("Symbol-level matrix:", counts.shape)

# ---------------------------------------------------------------- 3. SenMayo gene list
senmayo_raw = [g.strip() for g in open(os.path.join(DATA, "senmayo_genes.txt")) if g.strip()]
senmayo_all = sorted(set(senmayo_raw))
senmayo_in_annot = [g for g in senmayo_all if g in set(counts.index)]
print("SenMayo genes listed:", len(senmayo_raw), "unique:", len(senmayo_all),
      "present in annotated matrix:", len(senmayo_in_annot))
n_senmayo_unfiltered = len(senmayo_in_annot)

# ---------------------------------------------------------------- 4. low-expression filter
keep = (counts >= MIN_COUNT).sum(axis=1) >= MIN_SAMPLES
counts_f = counts[keep]
n_expressed = counts_f.shape[0]
senmayo_expr = [g for g in senmayo_in_annot if g in counts_f.index]
print("Expressed genes (>=10 counts in >=3 samples):", n_expressed)
print("SenMayo genes expressed:", len(senmayo_expr))

# ---------------------------------------------------------------- 5. normalization (DESeq2 median-of-ratios)
dds = DeseqDataSet(
    counts=counts_f.T,            # pydeseq2: samples x genes
    metadata=meta.set_index("gsm_id")[["condition"]],
    design="~condition",
    quiet=True,
)
dds.deseq2()
size_factors = pd.Series(np.asarray(dds.obs["size_factors"]), index=counts_f.columns)
print("Size factors:\n", size_factors)
norm = counts_f.div(size_factors, axis=1)
log_norm = np.log2(norm + 1)

# ---------------------------------------------------------------- 6. SenMayo score
# Per-gene z-score across the 9 samples, then mean over expressed SenMayo genes.
z = log_norm.loc[senmayo_expr]
z = z.sub(z.mean(axis=1), axis=0).div(z.std(axis=1, ddof=1), axis=0)
score = z.mean(axis=0)
sample_scores = {gsm: float(score[gsm]) for gsm in meta.gsm_id}

cond_order = ["proliferating", "early_senescent", "late_senescent"]
group_stats = {}
group_vals = {}
for c in cond_order:
    ids = meta.loc[meta.condition == c, "gsm_id"].tolist()
    vals = np.array([sample_scores[i] for i in ids])
    group_vals[c] = vals
    group_stats[c] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1))}
ordered = sorted(cond_order, key=lambda c: group_stats[c]["mean"])
t_res = stats.ttest_ind(group_vals["late_senescent"], group_vals["proliferating"], equal_var=True)
late_vs_prolif_p = float(t_res.pvalue)
print("SenMayo group stats:", group_stats, "ordered:", ordered, "p:", late_vs_prolif_p)

# ---------------------------------------------------------------- 7. DE with DESeq2 (pydeseq2)
def run_contrast(test, ref):
    st = DeseqStats(dds, contrast=["condition", test, ref], quiet=True)
    st.summary()
    res = st.results_df.copy()
    return res

res_late = run_contrast("late_senescent", "proliferating")
res_early = run_contrast("early_senescent", "proliferating")
# restrict to filtered gene universe
res_late = res_late.loc[counts_f.index]
res_early = res_early.loc[counts_f.index]

def sig_sets(res):
    ok = res["padj"].notna()
    up = ok & (res["padj"] < PADJ_T) & (res["log2FoldChange"] >= LFC_T)
    down = ok & (res["padj"] < PADJ_T) & (res["log2FoldChange"] <= -LFC_T)
    return up, down

up_late, down_late = sig_sets(res_late)
up_early, down_early = sig_sets(res_early)
senset = set(senmayo_expr)
is_sm = res_late.index.isin(senmayo_expr)

sm_tested_late = res_late.loc[is_sm].dropna(subset=["log2FoldChange"])
sm_tested_early = res_early.loc[res_early.index.isin(senmayo_expr)].dropna(subset=["log2FoldChange"])
n_senmayo_tested = int(sm_tested_late.shape[0])

# Enrichment: SenMayo genes among significantly up-regulated genes (late vs prolif),
# one-sided Fisher exact test (hypergeometric) over the tested universe.
universe = res_late["padj"].notna()
U = int(universe.sum())
K = int((universe & res_late.index.isin(senmayo_expr)).sum())
n_up = int(up_late.sum())
k = int((up_late & res_late.index.isin(senmayo_expr)).sum())
table = [[k, n_up - k], [K - k, U - K - n_up + k]]
_, enr_p = stats.fisher_exact(table, alternative="greater")
print("Enrichment table:", table, "p:", enr_p)

# ---------------------------------------------------------------- 8. canonical markers
markers = ["CDKN1A", "CDKN2A", "CDKN2B", "TP53", "LMNB1", "GLB1", "IL6", "CXCL8",
           "IL1A", "IL1B", "MMP1", "MMP3", "SERPINE1", "IGFBP7", "IGFBP3", "MKI67", "TOP2A", "CCNB1"]
marker_out = {}
for g in markers:
    if g not in res_late.index:
        print("marker not in expressed set:", g)
        continue
    l_lfc = float(res_late.loc[g, "log2FoldChange"])
    l_p = float(res_late.loc[g, "padj"]) if pd.notna(res_late.loc[g, "padj"]) else 1.0
    e_lfc = float(res_early.loc[g, "log2FoldChange"])
    e_p = float(res_early.loc[g, "padj"]) if pd.notna(res_early.loc[g, "padj"]) else 1.0
    if l_p < PADJ_T and e_p < PADJ_T and l_lfc > 0 and e_lfc > 0:
        direction = "up"
    elif l_p < PADJ_T and e_p < PADJ_T and l_lfc < 0 and e_lfc < 0:
        direction = "down"
    else:
        direction = "stage_dependent"
    marker_out[g] = {
        "late_vs_prolif_log2fc": l_lfc,
        "late_vs_prolif_padj": l_p,
        "early_vs_prolif_log2fc": e_lfc,
        "direction_in_senescence": direction,
    }
print(json.dumps(marker_out, indent=1))

# ---------------------------------------------------------------- 9. assemble summary
med_late = float(sm_tested_late["log2FoldChange"].median())
med_early = float(sm_tested_early["log2FoldChange"].median())

summary = {
    "dataset_summary": {
        "n_samples": 9,
        "conditions": cond_order,
        "normalization_method": "DESeq2 median-of-ratios size factors on raw featureCounts (Entrez->HGNC symbols, duplicate symbols summed); SenMayo scoring uses log2(normalized counts + 1)",
        "de_method": (f"pydeseq2 0.7.0 negative-binomial GLM (DESeq2 implementation), design ~condition, Wald test, "
                      f"Benjamini-Hochberg padj; no LFC shrinkage; low-count filter: >= {MIN_COUNT} counts in >= {MIN_SAMPLES} samples"),
        "de_padj_threshold": PADJ_T,
        "de_abs_log2fc_threshold": LFC_T,
        "senmayo_scoring_method": ("Per-gene z-score of log2(DESeq2-normalized counts+1) across the 9 samples for expressed SenMayo genes; "
                                   "sample score = mean z across genes (module-score style)"),
        "n_expressed_genes_tested": int(n_expressed),
        "n_senmayo_genes_unfiltered": int(n_senmayo_unfiltered),
        "n_senmayo_genes_tested": int(n_senmayo_tested),
    },
    "senmayo_sample_scores": sample_scores,
    "senmayo_group_summary": {
        "proliferating": group_stats["proliferating"],
        "early_senescent": group_stats["early_senescent"],
        "late_senescent": group_stats["late_senescent"],
        "ordered_groups_low_to_high": ordered,
        "late_vs_proliferating_pvalue": late_vs_prolif_p,
    },
    "differential_expression": {
        "late_vs_proliferating": {
            "n_sig_up": n_up,
            "n_sig_down": int(down_late.sum()),
            "senmayo_sig_up_count": k,
            "senmayo_median_log2fc": med_late,
            "senmayo_enrichment_pvalue": float(enr_p),
        },
        "early_vs_proliferating": {
            "n_sig_up": int(up_early.sum()),
            "n_sig_down": int(down_early.sum()),
            "senmayo_sig_up_count": int((up_early & res_early.index.isin(senmayo_expr)).sum()),
            "senmayo_median_log2fc": med_early,
        },
    },
    "canonical_markers": marker_out,
}

def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        if math.isnan(v) or math.isinf(v):
            raise ValueError("NaN/Inf in output")
        return v
    return o

with open(os.path.join(ROOT, "analysis", "intermediate_summary.json"), "w") as fh:
    json.dump(clean(summary), fh, indent=2)
with open(os.path.join(ROOT, "analysis", "de_late_vs_prolif.tsv"), "w") as fh:
    res_late.to_csv(fh, sep="\t")
with open(os.path.join(ROOT, "analysis", "de_early_vs_prolif.tsv"), "w") as fh:
    res_early.to_csv(fh, sep="\t")
print("Done.")
