import json
import math
import numpy as np
import pandas as pd
from scipy import stats
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

DATA = "data"
PADJ_T = 0.05
LFC_T = 1.0
MIN_CPM = 1.0
MIN_SAMPLES = 3  # smallest group size

# ---------- 1. Load counts; map columns to GSM IDs ----------
raw = pd.read_csv(f"{DATA}/GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz",
                  sep="\t", header=None, dtype=str)
bam_names = raw.iloc[0, 1:].tolist()          # pro1.bam ... deep_sen3.bam
body = raw.iloc[2:].copy()                    # row 1 is "Sample N" header
body.columns = ["entrez_id"] + bam_names
body = body.set_index("entrez_id").astype(np.int64)

meta = pd.read_csv(f"{DATA}/sample_metadata.csv")
# Column order in featureCounts file: pro1-3, early_sen1-3, deep_sen1-3
# -> maps to GEO titles Proliferating rep1-3, Early Senescence rep1-3, Deep Senescence rep1-3
bam_to_gsm = {
    "pro1.bam": "GSM2948602", "pro2.bam": "GSM2948603", "pro3.bam": "GSM2948604",
    "early_sen1.bam": "GSM2948605", "early_sen2.bam": "GSM2948606", "early_sen3.bam": "GSM2948607",
    "deep_sen1.bam": "GSM2948608", "deep_sen2.bam": "GSM2948609", "deep_sen3.bam": "GSM2948610",
}
# sanity-check the mapping against metadata titles
title_map = {"pro": "Proliferating", "early_sen": "Early Senescence", "deep_sen": "Deep Senescence"}
m = meta.set_index("gsm_id")
for b, g in bam_to_gsm.items():
    stem = b.replace(".bam", "")
    prefix, rep = stem[:-1], stem[-1]
    assert m.loc[g, "geo_title"] == f"{title_map[prefix]} rep{rep}", (b, g, m.loc[g, "geo_title"])

counts = body.rename(columns=bam_to_gsm)
gsm_order = meta["gsm_id"].tolist()
counts = counts[gsm_order]
cond = m.loc[gsm_order, "condition"]

# ---------- 2. Map Entrez -> HGNC symbol ----------
sym = pd.read_csv(f"{DATA}/hgnc_entrez_to_symbol.tsv", sep="\t", dtype=str)
sym["entrez_id"] = sym["entrez_id"].str.strip()
sym = sym.drop_duplicates("entrez_id").set_index("entrez_id")["symbol"]
counts.index = counts.index.astype(str)
counts["symbol"] = counts.index.map(sym)
n_unmapped = int(counts["symbol"].isna().sum())
counts = counts.dropna(subset=["symbol"])
counts = counts.groupby("symbol").sum()      # collapse duplicated symbols
n_genes_mapped = counts.shape[0]

# ---------- 3. Low-expression filter ----------
lib = counts.sum(axis=0)
cpm = counts.div(lib, axis=1) * 1e6
keep = (cpm >= MIN_CPM).sum(axis=1) >= MIN_SAMPLES
counts_f = counts[keep]
n_expressed = int(keep.sum())

# ---------- 4. Normalization: DESeq2 median-of-ratios size factors ----------
log_counts = np.log(counts_f.clip(lower=1))
log_geo_mean = log_counts.mean(axis=1)
valid = np.isfinite(log_geo_mean) & (counts_f > 0).all(axis=1)
ratios = counts_f[valid].div(np.exp(log_geo_mean[valid]), axis=0)
size_factors = ratios.median(axis=0)
norm = counts_f.div(size_factors, axis=1)
log2_norm = np.log2(norm + 1)

# ---------- 5. SenMayo set ----------
senmayo = [g.strip() for g in open(f"{DATA}/senmayo_genes.txt") if g.strip()]
senmayo_set = sorted(set(senmayo))
# genes in the SenMayo set that are present in the mapped matrix (before expression filter)
sen_unfiltered = [g for g in senmayo_set if g in counts.index]
sen_tested = [g for g in senmayo_set if g in counts_f.index]
print("SenMayo listed:", len(senmayo_set), "found in matrix:", len(sen_unfiltered),
      "tested after filter:", len(sen_tested))

# ---------- 6. SenMayo score: mean of per-gene z-scores (across 9 samples) ----------
Z = log2_norm.loc[sen_tested]
Z = Z.sub(Z.mean(axis=1), axis=0).div(Z.std(axis=1, ddof=1), axis=0)
Z = Z.dropna(how="any")
scores = Z.mean(axis=0)
sample_scores = {g: float(scores[g]) for g in gsm_order}

grp = {c: [sample_scores[g] for g in gsm_order if cond[g] == c]
       for c in ["proliferating", "early_senescent", "late_senescent"]}
gsum = {c: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))} for c, v in grp.items()}
ordered = sorted(gsum, key=lambda c: gsum[c]["mean"])
t_p = stats.ttest_ind(grp["late_senescent"], grp["proliferating"], equal_var=False).pvalue

# ---------- 7. DE with PyDESeq2 ----------
counts_t = counts_f.T.astype(int)
counts_t.index = gsm_order
meta_de = pd.DataFrame({"condition": cond}).loc[gsm_order]
meta_de["condition"] = pd.Categorical(meta_de["condition"],
                                      categories=["proliferating", "early_senescent", "late_senescent"])
dds = DeseqDataSet(counts=counts_t, metadata=meta_de, design="~condition",
                   refit_cooks=True, quiet=True)
dds.deseq2()

def contrast(a, b):
    st = DeseqStats(dds, contrast=["condition", a, b], quiet=True)
    st.summary()
    return st.results_df.copy()

res_late = contrast("late_senescent", "proliferating")
res_early = contrast("early_senescent", "proliferating")

def sig_counts(res):
    r = res.dropna(subset=["padj", "log2FoldChange"])
    up = (r["padj"] < PADJ_T) & (r["log2FoldChange"] >= LFC_T)
    dn = (r["padj"] < PADJ_T) & (r["log2FoldChange"] <= -LFC_T)
    return r, int(up.sum()), int(dn.sum()), up

r_late, n_up_l, n_dn_l, up_l = sig_counts(res_late)
r_early, n_up_e, n_dn_e, up_e = sig_counts(res_early)

sen_l = r_late.loc[r_late.index.intersection(sen_tested)]
sen_e = r_early.loc[r_early.index.intersection(sen_tested)]
sen_up_l = int(up_l.reindex(sen_l.index).fillna(False).sum())
sen_up_e = int(up_e.reindex(sen_e.index).fillna(False).sum())
sen_med_l = float(sen_l["log2FoldChange"].median())
sen_med_e = float(sen_e["log2FoldChange"].median())

# Hypergeometric enrichment of SenMayo among significantly up genes (late vs prolif)
universe = r_late.dropna(subset=["padj"]).index
universe = [g for g in universe]
sen_in_u = [g for g in sen_tested if g in universe]
up_in_u = [g for g in universe if up_l.get(g, False)]
k = len([g for g in sen_in_u if g in set(up_in_u)])
enr_p = float(stats.hypergeom.sf(k - 1, len(universe), len(sen_in_u), len(up_in_u)))

# ---------- 8. Canonical markers ----------
markers = ["CDKN1A", "CDKN2A", "CDKN2B", "TP53", "GLB1", "LMNB1", "MKI67", "TOP2A",
           "CCNB1", "MCM2", "IL6", "IL1A", "IL1B", "CXCL8", "MMP1", "MMP3", "SERPINE1", "IGFBP3"]
markers = [g for g in markers if g in r_late.index and g in r_early.index]
mk = {}
for g in markers:
    l, e = r_late.loc[g], r_early.loc[g]
    lp, ep = l["padj"], e["padj"]
    lf, ef = l["log2FoldChange"], e["log2FoldChange"]
    lsig = pd.notna(lp) and lp < PADJ_T and abs(lf) >= LFC_T
    esig = pd.notna(ep) and ep < PADJ_T and abs(ef) >= LFC_T
    if lsig and esig and np.sign(lf) == np.sign(ef):
        direction = "up" if lf > 0 else "down"
    else:
        direction = "stage_dependent"
    mk[g] = {
        "late_vs_prolif_log2fc": round(float(lf), 6),
        "late_vs_prolif_padj": float(lp),
        "early_vs_prolif_log2fc": round(float(ef), 6),
        "direction_in_senescence": direction,
    }

def f(x):
    x = float(x)
    assert math.isfinite(x), x
    return x

submission = {
    "dataset_summary": {
        "n_samples": 9,
        "conditions": ["proliferating", "early_senescent", "late_senescent"],
        "normalization_method": "DESeq2 median-of-ratios size factors on featureCounts integer counts (log2(normalized+1) for scoring)",
        "de_method": (f"PyDESeq2 negative-binomial GLM, design ~condition, Wald test, "
                      f"Benjamini-Hochberg padj; low-count filter CPM>={MIN_CPM} in >={MIN_SAMPLES} samples; "
                      f"no LFC shrinkage; thresholds padj<{PADJ_T} and |log2FC|>={LFC_T}"),
        "de_padj_threshold": PADJ_T,
        "de_abs_log2fc_threshold": LFC_T,
        "senmayo_scoring_method": ("Per-gene z-score of log2(size-factor-normalized counts+1) across all 9 samples, "
                                   "averaged over expressed SenMayo genes per sample"),
        "n_expressed_genes_tested": n_expressed,
        "n_senmayo_genes_unfiltered": len(sen_unfiltered),
        "n_senmayo_genes_tested": len(sen_tested),
    },
    "senmayo_sample_scores": {g: f(sample_scores[g]) for g in gsm_order},
    "senmayo_group_summary": {
        "proliferating": {"mean": f(gsum["proliferating"]["mean"]), "sd": f(gsum["proliferating"]["sd"])},
        "early_senescent": {"mean": f(gsum["early_senescent"]["mean"]), "sd": f(gsum["early_senescent"]["sd"])},
        "late_senescent": {"mean": f(gsum["late_senescent"]["mean"]), "sd": f(gsum["late_senescent"]["sd"])},
        "ordered_groups_low_to_high": ordered,
        "late_vs_proliferating_pvalue": f(t_p),
    },
    "differential_expression": {
        "late_vs_proliferating": {
            "n_sig_up": n_up_l,
            "n_sig_down": n_dn_l,
            "senmayo_sig_up_count": sen_up_l,
            "senmayo_median_log2fc": f(sen_med_l),
            "senmayo_enrichment_pvalue": f(enr_p),
        },
        "early_vs_proliferating": {
            "n_sig_up": n_up_e,
            "n_sig_down": n_dn_e,
            "senmayo_sig_up_count": sen_up_e,
            "senmayo_median_log2fc": f(sen_med_e),
        },
    },
    "canonical_markers": mk,
    "biological_interpretation": {
        "primary_conclusion": "",
        "stage_comparison": "",
        "limitations": [],
    },
}

with open("submission_partial.json", "w") as fh:
    json.dump(submission, fh, indent=2)

# Diagnostics for writing the interpretation
print("unmapped entrez:", n_unmapped, "genes mapped:", n_genes_mapped)
print("size factors:", size_factors.round(3).to_dict())
print("group summary:", json.dumps(gsum, indent=1))
print("ordered:", ordered, "t p:", t_p)
print("late DE up/down:", n_up_l, n_dn_l, "early:", n_up_e, n_dn_e)
print("SenMayo up late:", sen_up_l, "median lfc late:", sen_med_l, "early:", sen_med_e, "enr p:", enr_p, "k:", k, "in_u", len(sen_in_u), "up_u", len(up_in_u))
print(pd.DataFrame(mk).T.to_string())
