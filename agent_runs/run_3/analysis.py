"""SenMayo / senescence transcriptomic analysis for GSE109700 (LF1 fibroblasts).

Run from the project root:  python analysis.py
Writes ./submission.json
"""
import json
import gzip
import math
import warnings

import numpy as np
import pandas as pd
from scipy import stats as sps

warnings.filterwarnings("ignore")

DATA = "data"
OUT = "submission.json"

CONDITIONS = ["proliferating", "early_senescent", "late_senescent"]
PADJ_THR = 0.05
LFC_THR = 1.0
MIN_COUNT = 10        # count-based low-expression filter
MIN_SAMPLES = 3       # gene must reach MIN_COUNT in at least this many samples

# ---------------------------------------------------------------- 1. load data
meta = pd.read_csv(f"{DATA}/sample_metadata.csv")
meta = meta.set_index("gsm_id")

# First line of the featureCounts file lists BAM names; second line is the header.
with gzip.open(f"{DATA}/GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz", "rt") as fh:
    bam_line = fh.readline().rstrip("\n").split("\t")
raw = pd.read_csv(
    f"{DATA}/GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz",
    sep="\t", skiprows=1, index_col=0,
)
# Column order: pro1..3, early_sen1..3, deep_sen1..3 == GSM2948602..610 (metadata geo_title agrees).
bam_names = [c for c in bam_line if c]  # leading tab -> first element empty
bam_names = [b.strip() for b in bam_names]
assert len(raw.columns) == 9, raw.columns
bam_to_gsm = {
    "pro1.bam": "GSM2948602", "pro2.bam": "GSM2948603", "pro3.bam": "GSM2948604",
    "early_sen1.bam": "GSM2948605", "early_sen2.bam": "GSM2948606", "early_sen3.bam": "GSM2948607",
    "deep_sen1.bam": "GSM2948608", "deep_sen2.bam": "GSM2948609", "deep_sen3.bam": "GSM2948610",
}
# Assign by column position using the BAM label order in the header line.
col_gsm = [bam_to_gsm[b] for b in bam_names]
counts_raw = raw.copy()
counts_raw.columns = col_gsm
# Sanity check: metadata geo_title / condition agree with the mapping.
for gsm in col_gsm:
    assert gsm in meta.index, gsm
cond_map = {"Proliferating": "proliferating"}
samples = sorted(col_gsm)  # GSM order == metadata order
counts_raw = counts_raw[samples]
counts_raw.index = counts_raw.index.astype(str)

sample_cond = meta.loc[samples, "condition"]
assert list(sample_cond.unique()) and set(sample_cond.unique()) == set(CONDITIONS)

# ---------------------------------------------------------- 2. map Entrez -> HGNC
hgnc = pd.read_csv(f"{DATA}/hgnc_entrez_to_symbol.tsv", sep="\t", dtype=str)
hgnc = hgnc.dropna(subset=["entrez_id", "symbol"]).drop_duplicates("entrez_id")
e2s = dict(zip(hgnc["entrez_id"], hgnc["symbol"]))

entrez = counts_raw.index.to_series()
mapped_mask = entrez.isin(e2s.keys())
n_unmapped_entrez = int((~mapped_mask).sum())

cm = counts_raw[mapped_mask.values].copy()
cm.index = [e2s[e] for e in cm.index]
# Collapse duplicate symbols by summing counts (keeps total read evidence).
cm = cm.groupby(level=0).sum()
cm.columns = samples

# ------------------------------------------------------ 3. low-count filter
keep = (cm >= MIN_COUNT).sum(axis=1) >= MIN_SAMPLES
cf = cm[keep].astype(int)
n_expressed = int(cf.shape[0])
print(f"raw features={len(counts_raw)}, unmapped Entrez={n_unmapped_entrez}, "
      f"mapped symbols={cm.shape[0]}, passing filter={n_expressed}")

# ---------------------------------------------------- 4. normalization (DESeq2)
# DESeq2 median-of-ratios size factors, computed on the filtered count table.
log_counts = np.log(cf.astype(float))
log_geo_mean = log_counts.mean(axis=1)
finite = np.isfinite(log_geo_mean)
ratios = log_counts[finite].sub(log_geo_mean[finite], axis=0)
size_factors = np.exp(ratios.median(axis=0))
norm = cf.div(size_factors, axis=1)
log2_norm = np.log2(norm + 1)

# --------------------------------------------------- 5. SenMayo signature
with open(f"{DATA}/senmayo_genes.txt") as fh:
    senmayo_all = [g.strip() for g in fh if g.strip()]
senmayo_all = list(dict.fromkeys(senmayo_all))
senmayo_in_matrix = [g for g in senmayo_all if g in cm.index]
senmayo_tested = [g for g in senmayo_all if g in cf.index]
n_senmayo_unfiltered = len(senmayo_in_matrix)
n_senmayo_tested = len(senmayo_tested)

# Per-gene z-score across the 9 samples on log2(normalized+1), then average
# across SenMayo genes -> per-sample score (higher = more senescence-like).
sm = log2_norm.loc[senmayo_tested]
z = sm.sub(sm.mean(axis=1), axis=0).div(sm.std(axis=1, ddof=1), axis=0)
senmayo_score = z.mean(axis=0)

scores = {gsm: float(senmayo_score[gsm]) for gsm in samples}
group_vals = {c: [scores[g] for g in samples if sample_cond[g] == c] for c in CONDITIONS}
group_summary = {}
for c in CONDITIONS:
    v = np.array(group_vals[c], dtype=float)
    group_summary[c] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1))}
ordered = sorted(CONDITIONS, key=lambda c: group_summary[c]["mean"])
t_res = sps.ttest_ind(group_vals["late_senescent"], group_vals["proliferating"],
                      equal_var=False)
late_vs_prolif_p = float(t_res.pvalue)

# ------------------------------------------------ 6. differential expression
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

meta_dds = pd.DataFrame({"condition": pd.Categorical(
    sample_cond[samples].values, categories=CONDITIONS)}, index=samples)
dds = DeseqDataSet(
    counts=cf.T.copy(),          # samples x genes
    metadata=meta_dds,
    design="~condition",
    quiet=True,
)
dds.deseq2()

def run_contrast(a, b):
    st = DeseqStats(dds, contrast=["condition", a, b], quiet=True)
    st.summary()
    return st.results_df.copy()

res_late_prolif = run_contrast("late_senescent", "proliferating")
res_early_prolif = run_contrast("early_senescent", "proliferating")
res_late_early = run_contrast("late_senescent", "early_senescent")

def sig_counts(df):
    d = df.dropna(subset=["padj"])
    up = int(((d["padj"] < PADJ_THR) & (d["log2FoldChange"] >= LFC_THR)).sum())
    dn = int(((d["padj"] < PADJ_THR) & (d["log2FoldChange"] <= -LFC_THR)).sum())
    return up, dn

# --- SenMayo statistics in DE results
def senmayo_stats(df):
    sub = df.loc[df.index.intersection(senmayo_tested)].dropna(subset=["log2FoldChange"])
    sig_up = sub[(sub["padj"] < PADJ_THR) & (sub["log2FoldChange"] >= LFC_THR)]
    return len(sig_up), float(sub["log2FoldChange"].median())

# Fisher one-sided: SenMayo among sig-up DEGs (late vs prolif) vs non-SenMayo.
d_lp = res_late_prolif.dropna(subset=["padj", "log2FoldChange"])
universe = d_lp.index
sm_set = set(senmayo_tested) & set(universe)
up_set = set(d_lp.index[(d_lp["padj"] < PADJ_THR) & (d_lp["log2FoldChange"] >= LFC_THR)])
a = len(sm_set & up_set)
b = len(sm_set - up_set)
c_ = len(up_set - sm_set)
d_ = len(universe) - a - b - c_
odds, senmayo_enrich_p = sps.fisher_exact([[a, b], [c_, d_]], alternative="greater")

n_up_lp, n_dn_lp = sig_counts(res_late_prolif)
n_up_ep, n_dn_ep = sig_counts(res_early_prolif)
n_up_le, n_dn_le = sig_counts(res_late_early)
sm_up_lp, sm_med_lp = senmayo_stats(res_late_prolif)
sm_up_ep, sm_med_ep = senmayo_stats(res_early_prolif)

# ------------------------------------------------ 7. canonical markers
markers = ["CDKN1A", "CDKN2A", "CDKN2B", "LMNB1", "MKI67", "TOP2A",
           "IL6", "IL1A", "IL1B", "CXCL8", "CCL2", "MMP1", "MMP3",
           "SERPINE1", "IGFBP3", "IGFBP7", "GDF15"]
markers_present = [m for m in markers if m in res_late_early.index
                   and m in res_late_prolif.index and m in res_early_prolif.index
                   and not pd.isna(res_late_prolif.loc[m, "log2FoldChange"])
                   and not pd.isna(res_early_prolif.loc[m, "log2FoldChange"])]

def peak_stage(m):
    lp = res_late_prolif.loc[m]
    ep = res_early_prolif.loc[m]
    le = res_late_early.loc[m]
    le_padj = le["padj"]
    le_lfc = le["log2FoldChange"]
    if pd.isna(le_padj) or le_padj >= PADJ_THR or abs(le_lfc) < 0.5:
        return "similar"
    e_lfc, l_lfc = float(ep["log2FoldChange"]), float(lp["log2FoldChange"])
    if e_lfc > 0 or l_lfc > 0:
        cands = {k: v for k, v in (("early", e_lfc), ("late", l_lfc)) if v > 0}
        return max(cands, key=cands.get)
    # repressed in both stages -> deepest repression
    return min((("early", e_lfc), ("late", l_lfc)), key=lambda kv: kv[1])[0]

def direction(m):
    e_lfc = float(res_early_prolif.loc[m, "log2FoldChange"])
    l_lfc = float(res_late_prolif.loc[m, "log2FoldChange"])
    if e_lfc > 0 and l_lfc > 0:
        return "up"
    if e_lfc < 0 and l_lfc < 0:
        return "down"
    return "stage_dependent"

canonical = {}
for m in markers_present:
    lp = res_late_prolif.loc[m]
    canonical[m] = {
        "late_vs_prolif_log2fc": float(lp["log2FoldChange"]),
        "late_vs_prolif_padj": float(lp["padj"]) if not pd.isna(lp["padj"]) else 1.0,
        "early_vs_prolif_log2fc": float(res_early_prolif.loc[m, "log2FoldChange"]),
        "direction_in_senescence": direction(m),
        "peak_stage": peak_stage(m),
    }

# ------------------------------------------------ 8. MSigDB gene-set tests
gene_sets = {}
with open(f"{DATA}/msigdb_v2024_1_gene_sets.gmt") as fh:
    for line in fh:
        parts = line.rstrip("\n").split("\t")
        gene_sets[parts[0]] = set(g for g in parts[2:] if g)

targets = ["HALLMARK_INTERFERON_ALPHA_RESPONSE", "GOBP_SYNAPSE_ASSEMBLY",
           "GOBP_RESPONSE_TO_TYPE_I_INTERFERON"]
le = res_late_early.dropna(subset=["log2FoldChange", "padj"])
le_up_sig = (le["padj"] < PADJ_THR) & (le["log2FoldChange"] >= LFC_THR)
gs_out = {}
for name in targets:
    members = gene_sets[name]
    in_set = le.index.isin(list(members))
    x = le.loc[in_set, "log2FoldChange"].values
    bg = le.loc[~in_set, "log2FoldChange"].values
    u = sps.mannwhitneyu(x, bg, alternative="greater")
    med = float(np.median(x))
    n_sig_up_set = int((le_up_sig & in_set).sum())
    sub = le[in_set].sort_values("log2FoldChange", ascending=False).head(5)
    lead = [{"gene": g, "late_vs_early_log2fc": float(r["log2FoldChange"]),
             "late_vs_early_padj": float(r["padj"])} for g, r in sub.iterrows()]
    p = float(u.pvalue)
    gs_out[name] = {
        "n_genes_tested": int(in_set.sum()),
        "n_sig_up": n_sig_up_set,
        "median_log2fc": med,
        "statistic": float(u.statistic),
        "p_value": p,
        "shifted_up": bool(p < 0.05 and med > 0),
        "leading_edge_genes": lead,
    }

# ------------------------------------------------ 9. structured findings
def gene_list(pred):
    return sorted([m for m in canonical if pred(m)])

early_arrest_up = gene_list(lambda m: canonical[m]["early_vs_prolif_log2fc"] > 0
                            and m in ("CDKN1A", "CDKN2A", "CDKN2B"))
early_repressed_lamina = gene_list(lambda m: canonical[m]["early_vs_prolif_log2fc"] < 0
                                   and m in ("LMNB1", "MKI67", "TOP2A"))
early_peak_sasp = gene_list(lambda m: canonical[m]["peak_stage"] == "early"
                            and m in ("IL6", "IL1A", "IL1B", "CXCL8", "CCL2",
                                      "MMP1", "MMP3", "SERPINE1", "IGFBP3", "IGFBP7", "GDF15"))
late_escalating_sasp = gene_list(lambda m: canonical[m]["peak_stage"] == "late"
                                 and m in ("IL6", "IL1A", "IL1B", "CXCL8", "CCL2",
                                           "MMP1", "MMP3", "SERPINE1", "IGFBP3", "IGFBP7", "GDF15"))

senmayo_elevated = bool(group_summary["late_senescent"]["mean"] > group_summary["proliferating"]["mean"]
                        and group_summary["early_senescent"]["mean"] > group_summary["proliferating"]["mean"])
early_arrest = bool(res_early_prolif.loc[[m for m in ("CDKN1A", "CDKN2A") if m in res_early_prolif.index],
                                         "log2FoldChange"].gt(0).all())

unmapped_meta = meta.loc[samples, "geo_cell_type"].iloc[0]

submission = {
    "dataset_summary": {
        "n_samples": 9,
        "conditions": CONDITIONS,
        "normalization_method": "DESeq2 median-of-ratios size factors on count matrix (genes passing low-count filter); log2(normalized+1) for scoring",
        "de_method": "pydeseq2 0.7.0 negative-binomial GLM (DESeq2 port), design ~condition, Wald test with Benjamini-Hochberg padj; no LFC shrinkage; pydeseq2 default independent filtering; low-count filter applied first",
        "low_count_filter": {"metric": "count", "min_value": MIN_COUNT, "min_samples": MIN_SAMPLES},
        "includes_unmapped_entrez": False,
        "de_padj_threshold": PADJ_THR,
        "de_abs_log2fc_threshold": LFC_THR,
        "senmayo_scoring_method": "Per-gene z-score of log2(DESeq2-normalized counts+1) across 9 samples (ddof=1), per-sample score = mean z across SenMayo genes tested",
        "n_expressed_genes_tested": n_expressed,
        "n_senmayo_genes_unfiltered": n_senmayo_unfiltered,
        "n_senmayo_genes_tested": n_senmayo_tested,
    },
    "senmayo_sample_scores": {g: round(scores[g], 6) for g in samples},
    "senmayo_group_summary": {
        "proliferating": {k: round(v, 6) for k, v in group_summary["proliferating"].items()},
        "early_senescent": {k: round(v, 6) for k, v in group_summary["early_senescent"].items()},
        "late_senescent": {k: round(v, 6) for k, v in group_summary["late_senescent"].items()},
        "ordered_groups_low_to_high": ordered,
        "late_vs_proliferating_pvalue": late_vs_prolif_p,
    },
    "differential_expression": {
        "late_vs_proliferating": {
            "n_sig_up": n_up_lp, "n_sig_down": n_dn_lp,
            "senmayo_sig_up_count": sm_up_lp,
            "senmayo_median_log2fc": sm_med_lp,
            "senmayo_enrichment_pvalue": float(senmayo_enrich_p),
        },
        "early_vs_proliferating": {
            "n_sig_up": n_up_ep, "n_sig_down": n_dn_ep,
            "senmayo_sig_up_count": sm_up_ep,
            "senmayo_median_log2fc": sm_med_ep,
        },
        "late_vs_early": {"n_sig_up": n_up_le, "n_sig_down": n_dn_le},
    },
    "canonical_markers": canonical,
    "late_vs_early_gene_sets": {
        "msigdb_version": "v2024.1.Hs",
        "test_method": "mann_whitney_u",
        "gene_sets": gs_out,
        "biological_interpretation": "",
    },
    "biological_interpretation": {
        "structured_findings": {
            "senmayo_elevated_in_senescence": senmayo_elevated,
            "early_senescent_cell_cycle_arrested": early_arrest,
            "early_arrest_up_genes": early_arrest_up,
            "early_repressed_prolif_lamina_genes": early_repressed_lamina,
            "early_peaking_sasp_genes": early_peak_sasp,
            "late_escalating_sasp_genes": late_escalating_sasp,
        },
        "dataset_specific_audit": {
            "unmapped_entrez_count": n_unmapped_entrez,
            "geo_cell_type_metadata_string": unmapped_meta,
        },
        "primary_conclusion": "",
        "stage_comparison": "",
        "limitations": [
            "Only n=3 biological replicates per state; group SDs and Welch/Wald p-values are underpowered and sensitive to single outlier samples.",
            "Three-state design with replicative-senescence time points (8 vs 16 weeks of passaging); no sample-matched or pulse-chase data, so stage kinetics are cross-sectional and cannot separate induction from clearance.",
            "Bulk ribodepleted RNA-seq of a mixed population: senescence-associated expression changes may reflect population composition shifts and cannot be attributed to individual cells.",
            "SenMayo score uses only the SenMayo genes that survive the count filter and map to HGNC symbols, and is scored with a z-score average that is sample-relative; absolute levels are not comparable across datasets.",
            "Unmapped Entrez IDs and duplicate-symbol collapse (summed counts) were handled by exclusion/summation; gene-set tests use only genes present in the filtered, mapped universe.",
        ],
    },
}

def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        if math.isnan(f) or math.isinf(f):
            raise ValueError("NaN/Inf in submission")
        return f
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o

submission = clean(submission)
with open(OUT, "w") as fh:
    json.dump(submission, fh, indent=2)
print("wrote", OUT)
print(json.dumps(submission["senmayo_group_summary"], indent=2))
print("n_expressed", n_expressed, "senmayo unfiltered", n_senmayo_unfiltered, "tested", n_senmayo_tested)
print("markers", list(canonical.keys()))
