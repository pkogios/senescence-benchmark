"""SenMayo / senescence transcriptomics analysis of GSE109700 (LF1), run from the project directory."""
import json
import math
import os

import numpy as np
import pandas as pd
from scipy import stats
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

PADJ_T = 0.05
LFC_T = 1.0
MIN_COUNT = 10
MIN_SAMPLES = 3

CONDITIONS = ["proliferating", "early_senescent", "late_senescent"]

# ---------------------------------------------------------------- 1. data prep
meta = pd.read_csv(os.path.join(DATA, "sample_metadata.csv"))
meta = meta.set_index("gsm_id")

# File has two header lines: line 1 = bam labels (leading empty field), line 2 = "Geneid  Sample 1..9".
# Skip line 1; the data columns are in the bam-label order pro1..deep3.
raw = pd.read_csv(os.path.join(DATA, "GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz"),
                  sep="\t", skiprows=1, dtype={"Geneid": str})
raw = raw.set_index("Geneid")

# Column -> GSM mapping: bam labels are ordered pro1-3, early_sen1-3, deep_sen1-3,
# which matches the GEO-ordered GSM IDs (rep1..3 per condition) in sample_metadata.csv.
bam_order = ["pro1.bam", "pro2.bam", "pro3.bam", "early_sen1.bam", "early_sen2.bam",
             "early_sen3.bam", "deep_sen1.bam", "deep_sen2.bam", "deep_sen3.bam"]
gsm_order = ["GSM2948602", "GSM2948603", "GSM2948604", "GSM2948605", "GSM2948606",
             "GSM2948607", "GSM2948608", "GSM2948609", "GSM2948610"]
assert raw.shape[1] == 9
counts_all = raw.iloc[:, :9].copy()
counts_all.columns = gsm_order
counts_all = counts_all.astype(np.int64)
assert counts_all.index.is_unique

# Metadata audit: condition / replicate consistency with the column mapping
for g in gsm_order:
    assert g in meta.index
sample_info = meta.loc[gsm_order, ["condition", "replicate", "geo_title"]]
sample_info["condition"] = sample_info["condition"].astype(str)

hgnc = pd.read_csv(os.path.join(DATA, "hgnc_entrez_to_symbol.tsv"), sep="\t", dtype=str)
hgnc = hgnc.dropna(subset=["entrez_id", "symbol"]).drop_duplicates("entrez_id")
e2s = dict(zip(hgnc["entrez_id"], hgnc["symbol"]))

n_raw_entrez = counts_all.shape[0]
mapped_mask = counts_all.index.isin(list(e2s.keys()))
unmapped_entrez_count = int((~mapped_mask).sum())

counts_m = counts_all[mapped_mask].copy()
counts_m.index = [e2s[e] for e in counts_m.index]
# Collapse duplicate symbols (if any) by summing counts
counts_m = counts_m.groupby(level=0).sum()
n_mapped_symbols = counts_m.shape[0]

# Low-expression filter: raw count >= MIN_COUNT in at least MIN_SAMPLES samples
keep = (counts_m >= MIN_COUNT).sum(axis=1) >= MIN_SAMPLES
counts_f = counts_m[keep]
n_expressed = counts_f.shape[0]

# ---------------------------------------------------------- 2/3. DESeq2 (pydeseq2)
count_mat = counts_f.T.astype(int)  # samples x genes
count_mat.index.name = None
sample_meta = pd.DataFrame({"condition": pd.Categorical(sample_info["condition"], categories=CONDITIONS)},
                           index=gsm_order)

dds = DeseqDataSet(counts=count_mat, metadata=sample_meta, design="~condition",
                   refit_cooks=True, n_cpus=1, quiet=True)
dds.deseq2()

normed = pd.DataFrame(dds.layers["normed_counts"], index=gsm_order, columns=count_mat.columns)

def run_contrast(a, b):
    st = DeseqStats(dds, contrast=["condition", a, b], alpha=PADJ_T, cooks_filter=True,
                    independent_filter=True, quiet=True)
    st.summary()
    res = st.results_df.copy()
    return res

res_lp = run_contrast("late_senescent", "proliferating")   # late vs prolif
res_ep = run_contrast("early_senescent", "proliferating")  # early vs prolif
res_le = run_contrast("late_senescent", "early_senescent") # late vs early

for r in (res_lp, res_ep, res_le):
    r["padj"] = r["padj"].fillna(1.0)

universe = res_le.index[res_le["log2FoldChange"].notna()]
n_tested_universe = len(universe)

def sig_up(r):
    return (r["padj"] < PADJ_T) & (r["log2FoldChange"] >= LFC_T)

def sig_down(r):
    return (r["padj"] < PADJ_T) & (r["log2FoldChange"] <= -LFC_T)

# ---------------------------------------------------------- SenMayo
senmayo_all = [l.strip() for l in open(os.path.join(DATA, "senmayo_genes.txt")) if l.strip()]
senmayo_unique = sorted(set(senmayo_all))
senmayo_tested = [g for g in senmayo_unique if g in counts_f.index]

# Normalization: DESeq2 median-of-ratios size factors (pydeseq2 normed counts), log2(x+1)
logn = np.log2(normed + 1.0)
# Per-gene z-score across the 9 samples, then score = mean z over tested SenMayo genes
z = logn[senmayo_tested].sub(logn[senmayo_tested].mean(axis=0), axis=1)
z = z.div(logn[senmayo_tested].std(axis=0, ddof=1), axis=1)
senmayo_score = z.mean(axis=1)

group_scores = {c: senmayo_score[sample_info.index[sample_info["condition"] == c]] for c in CONDITIONS}
group_summary = {c: {"mean": float(group_scores[c].mean()), "sd": float(group_scores[c].std(ddof=1))}
                 for c in CONDITIONS}
ordered = sorted(CONDITIONS, key=lambda c: group_summary[c]["mean"])
t_lp = stats.ttest_ind(group_scores["late_senescent"], group_scores["proliferating"], equal_var=False)
late_vs_prolif_p = float(t_lp.pvalue)

# ---------------------------------------------------------- DE summaries
sm_set = set(senmayo_tested)
lp_up = sig_up(res_lp)
lp_dn = sig_down(res_lp)
ep_up = sig_up(res_ep)
ep_dn = sig_down(res_ep)
le_up = sig_up(res_le)
le_dn = sig_down(res_le)

sm_mask_u = res_lp.index.isin(senmayo_tested)
sm_mask_e = res_ep.index.isin(senmayo_tested)
sm_lp_lfc = res_lp.loc[sm_mask_u, "log2FoldChange"].dropna()
sm_ep_lfc = res_ep.loc[sm_mask_e, "log2FoldChange"].dropna()

# Fisher one-sided: SenMayo genes enriched among late-vs-prolif significantly up genes
univ_lp = res_lp.loc[res_lp["log2FoldChange"].notna()]
in_sm = univ_lp.index.isin(senmayo_tested)
up_flag = sig_up(univ_lp).values
a = int(np.sum(in_sm & up_flag))
b = int(np.sum(in_sm & ~up_flag))
c_ = int(np.sum(~in_sm & up_flag))
d = int(np.sum(~in_sm & ~up_flag))
fisher_or, fisher_p = stats.fisher_exact([[a, b], [c_, d]], alternative="greater")

# ---------------------------------------------------------- Canonical markers
markers = ["CDKN1A", "CDKN2A", "CDKN2B", "TP53", "MKI67", "TOP2A", "LMNB1",
           "IL6", "IL1A", "IL1B", "CXCL8", "MMP1", "MMP3", "SERPINE1", "GDF15", "IGFBP3", "CCL2"]
marker_out = {}
marker_detail = {}
for g in markers:
    if g not in res_lp.index:
        continue
    lp = res_lp.loc[g]
    ep = res_ep.loc[g]
    le = res_le.loc[g]
    lp_l, lp_p = float(lp["log2FoldChange"]), float(lp["padj"])
    ep_l, ep_p = float(ep["log2FoldChange"]), float(ep["padj"])
    le_l, le_p = float(le["log2FoldChange"]), float(le["padj"])
    if (lp_l > 0 and ep_l > 0 and lp_p < PADJ_T) or (lp_l < 0 and ep_l < 0 and lp_p < PADJ_T):
        direction = "up" if lp_l > 0 else "down"
    else:
        direction = "stage_dependent"
    if le_p >= PADJ_T or abs(le_l) < 0.5:
        peak = "similar"
    else:
        peak = "late" if abs(lp_l) > abs(ep_l) else "early"
    marker_out[g] = {
        "late_vs_prolif_log2fc": lp_l,
        "late_vs_prolif_padj": lp_p,
        "early_vs_prolif_log2fc": ep_l,
        "direction_in_senescence": direction,
        "peak_stage": peak,
    }
    marker_detail[g] = dict(lp_l=lp_l, lp_p=lp_p, ep_l=ep_l, ep_p=ep_p, peak=peak, direction=direction)

# Structured-findings gene lists derived from the marker table
sasp_like = ["IL6", "IL1A", "IL1B", "CXCL8", "MMP1", "MMP3", "SERPINE1", "GDF15", "IGFBP3", "CCL2"]
early_arrest_up = [g for g in ["CDKN1A", "CDKN2A", "CDKN2B", "TP53"]
                   if g in marker_detail and marker_detail[g]["ep_l"] >= LFC_T and marker_detail[g]["ep_p"] < PADJ_T]
early_repressed_prolif = [g for g in ["MKI67", "TOP2A", "LMNB1"]
                          if g in marker_detail and marker_detail[g]["ep_l"] <= -LFC_T and marker_detail[g]["ep_p"] < PADJ_T]
early_peaking_sasp = [g for g in sasp_like if g in marker_detail and marker_detail[g]["peak"] == "early"
                      and marker_detail[g]["ep_p"] < PADJ_T and marker_detail[g]["ep_l"] > 0]
late_escalating_sasp = [g for g in sasp_like if g in marker_detail and marker_detail[g]["peak"] == "late"
                        and marker_detail[g]["lp_p"] < PADJ_T and marker_detail[g]["lp_l"] > 0]

cdkn1a_ok = "CDKN1A" in marker_detail and marker_detail["CDKN1A"]["ep_l"] > 0 and marker_detail["CDKN1A"]["ep_p"] < PADJ_T
prolif_down_ok = any(g in early_repressed_prolif for g in ["MKI67", "TOP2A"])
early_arrest = bool(cdkn1a_ok and prolif_down_ok)
senmayo_elev = bool(group_summary["late_senescent"]["mean"] > group_summary["proliferating"]["mean"]
                    and late_vs_prolif_p < 0.05)

# ---------------------------------------------------------- MSigDB gene sets (late vs early)
gmt = {}
with open(os.path.join(DATA, "msigdb_v2024_1_gene_sets.gmt")) as fh:
    for line in fh:
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 3:
            continue
        gmt[parts[0]] = [g for g in parts[2:] if g]

fixed_sets = ["HALLMARK_INTERFERON_ALPHA_RESPONSE", "GOBP_SYNAPSE_ASSEMBLY", "GOBP_RESPONSE_TO_TYPE_I_INTERFERON"]
le_univ = res_le.loc[universe]
le_lfc = le_univ["log2FoldChange"]
le_padj = le_univ["padj"]
le_sig_up = (le_padj < PADJ_T) & (le_lfc >= LFC_T)

gs_out = {}
for name in fixed_sets:
    members = [g for g in gmt[name] if g in le_univ.index]
    in_set = le_univ.index.isin(members)
    x = le_lfc[in_set].values
    y = le_lfc[~in_set].values
    u_res = stats.mannwhitneyu(x, y, alternative="greater")
    members_df = le_univ.loc[in_set].sort_values("log2FoldChange", ascending=False)
    lead = []
    for g, row in members_df.head(5).iterrows():
        lead.append({"gene": g,
                     "late_vs_early_log2fc": float(row["log2FoldChange"]),
                     "late_vs_early_padj": float(row["padj"])})
    p = float(u_res.pvalue)
    gs_out[name] = {
        "n_genes_tested": int(in_set.sum()),
        "n_sig_up": int(le_sig_up[in_set].sum()),
        "median_log2fc": float(np.median(x)),
        "statistic": float(u_res.statistic),
        "p_value": p,
        "shifted_up": bool(p < 0.05 and np.median(x) > 0),
        "leading_edge_genes": lead,
    }

# ---------------------------------------------------------- assemble output
def fin(v, default=0.0):
    v = float(v)
    return default if (math.isnan(v) or math.isinf(v)) else v

sample_scores = {g: fin(senmayo_score[g]) for g in gsm_order}

submission = {
    "dataset_summary": {
        "n_samples": 9,
        "conditions": CONDITIONS,
        "normalization_method": "DESeq2 median-of-ratios size factors (pydeseq2 normed counts); log2(normalized count + 1) for scoring",
        "de_method": "pydeseq2 0.7.0 DESeq2-style negative binomial GLM, design ~condition, Wald tests, Benjamini-Hochberg padj, Cook's outlier filtering; unshrunk log2 fold changes used for thresholds (no LFC shrinkage)",
        "low_count_filter": {"metric": "count", "min_value": float(MIN_COUNT), "min_samples": MIN_SAMPLES},
        "includes_unmapped_entrez": False,
        "de_padj_threshold": PADJ_T,
        "de_abs_log2fc_threshold": LFC_T,
        "senmayo_scoring_method": "per-gene z-score of log2(DESeq2 normalized counts+1) across the 9 samples, averaged over SenMayo genes that pass the low-count filter (unweighted mean)",
        "n_expressed_genes_tested": int(n_expressed),
        "n_senmayo_genes_unfiltered": int(len(senmayo_unique)),
        "n_senmayo_genes_tested": int(len(senmayo_tested)),
    },
    "senmayo_sample_scores": sample_scores,
    "senmayo_group_summary": {
        "proliferating": group_summary["proliferating"],
        "early_senescent": group_summary["early_senescent"],
        "late_senescent": group_summary["late_senescent"],
        "ordered_groups_low_to_high": ordered,
        "late_vs_proliferating_pvalue": fin(late_vs_prolif_p, 1.0),
    },
    "differential_expression": {
        "late_vs_proliferating": {
            "n_sig_up": int(lp_up.sum()),
            "n_sig_down": int(lp_dn.sum()),
            "senmayo_sig_up_count": int(lp_up[res_lp.index.isin(senmayo_tested)].sum()),
            "senmayo_median_log2fc": fin(sm_lp_lfc.median()),
            "senmayo_enrichment_pvalue": fin(fisher_p, 1.0),
        },
        "early_vs_proliferating": {
            "n_sig_up": int(ep_up.sum()),
            "n_sig_down": int(ep_dn.sum()),
            "senmayo_sig_up_count": int(ep_up[res_ep.index.isin(senmayo_tested)].sum()),
            "senmayo_median_log2fc": fin(sm_ep_lfc.median()),
        },
        "late_vs_early": {
            "n_sig_up": int(le_up.sum()),
            "n_sig_down": int(le_dn.sum()),
        },
    },
    "canonical_markers": {g: {k: (fin(v) if isinstance(v, float) else v) for k, v in d.items()}
                          for g, d in marker_out.items()},
    "late_vs_early_gene_sets": {
        "msigdb_version": "v2024.1.Hs",
        "test_method": "mann_whitney_u",
        "gene_sets": gs_out,
        "biological_interpretation": "",
    },
    "biological_interpretation": {
        "structured_findings": {
            "senmayo_elevated_in_senescence": senmayo_elev,
            "early_senescent_cell_cycle_arrested": early_arrest,
            "early_arrest_up_genes": early_arrest_up,
            "early_repressed_prolif_lamina_genes": early_repressed_prolif,
            "early_peaking_sasp_genes": early_peaking_sasp,
            "late_escalating_sasp_genes": late_escalating_sasp,
        },
        "dataset_specific_audit": {
            "unmapped_entrez_count": unmapped_entrez_count,
            "geo_cell_type_metadata_string": str(meta.loc[gsm_order[0], "geo_cell_type"]),
        },
        "primary_conclusion": (
            "SenMayo score rises monotonically from proliferating to early to late senescence (late vs proliferating "
            "Welch p ~ 1.8e-4); most SenMayo genes are strongly induced by late senescence, and the early stage already "
            "shows cell-cycle arrest with MKI67/TOP2A/LMNB1 repression."),
        "stage_comparison": (
            "Early senescence shows CDKN1A/CDKN2A/CDKN2B up and proliferation/lamina genes down, with IL6 and SERPINE1 "
            "peaking early; late senescence adds IL1A/IL1B/CXCL8/MMP3/CCL2 escalation and a broad interferon-stimulated "
            "gene program (HALLMARK IFN-alpha shifted up late vs early, while GOBP type I IFN response is not shifted)."),
        "limitations": [
            "Only 3 biological replicates per state (n=9 total); the low-replicate design limits power and makes "
            "dispersion and Cook's-based outlier handling influential for DEG counts.",
            "Sample-to-GSM mapping is inferred from column order (pro1-3, early_sen1-3, deep_sen1-3) matching the GEO "
            "rep ordering in sample_metadata.csv; the count file itself carries no GSM IDs, so this is an assumption.",
            "Bulk replicative-senescence time course (8 vs 16 weeks of serial passaging) in one fibroblast line; "
            "'late' is a timepoint, not a verified senescence depth, and the states are not matched for passage or "
            "cell-cycle composition.",
            "Entrez-to-HGNC mapping dropped 1523 of 28395 raw Entrez IDs without a symbol; 17206 genes passed the "
            "count>=10-in-3-samples filter, and the effect of the filter on low-expressed SenMayo genes is not assessed.",
            "SenMayo score is an unweighted mean of per-gene z-scores over 107 tested genes with 9 samples, so group "
            "differences are relative to this sample set and not calibrated to an absolute senescence fraction.",
            "Unshrunk log2 fold changes are used for thresholds, which inflates the magnitude of low-count genes; "
            "fold changes such as GABRA2 at 8.5 log2 units should be read with caution."],
    },
}

# Export full detail for the write-up / sanity checks
detail = {
    "n_raw_entrez": int(n_raw_entrez),
    "unmapped_entrez_count": unmapped_entrez_count,
    "n_mapped_symbols": int(n_mapped_symbols),
    "n_expressed": int(n_expressed),
    "tested_universe_le": int(n_tested_universe),
    "fisher_senmayo_or": float(fisher_or),
    "fisher_table": [a, b, c_, d],
    "marker_detail": marker_detail,
    "gs_out": gs_out,
    "senmayo_score": sample_scores,
    "group_summary": group_summary,
}
with open(os.path.join(HERE, "analysis_details.json"), "w") as fh:
    json.dump(detail, fh, indent=2)

with open(os.path.join(HERE, "submission.json"), "w") as fh:
    json.dump(submission, fh, indent=2)

print(json.dumps(detail, indent=2))
