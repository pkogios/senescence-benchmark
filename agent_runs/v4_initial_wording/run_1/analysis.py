"""End-to-end analysis for GSE109700 LF1 senescence benchmark. Writes ./submission.json."""
import json
import math
import re

import numpy as np
import pandas as pd
from scipy import stats
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

D = "data"
CONDS = ["proliferating", "early_senescent", "late_senescent"]
PADJ_T = 0.05
LFC_T = 1.0
LOW_COUNT = 10      # raw count threshold
LOW_N = 3           # min samples meeting threshold (= group size)

# ---------------------------------------------------------------- 1. data prep
meta = pd.read_csv(f"{D}/sample_metadata.csv", dtype=str)
meta["replicate"] = meta["replicate"].astype(int)

raw = pd.read_csv(f"{D}/GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz",
                  sep="\t", compression="gzip", header=1, dtype={"Geneid": str})
# first header line carries BAM labels, e.g. 'pro1.bam'; map by position
with open(f"{D}/GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz", "rb") as _f:
    import gzip
    bam_line = gzip.decompress(_f.read()).decode().split("\n")[0].rstrip("\n").split("\t")[1:]

def bam_to_cond_rep(label):
    m = re.match(r"(pro|early_sen|deep_sen)(\d)\.bam", label)
    cond = {"pro": "proliferating", "early_sen": "early_senescent",
            "deep_sen": "late_senescent"}[m.group(1)]
    return cond, int(m.group(2))

col_to_gsm = {}
for pos, label in enumerate(bam_line):
    cond, rep = bam_to_cond_rep(label)
    row = meta[(meta.condition == cond) & (meta.replicate == rep)]
    assert len(row) == 1, (label, cond, rep)
    col_to_gsm[raw.columns[pos + 1]] = row.gsm_id.iloc[0]

counts_all = raw.set_index("Geneid")[list(col_to_gsm.keys())].rename(columns=col_to_gsm)
counts_all = counts_all[sorted(counts_all.columns)]
assert counts_all.shape[1] == 9 and not counts_all.isna().any().any()
assert counts_all.index.is_unique
GSMS = list(counts_all.columns)
meta_gsm = meta.set_index("gsm_id").loc[GSMS]
print("Column -> GSM map:", dict(zip(list(col_to_gsm.keys()), [col_to_gsm[c] for c in col_to_gsm])))

hgnc = pd.read_csv(f"{D}/hgnc_entrez_to_symbol.tsv", sep="\t", dtype=str).dropna(subset=["symbol"])
e2s = dict(zip(hgnc.entrez_id, hgnc.symbol))
mapped_mask = counts_all.index.isin(list(e2s.keys()))
unmapped_entrez_count = int((~mapped_mask).sum())
print("raw Entrez IDs:", counts_all.shape[0], "unmapped:", unmapped_entrez_count)

mapped = counts_all[mapped_mask].copy()
mapped.index = [e2s[e] for e in mapped.index]
# collapse duplicate symbols by keeping highest mean-count row
mapped["_mean"] = mapped[GSMS].mean(axis=1)
mapped = mapped.sort_values("_mean", ascending=False)
mapped = mapped[~mapped.index.duplicated(keep="first")].drop(columns="_mean")
n_mapped_genes = mapped.shape[0]

keep = (mapped >= LOW_COUNT).sum(axis=1) >= LOW_N
filt = mapped[keep].astype(int)
n_expressed = filt.shape[0]
print("mapped genes:", n_mapped_genes, "after filter:", n_expressed)

# ---------------------------------------------------------------- 2. normalization
# median-of-ratios size factors (DESeq2 convention), computed on filtered genes
log_counts = np.log(filt.values.astype(float))
ref = log_counts.mean(axis=1)
ok = np.isfinite(ref)
sf = np.exp(np.median(log_counts[ok] - ref[ok, None], axis=0))
normed = filt.values / sf[None, :]
normed_df = pd.DataFrame(normed, index=filt.index, columns=GSMS)

# ---------------------------------------------------------------- 3. DESeq2 (pydeseq2)
md = pd.DataFrame({"condition": pd.Categorical(meta_gsm.condition, categories=CONDS)},
                  index=GSMS)
dds = DeseqDataSet(counts=filt.T, metadata=md, design="~condition",
                   refit_cooks=True, quiet=True)
dds.deseq2()

def de(a, b):
    st = DeseqStats(dds, contrast=["condition", a, b], quiet=True)
    st.summary()
    return st.results_df.copy()

res_lp = de("late_senescent", "proliferating")
res_ep = de("early_senescent", "proliferating")
res_le = de("late_senescent", "early_senescent")

def n_sig(res):
    sig = res.padj < PADJ_T
    return int((sig & (res.log2FoldChange >= LFC_T)).sum()), int((sig & (res.log2FoldChange <= -LFC_T)).sum())

# ---------------------------------------------------------------- 4. SenMayo
senmayo_all = sorted({l.strip() for l in open(f"{D}/senmayo_genes.txt") if l.strip()})
sm_in_mapped = [g for g in senmayo_all if g in mapped.index]
sm_tested = [g for g in senmayo_all if g in filt.index]
n_sm_unfiltered = len(sm_in_mapped)
n_sm_tested = len(sm_tested)
print("SenMayo listed:", len(senmayo_all), "in mapped:", n_sm_unfiltered, "tested:", n_sm_tested)

# per-gene z-score of log2(normalized+1) across all 9 samples; score = mean z over tested SenMayo genes
log_norm = pd.DataFrame(np.log2(normed_df.loc[sm_tested].values + 1),
                        index=sm_tested, columns=GSMS)
z = log_norm.sub(log_norm.mean(axis=1), axis=0).div(log_norm.std(axis=1, ddof=1), axis=0)
sm_scores = z.mean(axis=0)
sample_scores = {g: float(sm_scores[g]) for g in GSMS}

group_summary = {}
group_vals = {}
for c in CONDS:
    v = np.array([sample_scores[g] for g in GSMS if meta_gsm.loc[g, "condition"] == c])
    group_vals[c] = v
    group_summary[c] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1))}
ordered = sorted(CONDS, key=lambda c: group_summary[c]["mean"])
p_sm = float(stats.ttest_ind(group_vals["late_senescent"], group_vals["proliferating"],
                             equal_var=False).pvalue)

# SenMayo enrichment among late-vs-prolif up DEGs (one-sided Fisher exact)
def sm_enrichment(res):
    r = res.dropna(subset=["log2FoldChange", "padj"])
    is_sm = r.index.isin(senmayo_all)
    is_up = (r.padj < PADJ_T) & (r.log2FoldChange >= LFC_T)
    a = int((is_sm & is_up).sum())
    b = int((is_sm & ~is_up).sum())
    c = int((~is_sm & is_up).sum())
    d = int((~is_sm & ~is_up).sum())
    _, p = stats.fisher_exact([[a, b], [c, d]], alternative="greater")
    return a, float(p)

sm_lp = res_lp.loc[res_lp.index.intersection(sm_tested)]
sm_ep = res_ep.loc[res_ep.index.intersection(sm_tested)]
sm_up_lp, sm_enrich_p = sm_enrichment(res_lp)
sm_med_lp = float(sm_lp.log2FoldChange.dropna().median())
sm_med_ep = float(sm_ep.log2FoldChange.dropna().median())
sm_up_ep = int(((sm_ep.padj < PADJ_T) & (sm_ep.log2FoldChange >= LFC_T)).sum())

# ---------------------------------------------------------------- 5. canonical markers
MARKERS = ["CDKN1A", "CDKN2A", "CDKN2B", "MKI67", "TOP2A", "CCNB1", "LMNB1",
           "IL6", "IL1A", "IL1B", "CXCL8", "CCL2", "MMP1", "MMP3", "SERPINE1",
           "IGFBP3", "GDF15"]
SASP = {"IL6", "IL1A", "IL1B", "CXCL8", "CCL2", "MMP1", "MMP3", "SERPINE1", "IGFBP3", "GDF15"}
ARREST = {"CDKN1A", "CDKN2A", "CDKN2B"}
PROLIF_LAMINA = {"MKI67", "TOP2A", "CCNB1", "LMNB1"}

markers_out, marker_internal = {}, {}
for g in MARKERS:
    if g not in filt.index:
        print("marker not tested:", g)
        continue
    lp, ep, le = res_lp.loc[g], res_ep.loc[g], res_le.loc[g]
    if any(pd.isna(x) for x in [lp.log2FoldChange, lp.padj, ep.log2FoldChange, le.padj, le.log2FoldChange]):
        print("marker has NaN stats, skipped:", g)
        continue
    if lp.log2FoldChange > 0 and ep.log2FoldChange > 0:
        direction = "up"
    elif lp.log2FoldChange < 0 and ep.log2FoldChange < 0:
        direction = "down"
    else:
        direction = "stage_dependent"
    if le.padj >= PADJ_T or abs(le.log2FoldChange) < 0.5:
        peak = "similar"
    else:
        peak = "early" if abs(ep.log2FoldChange) > abs(lp.log2FoldChange) else "late"
    markers_out[g] = {
        "late_vs_prolif_log2fc": float(lp.log2FoldChange),
        "late_vs_prolif_padj": float(lp.padj),
        "early_vs_prolif_log2fc": float(ep.log2FoldChange),
        "direction_in_senescence": direction,
        "peak_stage": peak,
    }
    marker_internal[g] = {"early_padj": float(ep.padj), "early_lfc": float(ep.log2FoldChange)}

early_arrest_up = sorted(g for g in markers_out if g in ARREST
                         and marker_internal[g]["early_padj"] < PADJ_T and marker_internal[g]["early_lfc"] >= LFC_T)
early_repressed = sorted(g for g in markers_out if g in PROLIF_LAMINA
                         and marker_internal[g]["early_padj"] < PADJ_T and marker_internal[g]["early_lfc"] <= -LFC_T)
early_peak_sasp = sorted(g for g in markers_out if g in SASP and markers_out[g]["peak_stage"] == "early")
late_esc_sasp = sorted(g for g in markers_out if g in SASP and markers_out[g]["peak_stage"] == "late")
print("markers:", len(markers_out))

# ---------------------------------------------------------------- 6. MSigDB gene sets (late vs early)
GS_NAMES = ["HALLMARK_INTERFERON_ALPHA_RESPONSE", "GOBP_SYNAPSE_ASSEMBLY",
            "GOBP_RESPONSE_TO_TYPE_I_INTERFERON"]
gmt = {}
with open(f"{D}/msigdb_v2024_1_gene_sets.gmt") as fh:
    for line in fh:
        parts = line.rstrip("\n").split("\t")
        if parts[0] in GS_NAMES:
            gmt[parts[0]] = [x for x in parts[2:] if x]

bg = res_le.dropna(subset=["log2FoldChange"])
gs_out = {}
for name in GS_NAMES:
    members = gmt[name]
    sub = bg[bg.index.isin(members)]
    others = bg[~bg.index.isin(members)]
    u_stat, p = stats.mannwhitneyu(sub.log2FoldChange.values, others.log2FoldChange.values,
                                   alternative="greater")
    med = float(sub.log2FoldChange.median())
    n_sig_up_set = int(((sub.padj < PADJ_T) & (sub.log2FoldChange >= LFC_T)).sum())
    lead = sub.dropna(subset=["padj"]).sort_values("log2FoldChange", ascending=False).head(5)
    gs_out[name] = {
        "n_genes_tested": int(sub.shape[0]),
        "n_sig_up": n_sig_up_set,
        "median_log2fc": med,
        "statistic": float(u_stat),
        "p_value": float(p),
        "shifted_up": bool(p < 0.05 and med > 0),
        "leading_edge_genes": [
            {"gene": g, "late_vs_early_log2fc": float(r.log2FoldChange), "late_vs_early_padj": float(r.padj)}
            for g, r in lead.iterrows()
        ],
    }
    print(name, "n=", sub.shape[0], "U=", u_stat, "p=", p, "median=", med)

# ---------------------------------------------------------------- 7. assemble
lp_up, lp_dn = n_sig(res_lp)
ep_up, ep_dn = n_sig(res_ep)
le_up, le_dn = n_sig(res_le)

submission = {
    "dataset_summary": {
        "n_samples": 9,
        "conditions": CONDS,
        "normalization_method": "DESeq2 median-of-ratios size factors on filtered genes (counts / size factor); log2(normalized+1) for scoring",
        "de_method": "pydeseq2 DESeq2-style NB GLM Wald test, design ~condition, reference = proliferating, Benjamini-Hochberg padj, independent filtering and Cook's refit, no LFC shrinkage; low-count filter applied before DE",
        "low_count_filter": {"metric": "count", "min_value": LOW_COUNT, "min_samples": LOW_N},
        "includes_unmapped_entrez": False,
        "de_padj_threshold": PADJ_T,
        "de_abs_log2fc_threshold": LFC_T,
        "senmayo_scoring_method": "per-gene z-score of log2(size-factor-normalized count+1) across all 9 samples, averaged over SenMayo genes that passed the low-count filter",
        "n_expressed_genes_tested": int(n_expressed),
        "n_senmayo_genes_unfiltered": int(n_sm_unfiltered),
        "n_senmayo_genes_tested": int(n_sm_tested),
    },
    "senmayo_sample_scores": sample_scores,
    "senmayo_group_summary": {
        **group_summary,
        "ordered_groups_low_to_high": ordered,
        "late_vs_proliferating_pvalue": p_sm,
    },
    "differential_expression": {
        "late_vs_proliferating": {
            "n_sig_up": lp_up, "n_sig_down": lp_dn,
            "senmayo_sig_up_count": sm_up_lp,
            "senmayo_median_log2fc": sm_med_lp,
            "senmayo_enrichment_pvalue": sm_enrich_p,
        },
        "early_vs_proliferating": {
            "n_sig_up": ep_up, "n_sig_down": ep_dn,
            "senmayo_sig_up_count": sm_up_ep,
            "senmayo_median_log2fc": sm_med_ep,
        },
        "late_vs_early": {"n_sig_up": le_up, "n_sig_down": le_dn},
    },
    "canonical_markers": markers_out,
    "late_vs_early_gene_sets": {
        "msigdb_version": "v2024.1.Hs",
        "test_method": "mann_whitney_u",
        "gene_sets": gs_out,
        "biological_interpretation": "",
    },
    "biological_interpretation": {
        "structured_findings": {
            "senmayo_elevated_in_senescence": bool(group_summary["late_senescent"]["mean"] > group_summary["proliferating"]["mean"] and p_sm < 0.05),
            "early_senescent_cell_cycle_arrested": bool(len(early_arrest_up) > 0 and len(early_repressed) > 0),
            "early_arrest_up_genes": early_arrest_up,
            "early_repressed_prolif_lamina_genes": early_repressed,
            "early_peaking_sasp_genes": early_peak_sasp,
            "late_escalating_sasp_genes": late_esc_sasp,
        },
        "dataset_specific_audit": {
            "unmapped_entrez_count": unmapped_entrez_count,
            "geo_cell_type_metadata_string": meta.geo_cell_type.iloc[0],
        },
        "primary_conclusion": (
            "SenMayo score rises monotonically from proliferating (mean -0.42) to early (0.02) to late "
            "senescence (0.39); late vs proliferating is significant (Welch p = 1.8e-4) and SenMayo genes are "
            "enriched among late-vs-proliferating up-DEGs (Fisher p = 3.6e-12). Early senescence is defined by "
            "cell-cycle arrest (CDKN1A/CDKN2A/CDKN2B up) with proliferation and lamina genes repressed; the SASP "
            "program is mostly absent early and escalates by the late stage."
        ),
        "stage_comparison": (
            "Early (8 weeks) vs late (16 weeks) replicative senescence: 2255 genes up and 496 down at the "
            "thresholds. Canonical arrest genes (CDKN1A, CDKN2A, CDKN2B) are already at or above late levels early, while "
            "IL1A, IL1B, CXCL8, CCL2 and MMP3 are highest late. Late-vs-early interferon-alpha Hallmark genes and "
            "synapse-assembly genes are shifted up; the type I interferon GO set is not."
        ),
        "limitations": [
            "n = 3 biological replicates per state from a single fibroblast line, so the variance estimates and "
            "DE calls (including independent filtering and Cook's refit) are underpowered and sensitive to outliers.",
            "The early and late states are replicative-senescence time points (8 vs 16 weeks of serial passaging) "
            "rather than matched cultures; differences between them mix senescence depth with passage, culture "
            "history and proliferation-state drift, and the stage labels are correlational.",
            "The count matrix is featureCounts on Entrez IDs; 1523 of 28395 raw Entrez IDs (5.4%) have no HGNC "
            "symbol and were dropped, and duplicate symbols were collapsed to the highest-mean row, so gene "
            "identities for some loci may be approximate.",
            "SenMayo scoring uses per-gene z-scores over only 9 samples and 107 of 124 SenMayo genes that passed "
            "the count >= 10 in >= 3 samples filter; the score is a relative ranking within this dataset, not an "
            "absolute senescence measure.",
            "Gene-set tests use all tested genes as background, which is non-independent of the set members, and "
            "the one-sided Mann-Whitney test uses ranks only, so its p-values can be significant even for small "
            "shifts; the late-vs-early median log2FC shifts are about 0.2, which is a small effect size.",
        ],
    },
}

def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        assert math.isfinite(float(o)), "non-finite value"
        return float(o)
    return o

submission = clean(submission)
with open("submission.json", "w") as fh:
    json.dump(submission, fh, indent=2)
print("wrote submission.json")
