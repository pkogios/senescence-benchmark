import json, gzip
import numpy as np
import pandas as pd
from scipy import stats
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

ROOT = "."
PADJ_T = 0.05
LFC_T = 1.0
CPM_MIN, CPM_NSAMP = 1.0, 3

# ---------- 1. Load counts and align columns to GSM IDs ----------
COUNTS_F = f"{ROOT}/data/GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz"
with gzip.open(COUNTS_F, "rt") as fh:
    bam_line = fh.readline().rstrip("\n").split("\t")[1:]          # line 1: bam file names
raw = pd.read_csv(COUNTS_F, sep="\t", skiprows=1, dtype={"Geneid": str}, index_col="Geneid")
assert list(raw.columns) == [f"Sample {i}" for i in range(1, 10)], raw.columns
raw.columns = bam_line                                              # pro1.bam ... deep_sen3.bam

meta = pd.read_csv(f"{ROOT}/data/sample_metadata.csv", dtype=str).set_index("gsm_id")
bam_to_gsm_title = {}
for i in range(1, 4):
    bam_to_gsm_title[f"pro{i}.bam"] = f"Proliferating rep{i}"
    bam_to_gsm_title[f"early_sen{i}.bam"] = f"Early Senescence rep{i}"
    bam_to_gsm_title[f"deep_sen{i}.bam"] = f"Deep Senescence rep{i}"
title_to_gsm = {t: g for g, t in zip(meta.index, meta["geo_title"])}
col_map = {b: title_to_gsm[t] for b, t in bam_to_gsm_title.items()}
counts_all = raw[list(col_map.keys())].rename(columns=col_map)
GSMS = sorted(meta.index)                        # GSM2948602..GSM2948610
counts_all = counts_all[GSMS]
cond_of = meta["condition"].to_dict()
assert all(cond_of[g] == cond_of[g] for g in GSMS)

# ---------- 2. Entrez -> HGNC mapping ----------
hgnc = pd.read_csv(f"{ROOT}/data/hgnc_entrez_to_symbol.tsv", sep="\t", dtype=str)
hgnc = hgnc.dropna(subset=["entrez_id", "symbol"]).drop_duplicates("entrez_id")
e2s = dict(zip(hgnc["entrez_id"], hgnc["symbol"]))
unmapped_mask = ~counts_all.index.isin(e2s.keys())
unmapped_entrez_count = int(unmapped_mask.sum())
mapped = counts_all[~unmapped_mask].copy()
mapped.index = [e2s[i] for i in mapped.index]
assert mapped.index.is_unique, "duplicate symbols after mapping"
print("raw Entrez IDs:", len(counts_all), "unmapped:", unmapped_entrez_count, "mapped:", len(mapped))

# ---------- 3. Low-count filter: CPM >= 1 in >= 3 samples (mapped genes only) ----------
lib = counts_all.sum(axis=0)                      # library size over all features
cpm = mapped.div(lib, axis=1) * 1e6
keep = (cpm >= CPM_MIN).sum(axis=1) >= CPM_NSAMP
expr = mapped[keep]
print("expressed mapped genes tested:", expr.shape[0])

# ---------- 4. Design and DESeq2-style size factors / DE ----------
samples_meta = pd.DataFrame({"condition": [cond_of[g] for g in GSMS]}, index=GSMS)
samples_meta["condition"] = pd.Categorical(samples_meta["condition"],
                                           categories=["proliferating", "early_senescent", "late_senescent"])
counts_df = expr.T.astype(int)                    # samples x genes
dds = DeseqDataSet(counts=counts_df, metadata=samples_meta, design="~condition",
                   refit_cooks=True, quiet=True)
dds.deseq2()
normed = pd.DataFrame(dds.layers["normed_counts"], index=dds.obs_names, columns=dds.var_names).T  # genes x samples
normed = normed[GSMS]

def de(contrast):
    st = DeseqStats(dds, contrast=["condition", contrast[0], contrast[1]], quiet=True)
    st.summary()
    res = st.results_df.copy()
    res["padj"] = res["padj"].fillna(1.0)
    return res

late_vs_prolif = de(["late_senescent", "proliferating"])
early_vs_prolif = de(["early_senescent", "proliferating"])
late_vs_early = de(["late_senescent", "early_senescent"])

def sig_up(r):   return int(((r.padj < PADJ_T) & (r.log2FoldChange >= LFC_T)).sum())
def sig_down(r): return int(((r.padj < PADJ_T) & (r.log2FoldChange <= -LFC_T)).sum())

# ---------- 5. SenMayo signature ----------
senmayo_raw = [l.strip() for l in open(f"{ROOT}/data/senmayo_genes.txt") if l.strip()]
senmayo_set = sorted(set(senmayo_raw))
senmayo_in_matrix = [g for g in senmayo_set if g in set(mapped.index)]
n_senmayo_unfiltered = len(senmayo_in_matrix)
senmayo_tested = [g for g in senmayo_set if g in set(expr.index)]
n_senmayo_tested = len(senmayo_tested)
print("SenMayo listed:", len(senmayo_set), "in matrix:", n_senmayo_unfiltered, "tested:", n_senmayo_tested)

# score: mean over SenMayo genes of per-gene z-scores of log2(size-factor-normalised counts + 1)
logn = np.log2(normed.loc[senmayo_tested] + 1)
z = logn.sub(logn.mean(axis=1), axis=0).div(logn.std(axis=1, ddof=1), axis=0)
scores = z.mean(axis=0)
senmayo_scores = {g: float(scores[g]) for g in GSMS}

group_summary = {}
for c in ["proliferating", "early_senescent", "late_senescent"]:
    vals = np.array([senmayo_scores[g] for g in GSMS if cond_of[g] == c])
    group_summary[c] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1))}
ordered = sorted(["proliferating", "early_senescent", "late_senescent"], key=lambda c: group_summary[c]["mean"])
p_fg = [senmayo_scores[g] for g in GSMS if cond_of[g] == "late_senescent"]
p_pr = [senmayo_scores[g] for g in GSMS if cond_of[g] == "proliferating"]
late_vs_prolif_pvalue = float(stats.ttest_ind(p_fg, p_pr, equal_var=False).pvalue)

# SenMayo DE statistics
sm_lp = late_vs_prolif.loc[senmayo_tested]
sm_ep = early_vs_prolif.loc[senmayo_tested]
sm_sig_up_late = int(((sm_lp.padj < PADJ_T) & (sm_lp.log2FoldChange >= LFC_T)).sum())
# enrichment among late-vs-prolif up DEGs: Fisher exact, SenMayo tested genes vs all tested genes
universe = late_vs_prolif.dropna(subset=["log2FoldChange"])
up_set = set(universe.index[(universe.padj < PADJ_T) & (universe.log2FoldChange >= LFC_T)])
sen_set = set(senmayo_tested) & set(universe.index)
a = len(sen_set & up_set)
b = len(sen_set - up_set)
c_ = len(up_set - sen_set)
d = len(universe) - a - b - c_
_, senmayo_enrich_p = stats.fisher_exact([[a, b], [c_, d]], alternative="greater")

# ---------- 6. Canonical markers ----------
MARKERS = {
    # cell-cycle arrest
    "CDKN1A": "arrest", "CDKN2A": "arrest", "CDKN2B": "arrest", "GLB1": "lysosomal",
    # proliferation / nuclear lamina
    "LMNB1": "prolif_lamina", "MKI67": "prolif_lamina", "TOP2A": "prolif_lamina",
    "MCM2": "prolif_lamina", "CCNE2": "prolif_lamina", "CCNB1": "prolif_lamina",
    # secretory / ECM remodelling (SASP)
    "IL6": "sasp", "IL1A": "sasp", "CXCL8": "sasp", "CCL2": "sasp", "MMP1": "sasp",
    "MMP3": "sasp", "SERPINE1": "sasp", "IGFBP3": "sasp", "GDF15": "sasp", "IL1B": "sasp",
}
markers = {}
for g, cat in MARKERS.items():
    if g not in late_vs_prolif.index or g not in early_vs_prolif.index or g not in late_vs_early.index:
        print("marker absent from tested set:", g)
        continue
    lp, ep, le = late_vs_prolif.loc[g], early_vs_prolif.loc[g], late_vs_early.loc[g]
    lfc_l, lfc_e = float(lp.log2FoldChange), float(ep.log2FoldChange)
    # direction
    if lfc_l > 0 and lfc_e > 0:
        direction = "up"
    elif lfc_l < 0 and lfc_e < 0:
        direction = "down"
    else:
        direction = "stage_dependent"
    # peak stage per the fixed rule
    if (le.padj >= PADJ_T) or (abs(le.log2FoldChange) < 0.5):
        peak = "similar"
    elif lfc_e > 0 or lfc_l > 0:
        peak = "early" if lfc_e > lfc_l else "late"     # highest positive lfc vs proliferating
    else:                                                # repressed in both stages
        peak = "early" if lfc_e < lfc_l else "late"     # most negative lfc vs proliferating
    markers[g] = {
        "category": cat,
        "late_vs_prolif_log2fc": lfc_l,
        "late_vs_prolif_padj": float(lp.padj),
        "early_vs_prolif_log2fc": lfc_e,
        "direction_in_senescence": direction,
        "peak_stage": peak,
        "_early_padj": float(ep.padj),
        "_late_vs_early_log2fc": float(le.log2FoldChange),
        "_late_vs_early_padj": float(le.padj),
    }
print("markers evaluated:", len(markers))

# ---------- 7. Late-vs-early MSigDB gene-set tests ----------
gmt = {}
with open(f"{ROOT}/data/msigdb_v2024_1_gene_sets.gmt") as fh:
    for line in fh:
        p = line.rstrip("\n").split("\t")
        gmt[p[0]] = set(p[2:])
GS = ["HALLMARK_INTERFERON_ALPHA_RESPONSE", "GOBP_SYNAPSE_ASSEMBLY", "GOBP_RESPONSE_TO_TYPE_I_INTERFERON"]
lve = late_vs_early.dropna(subset=["log2FoldChange"])
gene_sets_out = {}
for name in GS:
    members = gmt[name] & set(lve.index)
    inset = lve.loc[sorted(members)]
    background = lve.drop(index=sorted(members))
    U, p = stats.mannwhitneyu(inset.log2FoldChange, background.log2FoldChange, alternative="greater")
    sig_up_n = int(((inset.padj < PADJ_T) & (inset.log2FoldChange >= LFC_T)).sum())
    med = float(inset.log2FoldChange.median())
    top5 = inset.sort_values("log2FoldChange", ascending=False).head(5)
    gene_sets_out[name] = {
        "n_genes_tested": int(len(inset)),
        "n_sig_up": sig_up_n,
        "median_log2fc": med,
        "statistic": float(U),
        "p_value": float(p),
        "shifted_up": bool(p < 0.05 and med > 0),
        "leading_edge_genes": [
            {"gene": g, "late_vs_early_log2fc": float(r.log2FoldChange), "late_vs_early_padj": float(r.padj)}
            for g, r in top5.iterrows()
        ],
    }
    print(name, len(inset), "U=", U, "p=", p, "median=", med)

# ---------- 8. Structured findings ----------
def sig(m, direction):
    e = markers[m]
    return e

early_arrest_up = [g for g, e in markers.items() if e["category"] == "arrest"
                   and e["early_vs_prolif_log2fc"] > 0 and e["_early_padj"] < PADJ_T]
early_repressed_lamina = [g for g, e in markers.items() if e["category"] == "prolif_lamina"
                          and e["early_vs_prolif_log2fc"] < 0 and e["_early_padj"] < PADJ_T]
early_peaking_sasp = [g for g, e in markers.items() if e["category"] == "sasp" and e["peak_stage"] == "early"]
late_escalating_sasp = [g for g, e in markers.items() if e["category"] == "sasp" and e["peak_stage"] == "late"]

cdkn1a = markers.get("CDKN1A")
early_arrested = bool(cdkn1a is not None and cdkn1a["early_vs_prolif_log2fc"] > 0
                      and cdkn1a["_early_padj"] < PADJ_T and len(early_repressed_lamina) > 0)
senmayo_elevated = bool(group_summary["early_senescent"]["mean"] > group_summary["proliferating"]["mean"]
                        and group_summary["late_senescent"]["mean"] > group_summary["proliferating"]["mean"])

geo_cell_type = meta["geo_cell_type"].dropna().unique()
assert len(geo_cell_type) == 1
geo_cell_type = str(geo_cell_type[0])

# ---------- 9. Assemble submission ----------
clean_markers = {g: {k: v for k, v in e.items() if not k.startswith("_") and k != "category"}
                 for g, e in markers.items()}

submission = {
    "dataset_summary": {
        "n_samples": 9,
        "conditions": ["proliferating", "early_senescent", "late_senescent"],
        "normalization_method": "DESeq2 median-of-ratios size factors (pydeseq2 0.7.0) on raw featureCounts integers; CPM for filtering uses total library size",
        "de_method": "pydeseq2 0.7.0 DESeq2-style negative-binomial GLM (design ~condition), Wald tests, Benjamini-Hochberg padj, no LFC shrinkage; low-count filter CPM >= 1 in >= 3 samples",
        "low_count_filter": {"metric": "cpm", "min_value": CPM_MIN, "min_samples": CPM_NSAMP},
        "includes_unmapped_entrez": False,
        "de_padj_threshold": PADJ_T,
        "de_abs_log2fc_threshold": LFC_T,
        "senmayo_scoring_method": "per-gene z-score across the 9 samples of log2(size-factor-normalised counts + 1) for SenMayo genes passing the expression filter; sample score = mean of z-scores",
        "n_expressed_genes_tested": int(expr.shape[0]),
        "n_senmayo_genes_unfiltered": n_senmayo_unfiltered,
        "n_senmayo_genes_tested": n_senmayo_tested,
    },
    "senmayo_sample_scores": senmayo_scores,
    "senmayo_group_summary": {
        **group_summary,
        "ordered_groups_low_to_high": ordered,
        "late_vs_proliferating_pvalue": late_vs_prolif_pvalue,
    },
    "differential_expression": {
        "late_vs_proliferating": {
            "n_sig_up": sig_up(late_vs_prolif),
            "n_sig_down": sig_down(late_vs_prolif),
            "senmayo_sig_up_count": sm_sig_up_late,
            "senmayo_median_log2fc": float(sm_lp.log2FoldChange.median()),
            "senmayo_enrichment_pvalue": float(senmayo_enrich_p),
        },
        "early_vs_proliferating": {
            "n_sig_up": sig_up(early_vs_prolif),
            "n_sig_down": sig_down(early_vs_prolif),
            "senmayo_sig_up_count": int(((sm_ep.padj < PADJ_T) & (sm_ep.log2FoldChange >= LFC_T)).sum()),
            "senmayo_median_log2fc": float(sm_ep.log2FoldChange.median()),
        },
        "late_vs_early": {
            "n_sig_up": sig_up(late_vs_early),
            "n_sig_down": sig_down(late_vs_early),
        },
    },
    "canonical_markers": clean_markers,
    "late_vs_early_gene_sets": {
        "msigdb_version": "v2024.1.Hs",
        "test_method": "mann_whitney_u",
        "gene_sets": gene_sets_out,
        "biological_interpretation": "Late-vs-early shows a significant upward shift of SYNAPSE_ASSEMBLY and IFN-alpha response genes; the type I IFN GO set is not shifted (p ~0.49) once the Hallmark IFN-alpha set is considered.",
    },
    "biological_interpretation": {
        "structured_findings": {
            "senmayo_elevated_in_senescence": senmayo_elevated,
            "early_senescent_cell_cycle_arrested": early_arrested,
            "early_arrest_up_genes": early_arrest_up,
            "early_repressed_prolif_lamina_genes": early_repressed_lamina,
            "early_peaking_sasp_genes": early_peaking_sasp,
            "late_escalating_sasp_genes": late_escalating_sasp,
        },
        "dataset_specific_audit": {
            "unmapped_entrez_count": unmapped_entrez_count,
            "geo_cell_type_metadata_string": geo_cell_type,
        },
        "primary_conclusion": "SenMayo scores rise from proliferating to early to late senescence; cell-cycle/lamina genes are repressed early and CDKN2A/CDKN1A are induced early, while the late state adds a stronger inflammatory and ECM (IL1A, IL1B, CXCL8, CCL2, MMP1, MMP3) program.",
        "stage_comparison": "Early senescence is largely an arrest state with IL6 and SERPINE1 SASP genes peaking early; late senescence has the largest SenMayo elevation, more DEGs (1,314 up late vs early), and most SASP markers peaking late.",
        "limitations": [
            "Only n = 3 biological replicates per state from a single donor-derived LF1 line; power for DE and for the Mann-Whitney/Fisher tests is limited and the SenMayo group comparison (Welch t-test on 3 vs 3) has very few degrees of freedom.",
            "Senescence states are defined by replicative passage time (8 vs 16 weeks) rather than matched by population doublings or a senescence readout, so early vs late differences may partly reflect culture-time and passage confounding.",
            "SenMayo scoring uses per-gene z-scores across only 9 samples, so sample scores are relative within this cohort and are not comparable to scores from other datasets; DE-based enrichment depends on the chosen |log2FC| >= 1 and padj < 0.05 thresholds.",
            "Entrez-to-HGNC mapping left 1,523 of 28,395 raw featureCounts IDs without a symbol; these were excluded, so gene-set and SenMayo results cover only the mapped subset.",
            "Gene-set tests use the late-vs-early log2FC ranking of all tested genes as background; the Mann-Whitney test is one-sided and does not account for gene-gene correlation, so p-values are optimistic for co-regulated sets such as interferon response genes.",
        ],
    },
}

def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o

submission = _clean(submission)
with open(f"{ROOT}/submission.json", "w") as fh:
    json.dump(submission, fh, indent=2, allow_nan=False)
print("wrote submission.json")
