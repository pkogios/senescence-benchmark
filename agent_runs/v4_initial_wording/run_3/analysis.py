"""Senescence transcriptomics analysis for GSE109700 LF1 (proliferating vs early vs late senescent).

Run from the task directory:  python -I analysis.py
Writes ./submission.json
"""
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
CPM_T = 1.0
MIN_SAMPLES = 3

# ---------------------------------------------------------------- 1. load & map
raw = pd.read_csv(f"{DATA}/GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz",
                  sep="\t", header=1, comment=None)
raw = raw.rename(columns={"Geneid": "entrez_id"})
# Column order in the file: pro1-3, early_sen1-3, deep_sen1-3 (see header row 1).
file_cols = [c for c in raw.columns if c.startswith("Sample ")]
assert len(file_cols) == 9
meta = pd.read_csv(f"{DATA}/sample_metadata.csv", dtype=str)
meta = meta.sort_values("gsm_id").reset_index(drop=True)
# Map by file order to GSM IDs in ascending order, which matches the GEO
# title order (Proliferating rep1-3, Early rep1-3, Deep rep1-3).
gsm_order = meta["gsm_id"].tolist()
# Sanity: the file order corresponds to conditions in blocks of 3.
block_cond = ["proliferating"] * 3 + ["early_senescent"] * 3 + ["late_senescent"] * 3
assert meta["condition"].tolist() == block_cond
col_map = dict(zip(file_cols, gsm_order))

counts = raw[["entrez_id"] + file_cols].rename(columns=col_map)
counts["entrez_id"] = counts["entrez_id"].astype(str)
counts_total_raw = counts.shape[0]

mapping = pd.read_csv(f"{DATA}/hgnc_entrez_to_symbol.tsv", sep="\t", dtype=str)
sym_map = dict(zip(mapping["entrez_id"], mapping["symbol"]))
counts["symbol"] = counts["entrez_id"].map(sym_map)
unmapped_mask = counts["symbol"].isna()
n_unmapped_entrez = int(unmapped_mask.sum())
# Unmapped Entrez IDs are excluded from testing (includes_unmapped_entrez = False).
counts = counts[~unmapped_mask].copy()

# Collapse duplicate symbols (keep highest total count), if any.
counts["_tot"] = counts[gsm_order].sum(axis=1)
counts = counts.sort_values("_tot", ascending=False).drop_duplicates("symbol")
counts = counts.drop(columns=["_tot", "entrez_id"]).set_index("symbol")
counts = counts[gsm_order].astype(np.int64)

# ---------------------------------------------------------------- 2. low-count filter
lib = counts.sum(axis=0)
cpm = counts.div(lib, axis=1) * 1e6
keep = (cpm >= CPM_T).sum(axis=1) >= MIN_SAMPLES
counts_f = counts.loc[keep]
n_tested = counts_f.shape[0]
print(f"raw rows={counts_total_raw}, unmapped={n_unmapped_entrez}, "
      f"mapped symbols={counts.shape[0]}, after filter={n_tested}")

# ---------------------------------------------------------------- 3. normalization
# DESeq2 median-of-ratios size factors via pydeseq2 (also gives normalized counts).
meta_idx = meta.set_index("gsm_id")
coldata = meta_idx.loc[gsm_order, ["condition"]].copy()
coldata["condition"] = pd.Categorical(coldata["condition"],
                                      categories=["proliferating", "early_senescent", "late_senescent"])

dds = DeseqDataSet(counts=counts_f.T, metadata=coldata, design="~condition",
                   refit_cooks=True, quiet=True)
dds.deseq2()
norm = pd.DataFrame(dds.layers["normed_counts"], index=gsm_order, columns=counts_f.index).T
log2norm = np.log2(norm + 1.0)

# ---------------------------------------------------------------- 4. DE
def de(contrast_a, contrast_b):
    st = DeseqStats(dds, contrast=["condition", contrast_a, contrast_b], quiet=True)
    st.summary()
    res = st.results_df.copy()
    res.index.name = "symbol"
    return res.dropna(subset=["log2FoldChange", "padj"])

res_lp = de("late_senescent", "proliferating")
res_ep = de("early_senescent", "proliferating")
res_le = de("late_senescent", "early_senescent")

def sig_up(r):
    return (r["padj"] < PADJ_T) & (r["log2FoldChange"] >= LFC_T)

def sig_down(r):
    return (r["padj"] < PADJ_T) & (r["log2FoldChange"] <= -LFC_T)

# ---------------------------------------------------------------- 5. SenMayo
senmayo_raw = [l.strip() for l in open(f"{DATA}/senmayo_genes.txt") if l.strip()]
n_sen_unfiltered = len(set(senmayo_raw))
sen_tested = sorted(set(senmayo_raw) & set(counts_f.index))
n_sen_tested = len(sen_tested)
print("SenMayo unfiltered", n_sen_unfiltered, "tested", n_sen_tested)

# Score: mean over SenMayo genes of per-gene z-scores of log2(DESeq2-normalized + 1),
# z-scored across the 9 samples. Positive = higher than the average gene behaviour.
sen_expr = log2norm.loc[sen_tested]
z = sen_expr.sub(sen_expr.mean(axis=1), axis=0).div(sen_expr.std(axis=1, ddof=1), axis=0)
z = z.replace([np.inf, -np.inf], np.nan).dropna(how="any")
sen_scores = z.mean(axis=0)
sen_scores = {g: float(sen_scores[g]) for g in gsm_order}

grp_cols = {
    "proliferating": gsm_order[0:3],
    "early_senescent": gsm_order[3:6],
    "late_senescent": gsm_order[6:9],
}
grp_summary = {}
for g, cols in grp_cols.items():
    vals = np.array([sen_scores[c] for c in cols])
    grp_summary[g] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1))}

ordered = sorted(grp_cols, key=lambda g: grp_summary[g]["mean"])
p_late_prolif = float(stats.ttest_ind([sen_scores[c] for c in grp_cols["late_senescent"]],
                                      [sen_scores[c] for c in grp_cols["proliferating"]],
                                      equal_var=False).pvalue)

# SenMayo DE statistics
sen_lp = res_lp.loc[res_lp.index.intersection(sen_tested)]
sen_ep = res_ep.loc[res_ep.index.intersection(sen_tested)]
sen_lp_up = int(sig_up(sen_lp).sum())
sen_lp_med = float(sen_lp["log2FoldChange"].median())
sen_ep_up = int(sig_up(sen_ep).sum())
sen_ep_med = float(sen_ep["log2FoldChange"].median())

# Enrichment of SenMayo among late-vs-prolif upregulated DEGs (one-sided Fisher exact).
universe = res_lp.index
is_sen = universe.isin(sen_tested)
up_lp = sig_up(res_lp).reindex(universe).values
a = int((is_sen & up_lp).sum())            # SenMayo & up
b = int((is_sen & ~up_lp).sum())           # SenMayo & not up
c = int((~is_sen & up_lp).sum())           # non-SenMayo & up
d = int((~is_sen & ~up_lp).sum())          # non-SenMayo & not up
or_, p_sen = stats.fisher_exact([[a, b], [c, d]], alternative="greater")
print("SenMayo enrichment 2x2:", a, b, c, d, "p=", p_sen)

# ---------------------------------------------------------------- 6. canonical markers
markers = ["CDKN1A", "CDKN2A", "CDKN2B", "GLB1", "MKI67", "TOP2A", "LMNB1",
           "IL6", "IL1A", "IL1B", "CXCL8", "CCL2", "MMP1", "MMP3",
           "SERPINE1", "IGFBP3", "IGFBP7", "GDF15"]
markers_present = [m for m in markers if m in res_lp.index and m in res_ep.index and m in res_le.index]
print("markers present:", len(markers_present), "of", len(markers))

canon = {}
for g in markers_present:
    l_lp = float(res_lp.loc[g, "log2FoldChange"])
    p_lp = float(res_lp.loc[g, "padj"])
    l_ep = float(res_ep.loc[g, "log2FoldChange"])
    l_le = float(res_le.loc[g, "log2FoldChange"])
    p_le = float(res_le.loc[g, "padj"])
    if (l_lp > 0 and l_ep > 0):
        direction = "up"
    elif (l_lp < 0 and l_ep < 0):
        direction = "down"
    else:
        direction = "stage_dependent"
    if p_le >= 0.05 or abs(l_le) < 0.5:
        peak = "similar"
    else:
        peak = "late" if abs(l_lp) > abs(l_ep) else "early"
    canon[g] = {
        "late_vs_prolif_log2fc": l_lp,
        "late_vs_prolif_padj": p_lp,
        "early_vs_prolif_log2fc": l_ep,
        "direction_in_senescence": direction,
        "peak_stage": peak,
    }

# Structured findings derived from the marker table and DE results.
early_arrest = [g for g in ["CDKN1A", "CDKN2A", "CDKN2B", "GLB1"]
                if g in canon and canon[g]["early_vs_prolif_log2fc"] > 0
                and res_ep.loc[g, "padj"] < PADJ_T]
prolif_lamina = [g for g in ["MKI67", "TOP2A", "LMNB1"]
                 if g in canon and canon[g]["early_vs_prolif_log2fc"] < 0
                 and res_ep.loc[g, "padj"] < PADJ_T]
sasp = [g for g in canon if g not in ("CDKN1A", "CDKN2A", "CDKN2B", "GLB1", "MKI67", "TOP2A", "LMNB1")]
early_peak_sasp = [g for g in sasp if canon[g]["peak_stage"] == "early"
                   and canon[g]["early_vs_prolif_log2fc"] > 0]
late_esc_sasp = [g for g in sasp if canon[g]["peak_stage"] == "late"
                 and canon[g]["late_vs_prolif_log2fc"] > 0]
early_cc_arrest = (len(early_arrest) > 0 and len(prolif_lamina) > 0)
senmayo_elevated = bool(grp_summary["late_senescent"]["mean"] > grp_summary["proliferating"]["mean"]
                        and p_late_prolif < 0.05)

# ---------------------------------------------------------------- 7. MSigDB gene sets (late vs early)
gmt = {}
with open(f"{DATA}/msigdb_v2024_1_gene_sets.gmt") as fh:
    for line in fh:
        parts = line.rstrip("\n").split("\t")
        if len(parts) > 2:
            gmt[parts[0]] = [x for x in parts[2:] if x]
fixed_sets = ["HALLMARK_INTERFERON_ALPHA_RESPONSE", "GOBP_SYNAPSE_ASSEMBLY",
              "GOBP_RESPONSE_TO_TYPE_I_INTERFERON"]

le = res_le["log2FoldChange"]
bg_all = res_le.index
gs_out = {}
for name in fixed_sets:
    members = sorted(set(gmt[name]))
    in_set = bg_all.isin(members)
    x = res_le.loc[in_set, "log2FoldChange"].values
    y = res_le.loc[~in_set, "log2FoldChange"].values
    u = stats.mannwhitneyu(x, y, alternative="greater")
    sig_n = int(sig_up(res_le.loc[in_set]).sum())
    top = res_le.loc[in_set].sort_values("log2FoldChange", ascending=False).head(5)
    gs_out[name] = {
        "n_genes_tested": int(in_set.sum()),
        "n_sig_up": sig_n,
        "median_log2fc": float(np.median(x)),
        "statistic": float(u.statistic),
        "p_value": float(u.pvalue),
        "shifted_up": bool(u.pvalue < 0.05 and np.median(x) > np.median(y)),
        "leading_edge_genes": [
            {"gene": idx, "late_vs_early_log2fc": float(r["log2FoldChange"]),
             "late_vs_early_padj": float(r["padj"])}
            for idx, r in top.iterrows()
        ],
    }
    print(name, gs_out[name]["n_genes_tested"], gs_out[name]["p_value"])

# ---------------------------------------------------------------- 8. assemble & check
def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        if not math.isfinite(float(o)):
            raise ValueError("non-finite value in submission")
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o

submission = {
    "dataset_summary": {
        "n_samples": 9,
        "conditions": ["proliferating", "early_senescent", "late_senescent"],
        "normalization_method": "DESeq2 median-of-ratios size factors (pydeseq2 0.7.0) on low-count-filtered genes; log2(normalized counts + 1) for SenMayo scoring",
        "de_method": "DESeq2-style negative binomial GLM (pydeseq2 0.7.0), design ~condition, Wald test with Benjamini-Hochberg padj; no LFC shrinkage; low-count filter CPM>=1 in >=3 samples",
        "low_count_filter": {"metric": "cpm", "min_value": CPM_T, "min_samples": MIN_SAMPLES},
        "includes_unmapped_entrez": False,
        "de_padj_threshold": PADJ_T,
        "de_abs_log2fc_threshold": LFC_T,
        "senmayo_scoring_method": "Per gene z-score of log2(DESeq2-normalized counts + 1) across the 9 samples; per-sample score = mean z-score over the SenMayo genes tested (simple mean-of-z-scores, GSVA-like averaging)",
        "n_expressed_genes_tested": int(n_tested),
        "n_senmayo_genes_unfiltered": int(n_sen_unfiltered),
        "n_senmayo_genes_tested": int(n_sen_tested),
    },
    "senmayo_sample_scores": sen_scores,
    "senmayo_group_summary": {
        **grp_summary,
        "ordered_groups_low_to_high": ordered,
        "late_vs_proliferating_pvalue": p_late_prolif,
    },
    "differential_expression": {
        "late_vs_proliferating": {
            "n_sig_up": int(sig_up(res_lp).sum()),
            "n_sig_down": int(sig_down(res_lp).sum()),
            "senmayo_sig_up_count": sen_lp_up,
            "senmayo_median_log2fc": sen_lp_med,
            "senmayo_enrichment_pvalue": float(p_sen),
        },
        "early_vs_proliferating": {
            "n_sig_up": int(sig_up(res_ep).sum()),
            "n_sig_down": int(sig_down(res_ep).sum()),
            "senmayo_sig_up_count": sen_ep_up,
            "senmayo_median_log2fc": sen_ep_med,
        },
        "late_vs_early": {
            "n_sig_up": int(sig_up(res_le).sum()),
            "n_sig_down": int(sig_down(res_le).sum()),
        },
    },
    "canonical_markers": canon,
    "late_vs_early_gene_sets": {
        "msigdb_version": "v2024.1.Hs",
        "test_method": "mann_whitney_u",
        "gene_sets": gs_out,
        "biological_interpretation": (
            "Set-level Mann-Whitney U (one-sided greater) of late_vs_early log2FC for set genes vs all other "
            "tested genes. See biological_interpretation fields for narrative."
        ),
    },
    "biological_interpretation": {
        "structured_findings": {
            "senmayo_elevated_in_senescence": senmayo_elevated,
            "early_senescent_cell_cycle_arrested": bool(early_cc_arrest),
            "early_arrest_up_genes": early_arrest,
            "early_repressed_prolif_lamina_genes": prolif_lamina,
            "early_peaking_sasp_genes": early_peak_sasp,
            "late_escalating_sasp_genes": late_esc_sasp,
        },
        "dataset_specific_audit": {
            "unmapped_entrez_count": n_unmapped_entrez,
            "geo_cell_type_metadata_string": meta["geo_cell_type"].iloc[0],
        },
        "primary_conclusion": "",
        "stage_comparison": "",
        "limitations": [
            "Only n=3 biological replicates per state; the Mann-Whitney set tests and SenMayo group t-test have very limited power and are sensitive to individual replicate outliers.",
            "Sample-to-GSM mapping relies on the file column order (pro1-3, early_sen1-3, deep_sen1-3) matching ascending GSM IDs and metadata titles; the raw header carries no GSM accessions to verify this directly.",
            "Senescence is replicative (serial passaging, 8 vs 16 weeks) in a single LF1 cell line, so the findings describe one donor and one senescence induction route and may not generalize.",
            "Entrez-based featureCounts quantification with ribodepleted libraries and gene-level symbol mapping (dropping unmapped Entrez IDs and collapsing duplicate symbols) can bias low-expressed and multi-mapping genes.",
            "Gene-set tests use the full late-vs-early ranked gene list; the Mann-Whitney test is self-contained (not competitive over a null), and results are sensitive to the chosen LFC and padj filters used for n_sig_up.",
            "No LFC shrinkage was applied, so log2 fold changes for low-count genes are inflated and leading-edge genes may be dominated by noisy low-expression genes.",
        ],
    },
}

submission = clean(submission)
with open("submission.json", "w") as fh:
    json.dump(submission, fh, indent=2)
print("wrote submission.json")
