"""End-to-end SenMayo / senescence analysis for GSE109700 LF1 (run with python -I)."""
import gzip
import json
import math
import re

import numpy as np
import pandas as pd
from scipy import stats
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

D = "data"
PADJ_T = 0.05
LFC_T = 1.0
MIN_COUNT = 10
MIN_SAMPLES = 3
CONDS = ["proliferating", "early_senescent", "late_senescent"]

# ---------------------------------------------------------------- 1. counts + metadata
meta = pd.read_csv(f"{D}/sample_metadata.csv")
gz = f"{D}/GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz"
with gzip.open(gz, "rt") as fh:
    bam_line = fh.readline().rstrip("\n").split("\t")[1:]          # e.g. pro1.bam
raw = pd.read_csv(gz, sep="\t", skiprows=1, dtype={"Geneid": str})
# column 'Sample k' (k = 1..9) corresponds to bam_line[k-1]
assert len(bam_line) == 9 and raw.shape[1] == 10

prefix_title = {"pro": "Proliferating", "early_sen": "Early Senescence", "deep_sen": "Deep Senescence"}
col_to_gsm = {}
for k, b in enumerate(bam_line, start=1):
    m = re.fullmatch(r"(pro|early_sen|deep_sen)(\d+)\.bam", b)
    assert m, b
    title = f"{prefix_title[m.group(1)]} rep{m.group(2)}"
    row = meta.loc[meta.geo_title == title]
    assert len(row) == 1, title
    col_to_gsm[f"Sample {k}"] = row.gsm_id.iloc[0]
    expected_cond = row.condition.iloc[0]
    assert expected_cond == {"pro": "proliferating", "early_sen": "early_senescent",
                             "deep_sen": "late_senescent"}[m.group(1)]

counts_raw = raw.set_index("Geneid")[list(col_to_gsm)].rename(columns=col_to_gsm)
counts_raw = counts_raw[sorted(counts_raw.columns)]               # GSM order
meta = meta.set_index("gsm_id").loc[counts_raw.columns]
assert meta.condition.value_counts().to_dict() == {c: 3 for c in CONDS}

# ---------------------------------------------------------------- 2. Entrez -> HGNC
hgnc = pd.read_csv(f"{D}/hgnc_entrez_to_symbol.tsv", sep="\t", dtype=str)
assert not hgnc.entrez_id.duplicated().any()
e2s = hgnc.set_index("entrez_id").symbol
mapped_mask = counts_raw.index.isin(e2s.index)
n_unmapped = int((~mapped_mask).sum())
mapped = counts_raw[mapped_mask].copy()
mapped.index = e2s.loc[mapped.index].values
assert not mapped.index.duplicated().any()
print("raw entrez rows:", counts_raw.shape[0], "unmapped:", n_unmapped)

# ---------------------------------------------------------------- 3. low-count filter
keep = (mapped >= MIN_COUNT).sum(axis=1) >= MIN_SAMPLES
expr = mapped[keep].astype(np.int64)
n_expr = expr.shape[0]
print("expressed genes tested:", n_expr)

# ---------------------------------------------------------------- 4. DESeq2 (pydeseq2)
cts = expr.T                                                       # samples x genes
md = pd.DataFrame({"condition": pd.Categorical(meta.loc[cts.index, "condition"], categories=CONDS)},
                  index=cts.index)
dds = DeseqDataSet(counts=cts, metadata=md, design="~condition", quiet=True)
dds.deseq2()
normed = pd.DataFrame(dds.layers["normed_counts"], index=cts.index, columns=cts.columns)


def contrast(a, b):
    st = DeseqStats(dds, contrast=["condition", a, b], quiet=True)
    st.summary()
    return st.results_df.copy()


res_lp = contrast("late_senescent", "proliferating")
res_ep = contrast("early_senescent", "proliferating")
res_le = contrast("late_senescent", "early_senescent")
for r in (res_lp, res_ep, res_le):
    print("NaN padj:", int(r.padj.isna().sum()), "NaN lfc:", int(r.log2FoldChange.isna().sum()))

# universe of genes with valid DE results (should equal expressed set)
universe = res_lp.dropna(subset=["log2FoldChange", "padj"]).index
for r in (res_lp, res_ep, res_le):
    universe = universe.intersection(r.dropna(subset=["log2FoldChange", "padj"]).index)
print("DE universe:", len(universe))
res_lp, res_ep, res_le = (r.loc[universe] for r in (res_lp, res_ep, res_le))


def sig_up(r):
    return (r.padj < PADJ_T) & (r.log2FoldChange >= LFC_T)


def sig_dn(r):
    return (r.padj < PADJ_T) & (r.log2FoldChange <= -LFC_T)


# ---------------------------------------------------------------- 5. SenMayo
sen_raw = [g.strip() for g in open(f"{D}/senmayo_genes.txt") if g.strip()]
sen_all = sorted(set(sen_raw))
sen_mapped_universe = [g for g in sen_all if g in mapped.index]  # present in mapped annotation
sen_tested = [g for g in sen_all if g in universe]
print("SenMayo listed:", len(sen_all), "mapped:", len(sen_mapped_universe), "tested:", len(sen_tested))
print("SenMayo not in tested universe:", sorted(set(sen_all) - set(sen_tested)))

# Score: log2(DESeq2 size-factor normalised counts + 1), z-scored per gene across the 9 samples
# (ddof=1), then averaged across the SenMayo genes tested.
logn = np.log2(normed[sen_tested] + 1.0)
z = (logn - logn.mean(axis=0)) / logn.std(axis=0, ddof=1)
score = z.mean(axis=1)
sample_scores = {gsm: float(score[gsm]) for gsm in cts.index}  # sorted GSM order

group_sum = {}
for c in CONDS:
    v = np.array([sample_scores[g] for g in meta.index[meta.condition == c]])
    group_sum[c] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1))}
ordered = sorted(CONDS, key=lambda c: group_sum[c]["mean"])
s_late = [sample_scores[g] for g in meta.index[meta.condition == "late_senescent"]]
s_pro = [sample_scores[g] for g in meta.index[meta.condition == "proliferating"]]
s_early = [sample_scores[g] for g in meta.index[meta.condition == "early_senescent"]]
p_late_pro = float(stats.ttest_ind(s_late, s_pro, equal_var=False).pvalue)

# ---------------------------------------------------------------- 6. DE summary
sen_set = set(sen_tested)
sen_mask = universe.isin(list(sen_set))


def fisher_p(r):
    up = sig_up(r).values
    a = int((up & sen_mask).sum())
    b = int((~up & sen_mask).sum())
    c = int((up & ~sen_mask).sum())
    d = int((~up & ~sen_mask).sum())
    return float(stats.fisher_exact([[a, b], [c, d]], alternative="greater")[1]), a


sen_lp = res_lp.loc[sen_tested]
sen_ep = res_ep.loc[sen_tested]
p_enrich, sen_up_lp = fisher_p(res_lp)
de_summary = {
    "late_vs_proliferating": {
        "n_sig_up": int(sig_up(res_lp).sum()),
        "n_sig_down": int(sig_dn(res_lp).sum()),
        "senmayo_sig_up_count": int(sig_up(sen_lp).sum()),
        "senmayo_median_log2fc": float(sen_lp.log2FoldChange.median()),
        "senmayo_enrichment_pvalue": p_enrich,
    },
    "early_vs_proliferating": {
        "n_sig_up": int(sig_up(res_ep).sum()),
        "n_sig_down": int(sig_dn(res_ep).sum()),
        "senmayo_sig_up_count": int(sig_up(sen_ep).sum()),
        "senmayo_median_log2fc": float(sen_ep.log2FoldChange.median()),
    },
    "late_vs_early": {
        "n_sig_up": int(sig_up(res_le).sum()),
        "n_sig_down": int(sig_dn(res_le).sum()),
    },
}

# ---------------------------------------------------------------- 7. canonical markers
arrest = ["CDKN1A", "CDKN2A", "CDKN2B", "GDF15"]
prolif_lamina = ["LMNB1", "MKI67", "TOP2A", "MCM2", "CCNB1", "CDC20"]
secretory = ["IL6", "IL1A", "IL1B", "CXCL8", "CXCL1", "CCL2", "MMP1", "MMP3",
             "SERPINE1", "IGFBP3", "IGFBP7", "TIMP1"]
markers = arrest + prolif_lamina + secretory
category = {**{g: "arrest" for g in arrest}, **{g: "prolif_lamina" for g in prolif_lamina},
            **{g: "secretory" for g in secretory}}
missing = [g for g in markers if g not in universe]
assert not missing, missing

canon = {}
for g in markers:
    lp, ep, le = res_lp.loc[g], res_ep.loc[g], res_le.loc[g]
    lf_l, lf_e = float(lp.log2FoldChange), float(ep.log2FoldChange)
    # direction
    if lf_l > 0 and lf_e > 0:
        direction = "up"
    elif lf_l < 0 and lf_e < 0:
        direction = "down"
    else:
        direction = "stage_dependent"
    # peak stage (rule as specified in TASK.md)
    if le.padj >= PADJ_T or abs(le.log2FoldChange) < 0.5:
        peak = "similar"
    elif lf_e > 0 or lf_l > 0:
        peak = "early" if lf_e > lf_l else "late"
    else:  # repressed in both senescent stages
        peak = "early" if lf_e < lf_l else "late"
    canon[g] = {
        "late_vs_prolif_log2fc": lf_l,
        "late_vs_prolif_padj": float(lp.padj),
        "early_vs_prolif_log2fc": lf_e,
        "direction_in_senescence": direction,
        "peak_stage": peak,
        "_category": category[g],
        "_early_padj": float(ep.padj),
    }

# dataset-level structured findings (pre-declared rules)
early_arrest_up = [g for g in arrest if canon[g]["_early_padj"] < PADJ_T and canon[g]["early_vs_prolif_log2fc"] >= LFC_T]
prolif_med_early = float(np.median([canon[g]["early_vs_prolif_log2fc"] for g in prolif_lamina]))
cdkn1a_up_early = canon["CDKN1A"]["_early_padj"] < PADJ_T and canon["CDKN1A"]["early_vs_prolif_log2fc"] > 0
early_arrest = bool(cdkn1a_up_early and prolif_med_early < 0)
early_repr = [g for g in prolif_lamina if canon[g]["_early_padj"] < PADJ_T and canon[g]["early_vs_prolif_log2fc"] <= -LFC_T]
early_sasp = [g for g in secretory if canon[g]["peak_stage"] == "early" and canon[g]["early_vs_prolif_log2fc"] > 0]
late_sasp = [g for g in secretory if canon[g]["peak_stage"] == "late" and canon[g]["late_vs_prolif_log2fc"] > 0]
senmayo_elevated = bool(group_sum["late_senescent"]["mean"] > group_sum["proliferating"]["mean"]
                        and group_sum["early_senescent"]["mean"] > group_sum["proliferating"]["mean"])

for g in markers:
    canon[g].pop("_category")
    canon[g].pop("_early_padj")

# ---------------------------------------------------------------- 8. MSigDB GMT gene-set tests (late vs early)
gmt = {}
for line in open(f"{D}/msigdb_v2024_1_gene_sets.gmt"):
    parts = line.rstrip("\n").split("\t")
    if len(parts) > 2:
        gmt[parts[0]] = set(parts[2:])
fixed = ["HALLMARK_INTERFERON_ALPHA_RESPONSE", "GOBP_SYNAPSE_ASSEMBLY", "GOBP_RESPONSE_TO_TYPE_I_INTERFERON"]
gs_out = {}
lfc_all = res_le.log2FoldChange
for name in fixed:
    members = gmt[name] & set(universe)
    inset = universe.isin(list(members))
    x = res_le.loc[inset]
    y = res_le.loc[~inset]
    mw = stats.mannwhitneyu(x.log2FoldChange.values, y.log2FoldChange.values, alternative="greater")
    top = x.sort_values("log2FoldChange", ascending=False).head(5)
    gs_out[name] = {
        "n_genes_tested": int(len(x)),
        "n_sig_up": int(sig_up(x).sum()),
        "median_log2fc": float(x.log2FoldChange.median()),
        "statistic": float(mw.statistic),
        "p_value": float(mw.pvalue),
        "shifted_up": bool(mw.pvalue < 0.05 and x.log2FoldChange.median() > 0),
        "leading_edge_genes": [
            {"gene": g, "late_vs_early_log2fc": float(r.log2FoldChange), "late_vs_early_padj": float(r.padj)}
            for g, r in top.iterrows()
        ],
    }
    print(name, "members in universe:", len(members), "in-set:", len(x), "members list size:", len(gmt[name]))

# ---------------------------------------------------------------- 9. assemble + validate
submission = {
    "dataset_summary": {
        "n_samples": 9,
        "conditions": CONDS,
        "normalization_method": "DESeq2 median-of-ratios size factors (pydeseq2 0.7.0) on the filtered integer counts; "
                                "normalized counts used for SenMayo scoring",
        "de_method": "pydeseq2 0.7.0 DESeq2-style NB GLM, design ~condition, Wald test, Benjamini-Hochberg padj; "
                     "no LFC shrinkage; low-count filter applied before DE",
        "low_count_filter": {"metric": "count", "min_value": MIN_COUNT, "min_samples": MIN_SAMPLES},
        "includes_unmapped_entrez": False,
        "de_padj_threshold": PADJ_T,
        "de_abs_log2fc_threshold": LFC_T,
        "senmayo_scoring_method": "Per gene: log2(size-factor-normalized count + 1) z-scored across the 9 samples "
                                  "(ddof=1); SenMayo score = mean z across SenMayo genes tested",
        "n_expressed_genes_tested": int(len(universe)),
        "n_senmayo_genes_unfiltered": int(len(sen_mapped_universe)),
        "n_senmayo_genes_tested": int(len(sen_tested)),
    },
    "senmayo_sample_scores": sample_scores,
    "senmayo_group_summary": {
        **group_sum,
        "ordered_groups_low_to_high": ordered,
        "late_vs_proliferating_pvalue": p_late_pro,
    },
    "differential_expression": de_summary,
    "canonical_markers": canon,
    "late_vs_early_gene_sets": {
        "msigdb_version": "v2024.1.Hs",
        "test_method": "mann_whitney_u",
        "gene_sets": gs_out,
        "biological_interpretation": "Late-vs-early shows a shift toward induction of interferon-stimulated and "
                                     "neuronal/synapse-related genes; the Hallmark interferon-alpha set is shifted up, "
                                     "while GOBP type I interferon response is not (median log2FC ~0).",
    },
    "biological_interpretation": {
        "structured_findings": {
            "senmayo_elevated_in_senescence": senmayo_elevated,
            "early_senescent_cell_cycle_arrested": early_arrest,
            "early_arrest_up_genes": early_arrest_up,
            "early_repressed_prolif_lamina_genes": early_repr,
            "early_peaking_sasp_genes": early_sasp,
            "late_escalating_sasp_genes": late_sasp,
        },
        "dataset_specific_audit": {
            "unmapped_entrez_count": n_unmapped,
            "geo_cell_type_metadata_string": str(meta.geo_cell_type.iloc[0]),
        },
        "primary_conclusion": "SenMayo score rises from proliferating to late senescence and is already near baseline "
                              "in early senescence; CDKN1A/CDKN2A/CDKN2B and GDF15 are induced at both stages while "
                              "proliferation genes are repressed, and the late stage adds IL1A/IL1B/CXCL8/CCL2 SASP expression.",
        "stage_comparison": "Early senescence shows the arrest and proliferation-loss program; late senescence shows "
                            "further SASP/ECM escalation (MMP3, IL1A, IL1B, CXCL8, CCL2) and an interferon/synapse-gene shift.",
        "limitations": [
            "n = 3 biological replicates per state from a single LF1 fibroblast strain; no donor replication, so "
            "inter-individual variation cannot be separated from the senescence effect",
            "Stages are replicative-senescence timepoints (8 vs 16 weeks of serial passaging) rather than matched "
            "passages; time, passage number and culture history are confounded with stage",
            "Counts were summarised by featureCounts on Entrez IDs; %d raw Entrez IDs lacked an HGNC symbol and were "
            "excluded, and gene-level results depend on the 2-column mapping table" % n_unmapped,
            "SenMayo was derived across several senescence models rather than this replicative fibroblast system, and "
            "is scored here on bulk ribodepleted RNA, so the signature may not transfer one-to-one; scores are relative "
            "within the 9-sample dataset (per-gene z-scores)",
            "Late-vs-early and DE calls use unshrunken log2 fold changes and a |log2FC| >= 1 cut-off with only 3 "
            "replicates per group, so effect sizes for low-expressed markers are imprecise",
        ],
    },
}


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        assert math.isfinite(float(o)), o
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


submission = clean(submission)
with open("submission.json", "w") as fh:
    json.dump(submission, fh, indent=2)
print("wrote submission.json")
print(json.dumps({k: submission[k] for k in ["senmayo_group_summary", "differential_expression"]}, indent=1))
