"""Step 2: SenMayo scoring, DE summaries, canonical markers, late-vs-early program; writes submission.json.
Run after analysis_step1.py. Run with: python -I analysis_step2.py
"""
import json
import numpy as np
import pandas as pd
from scipy import stats

PADJ = 0.05
LFC = 1.0
CONDS = ["proliferating", "early_senescent", "late_senescent"]

meta = pd.read_csv("data/sample_metadata.csv", dtype=str)
gsm_order = meta["gsm_id"].tolist()
geo_cell_type = meta["geo_cell_type"].unique()
assert len(geo_cell_type) == 1
geo_cell_type = geo_cell_type[0]
run = pd.read_csv("results/run_stats.csv", index_col=0)["value"]
unmapped = int(run["unmapped_entrez_count"])
n_tested = int(run["n_expressed_tested"])
n_sm_unf = int(run["n_senmayo_in_matrix"])
n_sm_tested = int(run["n_senmayo_tested"])

senmayo = [l.strip() for l in open("data/senmayo_genes.txt") if l.strip()]
sm_set = set(senmayo)

normed = pd.read_csv("results/normalized_counts.csv", index_col=0)[gsm_order]
DE = {n: pd.read_csv(f"results/de_{n}.csv", index_col=0)
      for n in ["late_vs_proliferating", "early_vs_proliferating", "late_vs_early"]}

# ---------- SenMayo score: per-gene z-score of log2(norm+1) across 9 samples, mean over tested SenMayo genes
sm_tested = [g for g in senmayo if g in normed.index]
assert len(sm_tested) == n_sm_tested
logx = np.log2(normed.loc[sm_tested] + 1.0)
z = logx.sub(logx.mean(axis=1), axis=0).div(logx.std(axis=1, ddof=1), axis=0)
score = z.mean(axis=0)
scores = {g: float(score[g]) for g in gsm_order}

grp = {c: [g for g, cc in zip(meta.gsm_id, meta.condition) if cc == c] for c in CONDS}
summ = {}
for c in CONDS:
    v = score[grp[c]].values
    summ[c] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1))}
ordered = sorted(CONDS, key=lambda c: summ[c]["mean"])
t_late = stats.ttest_ind(score[grp["late_senescent"]].values,
                         score[grp["proliferating"]].values, equal_var=False)
p_late_prolif = float(t_late.pvalue)

def sig_mask(df):
    return (df.padj < PADJ) & (df.log2FoldChange.abs() >= LFC)

# ---------- DE summaries
def de_block(name):
    d = DE[name]
    s = sig_mask(d)
    up = s & (d.log2FoldChange > 0)
    dn = s & (d.log2FoldChange < 0)
    sm_idx = [g for g in sm_tested if g in d.index]
    sm = d.loc[sm_idx]
    sm_sig_up = ((sm.padj < PADJ) & (sm.log2FoldChange >= LFC))
    return {
        "n_sig_up": int(up.sum()), "n_sig_down": int(dn.sum()),
        "senmayo_sig_up_count": int(sm_sig_up.sum()),
        "senmayo_median_log2fc": float(sm.log2FoldChange.median()),
        "_n_sm": len(sm_idx), "_up_set": set(d.index[up]),
    }

bl = de_block("late_vs_proliferating")
be = de_block("early_vs_proliferating")
bv = de_block("late_vs_early")

# Hypergeometric enrichment of SenMayo among significantly up genes (late vs prolif)
d = DE["late_vs_proliferating"].dropna(subset=["padj"])
universe = d.index
M = len(universe)
n_set = len([g for g in sm_tested if g in set(universe)])
N_up = len(bl["_up_set"] & set(universe))
k = len(bl["_up_set"] & sm_set & set(universe))
enr_p = float(stats.hypergeom.sf(k - 1, M, n_set, N_up))

late_block = {
    "n_sig_up": bl["n_sig_up"], "n_sig_down": bl["n_sig_down"],
    "senmayo_sig_up_count": bl["senmayo_sig_up_count"],
    "senmayo_median_log2fc": bl["senmayo_median_log2fc"],
    "senmayo_enrichment_pvalue": enr_p,
}
early_block = {k2: be[k2] for k2 in ["n_sig_up", "n_sig_down", "senmayo_sig_up_count", "senmayo_median_log2fc"]}
lve_block = {"n_sig_up": bv["n_sig_up"], "n_sig_down": bv["n_sig_down"]}

# ---------- Canonical markers
CANON = {
    # cell-cycle arrest / senescence-associated cell-cycle inhibitors
    "CDKN1A": "arrest", "CDKN2A": "arrest", "CDKN2B": "arrest", "GDF15": "arrest",
    # proliferation / nuclear lamina
    "LMNB1": "prolif_lamina", "MKI67": "prolif_lamina", "TOP2A": "prolif_lamina",
    "MCM2": "prolif_lamina", "CCNB1": "prolif_lamina",
    # secretory / ECM remodeling (SASP)
    "IL6": "sasp", "IL1A": "sasp", "IL1B": "sasp", "CXCL8": "sasp", "CXCL1": "sasp",
    "CCL2": "sasp", "MMP1": "sasp", "MMP3": "sasp", "SERPINE1": "sasp", "IGFBP3": "sasp",
}
rows = {}
for g in CANON:
    lp = DE["late_vs_proliferating"].loc[g]
    ep = DE["early_vs_proliferating"].loc[g]
    sig_l = lp.padj < PADJ
    sig_e = ep.padj < PADJ
    if sig_l and sig_e and np.sign(lp.log2FoldChange) == np.sign(ep.log2FoldChange):
        direction = "up" if lp.log2FoldChange > 0 else "down"
    else:
        direction = "stage_dependent"
    rows[g] = {
        "late_vs_prolif_log2fc": float(lp.log2FoldChange),
        "late_vs_prolif_padj": float(lp.padj),
        "early_vs_prolif_log2fc": float(ep.log2FoldChange),
        "direction_in_senescence": direction,
    }

# Structured biology groups (data-driven from the marker table)
def sig_up(g):
    return rows[g]["early_vs_prolif_log2fc"] > 0 and DE["early_vs_proliferating"].loc[g].padj < PADJ
def sig_dn(g):
    return rows[g]["early_vs_prolif_log2fc"] < 0 and DE["early_vs_proliferating"].loc[g].padj < PADJ
early_arrest_up = [g for g in CANON if CANON[g] == "arrest" and sig_up(g)]
early_repr = [g for g in CANON if CANON[g] == "prolif_lamina" and sig_dn(g)]
sasp = [g for g in CANON if CANON[g] == "sasp"]
early_peak = [g for g in sasp
              if sig_up(g) and rows[g]["early_vs_prolif_log2fc"] > rows[g]["late_vs_prolif_log2fc"]]
late_esc = [g for g in sasp
            if rows[g]["late_vs_prolif_log2fc"] > 0 and DE["late_vs_proliferating"].loc[g].padj < PADJ
            and rows[g]["late_vs_prolif_log2fc"] > rows[g]["early_vs_prolif_log2fc"]]

senmayo_elevated = bool(summ["late_senescent"]["mean"] > summ["proliferating"]["mean"]
                        and summ["early_senescent"]["mean"] > summ["proliferating"]["mean"])
early_arrested = bool(sig_up("CDKN1A") and len(early_repr) >= 3)

# ---------- Late-vs-early non-SenMayo, non-cell-cycle program (neuronal/synaptic/axon-guidance-like)
# Representative genes chosen from the top significant, expressed (baseMean>=50), non-SenMayo late-vs-early
# up genes after manual review of the ranked list (see README-style notes in final message).
REP = ["STMN2", "CADPS", "ADD2", "NCAM1", "DNER", "NTNG1", "SCN2B", "SYNDIG1", "UNC13A"]
dv = DE["late_vs_early"]
rep = []
for g in REP:
    assert g not in sm_set, g
    r = dv.loc[g]
    assert r.padj < PADJ and r.log2FoldChange > 0 and r.baseMean >= 50, g
    rep.append({
        "gene": g,
        "late_vs_early_log2fc": float(r.log2FoldChange),
        "late_vs_early_padj": float(r.padj),
        "early_vs_prolif_log2fc": float(DE["early_vs_proliferating"].loc[g].log2FoldChange),
    })

submission = {
    "dataset_summary": {
        "n_samples": 9,
        "conditions": CONDS,
        "normalization_method": "DESeq2 median-of-ratios size factors on raw featureCounts (DE); SenMayo scoring on size-factor-normalized counts as log2(x+1)",
        "de_method": "pydeseq2 0.7.0 (DESeq2 port): negative-binomial GLM, design ~condition, Wald test, Benjamini-Hochberg adjustment; unshrunken log2FoldChange; low-count filter CPM>=1 in >=3 samples",
        "low_count_filter": {"metric": "cpm", "min_value": 1.0, "min_samples": 3},
        "de_padj_threshold": PADJ,
        "de_abs_log2fc_threshold": LFC,
        "senmayo_scoring_method": "Per-gene z-score of log2(size-factor-normalized counts + 1) across the 9 samples, averaged across the SenMayo genes passing the expression filter",
        "n_expressed_genes_tested": n_tested,
        "n_senmayo_genes_unfiltered": n_sm_unf,
        "n_senmayo_genes_tested": n_sm_tested,
    },
    "senmayo_sample_scores": scores,
    "senmayo_group_summary": {
        "proliferating": summ["proliferating"],
        "early_senescent": summ["early_senescent"],
        "late_senescent": summ["late_senescent"],
        "ordered_groups_low_to_high": ordered,
        "late_vs_proliferating_pvalue": p_late_prolif,
    },
    "differential_expression": {
        "late_vs_proliferating": late_block,
        "early_vs_proliferating": early_block,
        "late_vs_early": lve_block,
    },
    "canonical_markers": rows,
    "late_vs_early_non_senmayo_program": {
        "dominant_program_name": "Neuronal/synaptic and axon-guidance-like gene program (non-SASP, non-cell-cycle)",
        "biological_interpretation": "Relative to early senescence, late (deep) senescent fibroblasts up-regulate a large set of neuron-like genes (synaptic vesicle/secretory machinery such as STMN2, CADPS, CADPS2, SCG2, UNC13A; cell-adhesion and axon-guidance molecules such as NCAM1, DNER, NTNG1, CHL1, CSMD1; ion-channel subunits such as SCN2B, SCN4B; and neurodevelopmental regulators). This program is not SenMayo-defined and is not driven by proliferation, indicating a late-stage cell-identity/state drift away from the early-senescent profile rather than the canonical SASP. Several of these genes show large changes from very low baselines in early senescence, so the program's magnitude should be treated cautiously.",
        "representative_genes": rep,
    },
    "biological_interpretation": {
        "structured_findings": {
            "senmayo_elevated_in_senescence": senmayo_elevated,
            "early_senescent_cell_cycle_arrested": early_arrested,
            "early_arrest_up_genes": early_arrest_up,
            "early_repressed_prolif_lamina_genes": early_repr,
            "early_peaking_sasp_genes": early_peak,
            "late_escalating_sasp_genes": late_esc,
        },
        "dataset_specific_audit": {
            "unmapped_entrez_count": unmapped,
            "geo_cell_type_metadata_string": geo_cell_type,
        },
        "primary_conclusion": "",
        "stage_comparison": "",
        "limitations": [],
    },
}

# Write interim JSON (narrative fields are filled in by the final step after reviewing numbers)
with open("results/submission_draft.json", "w") as f:
    json.dump(submission, f, indent=2, allow_nan=False)
print(json.dumps({k: submission[k] for k in ["dataset_summary", "senmayo_group_summary", "differential_expression"]}, indent=2))
print(json.dumps(submission["canonical_markers"], indent=1))
print(json.dumps(submission["biological_interpretation"]["structured_findings"], indent=1))
print(json.dumps(scores, indent=1))
