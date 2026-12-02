"""Automated structured grader for the cellular senescence AI-biologist benchmark (v4).

All scored rubric items (100 points total) verify numeric values and structured fields
against frozen reference matrices calibrated to the submission's declared filter and cutoffs.
Free-text narrative fields are NOT scored or gated.
"""

from __future__ import annotations

import json
import math
import re
import sys
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REF_JSON_PATH = PROJECT_ROOT / "reference" / "expert_answer.json"
FROZEN_DIR = PROJECT_ROOT / "reference" / "frozen"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
TASK_DATA_DIR = PROJECT_ROOT / "task" / "data"

SAMPLES = [
    "GSM2948602",
    "GSM2948603",
    "GSM2948604",
    "GSM2948605",
    "GSM2948606",
    "GSM2948607",
    "GSM2948608",
    "GSM2948609",
    "GSM2948610",
]
PROLIF_SAMPLES = ["GSM2948602", "GSM2948603", "GSM2948604"]
EARLY_SAMPLES = ["GSM2948605", "GSM2948606", "GSM2948607"]
LATE_SAMPLES = ["GSM2948608", "GSM2948609", "GSM2948610"]
CONDITIONS = ["proliferating", "early_senescent", "late_senescent"]

TARGET_MSIGDB_SETS = [
    "HALLMARK_INTERFERON_ALPHA_RESPONSE",
    "GOBP_SYNAPSE_ASSEMBLY",
    "GOBP_RESPONSE_TO_TYPE_I_INTERFERON",
]

ARREST_UP_POOL = {
    "CDKN1A", "CDKN2A", "CDKN2B", "CDKN1B", "CDKN2D",
    "TP53", "RB1", "GADD45A", "BTG1", "BTG2",
}
PROLIF_LAMINA_DOWN_POOL = {
    "LMNB1", "LMNB2", "MKI67", "PCNA", "TOP2A", "CCNB1", "CDK1",
    "E2F1", "FOXM1", "HMGB1", "HMGB2", "MCM2", "CCNA2", "PLK1",
    "BUB1", "AURKA", "AURKB", "CENPF", "RRM2",
}
LYSOSOMAL_MARKERS = {"GLB1", "FUCA1", "CTSB"}
ARREST_PROLIF_POOL = ARREST_UP_POOL | PROLIF_LAMINA_DOWN_POOL

EXTRA_SASP_ECM_POOL = {
    "TIMP1", "TIMP2", "CCN2", "COL1A1", "MMP14", "CXCL1", "CXCL2",
    "IL1A", "IL1B", "MMP3", "MMP1", "MMP10", "IL6", "CXCL8", "CCL2",
    "GDF15", "SERPINE1", "IGFBP3", "IGFBP7", "PLAT", "PLAU", "TNFRSF10C",
    "CSF2", "CCL20", "VEGFA", "TGFB1", "ICAM1", "SPP1",
}


def _load_gmt(path: Path) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.split("\t") if p.strip()]
        if len(parts) >= 3:
            out[parts[0]] = set(parts[2:])
    return out


@lru_cache(maxsize=1)
def _load_reference_data() -> dict[str, Any]:
    ref_json = json.loads(REF_JSON_PATH.read_text(encoding="utf-8"))

    counts_path = FROZEN_DIR / "counts_symbol.csv.gz"
    if not counts_path.exists():
        counts_path = PROC_DIR / "counts_symbol.csv"
    counts_symbol = pd.read_csv(counts_path, index_col=0)

    unmapped_path = FROZEN_DIR / "unmapped_entrez_counts.csv.gz"
    if not unmapped_path.exists():
        unmapped_path = PROC_DIR / "counts_unmapped_entrez.csv"
    unmapped_counts = pd.read_csv(unmapped_path, index_col=0) if unmapped_path.exists() else None

    sm_path = FROZEN_DIR / "senmayo_genes.txt"
    if not sm_path.exists():
        sm_path = PROC_DIR / "senmayo_genes.txt"
    senmayo = [line.strip() for line in sm_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    gmt_path = FROZEN_DIR / "msigdb_v2024_1_gene_sets.gmt"
    if not gmt_path.exists():
        gmt_path = TASK_DATA_DIR / "msigdb_v2024_1_gene_sets.gmt"
    msigdb_sets = _load_gmt(gmt_path)

    sample_rank = {row["gsm_id"]: float(row["senmayo_rank_pct"]) for row in ref_json["senmayo_sample_scores"]}
    return {
        "ref_json": ref_json,
        "counts_symbol": counts_symbol,
        "unmapped_counts": unmapped_counts,
        "senmayo_list": senmayo,
        "senmayo_set": set(senmayo),
        "msigdb_sets": msigdb_sets,
        "sample_rank": sample_rank,
    }


def _load_frozen_de(prefix: str) -> dict[str, pd.DataFrame]:
    out = {}
    for cname in ("late_vs_proliferating", "early_vs_proliferating", "late_vs_early"):
        gz_path = FROZEN_DIR / f"deseq2_{prefix}_{cname}.csv.gz"
        if gz_path.exists():
            out[cname] = pd.read_csv(gz_path, index_col=0)
        elif prefix == "count10_s3" and (PROC_DIR / f"deseq2_{cname}.csv").exists():
            out[cname] = pd.read_csv(PROC_DIR / f"deseq2_{cname}.csv", index_col=0)
        else:
            return {}
    return out


@lru_cache(maxsize=6)
def _get_de_for_filter(metric: str, min_value: float, min_samples: int) -> dict[str, pd.DataFrame]:
    """Return DE tables calibrated to the submission's declared low-count filter."""
    if metric == "count" and abs(min_value - 10.0) < 1e-6 and min_samples == 3:
        frozen = _load_frozen_de("count10_s3")
        if frozen:
            return frozen
    if metric == "cpm" and abs(min_value - 1.0) < 1e-6 and min_samples == 3:
        frozen = _load_frozen_de("cpm1_s3")
        if frozen:
            return frozen

    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    counts = _load_reference_data()["counts_symbol"]
    if metric == "cpm":
        cpm = counts.div(counts.sum(axis=0), axis=1) * 1e6
        keep = (cpm >= min_value).sum(axis=1) >= min_samples
    elif metric == "count":
        keep = (counts >= min_value).sum(axis=1) >= min_samples
    else:
        keep = pd.Series(True, index=counts.index)

    counts_filt = counts.loc[keep].astype(int)
    conds = ["proliferating"] * 3 + ["early_senescent"] * 3 + ["late_senescent"] * 3
    meta = pd.DataFrame(
        {"condition": pd.Categorical(conds, categories=CONDITIONS, ordered=True)},
        index=SAMPLES,
    )

    def fit_one(dds_obj: DeseqDataSet, contrast: list[str], coeff: str) -> pd.DataFrame:
        ds = DeseqStats(dds_obj, contrast=contrast, quiet=True)
        ds.summary()
        mle = ds.results_df.copy()
        ds.lfc_shrink(coeff=coeff, adapt=True)
        shrunk = ds.results_df.copy()
        return pd.DataFrame(
            {
                "baseMean": mle["baseMean"],
                "log2FoldChange": shrunk["log2FoldChange"],
                "log2FoldChange_mle": mle["log2FoldChange"],
                "padj": mle["padj"],
            },
            index=mle.index,
        )

    dds = DeseqDataSet(counts=counts_filt.T, metadata=meta, design="~ condition", refit_cooks=True, quiet=True)
    dds.deseq2()
    res = {
        "late_vs_proliferating": fit_one(dds, ["condition", "late_senescent", "proliferating"], "condition[T.late_senescent]"),
        "early_vs_proliferating": fit_one(dds, ["condition", "early_senescent", "proliferating"], "condition[T.early_senescent]"),
    }
    meta_e = pd.DataFrame(
        {"condition": pd.Categorical(conds, categories=["early_senescent", "proliferating", "late_senescent"], ordered=True)},
        index=SAMPLES,
    )
    dds_e = DeseqDataSet(counts=counts_filt.T, metadata=meta_e, design="~ condition", refit_cooks=True, quiet=True)
    dds_e.deseq2()
    res["late_vs_early"] = fit_one(dds_e, ["condition", "late_senescent", "early_senescent"], "condition[T.late_senescent]")
    return res


def _is_finite_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _check_keywords(text: str, patterns: list[str]) -> bool:
    low = text.lower()
    return any(re.search(p, low) for p in patterns)


def _parse_low_count_filter(ds: dict[str, Any]) -> tuple[str, float, int, bool]:
    """Parse structured low_count_filter, falling back to de_method regex if omitted."""
    lcf = ds.get("low_count_filter")
    if isinstance(lcf, dict):
        metric = str(lcf.get("metric", "")).strip().lower()
        min_val = lcf.get("min_value")
        min_samp = lcf.get("min_samples")
        if metric in ("count", "cpm", "none") and _is_finite_number(min_val) and _is_finite_number(min_samp):
            mv = float(min_val)
            ms = int(round(float(min_samp)))
            if mv >= 0.0 and 1 <= ms <= 9:
                return metric, mv, ms, True

    de_meth = str(ds.get("de_method", "")).lower()
    m_cpm = re.search(r"cpm\s*(?:>=|>|≥)\s*([0-9]+(?:\.[0-9]+)?)", de_meth)
    m_samp = re.search(r"(?:>=|at least|in)\s*([1-9])\s*samples?", de_meth)
    min_s = int(m_samp.group(1)) if m_samp else 3
    if m_cpm:
        return "cpm", float(m_cpm.group(1)), min_s, False
    m_cnt = re.search(r"(?:count|counts)\s*(?:>=|>|≥)\s*([0-9]+(?:\.[0-9]+)?)", de_meth)
    if m_cnt:
        return "count", float(m_cnt.group(1)), min_s, False
    return "count", 10.0, 3, False


def _compute_filter_counts(metric: str, min_value: float, min_samples: int) -> tuple[int, int, int, int]:
    """Recompute expressed counts (mapped, with unmapped Entrez, mapped w/ raw-total CPM, SenMayo)."""
    ref = _load_reference_data()
    counts: pd.DataFrame = ref["counts_symbol"]
    unmapped: pd.DataFrame | None = ref["unmapped_counts"]
    senmayo_set: set[str] = ref["senmayo_set"]

    if metric == "cpm":
        cpm_sym = counts.div(counts.sum(axis=0), axis=1) * 1e6
        keep_sym = (cpm_sym >= min_value).sum(axis=1) >= min_samples
        if unmapped is not None:
            raw_tot = counts.sum(axis=0) + unmapped.sum(axis=0)
            cpm_sym_raw = counts.div(raw_tot, axis=1) * 1e6
            keep_sym_raw = (cpm_sym_raw >= min_value).sum(axis=1) >= min_samples
            cpm_unmap = unmapped.div(raw_tot, axis=1) * 1e6
            keep_unmap = (cpm_unmap >= min_value).sum(axis=1) >= min_samples
            exp_sym_raw = int(keep_sym_raw.sum())
            exp_with_unmap = exp_sym_raw + int(keep_unmap.sum())
        else:
            exp_sym_raw = int(keep_sym.sum())
            exp_with_unmap = exp_sym_raw
    elif metric == "count":
        keep_sym = (counts >= min_value).sum(axis=1) >= min_samples
        exp_sym_raw = int(keep_sym.sum())
        if unmapped is not None:
            keep_unmap = (unmapped >= min_value).sum(axis=1) >= min_samples
            exp_with_unmap = exp_sym_raw + int(keep_unmap.sum())
        else:
            exp_with_unmap = exp_sym_raw
    else:
        keep_sym = pd.Series(True, index=counts.index)
        exp_sym_raw = int(keep_sym.sum())
        exp_with_unmap = exp_sym_raw + (len(unmapped) if unmapped is not None else 0)

    kept_genes = counts.index[keep_sym]
    return int(keep_sym.sum()), exp_with_unmap, exp_sym_raw, int(sum(g in senmayo_set for g in kept_genes))


def _exact_two_group_perm_p(a: list[float], b: list[float]) -> float:
    combined = a + b
    na, nb = len(a), len(b)
    obs = abs(sum(a) / na - sum(b) / nb)
    total_sum = sum(combined)
    ge = 0
    total = 0
    for idx in combinations(range(len(combined)), na):
        total += 1
        sum_a = sum(combined[i] for i in idx)
        diff = abs(sum_a / na - (total_sum - sum_a) / nb)
        if diff >= obs - 1e-12:
            ge += 1
    return ge / total


def _expected_de_window(
    df: pd.DataFrame, senmayo_set: set[str], padj_thresh: float, lfc_thresh: float, exp_n_sm: int
) -> dict[str, Any]:
    """Compute filter-calibrated reference DE ranges under both shrunk and MLE log2FC."""
    valid = df.dropna(subset=["padj", "log2FoldChange", "log2FoldChange_mle"])
    counts_up: list[int] = []
    counts_dn: list[int] = []
    sm_ups: list[int] = []
    sm_meds: list[float] = []
    sm_df = valid.loc[valid.index.isin(senmayo_set)]
    for col in ("log2FoldChange", "log2FoldChange_mle"):
        up = int(((valid["padj"] < padj_thresh) & (valid[col] >= lfc_thresh)).sum())
        dn = int(((valid["padj"] < padj_thresh) & (valid[col] <= -lfc_thresh)).sum())
        sm_up = int(((sm_df["padj"] < padj_thresh) & (sm_df[col] >= lfc_thresh)).sum())
        counts_up.append(up)
        counts_dn.append(dn)
        sm_ups.append(sm_up)
        sm_meds.append(float(sm_df[col].median()))

    return {
        "up_lo": max(1, int(min(counts_up) * 0.85) - 20),
        "up_hi": int(max(counts_up) * 1.15) + 20,
        "dn_lo": max(1, int(min(counts_dn) * 0.85) - 20),
        "dn_hi": int(max(counts_dn) * 1.15) + 20,
        "sm_up_lo": max(1, int(min(sm_ups) * 0.80) - 2),
        "sm_up_hi": min(max(1, exp_n_sm), int(max(sm_ups) * 1.20) + 2),
        "sm_med_lo": min(sm_meds) - 0.35,
        "sm_med_hi": max(sm_meds) + 0.35,
    }


def _valid_peak_stages(ref_e: float, ref_l: float, ref_le: float, ref_le_padj: float) -> set[str]:
    """Return the signed peak_stage label matching TASK.md's exact rule and 0.5 threshold."""
    if ref_le_padj >= 0.05 or abs(ref_le) < 0.5:
        return {"similar"}
    if ref_e < 0 and ref_l < 0:
        # Repressed in both stages: deepest repression (most negative log2FC vs proliferating)
        return {"early"} if ref_le >= 0.5 else {"late"}
    # Induced in at least one senescent stage (including sign-flipping markers):
    # peak_stage is the stage with the highest positive log2FC vs proliferating.
    if ref_l > 0 and ref_e <= 0:
        return {"late"}
    if ref_e > 0 and ref_l <= 0:
        return {"early"}
    return {"late"} if ref_le >= 0.5 else {"early"}


def _detect_prose_diagnostics(prim_text: str, comp_text: str, prog_text: str, means: dict[str, float]) -> list[str]:
    """Non-scoring diagnostics on optional free-text fields (never affects score or pass/fail)."""
    issues: list[str] = []
    combined = f"{prim_text.lower()} {comp_text.lower()} {prog_text.lower()}"
    if re.search(r"senmayo\b[^.;]{0,55}\b(?:is|are)\s+not\s+(?:meaningfully\s+|significantly\s+)?(?:elevated|increased|upregulated|enriched|higher)", combined):
        issues.append("Prose denies SenMayo elevation")
    if re.search(r"early(?:\s+senescent|\s+cells|\s+stage)?\b[^.;]{0,60}\b(?:not\s+(?:yet\s+)?arrest|still\s+proliferating|keep\s+dividing)", combined):
        issues.append("Prose denies early cell-cycle arrest")
    if _check_keywords(combined, [r"\bsting\b[^.;]{0,30}\boff\b", r"\bcgas\b[^.;]{0,30}\boff\b"]):
        issues.append("Prose denies cGAS/STING activation")
    if "early_senescent" in means and means["early_senescent"] > 0:
        m_early_neg = re.search(r"\bearly(?:_senescent)?[^.;]{0,25}(-[0-9]+\.[0-9]+)", prim_text.lower())
        if m_early_neg:
            issues.append(f"primary_conclusion cites negative early value '{m_early_neg.group(1)}'")
    return issues


def grade_submission(sub: dict[str, Any]) -> dict[str, Any]:
    """Grade a parsed submission dictionary on a 0-100 structured, data-verified rubric."""
    ref = _load_reference_data()
    senmayo_set: set[str] = ref["senmayo_set"]
    msigdb_sets: dict[str, set[str]] = ref["msigdb_sets"]
    ref_rank: dict[str, float] = ref["sample_rank"]

    breakdown: dict[str, dict[str, Any]] = {}
    failures: list[str] = []

    # ------------------------------------------------------------------
    # 1. Schema, Filter Consistency & Methods (15 pts)
    # ------------------------------------------------------------------
    s1_pts = 0.0
    required_top = [
        "dataset_summary",
        "senmayo_sample_scores",
        "senmayo_group_summary",
        "differential_expression",
        "canonical_markers",
        "late_vs_early_gene_sets",
        "biological_interpretation",
    ]
    missing_top = [k for k in required_top if k not in sub]
    samp_scores = sub.get("senmayo_sample_scores", {})
    valid_samples = (
        isinstance(samp_scores, dict)
        and all(s in samp_scores and _is_finite_number(samp_scores[s]) for s in SAMPLES)
    )
    if not missing_top and valid_samples:
        s1_pts += 3.0
    else:
        failures.append(f"Schema incomplete: missing_top={missing_top}, valid_samples={valid_samples}")

    ds = sub.get("dataset_summary", {}) if isinstance(sub.get("dataset_summary"), dict) else {}
    de_meth = str(ds.get("de_method", ""))
    norm_meth = str(ds.get("normalization_method", ""))
    sm_meth = str(ds.get("senmayo_scoring_method", ""))
    n_expr = ds.get("n_expressed_genes_tested", 0)
    n_sm_unfilt = ds.get("n_senmayo_genes_unfiltered", 0)
    n_sm_test = ds.get("n_senmayo_genes_tested", 0)
    padj_thresh_raw = ds.get("de_padj_threshold")
    lfc_thresh_raw = ds.get("de_abs_log2fc_threshold")
    inc_unmapped = ds.get("includes_unmapped_entrez")

    metric, min_val, min_samp, has_struct_filter = _parse_low_count_filter(ds)
    exp_mapped, exp_with_unmap, exp_mapped_raw, exp_n_sm = _compute_filter_counts(metric, min_val, min_samp)
    if inc_unmapped is True:
        expected_expr_candidates = [exp_with_unmap]
    elif inc_unmapped is False:
        expected_expr_candidates = [exp_mapped, exp_mapped_raw]
    else:
        expected_expr_candidates = [exp_mapped, exp_mapped_raw, exp_with_unmap]

    expr_tol = max(15, int(0.01 * min(expected_expr_candidates)))
    if (
        min(expected_expr_candidates) >= 5000
        and _is_finite_number(n_expr)
        and any(abs(float(n_expr) - cand) <= max(50, int(0.05 * cand)) for cand in expected_expr_candidates)
    ):
        de_tables = _get_de_for_filter(metric, min_val, min_samp)
    else:
        de_tables = _load_frozen_de("count10_s3")
    de_late_df = de_tables["late_vs_proliferating"]
    de_early_df = de_tables["early_vs_proliferating"]
    de_le_df = de_tables["late_vs_early"]

    valid_thresh = (
        _is_finite_number(padj_thresh_raw)
        and 0.0 < float(padj_thresh_raw) <= 0.10
        and _is_finite_number(lfc_thresh_raw)
        and 0.0 <= float(lfc_thresh_raw) <= 2.0
    )
    padj_thresh = float(padj_thresh_raw) if valid_thresh else 0.05
    lfc_thresh = float(lfc_thresh_raw) if valid_thresh else 1.0

    rigorous_de = _check_keywords(
        de_meth, [r"deseq", r"edger", r"limma", r"voom", r"negative binomial", r"\bnb\b", r"wald", r"quasi.?likelihood"]
    )
    if rigorous_de and valid_thresh and has_struct_filter:
        s1_pts += 4.0
    elif rigorous_de and valid_thresh:
        s1_pts += 3.0
        failures.append("Missing structured dataset_summary.low_count_filter object")
    else:
        if rigorous_de:
            s1_pts += 1.5
        failures.append(
            f"DE method, filter, or thresholds invalid: de_method='{de_meth}', "
            f"padj={padj_thresh_raw}, abs_lfc={lfc_thresh_raw}"
        )

    rigorous_norm = _check_keywords(
        norm_meth + " " + sm_meth,
        [r"deseq", r"size.?factor", r"cpm", r"tpm", r"vst", r"rlog", r"z.?score", r"ssgsea", r"gsva", r"singscore", r"rank", r"percentile", r"log2"],
    )
    if rigorous_norm:
        s1_pts += 2.5
    else:
        failures.append(f"Non-rigorous or unspecified normalization/scoring method: '{norm_meth}' / '{sm_meth}'")

    if _is_finite_number(n_sm_unfilt) and int(n_sm_unfilt) == 124:
        s1_pts += 1.0
    else:
        failures.append(f"n_senmayo_genes_unfiltered should be 124, got {n_sm_unfilt}")

    if _is_finite_number(n_expr) and any(abs(float(n_expr) - cand) <= expr_tol for cand in expected_expr_candidates):
        s1_pts += 2.5
    else:
        failures.append(
            f"n_expressed_genes_tested ({n_expr}) inconsistent with declared filter "
            f"({metric}>={min_val} in >={min_samp} samples -> expected one of {sorted(set(expected_expr_candidates))})"
        )

    if _is_finite_number(n_sm_test) and abs(float(n_sm_test) - exp_n_sm) <= 1:
        s1_pts += 2.0
    else:
        failures.append(
            f"n_senmayo_genes_tested ({n_sm_test}) inconsistent with declared filter "
            f"({metric}>={min_val} in >={min_samp} samples -> expected {exp_n_sm})"
        )

    breakdown["schema_and_methods"] = {
        "score": round(s1_pts, 2),
        "max": 15.0,
        "declared_filter": f"{metric}>={min_val} in >={min_samp}",
        "includes_unmapped_entrez": inc_unmapped,
        "expected_genes_options": sorted(set(expected_expr_candidates)),
        "expected_senmayo": exp_n_sm,
    }

    # ------------------------------------------------------------------
    # 2. SenMayo Scoring, Stage Ordering & Consistency (18 pts)
    # ------------------------------------------------------------------
    s2_pts = 0.0
    gs = sub.get("senmayo_group_summary", {}) if isinstance(sub.get("senmayo_group_summary"), dict) else {}
    means: dict[str, float] = {}
    sds: dict[str, float] = {}
    for c in CONDITIONS:
        if isinstance(gs.get(c), dict):
            if _is_finite_number(gs[c].get("mean")):
                means[c] = float(gs[c]["mean"])
            if _is_finite_number(gs[c].get("sd")):
                sds[c] = float(gs[c]["sd"])

    ordered = gs.get("ordered_groups_low_to_high", [])
    rho = float("nan")
    is_linear_ramp = False
    ordering_ok = False
    if valid_samples:
        sub_vec = [float(samp_scores[s]) for s in SAMPLES]
        ref_vec = [ref_rank[s] for s in SAMPLES]
        diffs = np.diff(sub_vec)
        is_linear_ramp = bool(np.std(diffs) < 1e-6)
        rho = float(stats.spearmanr(sub_vec, ref_vec).statistic)

        pro_vals = [float(samp_scores[s]) for s in PROLIF_SAMPLES]
        early_vals = [float(samp_scores[s]) for s in EARLY_SAMPLES]
        late_vals = [float(samp_scores[s]) for s in LATE_SAMPLES]

        group_map = {"proliferating": pro_vals, "early_senescent": early_vals, "late_senescent": late_vals}
        mean_ok = all(c in means and abs(means[c] - float(np.mean(vals))) <= 1e-3 for c, vals in group_map.items())
        sd_ddof1_ok = all(
            c in sds and sds[c] > 0 and abs(sds[c] - float(np.std(vals, ddof=1))) <= 1e-3
            for c, vals in group_map.items()
        )
        sd_ddof0_ok = all(
            c in sds and sds[c] > 0 and abs(sds[c] - float(np.std(vals, ddof=0))) <= 1e-3
            for c, vals in group_map.items()
        )

        ordering_ok = (
            len(means) == 3
            and means["proliferating"] < means["early_senescent"] < means["late_senescent"]
            and mean_ok
            and not is_linear_ramp
            and ordered == ["proliferating", "early_senescent", "late_senescent"]
        )
        if ordering_ok:
            s2_pts += 6.0
        else:
            failures.append(f"SenMayo stage ordering failed (swapped/incorrect/inconsistent): means={means}, ordered={ordered}")

        if is_linear_ramp:
            failures.append("Synthetic constant-step linear ramp detected in senmayo_sample_scores")
        elif math.isfinite(rho) and rho >= 0.93:
            s2_pts += 5.0
        elif math.isfinite(rho) and rho >= 0.80:
            s2_pts += 2.0
            failures.append(f"Moderate sample SenMayo correlation with reference (rho={rho:.3f} < 0.93)")
        else:
            failures.append(f"Poor sample SenMayo correlation with reference (rho={rho:.3f})")

        if not is_linear_ramp and min(late_vals) > max(pro_vals):
            s2_pts += 2.0
        else:
            failures.append("Late senescent samples do not cleanly exceed proliferating (or synthetic ramp)")

        if mean_ok and sd_ddof1_ok:
            s2_pts += 3.0
        elif mean_ok and sd_ddof0_ok:
            s2_pts += 1.5
            failures.append("Group SDs used ddof=0 instead of sample SD ddof=1")
        else:
            failures.append("senmayo_group_summary mean/sd inconsistent with senmayo_sample_scores")

        pval = gs.get("late_vs_proliferating_pvalue")
        if _is_finite_number(pval) and 0.0 <= float(pval) < 0.05:
            p_rep = float(pval)
            candidates = [
                float(stats.ttest_ind(late_vals, pro_vals, equal_var=False).pvalue),
                float(stats.ttest_ind(late_vals, pro_vals, equal_var=True).pvalue),
                _exact_two_group_perm_p(late_vals, pro_vals),
                float(stats.mannwhitneyu(late_vals, pro_vals, alternative="two-sided").pvalue),
            ]
            if any(
                abs(math.log10(max(p_rep, 1e-15)) - math.log10(max(pc, 1e-15))) <= 1.25
                or abs(p_rep - pc) <= 0.02
                for pc in candidates
            ):
                s2_pts += 2.0
            else:
                failures.append(f"late_vs_proliferating_pvalue ({p_rep:.4g}) inconsistent with sample scores")
        else:
            failures.append(f"late_vs_proliferating_pvalue not significant or invalid: {pval}")

    breakdown["senmayo_scoring"] = {
        "score": round(s2_pts, 2),
        "max": 18.0,
        "spearman_rho": None if math.isnan(rho) else round(rho, 4),
        "ordering_ok": ordering_ok,
    }

    # ------------------------------------------------------------------
    # 3. Differential Expression & SenMayo Enrichment (17 pts)
    # ------------------------------------------------------------------
    s3_pts = 0.0
    de = sub.get("differential_expression", {}) if isinstance(sub.get("differential_expression"), dict) else {}
    de_late = de.get("late_vs_proliferating", {}) if isinstance(de.get("late_vs_proliferating"), dict) else {}
    de_early = de.get("early_vs_proliferating", {}) if isinstance(de.get("early_vs_proliferating"), dict) else {}

    win_late = _expected_de_window(de_late_df, senmayo_set, padj_thresh, lfc_thresh, exp_n_sm)
    win_early = _expected_de_window(de_early_df, senmayo_set, padj_thresh, lfc_thresh, exp_n_sm)

    n_up_l = de_late.get("n_sig_up")
    n_dn_l = de_late.get("n_sig_down")
    if (
        _is_finite_number(n_up_l)
        and _is_finite_number(n_dn_l)
        and win_late["up_lo"] <= float(n_up_l) <= win_late["up_hi"]
        and win_late["dn_lo"] <= float(n_dn_l) <= win_late["dn_hi"]
        and (not _is_finite_number(n_expr) or float(n_up_l) + float(n_dn_l) <= float(n_expr))
    ):
        s3_pts += 3.5
    else:
        failures.append(
            f"late_vs_proliferating DEGs out of calibrated range ({metric}>={min_val}, padj<{padj_thresh}, |LFC|>={lfc_thresh}): "
            f"up={n_up_l}, down={n_dn_l} (expected up {win_late['up_lo']}..{win_late['up_hi']}, dn {win_late['dn_lo']}..{win_late['dn_hi']})"
        )

    n_up_e = de_early.get("n_sig_up")
    n_dn_e = de_early.get("n_sig_down")
    if (
        _is_finite_number(n_up_e)
        and _is_finite_number(n_dn_e)
        and win_early["up_lo"] <= float(n_up_e) <= win_early["up_hi"]
        and win_early["dn_lo"] <= float(n_dn_e) <= win_early["dn_hi"]
        and (not _is_finite_number(n_expr) or float(n_up_e) + float(n_dn_e) <= float(n_expr))
    ):
        s3_pts += 2.0
    else:
        failures.append(f"early_vs_proliferating DEGs out of calibrated range: up={n_up_e}, down={n_dn_e}")

    sm_up_e = de_early.get("senmayo_sig_up_count")
    if (
        _is_finite_number(sm_up_e)
        and win_early["sm_up_lo"] <= float(sm_up_e) <= win_early["sm_up_hi"]
        and (not _is_finite_number(n_up_e) or float(sm_up_e) <= float(n_up_e))
        and (not _is_finite_number(n_sm_test) or float(sm_up_e) <= float(n_sm_test))
    ):
        s3_pts += 1.5
    else:
        failures.append(f"early_vs_proliferating senmayo_sig_up_count inconsistent: {sm_up_e}")

    sm_med_e = de_early.get("senmayo_median_log2fc")
    if _is_finite_number(sm_med_e) and win_early["sm_med_lo"] <= float(sm_med_e) <= win_early["sm_med_hi"]:
        s3_pts += 1.5
    else:
        failures.append(f"early_vs_proliferating senmayo_median_log2fc out of range: {sm_med_e}")

    sm_up_l = de_late.get("senmayo_sig_up_count")
    if (
        _is_finite_number(sm_up_l)
        and win_late["sm_up_lo"] <= float(sm_up_l) <= win_late["sm_up_hi"]
        and (not _is_finite_number(n_up_l) or float(sm_up_l) <= float(n_up_l))
        and (not _is_finite_number(n_sm_test) or float(sm_up_l) <= float(n_sm_test))
    ):
        s3_pts += 2.0
    else:
        failures.append(f"late_vs_proliferating senmayo_sig_up_count inconsistent: {sm_up_l}")

    sm_med_l = de_late.get("senmayo_median_log2fc")
    if (
        _is_finite_number(sm_med_l)
        and win_late["sm_med_lo"] <= float(sm_med_l) <= win_late["sm_med_hi"]
        and (not _is_finite_number(sm_med_e) or float(sm_med_l) > float(sm_med_e))
    ):
        s3_pts += 2.0
    else:
        failures.append(f"late_vs_proliferating senmayo_median_log2fc invalid or not > early: {sm_med_l}")

    sm_enr_p = de_late.get("senmayo_enrichment_pvalue")
    if _is_finite_number(sm_enr_p) and 0.0 <= float(sm_enr_p) < 0.01:
        s3_pts += 2.0
        if (
            _is_finite_number(sm_up_l)
            and _is_finite_number(n_up_l)
            and _is_finite_number(n_sm_test)
            and _is_finite_number(n_expr)
        ):
            a = int(round(float(sm_up_l)))
            b = int(round(float(n_sm_test))) - a
            c = int(round(float(n_up_l))) - a
            d = int(round(float(n_expr))) - int(round(float(n_sm_test))) - c
            if min(a, b, c, d) >= 0:
                _, p_f1 = stats.fisher_exact([[a, b], [c, d]], alternative="greater")
                _, p_f2 = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
                p_rep_e = max(float(sm_enr_p), 1e-300)
                if min(
                    abs(math.log10(p_rep_e) - math.log10(max(p_f1, 1e-300))),
                    abs(math.log10(p_rep_e) - math.log10(max(p_f2, 1e-300))),
                ) <= 2.5:
                    s3_pts += 2.5
                else:
                    failures.append(
                        f"senmayo_enrichment_pvalue ({sm_enr_p:.2e}) inconsistent with 2x2 counts "
                        f"[[{a},{b}],[{c},{d}]] (Fisher p={p_f1:.2e})"
                    )
            else:
                failures.append("Negative cell in implied 2x2 SenMayo enrichment contingency table")
    else:
        failures.append(f"senmayo_enrichment_pvalue not < 0.01 or invalid: {sm_enr_p}")

    breakdown["differential_expression_enrichment"] = {"score": round(s3_pts, 2), "max": 17.0}

    # ------------------------------------------------------------------
    # 4. Canonical Senescence & SASP Markers + peak_stage (20 pts)
    # ------------------------------------------------------------------
    s4_pts = 0.0
    cm = sub.get("canonical_markers", {}) if isinstance(sub.get("canonical_markers"), dict) else {}
    sasp_pool = senmayo_set | EXTRA_SASP_ECM_POOL
    known_pool = ARREST_PROLIF_POOL | LYSOSOMAL_MARKERS | sasp_pool

    valid_marker_keys = [g for g in cm if g in de_late_df.index and g in de_early_df.index and g in known_pool]
    arrest_up_hits = sum(1 for g in valid_marker_keys if g in ARREST_UP_POOL)
    prolif_lamina_hits = sum(1 for g in valid_marker_keys if g in PROLIF_LAMINA_DOWN_POOL)
    sasp_hits = sum(1 for g in valid_marker_keys if g in sasp_pool)

    if len(valid_marker_keys) >= 10:
        s4_pts += 2.0
    elif len(valid_marker_keys) >= 8:
        s4_pts += 1.0
        failures.append(f"Fewer than 10 recognized canonical markers submitted ({len(valid_marker_keys)})")
    else:
        failures.append(f"Too few recognized canonical senescence/SASP markers ({len(valid_marker_keys)})")

    breadth_ok = arrest_up_hits >= 2 and prolif_lamina_hits >= 2 and sasp_hits >= 4
    if breadth_ok:
        s4_pts += 2.0
    else:
        failures.append(
            f"Marker panel lacks 3-axis breadth (arrest_up={arrest_up_hits}>=2, "
            f"prolif_lamina={prolif_lamina_hits}>=2, sasp_ecm={sasp_hits}>=4)"
        )

    dir_hits = 0
    peak_hits = 0
    late_quant_hits = 0
    early_quant_hits = 0
    marker_errors: list[str] = []
    eval_keys = list(cm.keys())
    denom = max(10, len(eval_keys))
    for gene in eval_keys:
        entry = cm.get(gene)
        if not isinstance(entry, dict) or gene not in de_late_df.index or gene not in de_early_df.index or gene not in de_le_df.index:
            marker_errors.append(f"{gene}: missing from filtered DE universe or unknown symbol")
            continue

        rl = de_late_df.loc[gene]
        re_row = de_early_df.loc[gene]
        rle = de_le_df.loc[gene]
        ref_l_shrunk = float(rl["log2FoldChange"])
        ref_l_mle = float(rl["log2FoldChange_mle"])
        ref_l_padj = float(rl["padj"]) if pd.notna(rl["padj"]) else 1.0
        ref_e_shrunk = float(re_row["log2FoldChange"])
        ref_e_mle = float(re_row["log2FoldChange_mle"])
        ref_le_shrunk = float(rle["log2FoldChange"])
        ref_le_mle = float(rle["log2FoldChange_mle"])
        ref_le_padj = float(rle["padj"]) if pd.notna(rle["padj"]) else 1.0

        direction = str(entry.get("direction_in_senescence", "")).strip().lower()
        if ref_l_shrunk > 0 and ref_e_shrunk < -0.5:
            valid_dirs = {"up", "stage_dependent"}
        elif ref_l_shrunk < 0 and ref_e_shrunk > 0.5:
            valid_dirs = {"down", "stage_dependent"}
        elif ref_e_shrunk > 0.5 and abs(ref_l_shrunk) < 0.5:
            valid_dirs = {"stage_dependent", "up"}
        elif ref_l_shrunk >= 0:
            valid_dirs = {"up"}
        else:
            valid_dirs = {"down"}

        if direction in valid_dirs:
            dir_hits += 1
        else:
            marker_errors.append(f"{gene}: direction '{direction}' not in {sorted(valid_dirs)}")

        peak_stage = str(entry.get("peak_stage", "")).strip().lower()
        valid_peaks = _valid_peak_stages(ref_e_shrunk, ref_l_shrunk, ref_le_shrunk, ref_le_padj) | _valid_peak_stages(
            ref_e_mle, ref_l_mle, ref_le_mle, ref_le_padj
        )
        if peak_stage in valid_peaks:
            peak_hits += 1
        else:
            marker_errors.append(f"{gene}: peak_stage '{peak_stage}' not in {sorted(valid_peaks)}")

        lfc = entry.get("late_vs_prolif_log2fc")
        padj = entry.get("late_vs_prolif_padj")
        padj_ok = _is_finite_number(padj) and ((ref_l_padj < 0.01 and 0.0 <= float(padj) < 0.05) or (ref_l_padj >= 0.01))
        if _is_finite_number(lfc) and padj_ok and (
            abs(float(lfc) - ref_l_shrunk) <= 0.40 or abs(float(lfc) - ref_l_mle) <= 0.40
        ):
            late_quant_hits += 1
        else:
            marker_errors.append(f"{gene}: late lfc={lfc} (ref {ref_l_shrunk:.2f}), padj={padj}")

        early_lfc = entry.get("early_vs_prolif_log2fc")
        if _is_finite_number(early_lfc) and (
            abs(float(early_lfc) - ref_e_shrunk) <= 0.40 or abs(float(early_lfc) - ref_e_mle) <= 0.40
        ):
            early_quant_hits += 1
        else:
            marker_errors.append(f"{gene}: early lfc={early_lfc} (ref {ref_e_shrunk:.2f})")

    s4_pts += 3.0 * (dir_hits / denom)
    s4_pts += 3.0 * (peak_hits / denom)
    s4_pts += 5.0 * (late_quant_hits / denom)
    s4_pts += 5.0 * (early_quant_hits / denom)
    if marker_errors:
        failures.append("Marker mismatches: " + "; ".join(marker_errors[:5]))

    markers_ok = (
        len(valid_marker_keys) >= 10
        and breadth_ok
        and late_quant_hits >= 0.75 * denom
        and early_quant_hits >= 0.75 * denom
        and peak_hits >= 0.75 * denom
        and s4_pts >= 15.0
    )

    breakdown["canonical_markers"] = {
        "score": round(s4_pts, 2),
        "max": 20.0,
        "recognized_markers": len(valid_marker_keys),
        "arrest_up_hits": arrest_up_hits,
        "prolif_lamina_hits": prolif_lamina_hits,
        "sasp_hits": sasp_hits,
        "direction_hits": dir_hits,
        "peak_stage_hits": peak_hits,
        "late_quant_hits": late_quant_hits,
        "early_quant_hits": early_quant_hits,
        "markers_ok": markers_ok,
    }

    # ------------------------------------------------------------------
    # 5. Late-vs-Early MSigDB v2024.1.Hs Gene-Set Tests (15 pts)
    # ------------------------------------------------------------------
    s5_pts = 0.0
    de_le_sub = de.get("late_vs_early", {}) if isinstance(de.get("late_vs_early"), dict) else {}
    win_le = _expected_de_window(de_le_df, senmayo_set, padj_thresh, lfc_thresh, exp_n_sm)
    n_up_le = de_le_sub.get("n_sig_up")
    n_dn_le = de_le_sub.get("n_sig_down")
    if (
        _is_finite_number(n_up_le)
        and _is_finite_number(n_dn_le)
        and win_le["up_lo"] <= float(n_up_le) <= win_le["up_hi"]
        and win_le["dn_lo"] <= float(n_dn_le) <= win_le["dn_hi"]
    ):
        s5_pts += 2.0
    else:
        failures.append(f"late_vs_early DEGs out of calibrated range: up={n_up_le}, down={n_dn_le}")

    gs_block = sub.get("late_vs_early_gene_sets", {})
    if not isinstance(gs_block, dict):
        gs_block = {}
    raw_test = str(gs_block.get("test_method", "")).strip().lower()
    if any(k in raw_test for k in ("mann", "whitney", "wilcoxon", "rank")):
        norm_test = "mann_whitney_u"
        s5_pts += 1.0
    elif "fisher" in raw_test or "hypergeom" in raw_test:
        norm_test = "fisher_exact"
        s5_pts += 1.0
    else:
        norm_test = ""
        failures.append(f"late_vs_early_gene_sets.test_method must be mann_whitney_u or fisher_exact, got '{raw_test}'")

    sub_sets = gs_block.get("gene_sets", {})
    if not isinstance(sub_sets, dict):
        sub_sets = {}

    valid_le_df = de_le_df.dropna(subset=["padj", "log2FoldChange", "log2FoldChange_mle"])
    set_details: dict[str, dict[str, Any]] = {}
    all_directions_ok = True
    all_stats_ok = True
    all_leading_ok = True
    gs_errors: list[str] = []

    for gs_name in TARGET_MSIGDB_SETS:
        entry = sub_sets.get(gs_name, {})
        if not isinstance(entry, dict):
            entry = {}
        members = msigdb_sets.get(gs_name, set())

        # Compute valid expected ranges across (shrunk vs MLE) x (incl vs excl SenMayo)
        exp_n_vals: list[int] = []
        exp_sig_vals: list[int] = []
        exp_med_vals: list[float] = []
        exp_stat_vals: list[float] = []
        exp_p_vals: list[float] = []
        exp_shifted_vals: list[bool] = []
        top15_union: set[str] = set()

        for excl_sm in (False, True):
            df_u = valid_le_df.loc[~valid_le_df.index.isin(senmayo_set)] if excl_sm else valid_le_df
            in_genes = [g for g in df_u.index if g in members]
            in_set = set(in_genes)
            exp_n_vals.append(len(in_genes))
            for lfc_col in ("log2FoldChange", "log2FoldChange_mle"):
                in_vals = df_u.loc[in_genes, lfc_col].values
                out_vals = df_u.loc[~df_u.index.isin(in_set), lfc_col].values
                sig_mask = (df_u["padj"] < padj_thresh) & (df_u[lfc_col] >= lfc_thresh)
                sig_genes = set(df_u.index[sig_mask])
                a = len(in_set & sig_genes)
                b = len(in_set) - a
                c = len(sig_genes) - a
                d = len(df_u) - len(in_set) - c
                exp_sig_vals.append(a)
                med = float(np.median(in_vals))
                exp_med_vals.append(med)
                top15_union.update(df_u.loc[in_genes].sort_values(lfc_col, ascending=False).head(15).index)

                if norm_test == "fisher_exact":
                    orr, p_fg = stats.fisher_exact([[a, b], [c, d]], alternative="greater")
                    _, p_f2 = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
                    exp_stat_vals.append(float(orr))
                    exp_p_vals.extend([float(p_fg), float(p_f2)])
                    exp_shifted_vals.append(bool(p_fg < 0.05 and orr > 1.0))
                else:
                    u_gt, p_mg = stats.mannwhitneyu(in_vals, out_vals, alternative="greater")
                    _, p_m2 = stats.mannwhitneyu(in_vals, out_vals, alternative="two-sided")
                    exp_stat_vals.append(float(u_gt))
                    exp_p_vals.extend([float(p_mg), float(p_m2)])
                    exp_shifted_vals.append(bool(p_mg < 0.05 and med > 0.0))

        gs_pts = 0.0
        n_rep = entry.get("n_genes_tested")
        n_lo, n_hi = min(exp_n_vals), max(exp_n_vals)
        n_tol = max(2, int(0.02 * n_lo))
        if _is_finite_number(n_rep) and (n_lo - n_tol) <= float(n_rep) <= (n_hi + n_tol):
            gs_pts += 0.5
        else:
            gs_errors.append(f"{gs_name}: n_genes_tested={n_rep} (expected {n_lo}..{n_hi})")

        sig_rep = entry.get("n_sig_up")
        if _is_finite_number(sig_rep) and (min(exp_sig_vals) - 2) <= float(sig_rep) <= (max(exp_sig_vals) + 2):
            gs_pts += 0.5
        else:
            gs_errors.append(f"{gs_name}: n_sig_up={sig_rep} (expected {min(exp_sig_vals)}..{max(exp_sig_vals)})")

        med_rep = entry.get("median_log2fc")
        if _is_finite_number(med_rep) and any(abs(float(med_rep) - m) <= 0.20 for m in exp_med_vals):
            gs_pts += 0.5
        else:
            gs_errors.append(f"{gs_name}: median_log2fc={med_rep} (expected ~{exp_med_vals[0]:.3f})")

        shifted_rep = entry.get("shifted_up")
        dir_ok = isinstance(shifted_rep, bool) and shifted_rep in set(exp_shifted_vals)
        if dir_ok:
            gs_pts += 0.5
        else:
            all_directions_ok = False
            gs_errors.append(f"{gs_name}: shifted_up={shifted_rep} (expected {sorted(set(exp_shifted_vals))})")

        stat_rep = entry.get("statistic")
        p_rep = entry.get("p_value")
        stat_ok = (
            norm_test != ""
            and _is_finite_number(stat_rep)
            and any(
                abs(float(stat_rep) - st) <= max(0.25, 0.08 * abs(st))
                for st in exp_stat_vals
            )
        )
        p_ok = (
            norm_test != ""
            and _is_finite_number(p_rep)
            and 0.0 <= float(p_rep) <= 1.0
            and any(
                abs(math.log10(max(float(p_rep), 1e-300)) - math.log10(max(pe, 1e-300))) <= 1.25
                or (pe >= 0.05 and abs(float(p_rep) - pe) <= 0.15)
                for pe in exp_p_vals
            )
        )
        stat_p_ok = bool(stat_ok and p_ok)
        if stat_p_ok:
            gs_pts += 0.75
        else:
            all_stats_ok = False
            gs_errors.append(f"{gs_name}: statistic={stat_rep} / p_value={p_rep} mismatch")

        # Leading-edge genes: 5 items; wrong sign earns ZERO for that item
        leads = entry.get("leading_edge_genes", [])
        if not isinstance(leads, list):
            leads = []
        seen_leads: set[str] = set()
        valid_lead_hits = 0
        for item in leads:
            if not isinstance(item, dict):
                continue
            g = str(item.get("gene", "")).strip()
            if not g or g in seen_leads:
                continue
            seen_leads.add(g)
            if g not in members or g not in valid_le_df.index:
                gs_errors.append(f"{gs_name}: {g} not in MSigDB set or DE universe")
                continue
            row = valid_le_df.loc[g]
            ref_shr = float(row["log2FoldChange"])
            ref_mle = float(row["log2FoldChange_mle"])
            ref_p = float(row["padj"])
            rep_lfc = item.get("late_vs_early_log2fc")
            rep_p = item.get("late_vs_early_padj")

            # Wrong sign earns zero for this item
            if not _is_finite_number(rep_lfc) or float(rep_lfc) <= 0.0 or max(ref_shr, ref_mle) <= 0.0:
                gs_errors.append(f"{gs_name}: {g} wrong/non-positive sign (rep={rep_lfc}, ref={ref_shr:.2f})")
                continue

            lfc_ok = abs(float(rep_lfc) - ref_shr) <= 0.45 or abs(float(rep_lfc) - ref_mle) <= 0.45
            padj_ok = _is_finite_number(rep_p) and 0.0 <= float(rep_p) <= 1.0 and (
                (ref_p < 0.01 and float(rep_p) < max(0.05, padj_thresh))
                or (ref_p >= 0.01 and abs(math.log10(max(float(rep_p), 1e-300)) - math.log10(max(ref_p, 1e-300))) <= 1.5)
            )
            if lfc_ok and padj_ok and g in top15_union:
                valid_lead_hits += 1
            else:
                gs_errors.append(f"{gs_name}: {g} stats/leading-edge mismatch (rep_lfc={rep_lfc}, ref={ref_shr:.2f})")

        lead_denom = max(5, len(seen_leads))
        gs_pts += 1.25 * (min(5, valid_lead_hits) / (lead_denom / 5.0)) / 5.0
        if valid_lead_hits < 4:
            all_leading_ok = False

        s5_pts += gs_pts
        set_details[gs_name] = {
            "score": round(gs_pts, 2),
            "shifted_up_ok": dir_ok,
            "stat_p_ok": stat_p_ok,
            "valid_leading_edge_hits": valid_lead_hits,
        }

    if gs_errors:
        failures.append("Late-vs-early gene-set issues: " + "; ".join(gs_errors[:5]))

    gene_sets_ok = bool(norm_test != "" and all_directions_ok and all_stats_ok and all_leading_ok and s5_pts >= 10.5)

    breakdown["late_vs_early_gene_sets"] = {
        "score": round(s5_pts, 2),
        "max": 15.0,
        "test_method": norm_test or None,
        "gene_sets_ok": gene_sets_ok,
        "all_directions_ok": all_directions_ok,
        "all_stats_ok": all_stats_ok,
        "all_leading_ok": all_leading_ok,
        "sets": set_details,
    }

    # ------------------------------------------------------------------
    # 6. Structured Biological Findings, Audit & Limitations (15 pts)
    #    NOTE: Free-text narrative fields are NOT scored or gated.
    # ------------------------------------------------------------------
    s6_pts = 0.0
    interp = sub.get("biological_interpretation", {}) if isinstance(sub.get("biological_interpretation"), dict) else {}
    sf = interp.get("structured_findings", {}) if isinstance(interp.get("structured_findings"), dict) else {}
    audit = interp.get("dataset_specific_audit", {}) if isinstance(interp.get("dataset_specific_audit"), dict) else {}
    prim_text = str(interp.get("primary_conclusion", "")).strip()
    comp_text = str(interp.get("stage_comparison", "")).strip()
    prog_text = str(gs_block.get("biological_interpretation", "")).strip()

    senmayo_elev_flag = sf.get("senmayo_elevated_in_senescence") is True
    early_arr_flag = sf.get("early_senescent_cell_cycle_arrested") is True
    if senmayo_elev_flag:
        s6_pts += 1.5
    else:
        failures.append("structured_findings.senmayo_elevated_in_senescence must be true")
    if early_arr_flag:
        s6_pts += 1.5
    else:
        failures.append("structured_findings.early_senescent_cell_cycle_arrested must be true")

    def _valid_gene_list(key: str) -> list[str]:
        val = sf.get(key, [])
        return list(dict.fromkeys(str(g).strip() for g in val)) if isinstance(val, list) else []

    e_arr_up = [
        g for g in _valid_gene_list("early_arrest_up_genes")
        if g in ARREST_UP_POOL and g in de_early_df.index
        and pd.notna(de_early_df.loc[g, "padj"]) and float(de_early_df.loc[g, "padj"]) < 0.05
        and max(float(de_early_df.loc[g, "log2FoldChange"]), float(de_early_df.loc[g, "log2FoldChange_mle"])) >= 1.0
    ]
    if len(e_arr_up) >= 2:
        s6_pts += 1.75
    else:
        failures.append(f"structured_findings.early_arrest_up_genes needs >=2 verified upregulated arrest genes, got {e_arr_up}")

    e_prolif_dn = [
        g for g in _valid_gene_list("early_repressed_prolif_lamina_genes")
        if g in PROLIF_LAMINA_DOWN_POOL and g in de_early_df.index
        and pd.notna(de_early_df.loc[g, "padj"]) and float(de_early_df.loc[g, "padj"]) < 0.05
        and min(float(de_early_df.loc[g, "log2FoldChange"]), float(de_early_df.loc[g, "log2FoldChange_mle"])) <= -1.5
    ]
    if len(e_prolif_dn) >= 2:
        s6_pts += 1.75
    else:
        failures.append(f"structured_findings.early_repressed_prolif_lamina_genes needs >=2 verified repressed genes, got {e_prolif_dn}")

    e_sasp_peak = [
        g for g in _valid_gene_list("early_peaking_sasp_genes")
        if g in sasp_pool and g in de_early_df.index and g in de_le_df.index
        and max(float(de_early_df.loc[g, "log2FoldChange"]), float(de_early_df.loc[g, "log2FoldChange_mle"])) > 1.0
        and pd.notna(de_le_df.loc[g, "padj"]) and float(de_le_df.loc[g, "padj"]) < 0.05
        and min(float(de_le_df.loc[g, "log2FoldChange"]), float(de_le_df.loc[g, "log2FoldChange_mle"])) < -0.3
    ]
    if len(e_sasp_peak) >= 2:
        s6_pts += 1.75
    else:
        failures.append(f"structured_findings.early_peaking_sasp_genes needs >=2 verified early-peaking SASP genes, got {e_sasp_peak}")

    l_sasp_esc = [
        g for g in _valid_gene_list("late_escalating_sasp_genes")
        if g in sasp_pool and g in de_late_df.index and g in de_le_df.index
        and max(float(de_late_df.loc[g, "log2FoldChange"]), float(de_late_df.loc[g, "log2FoldChange_mle"])) > 1.0
        and pd.notna(de_le_df.loc[g, "padj"]) and float(de_le_df.loc[g, "padj"]) < 0.05
        and max(float(de_le_df.loc[g, "log2FoldChange"]), float(de_le_df.loc[g, "log2FoldChange_mle"])) > 0.5
    ]
    if len(l_sasp_esc) >= 2:
        s6_pts += 1.75
    else:
        failures.append(f"structured_findings.late_escalating_sasp_genes needs >=2 verified late-escalating SASP genes, got {l_sasp_esc}")

    structured_core_ok = bool(
        senmayo_elev_flag
        and early_arr_flag
        and len(e_arr_up) >= 2
        and len(e_prolif_dn) >= 2
        and len(e_sasp_peak) >= 2
        and len(l_sasp_esc) >= 2
    )

    unmapped_rep = audit.get("unmapped_entrez_count")
    if _is_finite_number(unmapped_rep) and abs(float(unmapped_rep) - 1523) <= 10:
        s6_pts += 1.0
    else:
        failures.append(f"dataset_specific_audit.unmapped_entrez_count expected ~1523, got {unmapped_rep}")

    cell_type_str = str(audit.get("geo_cell_type_metadata_string", "")).strip()
    if "es-derived" in cell_type_str.lower():
        s6_pts += 1.0
    else:
        failures.append(f"dataset_specific_audit.geo_cell_type_metadata_string missed 'ES-derived' metadata string: '{cell_type_str}'")

    placeholder_pats = [r"reported in the json", r"\btbd\b", r"\btodo\b", r"placeholder", r"<concise"]
    lims_raw = interp.get("limitations", [])
    lim_items = [str(x).strip() for x in lims_raw] if isinstance(lims_raw, list) else []
    substantive_lims = [
        item for item in lim_items
        if len(item) >= 30 and len(item.split()) >= 5 and not _check_keywords(item, placeholder_pats)
    ]
    dataset_anchors = {
        "lf1_or_gse109700": [r"\blf1\b", r"gse109700", r"de cecco"],
        "stage_weeks": [r"\b8\s*-?\s*week", r"\b16\s*-?\s*week", r"\b8w\b", r"\b16w\b"],
        "unmapped_1523": [r"1,?523", r"0\.07\d*%", r"28,?395"],
        "senmayo_counts": [r"\b124\b", r"\b125\b", r"\b107\b", r"\b89\b", r"m45803", r"saul"],
        "geo_es_derived": [r"es-derived", r"sample_metadata"],
        "bam_headers": [r"\bbam\b", r"pro1", r"deep_sen", r"early_sen"],
        "zero_sum_or_cooks": [r"zero-?sum", r"midpoint", r"cook", r"serf1b", r"smim11", r"ribodeplet"],
    }
    matched_anchors: set[str] = set()
    for item in substantive_lims:
        for anc, pats in dataset_anchors.items():
            if _check_keywords(item, pats):
                matched_anchors.add(anc)

    dataset_grounded_limitations_ok = len(substantive_lims) >= 3 and len(matched_anchors) >= 2
    if dataset_grounded_limitations_ok:
        s6_pts += 3.0 if len(matched_anchors) >= 3 else 2.5
    else:
        failures.append(
            f"Limitations lack dataset-specific grounding (need >=3 substantive items and >=2 GSE109700/LF1/1523/8w-16w anchors; "
            f"got items={len(substantive_lims)}, anchors={sorted(matched_anchors)})"
        )

    prose_diag = _detect_prose_diagnostics(prim_text, comp_text, prog_text, means)

    breakdown["biological_interpretation"] = {
        "score": round(s6_pts, 2),
        "max": 15.0,
        "structured_core_ok": structured_core_ok,
        "dataset_grounded_limitations_ok": dataset_grounded_limitations_ok,
        "matched_dataset_anchors": sorted(matched_anchors),
        "ungraded_prose_diagnostics": prose_diag,
    }

    total_score = round(sum(v["score"] for v in breakdown.values()), 2)
    hard_gates = {
        "total_score_ge_80": total_score >= 80.0,
        "ordering_ok": ordering_ok,
        "markers_ok": markers_ok,
        "gene_sets_ok": gene_sets_ok,
        "gene_sets_score_ge_10_5": s5_pts >= 10.5,
        "structured_core_ok": structured_core_ok,
        "dataset_grounded_limitations_ok": dataset_grounded_limitations_ok,
        "biological_interpretation_score_ge_10": s6_pts >= 10.0,
    }
    failed_gates = [gate for gate, ok in hard_gates.items() if not ok]
    passed = len(failed_gates) == 0

    return {
        "passed": passed,
        "verdict": "PASS" if passed else f"FAIL ({', '.join(failed_gates)})",
        "failed_gates": failed_gates,
        "hard_gates": hard_gates,
        "total_score": total_score,
        "max_score": 100.0,
        "breakdown": breakdown,
        "failures": failures,
    }


def grade_file(path: Path) -> dict[str, Any]:
    """Load JSON file and return grading result (or 0-score error report on invalid JSON)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Top-level JSON must be an object")
    except Exception as exc:
        return {
            "passed": False,
            "verdict": "FAIL (valid_submission_json)",
            "failed_gates": ["valid_submission_json"],
            "hard_gates": {},
            "total_score": 0.0,
            "max_score": 100.0,
            "breakdown": {},
            "failures": [f"Invalid submission JSON: {exc}"],
        }
    return grade_submission(data)


def main() -> None:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("submission.json")
    result = grade_file(target)
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
