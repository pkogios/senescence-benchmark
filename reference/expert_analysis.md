# Reference Expert Analysis: Cellular Senescence Transcriptomics (GSE109700)

## 1. Dataset & Gene Set Selection
- **Dataset:** GEO `GSE109700` (De Cecco et al., *Nature* 2019, PMID `30728521`). LF1 primary normal diploid human embryonic lung fibroblasts (note GEO SOFT anomaly: `'ES-derived lung fibroblast cells'`) profiled across `proliferating` (n=3), `early_senescent` (n=3, 8w), and `late_senescent` (n=3, 16w).
- **Gene counts:** Raw integer `featureCounts` mapped via HGNC complete set from 28,395 Entrez IDs to 26,872 unique HGNC symbols (1,523 unmapped Entrez IDs = 0.074% of total counts); 17,206 genes pass `>= 10` counts in `>= 3` samples (17,204 valid `padj` after Cook's outlier filtering of `SERF1B` and `SMIM11`).
- **Gene Set:** `SAUL_SEN_MAYO` (MSigDB `M45803`, Saul et al., *Nat Commun* 2022, PMID `35974106`). MSigDB maps 125 source identifiers to 124 human symbols (all 124 present unfiltered; 107/124 pass expression filter).

## 2. SenMayo Scoring Across Stages
- **Sample-independent rank percentile (`0-100%`):** proliferating = 53.71% (SD 0.42), early = 59.46% (SD 0.12), late = 63.88% (SD 0.75).
- **Proliferating-referenced z-score (prolif mean = 0):** proliferating = -0.000, early = +0.439, late = +0.811.
- **Pooled cohort z-score (zero-sum coupled):** proliferating = -0.417, early = +0.023, late = +0.394.
- **Sensitivity (`log2(CPM+1)` across all 124 genes):** proliferating = -0.240, early = -0.129, late = +0.370.
- **Exact permutation trend test (1,680 assignments):** Spearman rho = 0.949, exact 1-sided p = 0.000595 (2-sided p = 0.001190).
- **Late vs Proliferating rank diff:** 10.16% (Welch p = 0.0001864, Holm p = 0.0005591, exact perm 2-sided p = 0.10).

## 3. Differential Expression & Canonical Markers (`PyDESeq2` + `apeGLM`)
- **Late Senescent vs Proliferating (`apeGLM` shrunk):** 6070 DEGs (`padj < 0.05, |LFC| >= 1`; 3781 up, 2289 down; unshrunk MLE: 6225).
- **SenMayo enrichment (Late vs Prolif, shrunk):** 57/107 up (OR = 4.09, 1-sided p = 1.38e-12), median shrunk log2FC = 1.261.
- **Early vs Late Nuance:** Cell-cycle arrest (`CDKN1A`, `CDKN2A` up; `LMNB1`, `MKI67` down) is established immediately at 8w and partially attenuates by 16w (`MKI67` -8.83 -> -5.08, `late_vs_early padj` = 5.02e-95), whereas late SASP (`CXCL8`, `CCL2`, and `MMP3` shifting from -1.26 early to +3.93 late) matures progressively.
- **Late-vs-Early MSigDB v2024.1.Hs Gene Sets:** `HALLMARK_INTERFERON_ALPHA_RESPONSE` is shifted upward on rank test (Mann-Whitney U=993655, p=3.97e-05; Fisher ORA p=1.74e-02), `GOBP_SYNAPSE_ASSEMBLY` is strongly enriched on both rank test and Fisher ORA (p_mw=3.57e-05, Fisher p=1.65e-10), while `GOBP_RESPONSE_TO_TYPE_I_INTERFERON` shows no upward shift (p_mw=0.592).

## 4. Limitations
- Small sample size (n=3 serial clonal replicates from a single LF1 cell line, N=9 total) limits statistical power (minimum two-sided 3-vs-3 permutation p=0.10) and yields inflated Wald significance due to low technical variance compared with independent human donors.
- Single cell line and replicative senescence modality only (LF1 normal diploid lung fibroblasts at 8w and 16w snapshots; GEO SOFT anomalously labels them 'ES-derived'), with no irradiation, oncogene-induced, or in vivo tissue validation.
- Cross-sectional bulk ribodepleted total RNA-seq averages across heterogeneous cellular subpopulations and lacks single-cell or secretome/protein confirmation, so partial attenuation of MKI67/LMNB1/IL6 between 8w and 16w cannot separate subpopulation escape from transcriptional remodeling.
- Pooled gene-wise z-scores impose zero-sum coupling across the 9 samples (making early_senescent +0.023 appear near the cohort midpoint rather than proliferating baseline), whereas sample-independent rank percentiles (+5.75% early, +10.16% late) avoid this artifact; gene-level bootstrap CIs also assume independence among co-regulated SASP genes.
- MSigDB SAUL_SEN_MAYO (M45803) maps 125 source identifiers to 124 human symbols (107 passing count >= 10 in >= 3 samples), and PyDESeq2 Cook's outlier filtering sets padj=NaN for 2 genes (SERF1B, SMIM11) in the 3-group model (17,204 tested) and 9 genes in the pooled binary model (17,197 tested).
