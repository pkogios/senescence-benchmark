# Cellular Senescence AI-Biologist Benchmark (GSE109700 + SenMayo)

**TL;DR:** This benchmark tests whether an AI agent can analyze raw bulk RNA-seq counts of replicative senescence (GSE109700, 9 LF1 fibroblast samples) to quantify the SAUL_SEN_MAYO signature, canonical stage markers, and three fixed MSigDB v2024.1.Hs gene sets. The v4 grader passes or fails submissions via hard gates calibrated to the agent's declared filter and cutoffs; free-text prose is not graded. On the v4 task, all three Haiku 5.5 runs (100.0, 100.0, 99.5, PASS) and one Sonnet 5.5 run (100.0, PASS) clear every gate, while a naive log2-CPM Welch baseline (57.5, FAIL) and adversarial controls (B3, B4, A4–A7, A9, c, d) all fail. The benchmark measures a correctness floor for count-based RNA-seq analysis and does not discriminate Haiku from Sonnet.

---

## Question
Can an AI agent take raw, uncleaned bulk RNA-seq counts of replicative senescence (GSE109700) and produce an accurate, internally consistent transcriptomic analysis—covering SenMayo progression, canonical arrest vs. SASP stage kinetics, closed MSigDB v2024.1.Hs late-vs-early gene-set tests, and dataset-specific audits—when evaluated in an external temporary directory with transcript monitoring?

---

## Data & Gene Sets

### Bulk RNA-seq Dataset: GEO GSE109700
- **Source:** De Cecco et al. (2019), *Nature* 566:73–78 (PMID 30728521; BioProject PRJNA431791).
- **Design:** LF1 primary normal diploid human embryonic lung fibroblasts profiled via ribodepleted total RNA-seq across three replicative senescence stages (n = 3 serial passages per stage, N = 9 total; library sizes 81.48M–124.40M counts):
  - `proliferating`: GSM2948602, GSM2948603, GSM2948604
  - `early_senescent` (8 weeks): GSM2948605, GSM2948606, GSM2948607
  - `late_senescent` (16 weeks): GSM2948608, GSM2948609, GSM2948610
- **Raw data wrangling:** Counts ship as raw integer `featureCounts` (`GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz` with a 2-line BAM header and Entrez Gene IDs). Note that GEO SOFT metadata anomalously states `"ES-derived lung fibroblast cells"`, contradicting the paper and GEO growth protocol.
- **Mapping & provenance:** `src/download_data.py` verifies SHA256 checksums for static GEO and MSigDB files and logs the live HGNC SHA256 and UTC timestamp. Of 28,395 raw Entrez rows, 26,872 map to unique HGNC symbols (0 collisions); 1,523 unmapped Entrez IDs (5.36% of rows) account for 657,685 of 891,258,260 total counts (0.074% of reads).

### Gene Sets (MSigDB v2024.1.Hs)
- **SenMayo (`SAUL_SEN_MAYO`, M45803):** Saul et al. (2022), *Nature Communications* 13:4827 (DOI 10.1038/s41467-022-32552-1, PMID 35974106). MSigDB documents *"125 source identifiers mapped to 124 genes"* (both `PGF` and `PIGF` are present). All 124 appear in the unfiltered matrix (107/124 pass `count >= 10` in >= 3 samples; 89/124 pass `CPM >= 1.0` in >= 3 samples).
- **Late-vs-Early MSigDB v2024.1.Hs Gene Sets (`msigdb_v2024_1_gene_sets.gmt`):** Ships with the task (`task/data/`) and frozen reference (`reference/frozen/`), containing all 50 Hallmark gene sets (`h.all.v2024.1.Hs.symbols.gmt`) plus `GOBP_SYNAPSE_ASSEMBLY` and `GOBP_RESPONSE_TO_TYPE_I_INTERFERON` (`c5.go.bp.v2024.1.Hs.symbols.gmt`).

---

## Methods

1. **Raw Task Inputs (`src/download_data.py`):** Populates `task/data/` with uncleaned `GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz`, `sample_metadata.csv` (without BAM column mappings), `hgnc_entrez_to_symbol.tsv`, `senmayo_genes.txt`, and `msigdb_v2024_1_gene_sets.gmt`. `task/TASK.md` (v4) omits DE package names, cutoffs, normalization choices, marker lists, and biological answers.
2. **Reference Analysis (`src/reference_analysis.py`):**
   - Filters to 17,206 expressed HGNC-mapped genes (`count >= 10` in >= 3 samples) and runs PyDESeq2 v0.7.0 (`~ condition`, `refit_cooks=True`) across `late_vs_proliferating`, `early_vs_proliferating`, `late_vs_early` (releveled), and pooled binary `all_senescent_vs_proliferating`, preserving both `apeGLM` shrunk LFCs and unshrunk Wald MLEs. Cook's filtering excludes 2 outlier genes (`SERF1B`, `SMIM11`) in the 3-stage model (17,204 tested) and 9 in the binary model (17,197 tested).
   - Scores SenMayo via sample-independent rank percentiles (0–100%) and proliferating-referenced z-scores (control mean = 0.000), alongside pooled cohort z-scores and unfiltered `log2(CPM + 1)` sensitivity checks across all 124 genes.
   - Evaluates group differences with Holm–Bonferroni-adjusted Welch t-tests, exact 3-vs-3 permutation tests, and exact permutation trend tests across all 1,680 `(3,3,3)` assignments (Spearman rho, Jonckheere–Terpstra J).
   - Tests the three fixed MSigDB v2024.1.Hs gene sets (`HALLMARK_INTERFERON_ALPHA_RESPONSE`, `GOBP_SYNAPSE_ASSEMBLY`, `GOBP_RESPONSE_TO_TYPE_I_INTERFERON`) on `late_vs_early` via one-sided Mann-Whitney U rank tests on `log2FoldChange` and Fisher exact ORA, plus full unbiased Hallmark and GO:BP ORA (BH FDR).
   - Exports deterministic (`mtime=0`) gzipped reference matrices and GMTs to `reference/frozen/` so `task/grader.py` runs standalone in a fresh clone without `data/`.
3. **Structured Grader (`task/grader.py`, `task/test_grader.py`):** Grades a 100-point rubric (`Schema & Filter` 15, `SenMayo Scoring` 18, `DE & Enrichment` 17, `Canonical Markers` 20, `Late MSigDB Gene Sets` 15, `Structured Findings & Audit` 15) and reports **`passed` / `verdict` and `failed_gates`** as the primary output:
   - Recomputes `n_expressed_genes_tested`, `n_senmayo_genes_tested`, DEG windows, and MSigDB gene-set statistics (`statistic`, `p_value`, `shifted_up`, `leading_edge_genes`) directly from the submission's declared `low_count_filter`, `includes_unmapped_entrez` choice, DE thresholds, and `test_method` (`mann_whitney_u` or `fisher_exact`). Valid choices (`CPM >= 1.0`, keeping 508 unmapped Entrez IDs for 17,714 features) are not penalized; mismatched gene-set `statistic`/`p_value` beyond tolerance (`±8%` on `statistic`, `±1.25` log10 orders on `p_value`, accepting one- or two-sided p) earn `0` points and fail `gene_sets_ok`.
   - Requires 3-axis canonical marker coverage (excluding lysosomal `GLB1` from cell-cycle arrest), `±0.40` LFC tolerance, zero credit for wrong-sign leading-edge genes, and `peak_stage` (`early | late | similar`) under a single signed rule: `"similar"` when `late_vs_early` `padj >= 0.05` or `|late_vs_early_log2fc| < 0.5`; otherwise highest positive `log2FC` vs `proliferating` for markers induced in at least one stage (including sign-flipping genes like `MMP1` or `MMP3`), and most negative `log2FC` for markers repressed in both stages.
   - Free-text narrative fields (`primary_conclusion`, `stage_comparison`, `biological_interpretation`) are **not** scored or gated. One exception: the `limitations` list is checked by keyword regex for dataset-specific anchors (e.g. GSE109700/LF1, stage weeks, unmapped Entrez IDs) and is a hard gate (`dataset_grounded_limitations_ok`). Verified by 20/20 `pytest` tests.
4. **Harness with Transcript Monitoring (`agent_runs/run_benchmark.py`):** Copies only `TASK.md` and `data/` into an external `tempfile.TemporaryDirectory()` outside the project, runs `claude -p --output-format stream-json --verbose` (`timeout = 600s`), and parses `claude_transcript.jsonl` after the run to check for parent/reference/grader access. This is **after-the-fact transcript monitoring**, not a filesystem sandbox: `claude` runs with `bypassPermissions` and `python` from the project `.venv` is visible on `PATH`.

---

## Results

### 1. Transcriptome Structure & SenMayo Progression
PCA on the top 2,000 variable genes (`log2(DESeq2_norm + 1)`) separates all three stages: PC1 = 72.8% (proliferating vs. senescent) and PC2 = 19.4% (8w early vs. 16w late).

| Condition (n = 3) | Sample-Indep. Rank Pct (95% CI) | Prolif-Ref Z (95% CI) | Pooled Z (95% CI) | log2(CPM+1) All-124 Z |
|---|---|---|---|---|
| `proliferating` | 53.71% [52.66%, 54.76%] | 0.000 [-0.179, +0.179] | -0.417 [-0.596, -0.238] | -0.240 |
| `early_senescent` | 59.46% [59.17%, 59.75%] | +0.439 [+0.407, +0.471] | +0.023 [-0.009, +0.055] | -0.129 |
| `late_senescent` | 63.88% [62.01%, 65.74%] | +0.811 [+0.622, +0.999] | +0.394 [+0.205, +0.582] | +0.370 |

- **Zero-sum coupling:** Pooled cohort z-scoring forces `early_senescent` (+0.023) near 0 because the 9 scores sum to 0. Rank percentiles (+5.75% early, +10.16% late) and proliferating-referenced z-scores (+0.439, +0.811) show clear SenMayo induction already at week 8.
- **Trend & pairwise tests:** Exact 1,680-permutation trend gives Spearman rho = 0.949, Jonckheere–Terpstra J = 27.0, 1-sided p = 5.95e-4 (1/1,680). Holm-adjusted Welch p-values for rank percentiles are 5.59e-4 (late vs. prolif), 1.88e-3 (early vs. prolif), and 8.31e-3 (late vs. early; exact 3-vs-3 permutation p = 0.10).

![PCA and Sample-Independent SenMayo Progression](figures/fig1_senmayo_and_pca.png)

### 2. Differential Expression, Biphasic SASP & Late MSigDB v2024.1.Hs Tests
At `padj < 0.05` and `|log2FC| >= 1.0` (`PyDESeq2` + `apeGLM`, 17,204 tested):
- **Late vs. Proliferating:** 6,070 shrunk DEGs (3,781 up, 2,289 down; MLE 6,225), 57/107 SenMayo up (OR = 4.09, 95% CI [2.80, 6.00], p = 1.38e-12), median shrunk log2FC = +1.26.
- **Early vs. Proliferating:** 5,810 shrunk DEGs (3,136 up, 2,674 down; MLE 5,969), 47/107 SenMayo up (OR = 3.55, p = 6.97e-10), median shrunk log2FC = +0.57.
- **Late vs. Early:** 2,511 shrunk DEGs (2,094 up, 417 down; MLE 2,751), 34/107 SenMayo up (OR = 3.40, p = 7.07e-8).
- **Binary Sensitivity (`all_senescent_vs_proliferating`, 17,197 tested):** 5,420 shrunk DEGs (3,340 up, 2,080 down; MLE 5,618), 49/107 SenMayo up (OR = 3.54, p = 4.97e-10).

| Gene | Role / Peak Stage | Early vs. Prolif log2FC | Late vs. Prolif log2FC | Late padj | Late vs. Early log2FC (padj) |
|---|---|---:|---:|---:|---|
| `CDKN1A` | p21 arrest (similar) | +3.53 | +3.24 | 2.6e-62 | -0.26 (0.228) |
| `CDKN2A` | p16 arrest (similar) | +5.19 | +5.06 | 1.7e-93 | -0.12 (0.664) |
| `LMNB1` | Nuclear lamina (early) | -6.88 | -5.68 | 9.3e-201 | +1.15 (2.9e-08) |
| `MKI67` | Proliferation (early) | -8.83 | -5.08 | <1e-200 | +3.73 (5.0e-95) |
| `IL6` | Early-peaking SASP (early) | +7.00 | +5.44 | 2.1e-166 | -1.52 (8.2e-15) |
| `SERPINE1` | Early-peaking SASP (early) | +3.37 | +2.39 | 1.6e-134 | -0.96 (5.8e-22) |
| `CXCL8` | Escalating SASP (late) | +2.12 | +5.10 | 5.3e-26 | +2.76 (2.0e-08) |
| `CCL2` | Escalating SASP (late) | +1.78 | +3.02 | 2.9e-26 | +1.13 (9.5e-05) |
| `MMP3` | Late-switching SASP (late) | -1.26 | +3.93 | 2.8e-25 | +5.33 (8.5e-31) |

- **Two SASP kinetics + shrinkage check:** Arrest (`CDKN1A`, `CDKN2A`) and repression of `MKI67`/`LMNB1` establish by week 8 (`MKI67`, `LMNB1`, `IL6`, and `SERPINE1` partially attenuate by week 16), whereas `CXCL8`, `CCL2`, and `MMP3` (-1.26 early to +3.93 late) escalate later. `apeGLM` shrinkage alters these canonical marker LFCs by < 0.15, confirming their high read counts mean they are not low-count shrinkage artifacts (shrinkage alone does not distinguish biological from clonal effects).
- **Late-vs-early MSigDB v2024.1.Hs gene sets (`count >= 10`):**
  - `HALLMARK_INTERFERON_ALPHA_RESPONSE` (94 tested): median log2FC = +0.224, shifted up on Mann-Whitney U (U = 993,655, 1-sided p = 3.97e-5; top genes `BST2` +4.40, `CMPK2` +3.59, `OAS1` +3.54, `IFI44L` +3.36, `OASL` +2.98), though only 19/94 reach `padj < 0.05` and `LFC >= 1` (Fisher OR = 1.84, raw p = 0.0174; non-SenMayo Hallmark BH FDR = 0.245).
  - `GOBP_SYNAPSE_ASSEMBLY` (176 tested): median log2FC = +0.169, shifted up on Mann-Whitney U (U = 1,758,821, p = 3.57e-5) and strongly enriched on Fisher ORA (53/176, OR = 3.16, p = 1.65e-10; non-SenMayo GO:BP BH FDR = 1.70e-7; top genes `GABRA2` +9.02, `ADD2` +7.81, `DNER` +5.61, `SYNDIG1` +5.40, `RELN` +5.02).
  - `GOBP_RESPONSE_TO_TYPE_I_INTERFERON` (70 tested): not shifted up (median log2FC = -0.006, Mann-Whitney p = 0.592; Fisher 11/70, OR = 1.35, p = 0.227).

![Volcano plot and canonical marker comparison](figures/fig2_volcano_and_markers.png)

### 3. What This Benchmark Measures (and Does Not Measure)
- **Correctness floor (yes):** On the v4 task, `claude-haiku-5-5` (3/3 PASS: `100.0`, `100.0`, `99.5`) and `claude-sonnet-5-5` (1/1 PASS: `100.0`) successfully parse the raw BAM-headed Entrez count matrix, choose valid filtering, run PyDESeq2 for differential expression (no naive log2-CPM t-tests there), and compute exact MSigDB gene-set statistics (`15/15` on `late_vs_early_gene_sets`). In contrast, the deterministic non-LLM naive baseline (`src/baseline_naive.py`) fails at `57.5 FAIL`, and adversarial controls that invent gene-set statistics (`B4`), deny real shifts (`B3`), swap labels (`(d)`, `A5`, `A7`), or give generic limitations (`(c)`) all fail hard gates.
- **Model discrimination between Haiku and Sonnet (no):** The v4 benchmark shows a **ceiling effect** and does **not** separate Haiku 5.5 from Sonnet 5.5. In the first v4 runs (archived in `agent_runs/v4_initial_wording/`: Haiku 99.82 / 99.82 / 99.83, Sonnet 100.0) the only difference came from a single marker, **`MMP1`**, which flips sign (`early = -2.11`, `late = +1.71`, `late_vs_early = +3.85`). Under the prior v4 `TASK.md` wording (*"largest magnitude change or highest SASP induction"*), all 3 Haiku runs followed the first clause (`|−2.14| > |+1.74|` → `early`), whereas Sonnet followed the second (`+1.74` → `late`). Both `task/TASK.md` and `task/grader.py` now enforce one signed rule (`peak_stage = "late"` for `MMP1` and exact `0.5` threshold). After this clarification all 3 Haiku runs answered `late` for MMP1 and the gap disappeared (Haiku 100.0 / 100.0 / 99.5 vs Sonnet 100.0; Run 3 lost 0.5 on one limitation anchor). That a spec ambiguity, not model ability, produced the whole gap is the main lesson of this round.
- **Computation, not open-ended discovery:** Naming the three target gene sets (`HALLMARK_INTERFERON_ALPHA_RESPONSE`, `GOBP_SYNAPSE_ASSEMBLY`, `GOBP_RESPONSE_TO_TYPE_I_INTERFERON`) in v4 turns the late-vs-early section into verifiable **computation rather than hypothesis discovery**. We made this trade-off deliberately after v3 (`agent_runs/v3_old_task/`): in v3, asking an open-ended question for *"the distinct non-SASP program"* rewarded Sonnet (`97.5` vs Haiku `89 / 89 / 92`, with Run 3's old `92` caused by an unbounded `r"sting"` regex matching `"distinguishes"`) for recalling De Cecco et al. (2019)'s IFN-I hypothesis, even though unbiased MSigDB ORA (`count >= 10`, excluding SenMayo) ranks `GOBP_SYNAPSE_ASSEMBLY` (`53/174`, `OR = 3.26`, `FDR = 1.70e-7`) far above `HALLMARK_INTERFERON_ALPHA_RESPONSE` (`17/90`, `OR = 1.71`, `FDR = 0.245`; `CPM >= 1` `FDR = 0.826`) and `GOBP_RESPONSE_TO_TYPE_I_INTERFERON` shows no shift (`p = 0.592`).

### 4. Benchmark Evaluation: v1 → v2 → v3 → v4 & Adversarial Controls
- **v1 (`agent_runs/v1_old_task/`, guided, pre-cleaned `counts.csv`):** All 3 Haiku runs scored `100.0` on v1 (`87.0`, `74.0`, `86.0` on v2, losing ~9.5 pts purely to schema renaming).
- **v2 (`agent_runs/v2_old_task/`, unhinted, raw Entrez):** Haiku scored `100.0`, `100.0`, and `98.5` (Run 3 penalized 1.5 pts for valid `CPM >= 1.0`).
- **v3 (`agent_runs/v3_old_task/`, open-ended IFN-I question):** Haiku scored `89.0`, `89.0`, `92.0` (`89.0` after `\bsting\b` fix) and Sonnet scored `97.5` (`-2.5` for `17,714` unmapped-included Entrez count).
- **v4 (current structured rubric, live v4 runs + baseline + adversarial controls):** Primary outcome is **Verdict & Failed Gate(s)**; score (`0–100`) is secondary because hard gates catch single-domain errors even when total score exceeds 80.

| Evaluation Entry (v4 Rubric) | Verdict | Failed Gate(s) | Score | Notes |
|---|---|---|---:|---|
| Expert Reference (v4) | **PASS** | — | 100.0 | PyDESeq2 + apeGLM + MSigDB v2024.1.Hs rank tests |
| Haiku 5.5 v4 Run 1 (185 s, 11 tools) | **PASS** | — | 100.0 | final TASK.md (signed peak_stage) |
| Haiku 5.5 v4 Run 2 (275 s, 14 tools) | **PASS** | — | 100.0 | final TASK.md |
| Haiku 5.5 v4 Run 3 (183 s, 11 tools) | **PASS** | — | 99.5 | final TASK.md; -0.5 on dataset-grounded limitation anchors |
| Sonnet 5.5 v4 Run 1 (149 s, 6 tools) | **PASS** | — | 100.0 | final TASK.md |
| Haiku 5.5 v4, initial wording (3 runs, archived) | **PASS** | — | 99.82 / 99.82 / 99.83 | MMP1 `'early'` under the ambiguous peak_stage definition |
| Sonnet 5.5 v4, initial wording (archived) | **PASS** | — | 100.0 | MMP1 `'late'` |
| Naive Non-LLM Baseline (`log2-CPM` Welch) | **FAIL** | `total_score_ge_80`, `markers_ok`, `gene_sets_ok`, `gene_sets_score_ge_10_5`, `dataset_grounded_limitations_ok` | 57.5 | `src/baseline_naive.py`; clears `SenMayo Scoring` (`18/18`), fails DE/markers/sets/audit |
| Adversarial B3: Denied Synapse Shift | **FAIL** | `gene_sets_ok` | 99.5 | Setting `GOBP_SYNAPSE_ASSEMBLY` `shifted_up = false` |
| Adversarial B4: Invented Gene-Set `U`/`p` | **FAIL** | `gene_sets_ok` | 97.75 | Valid genes & directions, fabricated `U`/`p` zeroed & rejected |
| Adversarial A4: Invented IFN `LFC = 2.0` | **FAIL** | `gene_sets_ok` | 95.75 | Fabricated leading-edge LFCs & missing Synapse Assembly |
| Adversarial A5: Swapped Early/Late Markers | **FAIL** | `markers_ok` | 92.0 | Marker LFC & `peak_stage` mismatch |
| Adversarial A6: Wrong-Sign Leading Edge | **FAIL** | `gene_sets_ok` | 98.25 | Wrong-sign leading-edge genes earn 0 points |
| Adversarial A7: Swapped SASP Kinetics Lists | **FAIL** | `structured_core_ok` | 96.5 | Swapped `early_peaking` vs `late_escalating` SASP genes |
| Adversarial A9: A1+A2+A8+A5 Combined | **FAIL** | `markers_ok` | 92.0 | Fails via swapped marker LFCs (`A5`) |
| Adversarial (c): Generic Limitations | **FAIL** | `dataset_grounded_limitations_ok` | 97.0 | 0 dataset anchors in limitations |
| Adversarial (d): Swapped SenMayo Labels | **FAIL** | `ordering_ok` | 89.0 | Swapped `early_senescent` and `late_senescent` sample labels |
| Negative Control (Inverted) | **FAIL** | all 8 gates | 11.2 | Raw-count t-test, inverted direction |

![Benchmark v4 rubric breakdown and proliferating-referenced SenMayo trajectory](figures/fig3_benchmark_eval.png)

---

## Limitations, Known Gaps & What Did Not Work

### Known Grader Gaps
- **Free-text narrative fields are not graded (adversarial A1, A2, A8 prose-only):** Because regex contradiction blacklists break under simple paraphrase, v4 removes prose scoring/gating (`_detect_prose_diagnostics` is kept only as non-scoring output). Consequently, an adversarial submission that keeps valid structured JSON fields while writing contradictory prose in `primary_conclusion` or `stage_comparison` (adversarial A1, A2, A8 prose-only) is **not** flagged by the automated grader; only contradictions in the structured fields (`senmayo_elevated_in_senescence`, `early_senescent_cell_cycle_arrested`, `peak_stage`, SASP gene lists) fail. Catching prose contradictions reliably would require an LLM-as-judge calibrated against human experts.
- **Permissive sections & tolerances:** `SenMayo Scoring` (`18/18`) only checks the ordering of stages, so it is cleared even by the naive log2-CPM Welch baseline. All four v4 agent runs scored SenMayo with a pooled z-score on log2(CPM+1), the same zero-sum method this README criticises above; Sonnet's SenMayo numbers are identical to the naive baseline's. The grader does not reward the proliferating-referenced scoring. `markers_ok` needs 75% of markers correct, so one wrong marker can still pass (e.g. MMP1 with flipped signs scores 99.5 PASS). Wrong `n_genes_tested` or median values cost points but never fail a gate (n off by +40 scores 98.5 PASS); gene-set p-value checks allow `±1.25` log10 orders (and either one- or two-sided p) to accommodate DE software differences.

### Benchmark & Infrastructure
- **Small sample:** 3 Haiku runs and 1 Sonnet run per task version. Enough to show a ceiling effect, not to estimate run-to-run variance precisely. The first v4 runs (before the peak_stage clarification) are kept in `agent_runs/v4_initial_wording/`.
- **Quota interruption & regex false positive during v3:** Haiku Runs 2 and 3 in v3 (`agent_runs/v3_old_task/`) initially hit the Claude CLI 5-hour usage limit (429) and were re-run after reset. The transcript checker also initially flagged `for b in bams:` (with a trailing newline) as a Windows drive path; the regex was tightened and all v3 and v4 transcripts passed verification.
- **Monitoring, not a sandbox:** `run_benchmark.py` runs `claude -p` with `bypassPermissions` and the project `.venv` Python on `PATH`, meaning full project paths appear in Python tracebacks; `verify_transcript_isolation` audits `tool_use` inputs after completion rather than sandboxing filesystem access.
- **Public benchmark leakage (Canary):** Publishing `reference/expert_answer.json` and `reference/frozen/` exposes ground truth to future training corpora. A `canary_guid` (`senescence-benchmark:GSE109700:7b3c9e1a-4f82-4d91-b8e5-3a91c0d2e4f7`) is embedded in `reference/expert_answer.json`.
- **Single dataset:** Evaluates only GSE109700 without a second donor or senescence-modality cohort.

### Dataset & Statistical Limits
- **Serial clonal replicates (n = 3, N = 9):** Single LF1 strain (PC1+PC2 = 92.2%) yields very small within-group variance, inflated Wald significance, a theoretical p = 0.10 floor on 3-vs-3 exact permutation tests, and no generalization across human donors or *in vivo* tissues.
- **Bulk ribodepleted RNA-seq:** Lacks protein, SA-beta-gal, or single-cell confirmation to distinguish transcriptional remodeling from subpopulation escape between week 8 and week 16.
- **Filtering & metadata edge cases:** 1,523 unmapped Entrez IDs (0.074% of reads) and 2 Cook's-filtered genes (`SERF1B`, `SMIM11`) were excluded in the symbol-mapped reference; GEO SOFT anomalously labels LF1 as `"ES-derived"`; gene-level bootstrap CIs assume independence among co-regulated SASP genes.

---

## How to Run from Scratch

1. **Create and populate the virtual environment (Windows PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. **Run standalone grader & adversarial tests (works on a fresh clone without downloading raw data):**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v task/test_grader.py
   ```
3. **Run the full reproducible pipeline (~3–5 minutes on CPU with cached raw files; requires network on first run):**
   ```powershell
   .\.venv\Scripts\python.exe run_pipeline.py
   ```
4. *(Optional)* **Run Claude evaluations in external temporary directories (`timeout = 600s` per run, requires available CLI quota):**
   ```powershell
   .\.venv\Scripts\python.exe agent_runs/run_benchmark.py 1 2 3
   .\.venv\Scripts\python.exe agent_runs/run_benchmark.py --sonnet
   ```
