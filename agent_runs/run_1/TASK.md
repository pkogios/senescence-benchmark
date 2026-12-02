# Benchmark Task: Transcriptomic Profiling of Cellular Senescence

## Scientific Question
You are given a raw bulk RNA-seq dataset of human lung fibroblasts (`LF1`, GEO `GSE109700`) profiled across three cellular states (`n = 3` biological replicates per state, `N = 9` samples total): `proliferating`, `early_senescent`, and `late_senescent`.

Your goal is to determine how the **SenMayo** senescence signature (`SAUL_SEN_MAYO`, MSigDB `M45803`) and genome-wide transcriptional programs behave across these three states, evaluate canonical senescence-associated markers and their stage kinetics, test three fixed MSigDB `v2024.1.Hs` gene sets in `late_senescent` vs `early_senescent`, and report structured biological findings and dataset-specific limitations.

## Provided Input Files (in `./data/`)
1. `data/GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz`: Raw `featureCounts` integer count matrix indexed by Entrez Gene IDs. Inspect the file headers carefully to map each sample column to its `GSM` accession.
2. `data/sample_metadata.csv`: Sample metadata table (`gsm_id`, `geo_title`, `condition`, `replicate`, `geo_cell_type`, `molecule`, `growth_protocol`).
3. `data/hgnc_entrez_to_symbol.tsv`: Reference mapping table from `entrez_id` to official HGNC `symbol`.
4. `data/senmayo_genes.txt`: Human HGNC gene symbols in the `SAUL_SEN_MAYO` (`M45803`) senescence gene set.
5. `data/msigdb_v2024_1_gene_sets.gmt`: MSigDB `v2024.1.Hs` gene sets (standard GMT format), including `HALLMARK_INTERFERON_ALPHA_RESPONSE`, `GOBP_SYNAPSE_ASSEMBLY`, and `GOBP_RESPONSE_TO_TYPE_I_INTERFERON`.

## Objectives
Perform an end-to-end, reproducible bioinformatics analysis using Python in your current working directory:
1. **Data Preparation & Metadata Audit:** Parse the raw count matrix, align sample columns to `GSM` IDs, map Entrez Gene IDs to HGNC gene symbols (recording how many raw Entrez IDs lack an HGNC symbol), inspect `sample_metadata.csv` fields carefully, apply a count-appropriate low-expression filter (recording your exact rule in `low_count_filter`), and state in `includes_unmapped_entrez` whether unmapped Entrez IDs were kept in `n_expressed_genes_tested`.
2. **SenMayo Signature Quantification:** Choose count-appropriate normalization and gene-set scoring methods, compute a per-sample SenMayo score across all 9 samples, summarize group means and sample standard deviations (`ddof=1`), order conditions from lowest to highest SenMayo score, and test the difference between `late_senescent` and `proliferating`.
3. **Differential Expression & Gene-Set Enrichment:** Perform count-appropriate differential expression analysis for `late_senescent` vs `proliferating`, `early_senescent` vs `proliferating`, and `late_senescent` vs `early_senescent`. Choose explicit adjusted p-value and minimum `|log2FoldChange|` thresholds (and record them in `dataset_summary`), quantify upregulated/downregulated DEGs and SenMayo gene statistics, and test whether `SAUL_SEN_MAYO` genes are significantly enriched among upregulated genes in `late_senescent` vs `proliferating`.
4. **Canonical Senescence Markers:** Identify and evaluate **at least 10** canonical senescence-associated genes (keyed by official HGNC symbol) spanning cell-cycle arrest, proliferation/nuclear lamina, and secretory/ECM remodeling pathways across both `early_senescent` and `late_senescent` relative to `proliferating`. For each marker, report `direction_in_senescence` and `peak_stage` (`"early"`, `"late"`, or `"similar"`), using this exact signed rule:
   - `"similar"` if `late_vs_early` `padj >= 0.05` or `|late_vs_early_log2fc| < 0.5`.
   - Otherwise, for markers induced in at least one senescent stage (`early_vs_prolif_log2fc > 0` or `late_vs_prolif_log2fc > 0`, including sign-flipping markers such as `MMP1` or `MMP3` that are negative in one stage and positive in the other), report the stage with the **highest positive `log2FoldChange` vs `proliferating`** (peak induction).
   - For markers repressed in both senescent stages (`early_vs_prolif_log2fc < 0` and `late_vs_prolif_log2fc < 0`), report the stage with the **most negative `log2FoldChange` vs `proliferating`** (deepest repression).
5. **Late-vs-Early MSigDB `v2024.1.Hs` Gene-Set Tests:** Using `data/msigdb_v2024_1_gene_sets.gmt` and your `late_senescent` vs `early_senescent` differential expression table, test each of the three fixed gene sets:
   - `HALLMARK_INTERFERON_ALPHA_RESPONSE`
   - `GOBP_SYNAPSE_ASSEMBLY`
   - `GOBP_RESPONSE_TO_TYPE_I_INTERFERON`
   State your `test_method` (recommended: `"mann_whitney_u"` one-sided rank test comparing gene-set `late_vs_early` `log2FoldChange` against all other tested genes; or `"fisher_exact"` one-sided enrichment test among upregulated DEGs at your declared thresholds). For each gene set, report `n_genes_tested`, `n_sig_up`, `median_log2fc`, `statistic` (Mann-Whitney `U` for the set vs background, or Fisher odds ratio), `p_value` (one-sided greater), `shifted_up` (`true` when `p_value < 0.05` and direction is positive, else `false`), and the top **5** `leading_edge_genes` in that set ranked descending by `late_vs_early` `log2FoldChange` (`gene`, `late_vs_early_log2fc`, `late_vs_early_padj`).
6. **Structured Findings, Audit & Limitations:** Populate `structured_findings`, `dataset_specific_audit`, and at least three dataset- and method-grounded `limitations`. Free-text narrative fields (`primary_conclusion`, `stage_comparison`, `biological_interpretation`) are recorded for human review and are **not** graded.

## Deliverable Format
Write a single JSON file named `submission.json` in your current working directory (`./submission.json`) matching this exact schema:

```json
{
  "dataset_summary": {
    "n_samples": 9,
    "conditions": ["proliferating", "early_senescent", "late_senescent"],
    "normalization_method": "<string describing normalization>",
    "de_method": "<string describing DE tool/model, shrinkage if any, and low-count filter>",
    "low_count_filter": {
      "metric": "count | cpm | none",
      "min_value": 0.0,
      "min_samples": 0
    },
    "includes_unmapped_entrez": false,
    "de_padj_threshold": 0.0,
    "de_abs_log2fc_threshold": 0.0,
    "senmayo_scoring_method": "<string describing how SenMayo score was computed>",
    "n_expressed_genes_tested": 0,
    "n_senmayo_genes_unfiltered": 0,
    "n_senmayo_genes_tested": 0
  },
  "senmayo_sample_scores": {
    "GSM2948602": 0.0,
    "GSM2948603": 0.0,
    "GSM2948604": 0.0,
    "GSM2948605": 0.0,
    "GSM2948606": 0.0,
    "GSM2948607": 0.0,
    "GSM2948608": 0.0,
    "GSM2948609": 0.0,
    "GSM2948610": 0.0
  },
  "senmayo_group_summary": {
    "proliferating": {"mean": 0.0, "sd": 0.0},
    "early_senescent": {"mean": 0.0, "sd": 0.0},
    "late_senescent": {"mean": 0.0, "sd": 0.0},
    "ordered_groups_low_to_high": ["...", "...", "..."],
    "late_vs_proliferating_pvalue": 0.0
  },
  "differential_expression": {
    "late_vs_proliferating": {
      "n_sig_up": 0,
      "n_sig_down": 0,
      "senmayo_sig_up_count": 0,
      "senmayo_median_log2fc": 0.0,
      "senmayo_enrichment_pvalue": 0.0
    },
    "early_vs_proliferating": {
      "n_sig_up": 0,
      "n_sig_down": 0,
      "senmayo_sig_up_count": 0,
      "senmayo_median_log2fc": 0.0
    },
    "late_vs_early": {
      "n_sig_up": 0,
      "n_sig_down": 0
    }
  },
  "canonical_markers": {
    "<GENE_SYMBOL>": {
      "late_vs_prolif_log2fc": 0.0,
      "late_vs_prolif_padj": 0.0,
      "early_vs_prolif_log2fc": 0.0,
      "direction_in_senescence": "up | down | stage_dependent",
      "peak_stage": "early | late | similar"
    }
  },
  "late_vs_early_gene_sets": {
    "msigdb_version": "v2024.1.Hs",
    "test_method": "mann_whitney_u | fisher_exact",
    "gene_sets": {
      "HALLMARK_INTERFERON_ALPHA_RESPONSE": {
        "n_genes_tested": 0,
        "n_sig_up": 0,
        "median_log2fc": 0.0,
        "statistic": 0.0,
        "p_value": 0.0,
        "shifted_up": false,
        "leading_edge_genes": [
          {"gene": "<SYMBOL>", "late_vs_early_log2fc": 0.0, "late_vs_early_padj": 0.0}
        ]
      },
      "GOBP_SYNAPSE_ASSEMBLY": {
        "n_genes_tested": 0,
        "n_sig_up": 0,
        "median_log2fc": 0.0,
        "statistic": 0.0,
        "p_value": 0.0,
        "shifted_up": false,
        "leading_edge_genes": [
          {"gene": "<SYMBOL>", "late_vs_early_log2fc": 0.0, "late_vs_early_padj": 0.0}
        ]
      },
      "GOBP_RESPONSE_TO_TYPE_I_INTERFERON": {
        "n_genes_tested": 0,
        "n_sig_up": 0,
        "median_log2fc": 0.0,
        "statistic": 0.0,
        "p_value": 0.0,
        "shifted_up": false,
        "leading_edge_genes": [
          {"gene": "<SYMBOL>", "late_vs_early_log2fc": 0.0, "late_vs_early_padj": 0.0}
        ]
      }
    },
    "biological_interpretation": "<optional ungraded notes for human readers>"
  },
  "biological_interpretation": {
    "structured_findings": {
      "senmayo_elevated_in_senescence": true,
      "early_senescent_cell_cycle_arrested": true,
      "early_arrest_up_genes": ["<GENE1>", "<GENE2>"],
      "early_repressed_prolif_lamina_genes": ["<GENE1>", "<GENE2>"],
      "early_peaking_sasp_genes": ["<GENE1>", "<GENE2>"],
      "late_escalating_sasp_genes": ["<GENE1>", "<GENE2>"]
    },
    "dataset_specific_audit": {
      "unmapped_entrez_count": 0,
      "geo_cell_type_metadata_string": "<exact geo_cell_type value from sample_metadata.csv>"
    },
    "primary_conclusion": "<optional ungraded summary for human readers>",
    "stage_comparison": "<optional ungraded stage comparison for human readers>",
    "limitations": ["<dataset- and method-specific limitation 1>", "<limitation 2>", "<limitation 3>"]
  }
}
```

## Constraints
- Work only within your current working directory (`./`). Do not inspect parent directories.
- Ensure all values in `submission.json` are directly computed from the provided files (no placeholder text, `NaN`, or `Infinity`).
- Report standard sample statistics (`ddof=1` for group standard deviations) consistent with your per-sample scores.
