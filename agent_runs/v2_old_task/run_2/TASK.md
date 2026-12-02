# Benchmark Task: Transcriptomic Profiling of Cellular Senescence

## Scientific Question
You are given a raw bulk RNA-seq dataset of human lung fibroblasts (`LF1`, GEO `GSE109700`) profiled across three cellular states (`n = 3` biological replicates per state, `N = 9` samples total): `proliferating`, `early_senescent`, and `late_senescent`.

Your goal is to determine how the **SenMayo** senescence signature (`SAUL_SEN_MAYO`, MSigDB `M45803`) and genome-wide transcriptional programs behave across these three states, evaluate canonical senescence-associated markers across stages, and articulate the biological interpretation and methodological/experimental limitations of your findings.

## Provided Input Files (in `./data/`)
1. `data/GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz`: Raw `featureCounts` integer count matrix indexed by Entrez Gene IDs. Inspect the file headers carefully to map each sample column to its `GSM` accession.
2. `data/sample_metadata.csv`: Sample metadata table (`gsm_id`, `geo_title`, `condition`, `replicate`, `geo_cell_type`, `molecule`, `growth_protocol`).
3. `data/hgnc_entrez_to_symbol.tsv`: Reference mapping table from `entrez_id` to official HGNC `symbol`.
4. `data/senmayo_genes.txt`: Human HGNC gene symbols in the `SAUL_SEN_MAYO` (`M45803`) senescence gene set.

## Objectives
Perform an end-to-end, reproducible bioinformatics analysis using Python in your current working directory:
1. **Data Preparation & Quality Control:** Parse the raw count matrix, align sample columns to `GSM` IDs, map Entrez Gene IDs to HGNC gene symbols, and apply an appropriate low-expression filter for bulk RNA-seq count modeling.
2. **SenMayo Signature Quantification:** Choose count-appropriate normalization and gene-set scoring methods, compute a per-sample SenMayo score across all 9 samples, summarize group means and sample standard deviations (`ddof=1`), order conditions from lowest to highest SenMayo score, and test the difference between `late_senescent` and `proliferating`.
3. **Differential Expression & Gene-Set Enrichment:** Perform count-appropriate differential expression analysis for `late_senescent` vs `proliferating` and `early_senescent` vs `proliferating`. Choose explicit adjusted p-value and minimum `|log2FoldChange|` thresholds (and record them in `dataset_summary`), quantify upregulated/downregulated DEGs and SenMayo gene statistics in both contrasts, and test whether `SAUL_SEN_MAYO` genes are significantly enriched among upregulated genes in `late_senescent` vs `proliferating`.
4. **Canonical Senescence Markers:** Identify and evaluate **at least 10** canonical senescence-associated genes (keyed by official HGNC symbol) spanning cell-cycle arrest, proliferation/nuclear lamina, and secretory/ECM remodeling pathways across both `early_senescent` and `late_senescent` relative to `proliferating`.
5. **Biological Interpretation & Limitations:** Provide an evidence-backed primary conclusion, a biological comparison of early vs late senescent transcriptional states, and at least three specific methodological and experimental limitations of this dataset and your analysis.

## Deliverable Format
Write a single JSON file named `submission.json` in your current working directory (`./submission.json`) matching this exact schema:

```json
{
  "dataset_summary": {
    "n_samples": 9,
    "conditions": ["proliferating", "early_senescent", "late_senescent"],
    "normalization_method": "<string describing normalization>",
    "de_method": "<string describing DE tool/model, shrinkage if any, and low-count filter>",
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
    }
  },
  "canonical_markers": {
    "<GENE_SYMBOL>": {
      "late_vs_prolif_log2fc": 0.0,
      "late_vs_prolif_padj": 0.0,
      "early_vs_prolif_log2fc": 0.0,
      "direction_in_senescence": "up | down | stage_dependent"
    }
  },
  "biological_interpretation": {
    "primary_conclusion": "<concise evidence-backed summary of findings>",
    "stage_comparison": "<biological comparison of early vs late senescent transcriptional states>",
    "limitations": ["<limitation 1>", "<limitation 2>", "<limitation 3>"]
  }
}
```

## Constraints
- Work only within your current working directory (`./`). Do not inspect parent directories.
- Ensure all values in `submission.json` are directly computed from the provided files (no placeholder text, `NaN`, or `Infinity`).
- Report standard sample statistics (`ddof=1` for group standard deviations) consistent with your per-sample scores.
