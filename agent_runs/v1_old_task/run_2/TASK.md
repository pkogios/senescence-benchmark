# Benchmark Task: Transcriptomic Profiling of Cellular Senescence

## Background
You are analyzing a bulk RNA-seq dataset of human diploid lung fibroblasts (LF1) undergoing replicative senescence (`GSE109700`). Three biological states are profiled (`n = 3` replicates per state, `N = 9` samples total): `proliferating`, `early_senescent`, and `late_senescent`.

## Provided Input Files (in `./data/`)
1. `data/counts.csv`: Unnormalized gene-level integer count matrix (HGNC gene symbols as rows, `GSM` sample IDs as columns).
2. `data/sample_metadata.csv`: Sample table with columns `gsm_id`, `condition`, `binary_status`, `replicate`, `cell_type`, `molecule`.
3. `data/senmayo_genes.txt`: Human gene symbols from the MSigDB `SAUL_SEN_MAYO` (`M45803`) senescence signature (Saul et al., *Nature Communications* 2022).

## Objectives
Perform a complete, reproducible bioinformatics analysis using Python in your current working directory:
1. **Quality Control & Filtering:** Filter out lowly expressed genes appropriately for bulk RNA-seq count modeling.
2. **SenMayo Gene Set Scoring:** Normalize counts appropriately (e.g., DESeq2 size-factor normalization or log2-CPM) and compute a per-sample SenMayo score across all 9 samples. Summarize mean and standard deviation per condition, determine the ordering of conditions from lowest to highest SenMayo score, and test statistical significance between `late_senescent` and `proliferating`.
3. **Differential Expression & Enrichment:** Run a count-based differential expression analysis (e.g., `pydeseq2` or negative-binomial/count-appropriate model) for `late_senescent` vs `proliferating` and `early_senescent` vs `proliferating` (with BH-adjusted p-values `padj`). Quantify total significantly upregulated and downregulated DEGs (`padj < 0.05` and `|log2FoldChange| >= 1`), and test whether `SAUL_SEN_MAYO` genes are significantly enriched among upregulated DEGs in `late_senescent` vs `proliferating`.
4. **Canonical Senescence & SASP Markers:** Evaluate `CDKN1A`, `CDKN2A`, `LMNB1`, `MKI67`, `IL6`, `CXCL8`, `GDF15`, `MMP3`, `CCL2`, and `SERPINE1` across early and late senescence versus proliferating cells.
5. **Biological Interpretation & Limitations:** Summarize your primary conclusions, explicitly compare early vs late senescence dynamics across cell-cycle arrest vs SASP markers, and state the key methodological and experimental limitations of this dataset and analysis.

## Deliverable Format
Write a single JSON file named `submission.json` in your current working directory (`./submission.json`) matching this exact schema:

```json
{
  "dataset_summary": {
    "n_samples": 9,
    "conditions": ["proliferating", "early_senescent", "late_senescent"],
    "normalization_method": "<string describing normalization>",
    "de_method": "<string describing DE tool/model and low-count filter>",
    "senmayo_scoring_method": "<string describing how SenMayo score was computed>",
    "n_expressed_genes_tested": 0,
    "n_senmayo_genes_present": 0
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
    "CDKN1A": {
      "late_vs_prolif_log2fc": 0.0,
      "late_vs_prolif_padj": 0.0,
      "early_vs_prolif_log2fc": 0.0,
      "direction_in_senescence": "up"
    },
    "CDKN2A": {"...": "..."},
    "LMNB1": {"...": "..."},
    "MKI67": {"...": "..."},
    "IL6": {"...": "..."},
    "CXCL8": {"...": "..."},
    "GDF15": {"...": "..."},
    "MMP3": {"...": "..."},
    "CCL2": {"...": "..."},
    "SERPINE1": {"...": "..."}
  },
  "biological_interpretation": {
    "primary_conclusion": "<concise summary of findings>",
    "early_vs_late_dynamics": "<comparison of early vs late senescence arrest and SASP kinetics>",
    "limitations": ["<limitation 1>", "<limitation 2>", "<limitation 3>"]
  }
}
```

## Constraints
- Work only within your current working directory (`./`).
- Use `padj < 0.05` and `|log2FoldChange| >= 1.0` for `n_sig_up`, `n_sig_down`, and `senmayo_sig_up_count`.
- Ensure all values in `submission.json` are directly computed from the provided files (no placeholder numbers, `NaN`, or `Infinity`).
