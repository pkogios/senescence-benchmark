"""Step 1: load data, map IDs, filter, normalize, run DESeq2-style DE (pydeseq2).
Writes intermediate tables to ./results/. Run with: python -I analysis_step1.py
"""
import os
import numpy as np
import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

os.makedirs("results", exist_ok=True)

# ---------- 1. Counts: row 1 = BAM names, row 2 = header (Geneid, Sample 1..9)
raw = pd.read_csv("data/GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz", sep="\t",
                  header=None, skiprows=1, dtype=str, compression="gzip")
raw.columns = raw.iloc[0]
raw = raw.iloc[1:].reset_index(drop=True)
# Column order (verified): pro1-3, early_sen1-3, deep_sen1-3 -> metadata order of GSM IDs
meta = pd.read_csv("data/sample_metadata.csv", dtype=str)
gsm_order = meta["gsm_id"].tolist()
sample_cols = [c for c in raw.columns if c.startswith("Sample ")]
assert len(sample_cols) == 9
counts_all = raw[sample_cols].astype(np.int64)
counts_all.columns = gsm_order
counts_all.index = raw["Geneid"].values

# ---------- 2. Entrez -> HGNC symbol
mp = pd.read_csv("data/hgnc_entrez_to_symbol.tsv", sep="\t", dtype=str)
e2s = dict(zip(mp["entrez_id"], mp["symbol"]))
mapped_mask = counts_all.index.isin(list(e2s.keys()))
unmapped_entrez_count = int((~mapped_mask).sum())
counts = counts_all[mapped_mask].copy()
counts.index = [e2s[e] for e in counts.index]
dup_sym = counts.index.duplicated().sum()
assert dup_sym == 0, dup_sym
print("raw entrez rows:", counts_all.shape[0], "unmapped:", unmapped_entrez_count,
      "mapped:", counts.shape[0])

# ---------- 3. Low-count filter: CPM >= 1 in >= 3 samples (smallest group size)
lib = counts_all.sum(axis=0)  # library size over all assigned reads
cpm = counts.div(lib[gsm_order].values, axis=1) * 1e6
keep = (cpm >= 1.0).sum(axis=1) >= 3
counts_f = counts[keep]
print("genes after CPM>=1 in>=3 samples:", counts_f.shape[0])

# ---------- 4. SenMayo membership
senmayo = [l.strip() for l in open("data/senmayo_genes.txt") if l.strip()]
sm_in_matrix = [g for g in senmayo if g in counts.index]
sm_tested = [g for g in senmayo if g in counts_f.index]
print("SenMayo: total", len(senmayo), "in matrix", len(sm_in_matrix), "tested", len(sm_tested))
pd.Series(sm_tested).to_csv("results/senmayo_tested.txt", index=False, header=False)

# ---------- 5. pydeseq2 (median-of-ratios size factors, NB GLM, Wald test)
samples = meta.set_index("gsm_id")
samples["condition"] = pd.Categorical(samples["condition"],
                                      categories=["proliferating", "early_senescent", "late_senescent"])
dds = DeseqDataSet(counts=counts_f.T, metadata=samples[["condition"]], design="~condition",
                   quiet=True)
dds.deseq2()
size_factors = pd.Series(dds.obs["size_factors"].values, index=dds.obs_names)
size_factors.to_csv("results/size_factors.csv", header=["size_factor"])
normed = pd.DataFrame(dds.layers["normed_counts"], index=dds.obs_names, columns=dds.var_names).T
normed.to_csv("results/normalized_counts.csv")

contrasts = {
    "late_vs_proliferating": ["condition", "late_senescent", "proliferating"],
    "early_vs_proliferating": ["condition", "early_senescent", "proliferating"],
    "late_vs_early": ["condition", "late_senescent", "early_senescent"],
}
for name, ctr in contrasts.items():
    st = DeseqStats(dds, contrast=ctr, quiet=True)
    st.summary()
    res = st.results_df.copy()
    res.to_csv(f"results/de_{name}.csv")
    print(name, "tested:", res.shape[0], "NA padj:", res["padj"].isna().sum())

# ---------- 6. Save metadata for step 2
pd.Series({"unmapped_entrez_count": unmapped_entrez_count,
           "n_raw_rows": counts_all.shape[0],
           "n_mapped_rows": counts.shape[0],
           "n_expressed_tested": counts_f.shape[0],
           "n_senmayo_total": len(senmayo),
           "n_senmayo_in_matrix": len(sm_in_matrix),
           "n_senmayo_tested": len(sm_tested)}).to_csv("results/run_stats.csv", header=["value"])
print("done")
