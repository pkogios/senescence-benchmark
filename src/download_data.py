"""Download and prepare GSE109700 bulk RNA-seq counts and MSigDB SAUL_SEN_MAYO."""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
TASK_DATA_DIR = PROJECT_ROOT / "task" / "data"

GEO_COUNTS_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE109nnn/GSE109700/suppl/"
    "GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz"
)
GEO_GSM_SOFT_URL = (
    "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi"
    "?acc=GSE109700&targ=gsm&form=text&view=brief"
)
HGNC_URL = "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"
SENMAYO_URL = (
    "https://www.gsea-msigdb.org/gsea/msigdb/human/download_geneset.jsp"
    "?geneSetName=SAUL_SEN_MAYO&fileType=json"
)
MSIGDB_HALLMARK_URL = "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2024.1.Hs/h.all.v2024.1.Hs.symbols.gmt"
MSIGDB_GOBP_URL = "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2024.1.Hs/c5.go.bp.v2024.1.Hs.symbols.gmt"

# Expected SHA256 checksums for static GEO and MSigDB files
EXPECTED_SHA256 = {
    "GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz": "65876f55421ebe250091023f22573d4ca25f01a71ba70fa766415dad1d76621f",
    "GSE109700_gsm.soft.txt": "a679138b1f8fff1a1bcce8a3c7a1904fd3514e53a9282ea57b11e3f57cdf9101",
    "SAUL_SEN_MAYO.json": "4716e3238ea4a82e65f09ee05dfe073dcfa428e95c307a7e1c3044431a8559e9",
    "h.all.v2024.1.Hs.symbols.gmt": "ee2463540042078bfa3f67828e1e223bb354446d9fbb4d22845866835ba5c772",
    "c5.go.bp.v2024.1.Hs.symbols.gmt": "71df041c352cc810c11847db328bb94925c5448a009f310d224f2e8baa60b792",
}

SELECTED_GOBP_SETS = {"GOBP_SYNAPSE_ASSEMBLY", "GOBP_RESPONSE_TO_TYPE_I_INTERFERON"}


def sha256_file(path: Path) -> str:
    """Compute hex SHA256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_if_missing(url: str, dest: Path, timeout: int = 60) -> tuple[Path, str]:
    """Download URL to dest unless cached locally, then verify static SHA256 if pinned."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not (dest.exists() and dest.stat().st_size > 0):
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        dest.write_bytes(resp.content)

    digest = sha256_file(dest)
    expected = EXPECTED_SHA256.get(dest.name)
    if expected is not None and digest != expected:
        raise ValueError(
            f"SHA256 mismatch for {dest.name}: expected {expected}, got {digest}"
        )
    return dest, digest


def parse_gsm_metadata(soft_text: str) -> pd.DataFrame:
    """Parse brief SOFT text for GSE109700 into a clean sample metadata table."""
    records: list[dict[str, str]] = []
    cur: dict[str, str] = {}
    for line in soft_text.splitlines():
        if line.startswith("^SAMPLE = "):
            if cur:
                records.append(cur)
            cur = {"gsm_id": line.split(" = ", 1)[1].strip()}
        elif line.startswith("!Sample_title = "):
            cur["geo_title"] = line.split(" = ", 1)[1].strip()
        elif line.startswith("!Sample_source_name_ch1 = "):
            cur["source"] = line.split(" = ", 1)[1].strip()
        elif line.startswith("!Sample_growth_protocol_ch1 = "):
            cur["growth_protocol"] = line.split(" = ", 1)[1].strip()
        elif line.startswith("!Sample_characteristics_ch1 = "):
            val = line.split(" = ", 1)[1].strip()
            if ": " in val:
                k, v = val.split(": ", 1)
                cur[k.strip().replace(" ", "_")] = v.strip()
    if cur:
        records.append(cur)

    df = pd.DataFrame(records)
    state_map = {
        "proliferating": "proliferating",
        "early senescent": "early_senescent",
        "late senescent": "late_senescent",
    }
    df["condition"] = df["state"].map(state_map)
    if df["condition"].isna().any():
        raise ValueError(f"Unmapped sample states found: {df['state'].tolist()}")
    df["binary_status"] = df["condition"].map(
        lambda c: "proliferating" if c == "proliferating" else "senescent"
    )
    df["replicate"] = df.groupby("condition").cumcount() + 1
    if "cell_type" in df.columns:
        df = df.rename(columns={"cell_type": "geo_cell_type"})
    return df


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    TASK_DATA_DIR.mkdir(parents=True, exist_ok=True)

    counts_gz, counts_sha = download_if_missing(
        GEO_COUNTS_URL, RAW_DIR / "GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz"
    )
    soft_path, soft_sha = download_if_missing(
        GEO_GSM_SOFT_URL, RAW_DIR / "GSE109700_gsm.soft.txt"
    )
    hgnc_path, hgnc_sha = download_if_missing(
        HGNC_URL, RAW_DIR / "hgnc_complete_set.txt"
    )
    senmayo_path, sm_sha = download_if_missing(
        SENMAYO_URL, RAW_DIR / "SAUL_SEN_MAYO.json"
    )
    hallmark_path, hallmark_sha = download_if_missing(
        MSIGDB_HALLMARK_URL, RAW_DIR / "h.all.v2024.1.Hs.symbols.gmt"
    )
    gobp_path, gobp_sha = download_if_missing(
        MSIGDB_GOBP_URL, RAW_DIR / "c5.go.bp.v2024.1.Hs.symbols.gmt"
    )

    # Parse metadata
    meta = parse_gsm_metadata(soft_path.read_text(encoding="utf-8"))

    # Read raw featureCounts table (row 0 is BAM header, row 1 is Geneid + Sample 1..9)
    with gzip.open(counts_gz, "rt", encoding="utf-8") as fh:
        bam_header = fh.readline().strip().split("\t")
    raw_df = pd.read_csv(counts_gz, sep="\t", skiprows=1)
    sample_cols = [c for c in raw_df.columns if c != "Geneid"]
    if len(sample_cols) != len(meta):
        raise ValueError(f"Expected {len(meta)} sample columns, got {len(sample_cols)}")

    # Verify BAM order matches GSM order (pro1-3, early_sen1-3, deep_sen1-3)
    expected_prefixes = [
        "pro1", "pro2", "pro3",
        "early_sen1", "early_sen2", "early_sen3",
        "deep_sen1", "deep_sen2", "deep_sen3",
    ]
    for bam, pref in zip(bam_header, expected_prefixes):
        if not bam.startswith(pref):
            raise ValueError(f"Unexpected BAM column order: {bam} vs {pref}")

    meta["original_column"] = sample_cols
    meta["bam_file"] = bam_header
    col_rename = dict(zip(sample_cols, meta["gsm_id"]))

    raw_entrez = raw_df.rename(columns=col_rename).set_index("Geneid")
    raw_entrez.index = raw_entrez.index.astype(str)
    raw_entrez.to_csv(PROC_DIR / "counts_raw_entrez.csv")

    # Map Entrez IDs to official HGNC symbols
    hgnc = pd.read_csv(
        hgnc_path,
        sep="\t",
        usecols=["symbol", "entrez_id"],
        low_memory=False,
    ).dropna(subset=["entrez_id", "symbol"])
    hgnc["entrez_id"] = hgnc["entrez_id"].astype(int).astype(str)
    hgnc = hgnc.drop_duplicates(subset=["entrez_id"]).sort_values("entrez_id")
    entrez_to_symbol = dict(zip(hgnc["entrez_id"], hgnc["symbol"]))

    mapped = raw_entrez.copy()
    mapped["gene_symbol"] = mapped.index.map(entrez_to_symbol)
    n_total_entrez = int(len(mapped))
    total_raw_counts = int(raw_entrez.values.sum())

    unmapped_mask = mapped["gene_symbol"].isna()
    n_unmapped_entrez = int(unmapped_mask.sum())
    unmapped_counts_df = raw_entrez.loc[unmapped_mask].astype(int)
    unmapped_counts = int(unmapped_counts_df.values.sum())
    unmapped_counts_df.to_csv(PROC_DIR / "counts_unmapped_entrez.csv")

    mapped = mapped.dropna(subset=["gene_symbol"])
    n_mapped_rows = int(len(mapped))
    sym_counts = mapped.groupby("gene_symbol", sort=True).sum().astype(int)
    n_multi_entrez_collapsed = int(n_mapped_rows - len(sym_counts))

    sym_counts.to_csv(PROC_DIR / "counts_symbol.csv")
    meta.to_csv(PROC_DIR / "sample_metadata.csv", index=False)

    # Parse SenMayo gene list from MSigDB JSON
    sm_json = json.loads(senmayo_path.read_text(encoding="utf-8"))
    senmayo_genes = sm_json["SAUL_SEN_MAYO"]["geneSymbols"]
    (PROC_DIR / "senmayo_genes.txt").write_text("\n".join(senmayo_genes) + "\n", encoding="utf-8")

    # Build frozen MSigDB v2024.1.Hs GMT (all 50 Hallmark + selected GO:BP sets)
    gmt_lines = [line.strip() for line in hallmark_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for line in gobp_path.read_text(encoding="utf-8").splitlines():
        if line.strip() and line.split("\t", 1)[0] in SELECTED_GOBP_SETS:
            gmt_lines.append(line.strip())
    gmt_text = "\n".join(gmt_lines) + "\n"
    (PROC_DIR / "msigdb_v2024_1_gene_sets.gmt").write_text(gmt_text, encoding="utf-8")

    # Populate isolated task/data directory with RAW uncleaned inputs for data-wrangling evaluation
    stale_counts = TASK_DATA_DIR / "counts.csv"
    if stale_counts.exists():
        stale_counts.unlink()

    shutil.copy2(counts_gz, TASK_DATA_DIR / counts_gz.name)
    hgnc[["entrez_id", "symbol"]].to_csv(
        TASK_DATA_DIR / "hgnc_entrez_to_symbol.tsv", sep="\t", index=False
    )
    task_meta = meta[
        ["gsm_id", "geo_title", "condition", "replicate", "geo_cell_type", "molecule", "growth_protocol"]
    ].copy()
    task_meta.to_csv(TASK_DATA_DIR / "sample_metadata.csv", index=False)
    shutil.copy2(PROC_DIR / "senmayo_genes.txt", TASK_DATA_DIR / "senmayo_genes.txt")
    (TASK_DATA_DIR / "msigdb_v2024_1_gene_sets.gmt").write_text(gmt_text, encoding="utf-8")

    n_sm_overlap = sum(g in sym_counts.index for g in senmayo_genes)
    summary = {
        "geo_accession": "GSE109700",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "raw_sha256": {
            "counts_gz": counts_sha,
            "gsm_soft": soft_sha,
            "hgnc_complete_set": hgnc_sha,
            "saul_sen_mayo": sm_sha,
            "msigdb_hallmark_v2024_1": hallmark_sha,
            "msigdb_gobp_v2024_1": gobp_sha,
        },
        "samples": int(len(meta)),
        "raw_entrez_rows": n_total_entrez,
        "hgnc_mapped_rows": n_mapped_rows,
        "unmapped_entrez_rows": n_unmapped_entrez,
        "unmapped_entrez_pct_rows": round(100.0 * n_unmapped_entrez / n_total_entrez, 3),
        "total_raw_counts": total_raw_counts,
        "unmapped_counts": unmapped_counts,
        "unmapped_counts_pct": round(100.0 * unmapped_counts / total_raw_counts, 4),
        "multi_entrez_collapsed": n_multi_entrez_collapsed,
        "unique_hgnc_symbols": int(len(sym_counts)),
        "senmayo_msigdb_count": int(len(senmayo_genes)),
        "senmayo_present_in_counts": int(n_sm_overlap),
    }
    (PROC_DIR / "download_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
