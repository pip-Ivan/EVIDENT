"""
Load feature inputs (genes, GO terms, pathways) from Excel files.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd

from models import FeatureInputs
from utils import get_logger

log = get_logger("data_loader")


def _read_feature_column(path: Path, top_k: int = 10) -> List[str]:
    """Read `feature_name` column, clean, deduplicate, return top-k."""
    df = pd.read_excel(path)
    if "feature_name" not in df.columns:
        raise ValueError(f"'feature_name' column not found in {path.name}. "
                         f"Available columns: {list(df.columns)}")
    series = (
        df["feature_name"]
        .dropna()
        .astype(str)
        .str.strip()
        .loc[lambda s: s != ""]
        .drop_duplicates()
        .head(top_k)
    )
    return series.tolist()


def load_feature_inputs(base_dir: str, top_k: int = 10) -> FeatureInputs:
    """
    Load first `top_k` feature_name values from each Excel file.

    Expected directory structure:
        <base_dir>/
            Genes.xlsx
            GO.xlsx
            Reactome.xlsx
    """
    base = Path(base_dir)
    if not base.is_dir():
        raise FileNotFoundError(f"Directory not found: {base}")

    files = {
        "genes": base / "Genes.xlsx",
        "go_terms": base / "GO.xlsx",
        "pathways": base / "Reactome.xlsx",
    }

    for name, path in files.items():
        if not path.exists():
            raise FileNotFoundError(f"Required file missing: {path}")

    genes = _read_feature_column(files["genes"], top_k)
    go_terms = _read_feature_column(files["go_terms"], top_k)
    pathways = _read_feature_column(files["pathways"], top_k)

    # Disease name derived from folder name
    disease = base.name.replace("_", " ").strip()

    log.info(f"Loaded {len(genes)} genes, {len(go_terms)} GO terms, "
             f"{len(pathways)} pathways from '{base.name}'")

    return FeatureInputs(
        genes=genes,
        go_terms=go_terms,
        pathways=pathways,
        disease=disease,
    )
