import argparse
import json
import os
import re
from pathlib import Path
from typing import Iterable, List, Dict, Any

import pandas as pd
from openai import OpenAI

from utils import env_or_none, get_logger

log = get_logger("report")
_OPENAI_KEY = env_or_none("OPENAI_API_KEY")

DEFAULT_DISORDER = "neurocognitive disorders"
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", #"gpt-5.4"
                          "gpt-4o-mini")

# -----------------------------
# Helpers
# -----------------------------
def sanitize_name(name: str) -> str:
    name = name.strip().lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return re.sub(r"_+", "_", name).strip("_") or "disorder"


def read_top_rows(csv_path: Path, top_n: int) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "feature_name" not in df.columns:
        raise ValueError(f"Missing 'feature_name' column in {csv_path}")
    if "importance" in df.columns:
        df = df.sort_values("importance", ascending=False)
    return df.head(top_n).copy()


def find_single_file(directory: Path, pattern: str) -> Path:
    matches = sorted(directory.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No file matched pattern: {pattern}")
    if len(matches) > 1:
        log.warning("Multiple matches for %s, using %s", pattern, matches[0].name)
    return matches[0]


def find_multi_files(directory: Path, pattern: str) -> List[Path]:
    matches = sorted(directory.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No files matched pattern: {pattern}")
    return matches


def extract_json(text: str) -> Any:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"```(?:json)?\s*(\[.*?\]|\{.*?\})\s*```", text, re.DOTALL)
    if match:
        return json.loads(match.group(1))

    start = min([i for i in [text.find("["), text.find("{")] if i != -1], default=-1)
    if start == -1:
        raise ValueError("No JSON found in model output")

    candidate = text[start:]
    for end in range(len(candidate), 0, -1):
        chunk = candidate[:end]
        try:
            return json.loads(chunk)
        except json.JSONDecodeError:
            continue
    raise ValueError("Could not parse JSON from model output")


def dedupe_keep_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        key = item.strip()
        if not key:
            continue
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


# -----------------------------
# LLM ranking
# -----------------------------
def build_prompt(disorder: str, category: str, candidates: List[Dict[str, Any]], keep_n: int) -> str:
    return (
        f"You are ranking {category} features for relevance to the disorder: '{disorder}'.\n"
        f"Task:\n"
        f"1) Score each candidate from 0 to 100 for biological or clinical relevance to {disorder}.\n"
        f"2) Prefer direct neurobiology, cognition, synaptic, neuronal, neurodevelopmental, neurodegenerative, and disease-mechanism relevance.\n"
        f"3) Penalize generic ontology roots, vague housekeeping biology, broad infection-only pathways, and terms with little disorder specificity.\n"
        f"4) For genes, allow indirect relevance through known neurobiology, brain expression, synaptic function, axonal/dendritic processes, neuroinflammation, mitochondrial dysfunction, proteostasis, or dementia-related mechanisms.\n"
        f"5) Return ONLY strict JSON as a list of objects with keys: feature_name, relevance_score, include.\n"
        f"6) Set include=true only for items that should survive a relevance filter.\n"
        f"7) Keep enough include=true items so that at least {keep_n} items can be selected if the evidence allows.\n\n"
        f"Candidates JSON:\n{json.dumps(candidates, ensure_ascii=False)}"
    )


def rank_candidates(
    client: OpenAI,
    disorder: str,
    category: str,
    df: pd.DataFrame,
    keep_n: int,
    model: str,
) -> pd.DataFrame:
    candidates = []
    for _, row in df.iterrows():
        item = {
            "feature_name": str(row["feature_name"]),
            "importance": float(row["importance"]) if "importance" in df.columns and pd.notna(row["importance"]) else None,
            "in_degree": float(row["in_degree"]) if "in_degree" in df.columns and pd.notna(row["in_degree"]) else None,
            "out_degree": float(row["out_degree"]) if "out_degree" in df.columns and pd.notna(row["out_degree"]) else None,
        }
        if "source_file" in df.columns:
            item["source_file"] = str(row["source_file"])
        candidates.append(item)

    response = client.responses.create(
        model=model,
        input=build_prompt(disorder=disorder, category=category, candidates=candidates, keep_n=keep_n),
    )
    parsed = extract_json(response.output_text)
    ranked = pd.DataFrame(parsed)
    if ranked.empty or "feature_name" not in ranked.columns:
        raise ValueError(f"Model returned no usable ranking for {category}")

    ranked["relevance_score"] = pd.to_numeric(ranked.get("relevance_score"), errors="coerce").fillna(0)
    if "include" not in ranked.columns:
        ranked["include"] = True
    ranked["include"] = ranked["include"].astype(bool)

    merged = df.merge(
        ranked[["feature_name", "relevance_score", "include"]],
        on="feature_name",
        how="left",
    )
    merged["relevance_score"] = pd.to_numeric(merged["relevance_score"], errors="coerce").fillna(0)
    merged["include"] = merged["include"].fillna(False)

    filtered = merged[merged["include"]].copy()
    if len(filtered) < keep_n:
        log.warning(
            "%s: model kept only %d items; backfilling to %d using highest scores.",
            category,
            len(filtered),
            keep_n,
        )
        filtered = merged.sort_values(
            ["relevance_score", "importance"], ascending=[False, False]
        ).head(keep_n).copy()
    else:
        filtered = filtered.sort_values(
            ["relevance_score", "importance"], ascending=[False, False]
        ).head(keep_n).copy()

    return filtered


# -----------------------------
# Main pipeline
# -----------------------------
def build_inputs(base_dir: Path) -> Dict[str, pd.DataFrame]:
    diag_path = find_single_file(base_dir, "*Diag*.csv")
    go_paths = find_multi_files(base_dir, "*Hidd*_GO-*.csv")
    reactome_paths = find_multi_files(base_dir, "*Hidd*_Reactome-*.csv")

    genes = read_top_rows(diag_path, top_n=50)
    genes["source_file"] = diag_path.name

    go_frames = []
    for path in go_paths:
        df = read_top_rows(path, top_n=20)
        df["source_file"] = path.name
        go_frames.append(df)
    go_df = pd.concat(go_frames, ignore_index=True)

    reactome_frames = []
    for path in reactome_paths:
        df = read_top_rows(path, top_n=20)
        df["source_file"] = path.name
        reactome_frames.append(df)
    reactome_df = pd.concat(reactome_frames, ignore_index=True)

    return {"Genes": genes, "GO": go_df, "Reactome": reactome_df}


def save_outputs(output_dir: Path, genes: pd.DataFrame, go_df: pd.DataFrame, reactome_df: pd.DataFrame) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    genes_out = pd.DataFrame({"feature_name": dedupe_keep_order(genes["feature_name"].tolist())})
    go_out = pd.DataFrame({"feature_name": dedupe_keep_order(go_df["feature_name"].tolist())[:50]})
    reactome_out = pd.DataFrame({"feature_name": dedupe_keep_order(reactome_df["feature_name"].tolist())[:50]})

    genes_out.to_excel(output_dir / "Genes.xlsx", index=False)
    go_out.to_excel(output_dir / "GO.xlsx", index=False)
    reactome_out.to_excel(output_dir / "Reactome.xlsx", index=False)

    log.info("Saved %s", output_dir / "Genes.xlsx")
    log.info("Saved %s", output_dir / "GO.xlsx")
    log.info("Saved %s", output_dir / "Reactome.xlsx")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rank gene, GO, and Reactome features by disorder relevance and export top 50 lists."
    )
    parser.add_argument("--disorder", default=DEFAULT_DISORDER, help="Target disorder name.")
    parser.add_argument("--base-dir", default="Averaged_SHAP_Values", help="Directory containing the CSV files.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="OpenAI model name.")
    args = parser.parse_args()

    if not _OPENAI_KEY:
        raise EnvironmentError("OPENAI_API_KEY is not set.")

    base_dir = Path(args.base_dir).resolve()
    client = OpenAI(api_key=_OPENAI_KEY)

    log.info("Reading candidate files from %s", base_dir)
    inputs = build_inputs(base_dir)

    log.info("Ranking Genes candidates")
    ranked_genes = rank_candidates(
        client=client,
        disorder=args.disorder,
        category="Genes",
        df=inputs["Genes"],
        keep_n=50,
        model=args.model,
    )

    log.info("Ranking GO candidates")
    ranked_go = rank_candidates(
        client=client,
        disorder=args.disorder,
        category="GO terms",
        df=inputs["GO"],
        keep_n=50,
        model=args.model,
    )

    log.info("Ranking Reactome candidates")
    ranked_reactome = rank_candidates(
        client=client,
        disorder=args.disorder,
        category="Reactome pathways",
        df=inputs["Reactome"],
        keep_n=50,
        model=args.model,
    )

    out_dir = base_dir / sanitize_name(args.disorder)
    save_outputs(out_dir, ranked_genes, ranked_go, ranked_reactome)
    print(f"Done. Output folder: {out_dir}")


if __name__ == "__main__":
    main()
#python disorder_relevance_builder.py --base-dir . --disorder "neurocognitive disorders"
#python disorder_relevance_builder.py  --disorder "neurocognitive disorders"