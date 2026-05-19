"""
Evaluation metrics for ablation analysis across pipeline modes.

Extracts deterministic, comparable metrics from ReportOutput objects so
that different pipeline configurations can be compared quantitatively.

Produces two outputs:
  - entity_metrics.csv   — per-entity row with all features and scores
  - evaluation_summary.csv — one row per pipeline mode with aggregate stats

Designed for scientific manuscript tables / supplementary material.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from models import (
    EvidenceClaim, EvidenceLevel, PipelineMode, ReportOutput,
)
from utils import get_logger

log = get_logger("evaluation")


# ---------------------------------------------------------------------------
# Per-entity metric extraction
# ---------------------------------------------------------------------------
def _entity_row(ev, mode: str) -> Dict[str, Any]:
    """Build a flat dict of metrics for one entity in one mode."""
    s = ev.evidence_score
    return {
        "mode": mode,
        "entity": ev.entity,
        "entity_type": ev.entity_type,
        "evidence_level": ev.evidence_level.value if hasattr(ev.evidence_level, "value") else str(ev.evidence_level),
        # Composite score and features
        "composite": s.composite if s else "",
        "lit_count": s.lit_count if s else "",
        "lit_max_relevance": s.lit_max_relevance if s else "",
        "lit_mean_relevance": s.lit_mean_relevance if s else "",
        "disgenet_score": s.disgenet_score if s else "",
        "opentargets_score": s.opentargets_score if s else "",
        "clinical_trial": s.clinical_trial if s else "",
        "graph_degree": s.graph_degree if s else "",
        "cross_view_support": s.cross_view_support if s else "",
        # Counts
        "n_papers": len(ev.papers),
        "n_disease_assoc": len(ev.disease_associations),
        "n_opentargets": len(ev.opentargets_evidence),
        "n_clinical_trials": len(ev.clinical_trials),
        "n_graph_neighbors": len(ev.graph_neighbors),
        # Best paper scores
        "best_relevance": max((p.relevance_score for p in ev.papers), default=0),
        "best_similarity": max((p.similarity_score for p in ev.papers), default=0),
        "best_final": max((p.final_score for p in ev.papers), default=0),
        "best_selection": max(
            (p.selection_score if p.selection_score else p.final_score
             for p in ev.papers), default=0),
        # Evidence type distribution (semicolon-separated for CSV)
        "evidence_types": ";".join(
            f"{t}={c}" for t, c in
            Counter(p.evidence_type for p in ev.papers if p.evidence_type).most_common()
        ),
    }


def extract_entity_metrics(result: ReportOutput) -> List[Dict[str, Any]]:
    """Extract per-entity metrics from a single pipeline run."""
    rows = []
    for ev in result.entity_evidence:
        rows.append(_entity_row(ev, result.pipeline_mode))
    return rows


# ---------------------------------------------------------------------------
# Mode-level summary extraction
# ---------------------------------------------------------------------------
def extract_mode_summary(result: ReportOutput) -> Dict[str, Any]:
    """
    Extract aggregate metrics for one pipeline mode.

    Metrics are chosen to be meaningful across all modes (including
    modes without graph or LLM). Absent components produce 0 / empty
    values rather than N/A, so the CSV stays rectangular.
    """
    mode = result.pipeline_mode
    entities = result.entity_evidence
    n_ent = len(entities)

    # --- Evidence level distribution ---
    level_counts = Counter(
        ev.evidence_level.value if hasattr(ev.evidence_level, "value")
        else str(ev.evidence_level)
        for ev in entities
    )

    # --- Composite score statistics ---
    composites = [
        ev.evidence_score.composite
        for ev in entities if ev.evidence_score
    ]
    mean_comp = sum(composites) / len(composites) if composites else 0
    max_comp = max(composites) if composites else 0
    min_comp = min(composites) if composites else 0

    # --- Literature coverage ---
    total_papers = sum(len(ev.papers) for ev in entities)
    entities_with_papers = sum(1 for ev in entities if ev.papers)
    all_relevance = [
        p.relevance_score for ev in entities for p in ev.papers
    ]
    mean_relevance = (
        sum(all_relevance) / len(all_relevance) if all_relevance else 0
    )

    # --- Database coverage ---
    entities_with_disgenet = sum(
        1 for ev in entities if ev.disease_associations
    )
    entities_with_ot = sum(
        1 for ev in entities if ev.opentargets_evidence
    )
    entities_with_trials = sum(
        1 for ev in entities if ev.clinical_trials
    )

    # --- Graph metrics (0 for non-graph modes) ---
    n_graph_nodes = len(result.graph_nodes)
    n_graph_edges = len(result.graph_edges)
    graph_degrees = [
        ev.evidence_score.graph_degree
        for ev in entities if ev.evidence_score
    ]
    mean_graph_degree = (
        sum(graph_degrees) / len(graph_degrees) if graph_degrees else 0
    )
    cross_views = [
        ev.evidence_score.cross_view_support
        for ev in entities if ev.evidence_score
    ]
    mean_cross_view = (
        sum(cross_views) / len(cross_views) if cross_views else 0
    )

    # --- LLM synthesis counts (0 for non-LLM modes) ---
    n_diagnostic = len(result.diagnostic_relevance)
    n_therapeutic = len(result.therapeutic_relevance)
    n_themes = len(result.biological_themes)
    n_novelty = len(result.novelty_classifications)
    n_claims = len(result.claim_table)

    # --- Diagnostic category distribution ---
    diag_cats = Counter(dr.category for dr in result.diagnostic_relevance)
    ther_cats = Counter(tr.category for tr in result.therapeutic_relevance)

    # --- Claim confidence distribution ---
    claim_conf = Counter(c.confidence for c in result.claim_table)

    # --- Verification metrics (0 for non-verification modes) ---
    # Count verification issues from structured flags
    v_invalid_pmids = sum(
        len(dr.verification.invalid_pmids)
        for dr in result.diagnostic_relevance
    ) + sum(
        len(tr.verification.invalid_pmids)
        for tr in result.therapeutic_relevance
    ) + sum(
        len(c.verification.invalid_pmids)
        for c in result.claim_table
    )
    v_invalid_drugs = sum(
        len(tr.verification.invalid_drugs)
        for tr in result.therapeutic_relevance
    )
    v_invalid_trials = sum(
        len(tr.verification.invalid_trials)
        for tr in result.therapeutic_relevance
    )
    v_claims_downgraded = sum(
        1 for c in result.claim_table if c.verification.confidence_downgraded
    )

    # --- Weak entities ---
    n_weak = sum(
        1 for ev in entities
        if (ev.evidence_score and ev.evidence_score.is_weak)
        or ev.evidence_level == EvidenceLevel.WEAK
    )

    # --- Retrieved paper totals ---
    n_retrieved = len(result.retrieved_papers)
    n_filtered = len(result.filtered_papers)
    unique_pmids = len({
        p.pmid for p in result.filtered_papers if p.pmid
    })

    return {
        "mode": mode,
        # Entity counts
        "n_entities": n_ent,
        "n_genes": sum(1 for ev in entities if ev.entity_type == "gene"),
        "n_go_terms": sum(1 for ev in entities if ev.entity_type == "go_term"),
        "n_pathways": sum(1 for ev in entities if ev.entity_type == "pathway"),
        # Evidence level distribution
        "n_direct": level_counts.get("direct", 0),
        "n_pathway_level": level_counts.get("pathway_level", 0),
        "n_inferred": level_counts.get("inferred", 0),
        "n_weak": level_counts.get("weak_or_missing", 0),
        "n_weak_detected": n_weak,
        # Composite scores
        "mean_composite": round(mean_comp, 4),
        "max_composite": round(max_comp, 4),
        "min_composite": round(min_comp, 4),
        # Literature
        "n_papers_retrieved": n_retrieved,
        "n_papers_filtered": n_filtered,
        "n_unique_pmids": unique_pmids,
        "total_entity_papers": total_papers,
        "entities_with_papers": entities_with_papers,
        "mean_relevance_score": round(mean_relevance, 2),
        # Database coverage
        "entities_with_disgenet": entities_with_disgenet,
        "entities_with_opentargets": entities_with_ot,
        "entities_with_trials": entities_with_trials,
        # Graph
        "n_graph_nodes": n_graph_nodes,
        "n_graph_edges": n_graph_edges,
        "mean_graph_degree": round(mean_graph_degree, 4),
        "mean_cross_view_support": round(mean_cross_view, 4),
        # LLM synthesis
        "n_diagnostic_assessments": n_diagnostic,
        "n_therapeutic_assessments": n_therapeutic,
        "n_themes": n_themes,
        "n_novelty_classifications": n_novelty,
        "n_claims": n_claims,
        # Diagnostic categories
        "diag_established": diag_cats.get("established diagnostic relevance", 0),
        "diag_stratification": diag_cats.get("possible stratification relevance", 0),
        "diag_exploratory": diag_cats.get("exploratory diagnostic relevance", 0),
        "diag_insufficient": diag_cats.get("insufficient evidence", 0),
        # Therapeutic categories
        "ther_established": ther_cats.get("established therapeutic relevance", 0),
        "ther_emerging": ther_cats.get("emerging clinical relevance", 0),
        "ther_preclinical": ther_cats.get("preclinical/mechanistic relevance", 0),
        "ther_hypothesis": ther_cats.get("plausible but weak treatment hypothesis", 0),
        "ther_none": ther_cats.get("no meaningful treatment evidence", 0),
        # Claim confidence
        "claims_high": claim_conf.get("high", 0),
        "claims_moderate": claim_conf.get("moderate", 0),
        "claims_low": claim_conf.get("low", 0),
        "claims_speculative": claim_conf.get("speculative", 0),
        # Verification
        "verification_invalid_pmids": v_invalid_pmids,
        "verification_invalid_drugs": v_invalid_drugs,
        "verification_invalid_trials": v_invalid_trials,
        "verification_claims_downgraded": v_claims_downgraded,
    }


# ---------------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------------
def write_entity_csv(
    rows: List[Dict[str, Any]],
    output_path: str | Path,
) -> str:
    """Write per-entity metrics to CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        log.warning("No entity rows to write")
        return str(output_path)

    fieldnames = list(rows[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    log.info(f"Entity metrics CSV: {output_path} ({len(rows)} rows)")
    return str(output_path)


def write_summary_csv(
    summaries: List[Dict[str, Any]],
    output_path: str | Path,
) -> str:
    """Write mode-level summary to CSV. One row per mode."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not summaries:
        log.warning("No summaries to write")
        return str(output_path)

    fieldnames = list(summaries[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)

    log.info(f"Evaluation summary CSV: {output_path} ({len(summaries)} rows)")
    return str(output_path)


# ---------------------------------------------------------------------------
# Single-run evaluation (called from main.py per mode)
# ---------------------------------------------------------------------------
def evaluate_single_run(
    result: ReportOutput,
    output_dir: str | Path,
) -> Dict[str, Any]:
    """
    Extract and save evaluation metrics for a single pipeline run.

    Saves:
      - entity_metrics.csv  (per-entity detail)
      - evaluation_summary.csv (single-row summary for this mode)

    Returns the summary dict.
    """
    output_dir = Path(output_dir)

    entity_rows = extract_entity_metrics(result)
    write_entity_csv(entity_rows, output_dir / "entity_metrics.csv")

    summary = extract_mode_summary(result)
    write_summary_csv([summary], output_dir / "evaluation_summary.csv")

    return summary


# ---------------------------------------------------------------------------
# Multi-mode comparison (called from run_ablation.py)
# ---------------------------------------------------------------------------
def evaluate_ablation(
    results: Dict[str, ReportOutput],
    output_dir: str | Path,
) -> str:
    """
    Compare results across pipeline modes for ablation analysis.

    Args:
        results: {mode_name: ReportOutput} from each pipeline run
        output_dir: where to write combined outputs

    Saves:
      - ablation_entity_metrics.csv  (all entities, all modes)
      - ablation_summary.csv          (one row per mode)
      - ablation_summary.json         (same, machine-readable)

    Returns path to the summary CSV.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect per-entity metrics across all modes
    all_entity_rows: List[Dict[str, Any]] = []
    all_summaries: List[Dict[str, Any]] = []

    # Process in mode order
    mode_order = [m.value for m in PipelineMode]
    for mode_name in mode_order:
        if mode_name not in results:
            continue
        result = results[mode_name]
        all_entity_rows.extend(extract_entity_metrics(result))
        all_summaries.append(extract_mode_summary(result))

    # Write combined outputs
    write_entity_csv(
        all_entity_rows,
        output_dir / "ablation_entity_metrics.csv",
    )
    summary_path = write_summary_csv(
        all_summaries,
        output_dir / "ablation_summary.csv",
    )

    # JSON version for programmatic use
    json_path = output_dir / "ablation_summary.json"
    json_path.write_text(
        json.dumps(all_summaries, indent=2),
        encoding="utf-8",
    )
    log.info(f"Ablation JSON: {json_path}")

    # Print comparison table to console
    _print_comparison(all_summaries)

    return summary_path


def _print_comparison(summaries: List[Dict[str, Any]]) -> None:
    """Print a compact comparison table to stdout."""
    if not summaries:
        return

    # Key metrics for the comparison table
    key_cols = [
        ("mode", "Mode", 38),
        ("n_entities", "Ent", 4),
        ("n_direct", "DIR", 4),
        ("n_pathway_level", "PWY", 4),
        ("n_inferred", "INF", 4),
        ("n_weak", "WK", 4),
        ("mean_composite", "Comp", 6),
        ("total_entity_papers", "Pap", 4),
        ("n_graph_nodes", "Nodes", 6),
        ("n_graph_edges", "Edges", 6),
        ("n_diagnostic_assessments", "Diag", 5),
        ("n_therapeutic_assessments", "Ther", 5),
        ("n_claims", "Clm", 4),
        ("verification_invalid_pmids", "vPM", 4),
    ]

    header = " | ".join(label.ljust(width) for _, label, width in key_cols)
    sep = "-+-".join("-" * width for _, _, width in key_cols)

    print(f"\n{'=' * 60}")
    print("ABLATION COMPARISON")
    print(f"{'=' * 60}")
    print(header)
    print(sep)

    for s in summaries:
        row = " | ".join(
            str(s.get(key, "")).ljust(width)
            for key, _, width in key_cols
        )
        print(row)

    print(f"{'=' * 60}\n")
