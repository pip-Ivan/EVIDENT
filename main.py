"""
Biological Explainability Report Generator — Main Pipeline

Supports five ablation / experiment modes (each adds one component):

  retrieval_only                — retrieve evidence, no classification
  retrieval_rules               — retrieve + rule-based evidence classification
  retrieval_graph_rules         — retrieve + graph + rule-based classification
  retrieval_graph_llm           — retrieve + graph + LLM synthesis (default)
  retrieval_graph_llm_verification — full pipeline + verification pass

Usage:
    python main.py                                    # default (retrieval_graph_llm)
    python main.py --mode retrieval_only              # retrieval baseline
    python main.py --mode retrieval_rules             # rules ablation
    python main.py --mode retrieval_graph_rules        # graph + rules ablation
    python main.py --mode retrieval_graph_llm_verification  # with verification
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime

from data_loader import load_feature_inputs
from disgenet_client import fetch_disease_associations
from opentargets_client import fetch_opentargets_evidence
from clinicaltrials_client import fetch_clinical_trials
from diagnostic_evidence import synthesize_diagnostic_relevance
from therapeutic_evidence import synthesize_therapeutic_relevance
from graph_builder import (
    build_bio_knowledge_graph,
    detect_weak_entities,
    graph_to_serializable,
    summarize_entity_evidence,
)
from models import (
    ClinicalTrialRecord, DiseaseAssociation, EntityEvidence,
    OpenTargetsEvidence, Paper, PipelineMode, ReportOutput,
)
from pubmed_client import rank_papers, search_pubmed
from evaluation import evaluate_single_run
from report_generator import generate_explainability_report, generate_html_report
from verification import verify_outputs
from utils import get_logger

log = get_logger("main")


# ---------------------------------------------------------------------------
# Shared retrieval steps (used by ALL modes)
# ---------------------------------------------------------------------------
def retrieve_literature(
    genes: List[str],
    go_terms: List[str],
    pathways: List[str],
    disease: str,
    max_papers: int = 10,
    top_k: int = 5,
) -> tuple[Dict[str, List[Paper]], List[Paper], List[Paper]]:
    """Stage 1: Entity-centric PubMed retrieval + ranking."""
    all_retrieved: List[Paper] = []
    all_filtered: List[Paper] = []
    entity_papers: Dict[str, List[Paper]] = {}

    entities = (
        [(g, "gene") for g in genes]
        + [(go, "go_term") for go in go_terms]
        + [(pw, "pathway") for pw in pathways]
    )

    log.info(f"Retrieving literature for {len(entities)} entities x '{disease}'")

    for entity, etype in entities:
        papers = search_pubmed(entity=entity, entity_type=etype,
                               disease=disease, max_results=max_papers)
        all_retrieved.extend(papers)

        filtered = rank_papers(papers, disease, entity, top_k=top_k)
        all_filtered.extend(filtered)
        entity_papers[entity] = filtered

    log.info(f"Retrieved {len(all_retrieved)} papers total, "
             f"kept {len(all_filtered)} after filtering")
    return entity_papers, all_retrieved, all_filtered


def retrieve_database_evidence(
    disease: str, genes: List[str],
) -> tuple[
    Dict[str, List[DiseaseAssociation]],
    Dict[str, OpenTargetsEvidence],
    Dict[str, List[ClinicalTrialRecord]],
]:
    """Stages 2–4: DisGeNET + Open Targets + ClinicalTrials.gov."""
    log.info(f"Fetching DisGeNET associations for {len(genes)} genes")
    associations = fetch_disease_associations(disease, genes)

    log.info(f"Fetching Open Targets evidence for {len(genes)} genes")
    opentargets = fetch_opentargets_evidence(disease, genes)

    log.info(f"Fetching ClinicalTrials.gov for {len(genes)} genes")
    clinical_trials = fetch_clinical_trials(disease, genes)

    return associations, opentargets, clinical_trials


# ---------------------------------------------------------------------------
# Second-pass retrieval for weak/sparse entities
# ---------------------------------------------------------------------------
def second_pass_retrieval(
    weak_entities: List[EntityEvidence],
    entity_papers: Dict[str, List[Paper]],
    disease: str,
    max_papers: int = 8,
    top_k: int = 3,
) -> tuple[Dict[str, List[Paper]], List[Paper], List[Paper]]:
    """
    Graph-conditioned second-pass retrieval for weak entities.

    For entities with low composite evidence scores, attempts broader
    queries using graph neighbor context (if available) to find papers
    that the first pass missed.

    Uses a per-entity local retrieval list to avoid papers from one
    entity contaminating the merge/re-rank of another.

    Returns updated entity_papers dict and new papers lists.
    """
    all_new_retrieved: List[Paper] = []
    all_new_filtered: List[Paper] = []

    for ev in weak_entities:
        entity = ev.entity
        etype = ev.entity_type

        # Per-entity retrieval list — prevents cross-entity contamination
        entity_retrieved: List[Paper] = []

        # Build a richer query using graph neighbor context
        neighbor_terms = []
        for nb in ev.graph_neighbors[:4]:
            parts = nb.split(":", 1)
            if len(parts) == 2 and parts[0] not in ("paper", "disease"):
                label = parts[1].strip()[:30]
                if label:
                    neighbor_terms.append(label)

        log.info(f"Second-pass retrieval for weak entity: {entity} "
                 f"({etype}, neighbors={neighbor_terms[:3]})")

        papers = search_pubmed(
            entity=entity, entity_type=etype,
            disease=disease, max_results=max_papers,
        )
        entity_retrieved.extend(papers)

        # If graph neighbors exist, also try neighbor-augmented queries
        if neighbor_terms:
            for term in neighbor_terms[:2]:
                aug_papers = search_pubmed(
                    entity=f"{entity} {term}", entity_type=etype,
                    disease=disease, max_results=4,
                )
                entity_retrieved.extend(aug_papers)

        # Merge with existing papers for THIS entity only (deduplicate by PMID)
        existing = entity_papers.get(entity, [])
        existing_pmids = {p.pmid for p in existing if p.pmid}
        combined = list(existing)
        for p in entity_retrieved:
            if p.pmid and p.pmid not in existing_pmids:
                combined.append(p)
                existing_pmids.add(p.pmid)

        # Re-rank the combined set
        filtered = rank_papers(combined, disease, entity, top_k=top_k)
        entity_papers[entity] = filtered

        all_new_retrieved.extend(entity_retrieved)
        all_new_filtered.extend(filtered)

    log.info(f"Second-pass: retrieved {len(all_new_retrieved)} papers, "
             f"kept {len(all_new_filtered)} for {len(weak_entities)} weak entities")
    return entity_papers, all_new_retrieved, all_new_filtered


# ---------------------------------------------------------------------------
# Evidence aggregation (with or without graph)
# ---------------------------------------------------------------------------
def aggregate_entity_evidence(
    inputs, entity_papers, associations, opentargets, clinical_trials,
    G=None, apply_rules: bool = True,
) -> List[EntityEvidence]:
    """Build EntityEvidence list, optionally using a knowledge graph."""
    entity_evidence: List[EntityEvidence] = []

    for gene in inputs.genes:
        ev = summarize_entity_evidence(
            gene, "gene", G,
            entity_papers.get(gene, []),
            associations.get(gene, []),
            inputs.disease,
            ot_evidence=opentargets.get(gene),
            trials=clinical_trials.get(gene, []),
            apply_rules=apply_rules,
        )
        entity_evidence.append(ev)

    for go in inputs.go_terms:
        ev = summarize_entity_evidence(
            go, "go_term", G,
            entity_papers.get(go, []),
            [],
            inputs.disease,
            apply_rules=apply_rules,
        )
        entity_evidence.append(ev)

    for pw in inputs.pathways:
        ev = summarize_entity_evidence(
            pw, "pathway", G,
            entity_papers.get(pw, []),
            [],
            inputs.disease,
            apply_rules=apply_rules,
        )
        entity_evidence.append(ev)

    return entity_evidence


# ---------------------------------------------------------------------------
# Main pipeline — mode-aware
# ---------------------------------------------------------------------------
def run_pipeline(
    data_dir: str = "Neurocognitive",
    disease: str | None = None,
    top_k: int = 10,
    papers_per_entity: int = 10,
    papers_keep: int = 5,
    model: str = "gpt-4o-mini",
    output_dir: str = "output",
    mode: PipelineMode = PipelineMode.RETRIEVAL_GRAPH_LLM,
) -> ReportOutput:
    """
    Run the biological explainability pipeline in the specified mode.

    Modes form an additive chain — each builds on the previous:
      retrieval_only     → retrieve evidence only
      retrieval_rules    → + rule-based evidence classification
      retrieval_graph_rules → + knowledge graph construction
      retrieval_graph_llm   → + LLM synthesis (default)
      retrieval_graph_llm_verification → + verification pass
    """
    log.info("=" * 60)
    log.info(f"BIOLOGICAL EXPLAINABILITY REPORT GENERATOR")
    log.info(f"Mode: {mode.value}")
    log.info("=" * 60)

    # create a unique folder for this run
    base_out = Path(output_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_path = base_out / f"run_{timestamp}"
    out_path.mkdir(parents=True, exist_ok=False)
    output_dir = str(out_path)


    # ── Stage 1: Load inputs ──
    inputs = load_feature_inputs(data_dir, top_k=top_k)
    if disease:
        inputs.disease = disease
    log.info(f"Disease: {inputs.disease}")
    log.info(f"Genes:    {inputs.genes}")
    log.info(f"GO terms: {inputs.go_terms[:3]}... ({len(inputs.go_terms)} total)")
    log.info(f"Pathways: {inputs.pathways[:3]}... ({len(inputs.pathways)} total)")

    # ── Stage 2: Retrieve literature ──
    entity_papers, all_retrieved, all_filtered = retrieve_literature(
        inputs.genes, inputs.go_terms, inputs.pathways,
        inputs.disease, max_papers=papers_per_entity, top_k=papers_keep,
    )

    # ── Stage 3: Database evidence ──
    associations, opentargets, clinical_trials = retrieve_database_evidence(
        inputs.disease, inputs.genes,
    )

    # ── Stage 4: Build graph (graph modes only) ──
    G = None
    graph_nodes, graph_edges = [], []

    if mode.uses_graph:
        log.info("Building knowledge graph...")
        G = build_bio_knowledge_graph(
            inputs, entity_papers, associations,
            opentargets=opentargets,
            clinical_trials=clinical_trials,
        )
        graph_nodes, graph_edges = graph_to_serializable(G)
        log.info(f"Graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # ── Stage 5: Initial evidence aggregation + classification ──
    entity_evidence = aggregate_entity_evidence(
        inputs, entity_papers, associations, opentargets, clinical_trials,
        G=G,
        apply_rules=mode.uses_rules,
    )

    # ── Stage 5b: Second-pass retrieval for weak entities ──
    # Must happen BEFORE LLM synthesis so diagnostic/therapeutic
    # assessments operate on the enriched evidence set.
    if mode.uses_graph and mode.uses_rules:
        weak = detect_weak_entities(entity_evidence)
        if weak:
            log.info(f"Running second-pass retrieval for {len(weak)} weak entities...")
            entity_papers, sp_retrieved, sp_filtered = second_pass_retrieval(
                weak, entity_papers, inputs.disease,
                max_papers=papers_per_entity, top_k=papers_keep,
            )
            all_retrieved.extend(sp_retrieved)
            # sp_filtered contains re-ranked sets that include first-pass
            # papers, so deduplicate by PMID before extending all_filtered.
            existing_pmids = {p.pmid for p in all_filtered if p.pmid}
            for p in sp_filtered:
                if p.pmid and p.pmid not in existing_pmids:
                    all_filtered.append(p)
                    existing_pmids.add(p.pmid)

            # Rebuild graph so structure reflects new papers
            if sp_retrieved:
                log.info("Rebuilding knowledge graph with enriched evidence...")
                G = build_bio_knowledge_graph(
                    inputs, entity_papers, associations,
                    opentargets=opentargets,
                    clinical_trials=clinical_trials,
                )
                graph_nodes, graph_edges = graph_to_serializable(G)

            # Re-aggregate evidence with enriched papers and refreshed graph
            log.info("Re-aggregating evidence after second pass...")
            entity_evidence = aggregate_entity_evidence(
                inputs, entity_papers, associations,
                opentargets, clinical_trials,
                G=G, apply_rules=True,
            )

    # Flatten for output
    all_associations = [a for assoc_list in associations.values()
                        for a in assoc_list]
    all_ot = list(opentargets.values())
    all_ct = [ct for ct_list in clinical_trials.values() for ct in ct_list]

    # ── Stage 6: Diagnostic + Therapeutic synthesis (LLM modes only) ──
    # Runs AFTER second-pass so LLM sees the complete evidence set.
    diagnostic = []
    therapeutic = []

    if mode.uses_llm:
        log.info("Synthesizing diagnostic relevance...")
        diagnostic = synthesize_diagnostic_relevance(
            inputs, entity_evidence, model)
        log.info(f"Diagnostic assessments: {len(diagnostic)}")

        log.info("Synthesizing therapeutic relevance...")
        therapeutic = synthesize_therapeutic_relevance(
            inputs, entity_evidence, model)
        log.info(f"Therapeutic assessments: {len(therapeutic)}")
    else:
        log.info(f"Mode {mode.value} does not use LLM — "
                 f"diagnostic/therapeutic/themes will be empty")

    # ── Stage 7: Report generation + visualizations ──
    log.info(f"Generating report and visualizations (mode={mode.value})...")
    result = generate_explainability_report(
        inputs=inputs,
        entity_evidence=entity_evidence,
        graph_nodes=graph_nodes,
        graph_edges=graph_edges,
        all_papers=all_retrieved,
        filtered_papers=all_filtered,
        disease_associations=all_associations,
        G=G,
        model=model,
        output_dir=output_dir,
        diagnostic=diagnostic,
        therapeutic=therapeutic,
        opentargets_results=all_ot,
        clinical_trials=all_ct,
        mode=mode,
    )

    # ── Stage 8: Deterministic verification (verification mode only) ──
    if mode.uses_verification:
        log.info("Running deterministic verification on LLM outputs...")
        (
            v_diag, v_ther, v_themes, v_claims, v_report_md, v_result,
        ) = verify_outputs(
            entity_evidence=entity_evidence,
            diagnostic=result.diagnostic_relevance,
            therapeutic=result.therapeutic_relevance,
            themes=result.biological_themes,
            claims=result.claim_table,
            report_md=result.report_markdown,
        )
        # Update result with verified outputs
        result.diagnostic_relevance = v_diag
        result.therapeutic_relevance = v_ther
        result.biological_themes = v_themes
        result.claim_table = v_claims
        result.report_markdown = v_report_md

        # Re-save verified markdown and regenerate HTML so both reflect
        # the verified structured outputs (flags, downgraded confidence).
        out = Path(output_dir)
        (out / "report.md").write_text(v_report_md, encoding="utf-8")
        generate_html_report(
            inputs, entity_evidence, v_report_md,
            str(out / "report.html"),
            diagnostic=v_diag,
            therapeutic=v_ther,
            themes=v_themes,
        )
        log.info(f"Verification complete: {v_result.summary()}")

        # Save verification report
        v_json = {
            "total_checks": v_result.total_checks,
            "issues_count": len(v_result.issues),
            "pmids": {"checked": v_result.pmids_checked, "invalid": v_result.pmids_invalid},
            "drugs": {"checked": v_result.drugs_checked, "invalid": v_result.drugs_invalid},
            "trials": {"checked": v_result.trials_checked, "invalid": v_result.trials_invalid},
            "claims": {"checked": v_result.claims_checked, "flagged": v_result.claims_flagged},
            "issues": [
                {"entity": i.entity, "type": i.issue_type,
                 "detail": i.detail, "source": i.source_field}
                for i in v_result.issues
            ],
        }
        v_path = out / "verification_report.json"
        v_path.write_text(json.dumps(v_json, indent=2), encoding="utf-8")
        log.info(f"Verification report saved: {v_path}")

    # ── Save JSON output ──
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    json_path = out_path / "report_data.json"
    json_path.write_text(
        result.model_dump_json(indent=2),
        encoding="utf-8",
    )
    log.info(f"JSON output saved: {json_path}")

    # ── Evaluation metrics ──
    eval_summary = evaluate_single_run(result, output_dir)
    log.info(f"Evaluation metrics saved to {output_dir}")

    # Console preview
    print("\n" + "=" * 60)
    print(f"REPORT PREVIEW — mode: {mode.value}")
    print("=" * 60)
    print(result.report_markdown[:1500])
    print("...\n")
    print(f"Full outputs in: {out_path.resolve()}")
    print(f"  - report.html    (interactive HTML report)")
    print(f"  - report.md      (Markdown report)")
    print(f"  - report_data.json")
    if mode.uses_graph:
        print(f"  - knowledge_graph.html (interactive graph)")
        print(f"  - knowledge_graph.png")
    print(f"  - evidence_summary.png")
    if mode.uses_graph:
        print(f"  - entity_connections.png")
    if mode.uses_verification:
        print(f"  - verification_report.json")
    print(f"  - entity_metrics.csv")
    print(f"  - evaluation_summary.csv")
    print("=" * 60)

    return result


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def main():
    mode_choices = [m.value for m in PipelineMode]

    parser = argparse.ArgumentParser(
        description="Biological Explainability Report Generator"
    )
    parser.add_argument(
        "--data", default="Neurocognitive",
        help="Directory containing Genes.xlsx, GO.xlsx, Reactome.xlsx",
    )
    parser.add_argument(
        "--disease", default=None,
        help="Disease name (defaults to folder name)",
    )
    parser.add_argument(
        "--top-k", type=int, default=10,
        help="Number of top features to load from each file",
    )
    parser.add_argument(
        "--papers-per-entity", type=int, default=10,
        help="Max PubMed papers to retrieve per entity",
    )
    parser.add_argument(
        "--papers-keep", type=int, default=5,
        help="Top-k papers to keep after ranking per entity",
    )
    parser.add_argument(
        "--model", default="gpt-4o-mini",
        help="LLM model for report generation",
    )
    parser.add_argument(
        "--output", default="output",
        help="Output directory for reports and visualizations",
    )
    parser.add_argument(
        "--mode", default="retrieval_graph_llm",
        choices=mode_choices,
        help=f"Pipeline mode ({', '.join(mode_choices)})",
    )
    args = parser.parse_args()

    run_pipeline(
        data_dir=args.data,
        disease=args.disease,
        top_k=args.top_k,
        papers_per_entity=args.papers_per_entity,
        papers_keep=args.papers_keep,
        model=args.model,
        output_dir=args.output,
        mode=PipelineMode(args.mode),
    )


if __name__ == "__main__":
    main()
