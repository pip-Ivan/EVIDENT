"""
Compact evidence context builder for LLM inputs.

Produces structured, token-efficient summaries that separate:
  - Raw evidence (papers, database hits, trials)
  - Deterministic scores/features (composite evidence score)
  - Graph structure (typed neighbors, cross-view support)

Used by diagnostic_evidence, therapeutic_evidence, and report_generator.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from models import (
    DiagnosticRelevance, EntityEvidence, EvidenceScore,
    FeatureInputs, TherapeuticRelevance,
)


def entity_evidence_card(ev: EntityEvidence) -> str:
    """
    Build a compact structured evidence card for one entity.

    Separates raw evidence, deterministic scores, and graph structure
    so the LLM can distinguish observed data from computed features.
    """
    lines = [f"### {ev.entity_type.upper()}: {ev.entity}"]

    # ── Deterministic scores ──
    lines.append(f"Evidence level: {ev.evidence_level.value}")
    if ev.evidence_score:
        s = ev.evidence_score
        lines.append(
            f"Composite: {s.composite:.3f} "
            f"[lit={s.lit_max_relevance:.2f}, dg={s.disgenet_score:.2f}, "
            f"ot={s.opentargets_score:.2f}, ct={s.clinical_trial:.2f}, "
            f"graph={s.graph_degree:.2f}, xview={s.cross_view_support:.2f}]"
        )

    # ── Database evidence (compact) ──
    if ev.disease_associations:
        top = ev.disease_associations[0]
        lines.append(f"DisGeNET: {top.disease_name} (score={top.score:.3f})"
                     + (f" +{len(ev.disease_associations)-1} more"
                        if len(ev.disease_associations) > 1 else ""))

    if ev.opentargets_evidence:
        ot = ev.opentargets_evidence[0]
        drug_str = ""
        if ot.drugs:
            names = [d.get("name", "?") for d in ot.drugs[:3]]
            drug_str = f", drugs: {', '.join(names)}"
        lines.append(
            f"OpenTargets: {ot.disease_name} "
            f"(score={ot.overall_score:.3f}, "
            f"genetic={ot.genetic_association:.3f}, "
            f"drug={ot.known_drug:.3f}{drug_str})"
        )

    if ev.clinical_trials:
        for ct in ev.clinical_trials[:2]:
            lines.append(
                f"Trial: {ct.nct_id} ({ct.status}, {ct.phase}) "
                f"— {ct.title[:60]}"
            )
            if ct.interventions:
                lines.append(f"  Interventions: {', '.join(ct.interventions[:3])}")

    # ── Literature (compact — title + PMID + scores + evidence type) ──
    if ev.papers:
        lines.append(f"Papers ({len(ev.papers)}):")
        for p in ev.papers[:4]:
            pmid = f"PMID:{p.pmid}" if p.pmid else "no-PMID"
            etype = f", type={p.evidence_type}" if p.evidence_type else ""
            sel = p.selection_score if p.selection_score else p.final_score
            lines.append(
                f"  [{pmid}] {p.title[:70]} "
                f"({p.journal[:20]}, {p.year}, "
                f"rel={p.relevance_score:.1f}, sel={sel:.2f}{etype})"
            )
            # Only include abstract snippet for high-scoring papers
            if p.abstract and sel >= 10.0:
                lines.append(f"    {p.abstract[:150]}...")

    # ── Graph structure (typed, compact) ──
    if ev.graph_neighbors:
        type_counts: Dict[str, int] = {}
        top_neighbors: List[str] = []
        for nb in ev.graph_neighbors[:12]:
            parts = nb.split(":", 1)
            if len(parts) == 2:
                ntype, label = parts
                type_counts[ntype] = type_counts.get(ntype, 0) + 1
                if ntype not in ("paper", "disease") and len(top_neighbors) < 4:
                    top_neighbors.append(f"{ntype}:{label[:25]}")
        counts_str = ", ".join(f"{t}={c}" for t, c in type_counts.items())
        lines.append(f"Graph: {counts_str}")
        if top_neighbors:
            lines.append(f"  Key neighbors: {', '.join(top_neighbors)}")

    return "\n".join(lines)


def build_evidence_context(
    inputs: FeatureInputs,
    entity_evidence: List[EntityEvidence],
    diagnostic: Optional[List[DiagnosticRelevance]] = None,
    therapeutic: Optional[List[TherapeuticRelevance]] = None,
    include_prior_assessments: bool = False,
) -> str:
    """
    Build compact structured evidence context for LLM consumption.

    Args:
        include_prior_assessments: If True, append diagnostic/therapeutic
            assessments (for report generation that builds on prior synthesis).
    """
    sections = [f"## Disease: {inputs.disease}"]
    sections.append(
        f"Entities: {len(inputs.genes)} genes, "
        f"{len(inputs.go_terms)} GO terms, "
        f"{len(inputs.pathways)} pathways\n"
    )

    for ev in entity_evidence:
        sections.append(entity_evidence_card(ev))

    if include_prior_assessments and diagnostic:
        lines = ["\n## DIAGNOSTIC ASSESSMENTS (pre-computed)"]
        for dr in diagnostic:
            lines.append(f"- {dr.entity} ({dr.entity_type}): {dr.category}")
            if dr.rationale:
                lines.append(f"  {dr.rationale[:120]}")
        sections.append("\n".join(lines))

    if include_prior_assessments and therapeutic:
        lines = ["\n## THERAPEUTIC ASSESSMENTS (pre-computed)"]
        for tr in therapeutic:
            drugs_str = f" — drugs: {', '.join(tr.drugs[:3])}" if tr.drugs else ""
            trials_str = f" — trials: {', '.join(tr.trials[:3])}" if tr.trials else ""
            lines.append(f"- {tr.entity} ({tr.entity_type}): {tr.category}{drugs_str}{trials_str}")
        sections.append("\n".join(lines))

    return "\n\n".join(sections)
