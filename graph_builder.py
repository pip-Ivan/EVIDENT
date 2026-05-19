"""
Biological knowledge graph construction and evidence aggregation.

Builds a heterogeneous NetworkX graph linking disease, genes, GO terms,
pathways, papers, disease associations, Open Targets evidence, and clinical
trials. Provides graph-aware context assembly for LLM synthesis.

IMPORTANT: Does NOT create hard-coded direct links between top genes, top
pathways, and top GO terms. Edges are only added when supported by literature,
database mappings, or labelled inference rules.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import networkx as nx

from models import (
    ClinicalTrialRecord, DiseaseAssociation, EntityEvidence, EntityType,
    EvidenceLevel, EvidenceScore, FeatureInputs, GraphEdge, GraphNode,
    OpenTargetsEvidence, Paper, WEAK_ENTITY_THRESHOLD,
)
from utils import get_logger

log = get_logger("graph")


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------
def build_bio_knowledge_graph(
    inputs: FeatureInputs,
    papers: Dict[str, List[Paper]],
    associations: Dict[str, List[DiseaseAssociation]],
    opentargets: Dict[str, OpenTargetsEvidence] | None = None,
    clinical_trials: Dict[str, List[ClinicalTrialRecord]] | None = None,
) -> nx.Graph:
    """
    Build a knowledge graph with typed nodes and weighted edges.

    Node types: disease, gene, go_term, pathway, paper, therapeutic_target,
                clinical_trial
    Edge types: associated_with, supported_by, linked_to, co_occurs_with,
                therapeutic_relevance, diagnostic_relevance, evidence_for
    """
    G = nx.Graph()
    opentargets = opentargets or {}
    clinical_trials = clinical_trials or {}

    disease = inputs.disease

    # Central disease node
    G.add_node(disease, entity_type=EntityType.DISEASE.value, label=disease)

    # --- Add genes (linked to disease only via evidence, not by default) ---
    for gene in inputs.genes:
        G.add_node(gene, entity_type=EntityType.GENE.value, label=gene)
        # Only add gene-disease edge with minimal weight; strengthen via evidence
        G.add_edge(disease, gene, relation="ranked_feature", weight=0.3)

    # --- Add GO terms (NOT directly linked to genes or pathways) ---
    for go in inputs.go_terms:
        node_id = f"GO:{go}"
        G.add_node(node_id, entity_type=EntityType.GO_TERM.value, label=go)
        G.add_edge(disease, node_id, relation="ranked_feature", weight=0.3)

    # --- Add pathways (NOT directly linked to genes or GO terms) ---
    for pw in inputs.pathways:
        node_id = f"PW:{pw}"
        G.add_node(node_id, entity_type=EntityType.PATHWAY.value, label=pw)
        G.add_edge(disease, node_id, relation="ranked_feature", weight=0.3)

    # --- Add papers and link to their query entities ---
    for entity, paper_list in papers.items():
        for p in paper_list:
            paper_id = f"PMID:{p.pmid}" if p.pmid else f"paper:{p.title[:40]}"
            if not G.has_node(paper_id):
                G.add_node(paper_id, entity_type=EntityType.PAPER.value,
                           label=p.title[:60], pmid=p.pmid,
                           score=p.relevance_score)
            entity_node = _resolve_entity_node(entity, inputs)
            if entity_node and G.has_node(entity_node):
                G.add_edge(entity_node, paper_id,
                           relation="supported_by",
                           weight=p.relevance_score / 10.0)

    # --- Strengthen gene-disease edges via DisGeNET ---
    for gene, assocs in associations.items():
        if not G.has_node(gene):
            continue
        for assoc in assocs:
            if G.has_edge(disease, gene):
                current = G[disease][gene].get("weight", 0.3)
                G[disease][gene]["weight"] = min(5.0, current + assoc.score)
                G[disease][gene]["relation"] = "associated_with"
                G[disease][gene]["disgenet_score"] = assoc.score
                G[disease][gene]["disgenet_disease"] = assoc.disease_name

    # --- Open Targets evidence → strengthen edges + add drug nodes ---
    for gene, ot_ev in opentargets.items():
        if not G.has_node(gene):
            continue
        if G.has_edge(disease, gene):
            current = G[disease][gene].get("weight", 0.3)
            G[disease][gene]["weight"] = min(5.0, current + ot_ev.overall_score * 2)
            G[disease][gene]["opentargets_score"] = ot_ev.overall_score
            if ot_ev.overall_score > 0.1:
                G[disease][gene]["relation"] = "associated_with"
        # Add drug nodes
        for drug in ot_ev.drugs[:5]:
            drug_name = drug.get("name", "")
            if not drug_name:
                continue
            drug_id = f"DRUG:{drug_name}"
            if not G.has_node(drug_id):
                G.add_node(drug_id,
                           entity_type=EntityType.THERAPEUTIC_TARGET.value,
                           label=drug_name,
                           mechanism=drug.get("mechanism", ""),
                           phase=drug.get("phase", ""))
            G.add_edge(gene, drug_id,
                       relation="therapeutic_relevance",
                       weight=0.8)

    # --- Clinical trials → add trial nodes ---
    for gene, trials in clinical_trials.items():
        if not G.has_node(gene):
            continue
        for ct in trials[:3]:
            trial_id = f"NCT:{ct.nct_id}"
            if not G.has_node(trial_id):
                G.add_node(trial_id,
                           entity_type=EntityType.CLINICAL_TRIAL.value,
                           label=ct.title[:50],
                           status=ct.status, phase=ct.phase)
            G.add_edge(gene, trial_id,
                       relation="evidence_for",
                       weight=0.6)

    # --- Cross-link entities that share papers (evidence-based) ---
    _add_co_occurrence_edges(G, papers, inputs)

    log.info(f"Graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


def _resolve_entity_node(entity: str, inputs: FeatureInputs) -> Optional[str]:
    """Map an entity string back to its graph node ID."""
    if entity in inputs.genes:
        return entity
    for go in inputs.go_terms:
        if entity == go:
            return f"GO:{go}"
    for pw in inputs.pathways:
        if entity == pw:
            return f"PW:{pw}"
    return None


def _add_co_occurrence_edges(
    G: nx.Graph,
    papers: Dict[str, List[Paper]],
    inputs: FeatureInputs,
) -> None:
    """Add edges between entities that share at least one paper."""
    pmid_to_entities: Dict[str, List[str]] = {}
    for entity, paper_list in papers.items():
        node = _resolve_entity_node(entity, inputs)
        if not node:
            continue
        for p in paper_list:
            key = p.pmid or p.title[:40]
            pmid_to_entities.setdefault(key, []).append(node)

    for pmid, entities in pmid_to_entities.items():
        for i, e1 in enumerate(entities):
            for e2 in entities[i+1:]:
                if not G.has_edge(e1, e2):
                    G.add_edge(e1, e2, relation="co_occurs_in_literature", weight=0.5)


# ---------------------------------------------------------------------------
# Composite evidence scoring — configuration
# ---------------------------------------------------------------------------
#
# WEIGHTS: each feature is normalised to [0, 1] before weighting.
# Weights sum to 1.0 so the composite score is directly interpretable
# as a weighted fraction of maximum possible evidence.
#
# Design rationale:
#   Literature (40% total) — primary evidence source; max_relevance
#       receives double weight because a single high-quality paper is
#       more informative than many marginal ones.
#   Database associations (30%) — DisGeNET GDA and Open Targets provide
#       curated, orthogonal validation. Equal weight reflects comparable
#       value when both are available.
#   Clinical trials (10%) — strong signal but sparse: many entities have
#       no trials. Lower weight avoids penalising preclinical findings.
#   Graph structure (20%) — degree and cross-view co-occurrence capture
#       how well-connected an entity is in the knowledge graph. These
#       are zero when the graph is not built (non-graph modes), so the
#       composite degrades gracefully.
#
# To modify: change values below. Assert in compute_evidence_score()
# guarantees the sum stays at 1.0.

EVIDENCE_WEIGHTS = {
    "lit_count":          0.10,   # min(paper_count / 5, 1)
    "lit_max_relevance":  0.20,   # max(relevance_score) / 20, capped
    "lit_mean_relevance": 0.10,   # mean(relevance_score) / 20, capped
    "disgenet_score":     0.15,   # best GDA score (already 0–1)
    "opentargets_score":  0.15,   # OT overall_score (0–1)
    "clinical_trial":     0.10,   # min(trial_count / 3, 1)
    "graph_degree":       0.10,   # degree / max_degree in graph
    "cross_view_support": 0.10,   # co-occurrence edges to other types
}

# Composite → EvidenceLevel thresholds (conservative, monotonic).
# A composite of 0.50 requires strong evidence from multiple sources.
# 0.30 is achievable with moderate literature + one database hit.
# Below 0.10, evidence is essentially absent.
EVIDENCE_THRESHOLDS = {
    "direct":   0.50,   # ≥ 0.50 → DIRECT
    "pathway":  0.30,   # ≥ 0.30 → PATHWAY
    "inferred": 0.10,   # ≥ 0.10 → INFERRED
                        # <  0.10 → WEAK
}

# WEAK_ENTITY_THRESHOLD is defined in models.py and imported above,
# so EvidenceScore.is_weak and detect_weak_entities() share one source of truth.


def _resolve_node_id(entity: str, entity_type: str) -> str:
    if entity_type == "go_term":
        return f"GO:{entity}"
    elif entity_type == "pathway":
        return f"PW:{entity}"
    return entity


def compute_evidence_score(
    papers: List[Paper],
    associations: List[DiseaseAssociation],
    ot_evidence: OpenTargetsEvidence | None = None,
    trials: List[ClinicalTrialRecord] | None = None,
    G: Optional[nx.Graph] = None,
    entity: str = "",
    entity_type: str = "",
) -> EvidenceScore:
    """
    Compute a composite evidence score from individually interpretable features.

    Feature groups:
      Literature   — paper count, max/mean relevance score (normalised 0–1)
      Database     — best DisGeNET GDA score, Open Targets overall score
      Clinical     — clinical trial count (normalised)
      Graph        — node degree, cross-view co-occurrence edges

    The composite is a weighted linear combination (weights sum to 1.0).
    Evidence level is determined by fixed thresholds on the composite:
      ≥ 0.50 → DIRECT
      ≥ 0.30 → PATHWAY
      ≥ 0.10 → INFERRED
      < 0.10 → WEAK

    Entities with composite < 0.20 are flagged as weak candidates for
    second-pass retrieval.
    """
    trials = trials or []

    # ── Literature features ──
    n_papers = len(papers)
    lit_count = min(n_papers / 5.0, 1.0)

    if papers:
        scores = [p.relevance_score for p in papers]
        lit_max = min(max(scores) / 20.0, 1.0)
        lit_mean = min(sum(scores) / len(scores) / 20.0, 1.0)
    else:
        lit_max = 0.0
        lit_mean = 0.0

    # ── Database features ──
    dg_score = max((a.score for a in associations), default=0.0)
    ot_score = ot_evidence.overall_score if ot_evidence else 0.0

    # ── Clinical trial feature ──
    ct_feat = min(len(trials) / 3.0, 1.0)

    # ── Graph-conditioned features ──
    graph_deg = 0.0
    cross_view = 0.0

    if G is not None and entity:
        node_id = _resolve_node_id(entity, entity_type)
        if G.has_node(node_id):
            # Degree normalised by max degree in graph (robust to graph size)
            max_deg = max(dict(G.degree()).values()) if G.number_of_nodes() > 0 else 1
            graph_deg = min(G.degree(node_id) / max(max_deg, 1), 1.0)

            # Cross-view support: count co-occurrence edges to nodes of
            # different entity types (evidence-based only, NOT false links)
            own_type = entity_type
            for nb in G.neighbors(node_id):
                nb_type = G.nodes[nb].get("entity_type", "")
                edge_rel = G[node_id][nb].get("relation", "")
                if (nb_type != own_type
                        and nb_type not in ("disease", "paper")
                        and edge_rel == "co_occurs_in_literature"):
                    cross_view += 0.25
            cross_view = min(cross_view, 1.0)

    # ── Composite score ──
    features = {
        "lit_count": lit_count,
        "lit_max_relevance": lit_max,
        "lit_mean_relevance": lit_mean,
        "disgenet_score": dg_score,
        "opentargets_score": ot_score,
        "clinical_trial": ct_feat,
        "graph_degree": graph_deg,
        "cross_view_support": cross_view,
    }
    assert abs(sum(EVIDENCE_WEIGHTS.values()) - 1.0) < 1e-6, \
        f"EVIDENCE_WEIGHTS must sum to 1.0, got {sum(EVIDENCE_WEIGHTS.values())}"
    composite = sum(features[k] * EVIDENCE_WEIGHTS[k] for k in EVIDENCE_WEIGHTS)
    composite = round(composite, 4)

    # ── Map to evidence level ──
    if composite >= EVIDENCE_THRESHOLDS["direct"]:
        level = EvidenceLevel.DIRECT
    elif composite >= EVIDENCE_THRESHOLDS["pathway"]:
        level = EvidenceLevel.PATHWAY
    elif composite >= EVIDENCE_THRESHOLDS["inferred"]:
        level = EvidenceLevel.INFERRED
    else:
        level = EvidenceLevel.WEAK

    return EvidenceScore(
        lit_count=round(lit_count, 4),
        lit_max_relevance=round(lit_max, 4),
        lit_mean_relevance=round(lit_mean, 4),
        disgenet_score=round(dg_score, 4),
        opentargets_score=round(ot_score, 4),
        clinical_trial=round(ct_feat, 4),
        graph_degree=round(graph_deg, 4),
        cross_view_support=round(cross_view, 4),
        composite=composite,
        level=level.value,
    )


def detect_weak_entities(
    entity_evidence: List[EntityEvidence],
) -> List[EntityEvidence]:
    """
    Return entities whose composite evidence score is below the weak
    threshold. These are candidates for second-pass retrieval.
    """
    weak = []
    for ev in entity_evidence:
        if ev.evidence_score is not None and ev.evidence_score.is_weak:
            weak.append(ev)
        elif ev.evidence_level == EvidenceLevel.WEAK:
            weak.append(ev)
    if weak:
        log.info(f"Weak entities detected: {len(weak)}/{len(entity_evidence)} — "
                 + ", ".join(e.entity[:25] for e in weak[:8]))
    return weak


# ---------------------------------------------------------------------------
# Evidence aggregation over the graph
# ---------------------------------------------------------------------------
def summarize_entity_evidence(
    entity: str,
    entity_type: str,
    G: Optional[nx.Graph],
    papers: List[Paper],
    associations: List[DiseaseAssociation],
    disease: str,
    ot_evidence: OpenTargetsEvidence | None = None,
    trials: List[ClinicalTrialRecord] | None = None,
    apply_rules: bool = True,
) -> EntityEvidence:
    """
    Aggregate evidence for a single entity with composite scoring.

    Args:
        G: Knowledge graph (None in non-graph modes).
        apply_rules: If False, skip scoring (retrieval_only mode).
    """
    # Collect graph neighbors
    neighbors = []
    if G is not None:
        node_id = _resolve_node_id(entity, entity_type)
        if G.has_node(node_id):
            for nb in G.neighbors(node_id):
                ntype = G.nodes[nb].get("entity_type", "")
                label = G.nodes[nb].get("label", nb)
                neighbors.append(f"{ntype}:{label}")

    # Composite evidence scoring
    if apply_rules:
        score = compute_evidence_score(
            papers, associations, ot_evidence, trials,
            G=G, entity=entity, entity_type=entity_type,
        )
        level = EvidenceLevel(score.level)
    else:
        score = None
        level = EvidenceLevel.WEAK

    return EntityEvidence(
        entity=entity,
        entity_type=entity_type,
        papers=papers,
        disease_associations=associations,
        opentargets_evidence=[ot_evidence] if ot_evidence else [],
        clinical_trials=trials or [],
        evidence_level=level,
        evidence_score=score,
        graph_neighbors=neighbors[:15],
    )


# ---------------------------------------------------------------------------
# Serialization helpers for ReportOutput
# ---------------------------------------------------------------------------
def graph_to_serializable(G: nx.Graph) -> Tuple[List[GraphNode], List[GraphEdge]]:
    """Convert NetworkX graph to serializable Pydantic models."""
    nodes = []
    for nid, data in G.nodes(data=True):
        nodes.append(GraphNode(
            id=str(nid),
            entity_type=data.get("entity_type", EntityType.DISEASE.value),
            label=data.get("label", str(nid)),
            metadata={k: v for k, v in data.items()
                      if k not in ("entity_type", "label")},
        ))
    edges = []
    for u, v, data in G.edges(data=True):
        edges.append(GraphEdge(
            source=str(u),
            target=str(v),
            relation=data.get("relation", "related"),
            weight=data.get("weight", 1.0),
        ))
    return nodes, edges
