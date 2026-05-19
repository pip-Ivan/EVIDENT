"""
Data models for the biological explainability report system.
Uses Pydantic for validation and serialization.
"""
from __future__ import annotations

from dataclasses import field
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------
class PipelineMode(str, Enum):
    """Ablation / experiment modes — each adds one component."""
    RETRIEVAL_ONLY = "retrieval_only"
    RETRIEVAL_RULES = "retrieval_rules"
    RETRIEVAL_GRAPH_RULES = "retrieval_graph_rules"
    RETRIEVAL_GRAPH_LLM = "retrieval_graph_llm"
    RETRIEVAL_GRAPH_LLM_VERIFICATION = "retrieval_graph_llm_verification"

    @property
    def uses_graph(self) -> bool:
        return self in (
            self.RETRIEVAL_GRAPH_RULES,
            self.RETRIEVAL_GRAPH_LLM,
            self.RETRIEVAL_GRAPH_LLM_VERIFICATION,
        )

    @property
    def uses_llm(self) -> bool:
        return self in (
            self.RETRIEVAL_GRAPH_LLM,
            self.RETRIEVAL_GRAPH_LLM_VERIFICATION,
        )

    @property
    def uses_rules(self) -> bool:
        return self != self.RETRIEVAL_ONLY

    @property
    def uses_verification(self) -> bool:
        return self == self.RETRIEVAL_GRAPH_LLM_VERIFICATION


class EvidenceLevel(str, Enum):
    DIRECT = "direct"
    PATHWAY = "pathway_level"
    INFERRED = "inferred"
    WEAK = "weak_or_missing"


class EntityType(str, Enum):
    GENE = "gene"
    GO_TERM = "go_term"
    PATHWAY = "pathway"
    DISEASE = "disease"
    PAPER = "paper"
    THERAPEUTIC_TARGET = "therapeutic_target"
    CLINICAL_TRIAL = "clinical_trial"
    DIAGNOSTIC_SIGNAL = "diagnostic_signal"
    EVIDENCE_THEME = "evidence_theme"


# ---------------------------------------------------------------------------
# Input data
# ---------------------------------------------------------------------------
class FeatureInputs(BaseModel):
    """Structured container for the three input feature lists."""
    genes: List[str] = Field(default_factory=list)
    go_terms: List[str] = Field(default_factory=list)
    pathways: List[str] = Field(default_factory=list)
    disease: str = ""


# ---------------------------------------------------------------------------
# PubMed / Literature
# ---------------------------------------------------------------------------
class Paper(BaseModel):
    """A single PubMed article with metadata."""
    pmid: str = ""
    title: str = ""
    abstract: str = ""
    authors: List[str] = Field(default_factory=list)
    journal: str = ""
    year: int = 0
    doi: str = ""
    relevance_score: float = 0.0
    quality_score: float = 0.0
    similarity_score: float = 0.0
    final_score: float = 0.0
    selection_score: float = 0.0    # alias for final_score; set after diversity selection
    evidence_type: str = ""         # biological evidence category (see _classify_evidence_type)
    query_entity: str = ""          # which gene/GO/pathway triggered retrieval
    query_entity_type: str = ""     # gene | go_term | pathway
    query_tier: int = 0             # which query tier retrieved this paper
    query_string: str = ""          # the PubMed query that found this paper


# ---------------------------------------------------------------------------
# DisGeNET
# ---------------------------------------------------------------------------
class DiseaseAssociation(BaseModel):
    """A gene–disease association from DisGeNET."""
    gene: str
    disease_name: str = ""
    disease_id: str = ""
    score: float = 0.0
    source: str = ""
    pmids: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Open Targets
# ---------------------------------------------------------------------------
class OpenTargetsEvidence(BaseModel):
    """Target-disease evidence from Open Targets Platform."""
    gene: str
    disease_name: str = ""
    disease_id: str = ""                    # EFO ID
    overall_score: float = 0.0
    genetic_association: float = 0.0
    known_drug: float = 0.0
    literature: float = 0.0
    animal_model: float = 0.0
    affected_pathway: float = 0.0
    drugs: List[Dict[str, Any]] = Field(default_factory=list)
    source: str = "OpenTargets"


# ---------------------------------------------------------------------------
# ClinicalTrials.gov
# ---------------------------------------------------------------------------
class ClinicalTrialRecord(BaseModel):
    """A clinical trial record from ClinicalTrials.gov."""
    nct_id: str = ""
    title: str = ""
    status: str = ""                        # e.g. RECRUITING, COMPLETED
    phase: str = ""                         # e.g. Phase 2, Phase 3
    conditions: List[str] = Field(default_factory=list)
    interventions: List[str] = Field(default_factory=list)
    query_entity: str = ""
    url: str = ""


# ---------------------------------------------------------------------------
# Knowledge graph
# ---------------------------------------------------------------------------
class GraphNode(BaseModel):
    id: str
    entity_type: EntityType
    label: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    source: str
    target: str
    relation: str
    weight: float = 1.0
    evidence: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Composite evidence scoring
# ---------------------------------------------------------------------------
# Entities with composite below this threshold are flagged as weak candidates
# for graph-conditioned second-pass retrieval.
# Defined here (in models.py) so EvidenceScore.is_weak stays consistent with
# the detection logic in graph_builder.py, which imports this constant.
WEAK_ENTITY_THRESHOLD: float = 0.20


class EvidenceScore(BaseModel):
    """
    Composite evidence score with transparent feature decomposition.

    Each feature is individually interpretable. The composite score is a
    weighted sum mapped to evidence levels via fixed thresholds.
    """
    # Literature features (0–1 normalised)
    lit_count: float = 0.0          # min(paper_count / 5, 1.0)
    lit_max_relevance: float = 0.0  # max_relevance_score / 20.0  (capped)
    lit_mean_relevance: float = 0.0 # mean_relevance_score / 20.0 (capped)

    # Database association features (0–1)
    disgenet_score: float = 0.0     # max DisGeNET GDA score (already 0–1)
    opentargets_score: float = 0.0  # Open Targets overall score (0–1)

    # Clinical evidence (0–1)
    clinical_trial: float = 0.0     # min(trial_count / 3, 1.0)

    # Graph-conditioned features (0–1), zero when graph unavailable
    graph_degree: float = 0.0       # normalised node degree
    cross_view_support: float = 0.0 # co-occurrence edges to other entity types

    # Composite
    composite: float = 0.0         # weighted sum
    level: str = ""                # mapped evidence level

    @property
    def is_weak(self) -> bool:
        """Entity is weak if composite < WEAK_ENTITY_THRESHOLD (= 0.20)."""
        return self.composite < WEAK_ENTITY_THRESHOLD


# ---------------------------------------------------------------------------
# Evidence synthesis
# ---------------------------------------------------------------------------
class EntityEvidence(BaseModel):
    """Aggregated evidence for a single biological entity."""
    entity: str
    entity_type: str
    papers: List[Paper] = Field(default_factory=list)
    disease_associations: List[DiseaseAssociation] = Field(default_factory=list)
    opentargets_evidence: List[OpenTargetsEvidence] = Field(default_factory=list)
    clinical_trials: List[ClinicalTrialRecord] = Field(default_factory=list)
    evidence_level: EvidenceLevel = EvidenceLevel.WEAK
    evidence_score: Optional[EvidenceScore] = None
    summary: str = ""
    graph_neighbors: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Diagnostic & Therapeutic relevance
# ---------------------------------------------------------------------------
class VerificationFlags(BaseModel):
    """Structured verification state for an LLM-generated assessment."""
    verified: bool = False              # True after verification pass ran
    invalid_pmids: List[str] = Field(default_factory=list)
    invalid_drugs: List[str] = Field(default_factory=list)
    invalid_trials: List[str] = Field(default_factory=list)
    confidence_downgraded: bool = False
    original_confidence: str = ""
    # Original refs/provenance as returned by the LLM — stored when any
    # ref is flagged invalid so the pre-verification state is recoverable.
    original_supporting_refs: List[str] = Field(default_factory=list)
    original_provenance_ids: List[str] = Field(default_factory=list)


class DiagnosticRelevance(BaseModel):
    """Research-oriented diagnostic relevance for an entity."""
    entity: str
    entity_type: str = ""
    category: str = ""                  # established / stratification / exploratory / insufficient
    rationale: str = ""
    provenance: List[Dict[str, Any]] = Field(default_factory=list)  # [{source, id, score, note}]
    verification: VerificationFlags = Field(default_factory=VerificationFlags)


class TherapeuticRelevance(BaseModel):
    """Research-oriented treatment relevance for an entity."""
    entity: str
    entity_type: str = ""
    category: str = ""                  # established / emerging / preclinical / hypothesis / none
    rationale: str = ""
    drugs: List[str] = Field(default_factory=list)
    trials: List[str] = Field(default_factory=list)                 # NCT IDs
    provenance: List[Dict[str, Any]] = Field(default_factory=list)
    verification: VerificationFlags = Field(default_factory=VerificationFlags)


# ---------------------------------------------------------------------------
# Cross-view themes, novelty, claims
# ---------------------------------------------------------------------------
class BiologicalTheme(BaseModel):
    """A coherent biological theme discovered across ranked views."""
    theme: str
    description: str = ""
    supporting_entities: List[str] = Field(default_factory=list)
    evidence_sources: List[str] = Field(default_factory=list)


class NoveltyClassification(BaseModel):
    """Whether a finding is well-established vs potentially novel."""
    entity: str
    classification: str = ""            # well-established / emerging / potentially_novel / uncertain
    rationale: str = ""


class EvidenceClaim(BaseModel):
    """A single claim in the final claim table."""
    claim: str
    entities: List[str] = Field(default_factory=list)
    evidence_level: str = ""
    supporting_refs: List[str] = Field(default_factory=list)
    confidence: str = ""                # high / moderate / low / speculative
    verification: VerificationFlags = Field(default_factory=VerificationFlags)


# ---------------------------------------------------------------------------
# Final output
# ---------------------------------------------------------------------------
class ReportOutput(BaseModel):
    """Final output container with all structured results."""
    pipeline_mode: str = ""
    inputs: FeatureInputs
    retrieved_papers: List[Paper] = Field(default_factory=list)
    filtered_papers: List[Paper] = Field(default_factory=list)
    disease_associations: List[DiseaseAssociation] = Field(default_factory=list)
    opentargets_results: List[OpenTargetsEvidence] = Field(default_factory=list)
    clinical_trials: List[ClinicalTrialRecord] = Field(default_factory=list)
    graph_nodes: List[GraphNode] = Field(default_factory=list)
    graph_edges: List[GraphEdge] = Field(default_factory=list)
    entity_evidence: List[EntityEvidence] = Field(default_factory=list)
    biological_themes: List[BiologicalTheme] = Field(default_factory=list)
    diagnostic_relevance: List[DiagnosticRelevance] = Field(default_factory=list)
    therapeutic_relevance: List[TherapeuticRelevance] = Field(default_factory=list)
    novelty_classifications: List[NoveltyClassification] = Field(default_factory=list)
    claim_table: List[EvidenceClaim] = Field(default_factory=list)
    report_markdown: str = ""
