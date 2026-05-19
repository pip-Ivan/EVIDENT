"""
PubMed retrieval client with all-tier search, multi-criteria scoring,
semantic reranking (sentence-transformers), and diversity-aware selection.

Pipeline:
  1. Build tiered PubMed queries (strict → broad)
  2. Execute ALL tiers, merge/deduplicate PMIDs, track provenance
  3. Fetch metadata via efetch
  4. Pre-filter clearly low-value papers
  5. Score: relevance (lexical, ~20 pt) + quality (0–5) + semantic similarity (0–1)
  6. Combine: final_score = relevance + α·quality + β·similarity
  7. Diversity-aware greedy selection (study type × year bucket)

Semantic similarity uses a biomedical sentence-transformer (S-PubMedBert-MS-MARCO)
as the primary model, with all-MiniLM-L6-v2 as fallback, and lexical-only as
the final fallback if no embedding model is available.
"""
from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from models import Paper
from utils import get_logger, safe_get, env_or_none

log = get_logger("pubmed")

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

_NCBI_API_KEY = env_or_none("NCBI_API_KEY")
_CURRENT_YEAR = datetime.now().year

# ---------------------------------------------------------------------------
# Scoring reference lists
# ---------------------------------------------------------------------------
_STRONG_STUDY = ["meta-analysis", "systematic review", "genome-wide", "gwas",
                 "clinical trial", "cohort study", "randomized"]
_MECHANISM_TERMS = ["mechanism", "pathway", "signaling", "regulation",
                    "expression", "mutation", "variant", "polymorphism"]

# Journal quality prior — weak signal, must not dominate scoring.
# Curated high-impact biomedical journals as proxy for impact factor.
_TIER1_JOURNALS = {
    "nature", "science", "cell", "lancet", "new england journal of medicine",
    "jama", "bmj", "nature genetics", "nature medicine", "nature neuroscience",
    "neuron", "brain", "annals of neurology", "molecular cell",
}
_TIER2_JOURNALS = {
    "plos genetics", "genome research", "nucleic acids research",
    "human molecular genetics", "journal of neuroscience",
    "biological psychiatry", "cerebral cortex", "neuroimage",
    "frontiers in neuroscience", "frontiers in genetics",
    "journal of clinical investigation", "elife", "cell reports",
    "proceedings of the national academy of sciences",
}

# ---------------------------------------------------------------------------
# Semantic embedding — lazy-loaded, graceful fallback
#
# Priority: biomedical model → general model → lexical-only
# ---------------------------------------------------------------------------
_EMBED_MODEL: Any = None
_EMBED_AVAILABLE: Optional[bool] = None
_EMBED_MODEL_NAME: str = ""

_BIOMEDICAL_MODEL = "pritamdeka/S-PubMedBert-MS-MARCO"
_GENERAL_MODEL = "all-MiniLM-L6-v2"


def _load_embedder():
    """Lazy-load sentence-transformer: biomedical first, general fallback."""
    global _EMBED_MODEL, _EMBED_AVAILABLE, _EMBED_MODEL_NAME
    if _EMBED_AVAILABLE is not None:
        return
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        _EMBED_AVAILABLE = False
        log.warning("sentence-transformers not installed — lexical-only ranking")
        return

    # Try biomedical model first
    for name in [_BIOMEDICAL_MODEL, _GENERAL_MODEL]:
        try:
            _EMBED_MODEL = SentenceTransformer(name)
            _EMBED_MODEL_NAME = name
            _EMBED_AVAILABLE = True
            log.info(f"Semantic embedder loaded: {name}")
            return
        except Exception as exc:
            log.warning(f"Could not load {name}: {exc}")

    _EMBED_AVAILABLE = False
    log.warning("No embedding model available — lexical-only ranking")


def _encode_texts(texts: List[str]) -> Optional[np.ndarray]:
    """Encode texts to L2-normalised embeddings. Returns None if unavailable."""
    _load_embedder()
    if not _EMBED_AVAILABLE or _EMBED_MODEL is None:
        return None
    try:
        vecs = _EMBED_MODEL.encode(
            texts, show_progress_bar=False, normalize_embeddings=True)
        return np.asarray(vecs)
    except Exception as exc:
        log.warning(f"Embedding failed: {exc}")
        return None


# ---------------------------------------------------------------------------
# NCBI E-utilities core
# ---------------------------------------------------------------------------

def _base_params() -> dict:
    params: dict = {}
    if _NCBI_API_KEY:
        params["api_key"] = _NCBI_API_KEY
    return params


def _esearch(query: str, max_results: int = 10) -> List[str]:
    """Return PMIDs matching a PubMed query."""
    params = {
        **_base_params(),
        "db": "pubmed", "term": query,
        "retmax": str(max_results), "sort": "relevance", "retmode": "json",
    }
    resp = safe_get(ESEARCH_URL, params=params)
    if resp is None:
        return []
    try:
        return resp.json().get("esearchresult", {}).get("idlist", [])
    except Exception:
        log.warning("Failed to parse esearch JSON")
        return []


def _efetch(pmids: List[str]) -> List[Paper]:
    """Fetch article metadata for a list of PMIDs."""
    if not pmids:
        return []
    params = {
        **_base_params(),
        "db": "pubmed", "id": ",".join(pmids), "retmode": "xml",
    }
    resp = safe_get(EFETCH_URL, params=params)
    if resp is None:
        return []
    return _parse_pubmed_xml(resp.content)


def _xml_text(el: Optional[ET.Element], path: str, default: str = "") -> str:
    if el is None:
        return default
    node = el.find(path)
    if node is not None and node.text:
        return node.text.strip()
    return default


def _collect_text(el: Optional[ET.Element], path: str) -> str:
    if el is None:
        return ""
    parts = []
    for node in el.findall(path):
        text = ET.tostring(node, encoding="unicode", method="text").strip()
        if text:
            parts.append(text)
    return " ".join(parts)


def _parse_pubmed_xml(xml_bytes: bytes) -> List[Paper]:
    """Parse PubMed efetch XML into Paper objects."""
    papers: List[Paper] = []
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        log.warning("Failed to parse PubMed XML")
        return papers

    for article_el in root.findall(".//PubmedArticle"):
        medline = article_el.find("MedlineCitation")
        if medline is None:
            continue
        pmid = _xml_text(medline, "PMID")
        art = medline.find("Article")
        if art is None:
            continue

        title = _xml_text(art, "ArticleTitle")
        abstract = _collect_text(art, ".//AbstractText")
        journal = _xml_text(art, "Journal/Title")

        year_str = _xml_text(art, "Journal/JournalIssue/PubDate/Year")
        if not year_str:
            year_str = _xml_text(
                art, "Journal/JournalIssue/PubDate/MedlineDate", "0")
            year_str = year_str[:4] if len(year_str) >= 4 else "0"
        try:
            year = int(year_str)
        except ValueError:
            year = 0

        authors: List[str] = []
        for au in art.findall(".//Author"):
            last = _xml_text(au, "LastName")
            first = _xml_text(au, "ForeName")
            if last:
                authors.append(f"{last} {first}".strip())

        doi = ""
        for id_el in article_el.findall(".//ArticleId"):
            if id_el.get("IdType") == "doi" and id_el.text:
                doi = id_el.text.strip()
                break

        papers.append(Paper(
            pmid=pmid, title=title, abstract=abstract,
            authors=authors, journal=journal, year=year, doi=doi,
        ))
    return papers


# ---------------------------------------------------------------------------
# Query construction — domain-agnostic
# ---------------------------------------------------------------------------

def build_queries(
    entity: str, entity_type: str, disease: str,
    domain_hints: Optional[List[str]] = None,
) -> List[str]:
    """
    Build tiered PubMed queries from strict to broad.

    Args:
        domain_hints: Optional list of domain-specific terms for an
            additional broad query tier (e.g. ["brain", "nervous system"]).
            If None, this tier is skipped.
    """
    disease_words = [w for w in disease.split() if len(w) > 3]
    queries: List[str] = []

    if entity_type == "gene":
        # Tier 1: exact gene + exact disease phrase
        queries.append(
            f'({entity}[Title/Abstract]) AND ("{disease}"[Title/Abstract])')
        # Tier 2: gene + disease words (OR)
        if disease_words:
            dw = " OR ".join(f'{w}[Title/Abstract]' for w in disease_words)
            queries.append(f'({entity}[Title/Abstract]) AND ({dw})')
        # Tier 3: gene + configurable domain hints (if provided)
        if domain_hints:
            hints = " OR ".join(
                f'"{h}"[Title/Abstract]' for h in domain_hints)
            queries.append(f'({entity}[Title/Abstract]) AND ({hints})')
        # Tier 4: gene only (last resort)
        queries.append(f'{entity}[Title/Abstract]')

    elif entity_type in ("go_term", "pathway"):
        short = _extract_key_terms(entity)
        queries.append(
            f'("{entity}"[Title/Abstract]) AND ("{disease}"[Title/Abstract])')
        if short and disease_words:
            dw = " OR ".join(f'{w}[Title/Abstract]' for w in disease_words)
            queries.append(f'({short}[Title/Abstract]) AND ({dw})')
        if short:
            queries.append(f'{short}[Title/Abstract]')
    else:
        queries.append(f'{entity} AND "{disease}"')

    return queries


def _extract_key_terms(entity: str) -> str:
    """Extract searchable terms from a long GO/pathway name."""
    stopwords = {"of", "the", "and", "in", "to", "by", "for", "from",
                 "with", "into", "via", "involved", "process", "activity",
                 "regulation", "positive", "negative", "complex"}
    words = [w for w in entity.split()
             if w.lower() not in stopwords and len(w) > 2]
    return " ".join(words[:4])


# ---------------------------------------------------------------------------
# All-tier retrieval with merge & deduplication
# ---------------------------------------------------------------------------

def _retrieve_all_tiers(
    entity: str, entity_type: str, disease: str,
    max_per_tier: int = 10,
    domain_hints: Optional[List[str]] = None,
) -> Tuple[List[str], Dict[str, int], Dict[str, str]]:
    """
    Execute ALL query tiers, merge PMIDs, deduplicate.

    Returns:
        pmids: deduplicated ordered list
        provenance: pmid → best (lowest) tier number
        query_map: pmid → query string that first found it
    """
    queries = build_queries(entity, entity_type, disease, domain_hints)
    seen: Set[str] = set()
    ordered: List[str] = []
    provenance: Dict[str, int] = {}
    query_map: Dict[str, str] = {}

    for tier_idx, query in enumerate(queries, start=1):
        log.info(f"  tier {tier_idx}/{len(queries)}: "
                 f"'{query[:90]}' (max={max_per_tier})")
        pmids = _esearch(query, max_per_tier)
        new_count = 0
        for pid in pmids:
            if pid not in seen:
                seen.add(pid)
                ordered.append(pid)
                provenance[pid] = tier_idx
                query_map[pid] = query
                new_count += 1
        log.info(f"    -> {len(pmids)} hits, {new_count} new")
        time.sleep(0.35 if _NCBI_API_KEY else 0.5)

    log.info(f"  merged: {len(ordered)} unique PMIDs from {len(queries)} tiers")
    return ordered, provenance, query_map


# ---------------------------------------------------------------------------
# Semantic similarity (sentence-transformers)
# ---------------------------------------------------------------------------

def _build_semantic_query(
    entity: str, entity_type: str, disease: str,
) -> str:
    """
    Construct a compact query string for embedding-based comparison.

    Gene queries are precision-oriented (symbol + disease + functional terms).
    GO/pathway queries are broader to benefit from semantic matching.
    """
    if entity_type == "gene":
        return (f"{entity} gene {disease} "
                "expression regulation mechanism biomarker")
    elif entity_type == "go_term":
        return (f"{entity} biological process {disease} "
                "molecular function cellular mechanism")
    elif entity_type == "pathway":
        return (f"{entity} signaling pathway {disease} "
                "molecular mechanism therapeutic target")
    return f"{entity} {disease}"


def _compute_semantic_scores(
    papers: List[Paper], entity: str, entity_type: str, disease: str,
) -> bool:
    """
    Compute cosine similarity between a semantic query embedding and each
    paper's title + abstract embedding using a sentence-transformer model.

    Writes scores directly to paper.similarity_score.
    Returns True if embeddings were computed, False on fallback.
    """
    if not papers:
        return False

    query_text = _build_semantic_query(entity, entity_type, disease)
    doc_texts = [f"{p.title}. {p.abstract[:512]}" for p in papers]

    embeddings = _encode_texts([query_text] + doc_texts)
    if embeddings is None:
        return False

    query_vec = embeddings[0]
    doc_vecs = embeddings[1:]

    # Cosine similarity (vectors are L2-normalised by _encode_texts)
    sims = doc_vecs @ query_vec
    for i, p in enumerate(papers):
        p.similarity_score = round(float(sims[i]), 4)

    return True


# ---------------------------------------------------------------------------
# Pre-filter (discard clearly low-value papers)
# ---------------------------------------------------------------------------

def _prefilter(
    papers: List[Paper], entity: str, disease: str,
) -> List[Paper]:
    """
    Conservative pre-filter to remove clearly low-value papers:
      - No abstract
      - No mention of entity OR disease in title+abstract
    """
    entity_low = entity.lower()
    disease_low = disease.lower()
    disease_words = {w for w in disease_low.split() if len(w) > 3}

    kept = []
    for p in papers:
        if not p.abstract:
            continue
        full = (p.title + " " + p.abstract).lower()
        has_entity = entity_low in full
        has_disease = (disease_low in full
                       or any(w in full for w in disease_words))
        if not has_entity and not has_disease:
            continue
        kept.append(p)

    removed = len(papers) - len(kept)
    if removed:
        log.info(f"  pre-filter: removed {removed}/{len(papers)} "
                 "low-value papers")
    return kept


# ---------------------------------------------------------------------------
# Multi-criteria relevance scoring (~20 pt scale)
# ---------------------------------------------------------------------------

def _score_relevance(paper: Paper, entity: str, disease: str) -> float:
    """
    Lexical relevance score based on entity/disease mention patterns,
    recency, study type, mechanistic depth, and abstract substance.
    """
    entity_low = entity.lower()
    disease_low = disease.lower()
    disease_words = {w for w in disease_low.split() if len(w) > 3}

    t = paper.title.lower()
    a = paper.abstract.lower()
    full = t + " " + a
    s = 0.0

    # Entity mention (0–4)
    if entity_low in t:  s += 3.0
    if entity_low in a:  s += 1.0

    # Disease mention (0–4)
    if disease_low in full:
        s += 3.0
    elif any(w in full for w in disease_words):
        s += 1.5
    if disease_low in t:
        s += 1.0

    # Recency (0–3)
    if paper.year > 0:
        age = _CURRENT_YEAR - paper.year
        if   age <= 2:  s += 3.0
        elif age <= 5:  s += 2.0
        elif age <= 10: s += 1.0

    # Study type (0–1.5)
    if any(st in full for st in _STRONG_STUDY):
        s += 1.5
    elif "review" in full:
        s += 0.5

    # Mechanistic depth (0–3)
    s += min(3.0, sum(0.75 for m in _MECHANISM_TERMS if m in full))

    # Abstract substance (0–1.5)
    alen = len(paper.abstract)
    if   alen > 800: s += 1.5
    elif alen > 400: s += 1.0
    elif alen > 100: s += 0.5

    # Human study (0–1)
    if any(kw in full for kw in
           ["human", "patients", "clinical", "subjects"]):
        s += 1.0

    return round(s, 2)


# ---------------------------------------------------------------------------
# Quality scoring (0–5 scale)
# ---------------------------------------------------------------------------

def _score_quality(paper: Paper) -> float:
    """
    Intrinsic paper quality score. Journal prestige is a weak signal
    and does not dominate the total.

    Components:
      - Recency              (0–1.0)
      - Abstract depth       (0–1.0)
      - Study type strength  (0–1.0)
      - Journal quality prior (0–0.8)  weak signal, capped
      - Impact factor        (0–0.5)  placeholder hook
      - Citation count       (0–0.5)  placeholder hook
    Max without hooks: ~3.8
    """
    q = 0.0

    # Recency
    if paper.year > 0:
        age = _CURRENT_YEAR - paper.year
        if   age <= 2:  q += 1.0
        elif age <= 5:  q += 0.6
        elif age <= 10: q += 0.3

    # Abstract informativeness
    alen = len(paper.abstract)
    if   alen > 1200: q += 1.0
    elif alen > 600:  q += 0.7
    elif alen > 200:  q += 0.3

    # Study type strength
    full = (paper.title + " " + paper.abstract).lower()
    if any(st in full for st in _STRONG_STUDY):
        q += 1.0
    elif "review" in full:
        q += 0.4

    # Journal quality prior — weak signal, capped at 0.8
    if paper.journal:
        jlow = paper.journal.lower()
        if any(j in jlow for j in _TIER1_JOURNALS):
            q += 0.8
        elif any(j in jlow for j in _TIER2_JOURNALS):
            q += 0.4
        else:
            q += 0.1

    # Impact factor hook — enrich externally, e.g. via Scimago or CrossRef
    # if getattr(paper, 'impact_factor', None):
    #     q += min(0.5, paper.impact_factor / 40.0)

    # Citation count hook — enrich externally, e.g. via OpenCitations or iCite
    # if getattr(paper, 'citation_count', None):
    #     q += min(0.5, paper.citation_count / 200.0)

    return round(q, 2)


# ---------------------------------------------------------------------------
# Evidence-type classification (for scientific reporting)
# ---------------------------------------------------------------------------

def _classify_evidence_type(paper: Paper) -> str:
    """
    Classify the biological evidence type of a paper for scientific reporting.

    Priority-ordered so stronger evidence categories take precedence over
    weaker ones. Operates on title + abstract.

    Distinct from _classify_study_type(), which is used only for diversity
    selection during ranking.
    """
    full = (paper.title + " " + paper.abstract).lower()

    if any(t in full for t in ["meta-analysis", "systematic review", "cochrane"]):
        return "meta_analysis_or_systematic_review"
    if any(t in full for t in [
        "gwas", "genome-wide association", "snp", "variant", "mutation",
        "polymorphism", "copy number variation", "cnv", "locus", "allele",
        "hereditary", "germline", "somatic mutation",
    ]):
        return "genetic_association"
    if any(t in full for t in [
        "rnaseq", "rna-seq", "mrna expression", "gene expression",
        "transcriptom", "microarray", "differential expression",
        "upregulated", "downregulated", "expression profil",
        "single-cell", "scrna",
    ]):
        return "expression_evidence"
    if any(t in full for t in [
        "clinical trial", "randomized controlled", "phase ii", "phase iii",
        "phase 2", "phase 3", "biomarker", "diagnostic marker",
        "sensitivity", "specificity", "auc", "roc", "prognos",
        "patient cohort", "survival", "serum level",
    ]):
        return "clinical_biomarker"
    if any(t in full for t in [
        "pathway", "signaling", "cascade", "mechanism", "kinase",
        "phosphorylat", "transcription factor", "regulatory network",
        "protein interaction", "binding", "upstream", "downstream",
        "crosstalk", "feedback loop",
    ]):
        return "mechanistic_pathway"
    if any(t in full for t in [
        "mouse model", "rat model", "animal model", "knockout",
        "transgenic", "in vivo", "murine", "xenograft", "zebrafish",
    ]):
        return "animal_model"
    if any(t in full for t in [
        "cell line", "in vitro", "cell culture", "hela", "mcf-7",
        "hek293", "transfect", "overexpress", "knockdown", "sirna", "shrna",
    ]):
        return "cell_line"
    if any(t in full for t in ["review", "overview", "perspective", "commentary"]):
        return "review_only"
    return "indirect_or_weak"


# ---------------------------------------------------------------------------
# Diversity-aware final selection
# ---------------------------------------------------------------------------

def _classify_study_type(paper: Paper) -> str:
    full = (paper.title + " " + paper.abstract).lower()
    if any(t in full for t in ["meta-analysis", "systematic review"]):
        return "review"
    if any(t in full for t in ["clinical trial", "randomized", "rct"]):
        return "clinical_trial"
    if any(t in full for t in ["gwas", "genome-wide association"]):
        return "gwas"
    if any(t in full for t in ["cohort", "longitudinal", "case-control"]):
        return "observational"
    if any(t in full for t in ["in vitro", "cell line", "cell culture"]):
        return "in_vitro"
    if any(t in full for t in ["mouse", "rat", "animal model"]):
        return "animal"
    return "other"


def _year_bucket(year: int) -> str:
    if year <= 0:   return "unknown"
    age = _CURRENT_YEAR - year
    if age <= 2:    return "recent"
    if age <= 5:    return "5yr"
    if age <= 10:   return "10yr"
    return "older"


def _diversity_select(papers: List[Paper], top_k: int) -> List[Paper]:
    """
    Greedy diversity-aware selection from papers sorted by final_score.
    Penalises over-represented study types and year buckets.
    """
    if len(papers) <= top_k:
        return papers

    type_counts: Dict[str, int] = {}
    year_counts: Dict[str, int] = {}
    selected: List[Paper] = []
    remaining = list(papers)

    for _ in range(top_k):
        if not remaining:
            break

        best_idx = 0
        best_eff = -1.0

        for i, p in enumerate(remaining):
            stype = _classify_study_type(p)
            yb = _year_bucket(p.year)
            penalty = (0.15 * type_counts.get(stype, 0)
                       + 0.10 * year_counts.get(yb, 0))
            eff = p.final_score - penalty
            if eff > best_eff:
                best_eff = eff
                best_idx = i

        chosen = remaining.pop(best_idx)
        st = _classify_study_type(chosen)
        yb = _year_bucket(chosen.year)
        type_counts[st] = type_counts.get(st, 0) + 1
        year_counts[yb] = year_counts.get(yb, 0) + 1
        selected.append(chosen)

    return selected


# ---------------------------------------------------------------------------
# Public API — backward compatible
# ---------------------------------------------------------------------------

def search_pubmed(
    entity: str,
    entity_type: str,
    disease: str,
    max_results: int = 10,
    domain_hints: Optional[List[str]] = None,
) -> List[Paper]:
    """
    Search PubMed across ALL query tiers, merge and deduplicate.

    Args:
        domain_hints: Optional domain-specific terms for an additional
            broad query tier (e.g. ["brain", "nervous system"]).

    Returns papers with metadata and provenance tags, unscored.
    """
    log.info(f"PubMed search: '{entity}' ({entity_type}) + '{disease}'")
    pmids, provenance, query_map = _retrieve_all_tiers(
        entity, entity_type, disease,
        max_per_tier=max_results, domain_hints=domain_hints,
    )
    if not pmids:
        log.info("  -> No results across all query tiers")
        return []

    # Fetch metadata in batches of 200 (NCBI limit)
    papers: List[Paper] = []
    for i in range(0, len(pmids), 200):
        batch = pmids[i:i + 200]
        papers.extend(_efetch(batch))
        if i + 200 < len(pmids):
            time.sleep(0.35 if _NCBI_API_KEY else 0.5)

    for p in papers:
        p.query_entity = entity
        p.query_entity_type = entity_type
        p.query_tier = provenance.get(p.pmid, 0)
        p.query_string = query_map.get(p.pmid, "")

    log.info(f"  -> {len(papers)} papers fetched "
             f"from {len(pmids)} unique PMIDs")
    return papers


def rank_papers(
    papers: List[Paper],
    disease: str,
    entity: str,
    top_k: int = 5,
    semantic: bool = True,
    alpha: float = 0.3,
    beta: float = 2.0,
) -> List[Paper]:
    """
    Score, filter, and select top papers with diversity-aware reranking.

    Scoring pipeline:
      1. Pre-filter clearly low-value papers
      2. Lexical relevance score (0–~20) → paper.relevance_score
      3. Quality score (0–~4) → paper.quality_score
      4. Semantic similarity (0–1) → paper.similarity_score
      5. Combined → paper.final_score = relevance + α·quality + β·similarity
      6. Diversity-aware greedy selection

    All component scores are preserved as separate fields.

    Args:
        semantic: Compute real semantic similarity (default True).
                  Falls back to lexical-only if embeddings unavailable.
        alpha: Weight for quality score in final combination.
        beta: Weight for semantic similarity in final combination.
    """
    if not papers:
        return []

    # Step 1: Pre-filter
    papers = _prefilter(papers, entity, disease)
    if not papers:
        return []

    # Step 2–3: Relevance + quality
    for p in papers:
        p.relevance_score = _score_relevance(p, entity, disease)
        p.quality_score = _score_quality(p)

    # Step 4: Semantic similarity
    used_semantic = False
    if semantic:
        etype = papers[0].query_entity_type if papers else "gene"
        used_semantic = _compute_semantic_scores(
            papers, entity, etype, disease)
        if used_semantic:
            log.info(f"  semantic ({_EMBED_MODEL_NAME}): "
                     f"scored {len(papers)} papers")

    # Step 5: Combine scores + classify evidence type
    # relevance_score (lexical, 0–~20) is kept untouched for graph_builder.py
    # which normalises it with /20.0. final_score drives ranking.
    for p in papers:
        p.final_score = round(
            p.relevance_score
            + alpha * p.quality_score
            + (beta * p.similarity_score if used_semantic else 0.0),
            2,
        )
        p.evidence_type = _classify_evidence_type(p)

    papers.sort(key=lambda p: p.final_score, reverse=True)

    # Step 6: Diversity-aware selection
    selected = _diversity_select(papers, top_k)

    # selection_score marks the papers that were actually chosen.
    # All four component scores (relevance, quality, similarity, final) remain
    # scientifically distinct and are not overwritten.
    for p in selected:
        p.selection_score = p.final_score

    log.info(f"Ranked {len(papers)} papers for '{entity}' + '{disease}': "
             f"top scores = {[p.final_score for p in selected[:3]]}")
    return selected
