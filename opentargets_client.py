"""
Open Targets Platform client for target–disease evidence and drug data.

Uses the public GraphQL API (no API key required).
Endpoint: https://api.platform.opentargets.org/api/v4/graphql
"""
from __future__ import annotations

import time
from typing import Dict, List

import requests

from models import OpenTargetsEvidence
from utils import get_logger

log = get_logger("opentargets")

GRAPHQL_URL = "https://api.platform.opentargets.org/api/v4/graphql"

# Maps gene symbol → Ensembl ID (cached per session)
_ENSG_CACHE: Dict[str, str] = {}


def _symbol_to_ensembl(gene: str) -> str | None:
    """Resolve gene symbol to Ensembl ID via Open Targets search."""
    if gene in _ENSG_CACHE:
        return _ENSG_CACHE[gene]

    query = """
    query search($q: String!) {
      search(queryString: $q, entityNames: ["target"], page: {size: 3, index: 0}) {
        hits { id name }
      }
    }
    """
    try:
        resp = requests.post(GRAPHQL_URL, json={"query": query, "variables": {"q": gene}}, timeout=15)
        resp.raise_for_status()
        hits = resp.json().get("data", {}).get("search", {}).get("hits", [])
        for h in hits:
            if gene.upper() in h.get("name", "").upper() or gene.upper() in h.get("id", "").upper():
                _ENSG_CACHE[gene] = h["id"]
                return h["id"]
        if hits:
            _ENSG_CACHE[gene] = hits[0]["id"]
            return hits[0]["id"]
    except Exception as exc:
        log.warning(f"Ensembl lookup failed for {gene}: {exc}")
    return None


def _search_disease_id(disease: str) -> str | None:
    """Resolve disease name to EFO ID via Open Targets search."""
    query = """
    query search($q: String!) {
      search(queryString: $q, entityNames: ["disease"], page: {size: 5, index: 0}) {
        hits { id name }
      }
    }
    """
    try:
        resp = requests.post(GRAPHQL_URL, json={"query": query, "variables": {"q": disease}}, timeout=15)
        resp.raise_for_status()
        hits = resp.json().get("data", {}).get("search", {}).get("hits", [])
        if hits:
            return hits[0]["id"]
    except Exception as exc:
        log.warning(f"Disease ID lookup failed for '{disease}': {exc}")
    return None


def _fetch_association(ensembl_id: str, disease_id: str, gene: str) -> OpenTargetsEvidence | None:
    """Fetch association score between a target and disease."""
    query = """
    query assoc($ensemblId: String!) {
      target(ensemblId: $ensemblId) {
        id
        approvedSymbol
        associatedDiseases(page: {size: 50, index: 0}) {
          rows {
            disease { id name }
            score
            datatypeScores { id score }
          }
        }
      }
    }
    """
    try:
        resp = requests.post(
            GRAPHQL_URL,
            json={"query": query, "variables": {"ensemblId": ensembl_id}},
            timeout=20,
        )
        resp.raise_for_status()
        data = resp.json().get("data", {}).get("target", {})
        if not data:
            return None

        rows = data.get("associatedDiseases", {}).get("rows", [])
        # Find the best matching disease
        best = None
        disease_id_lower = disease_id.lower()
        for row in rows:
            rid = row.get("disease", {}).get("id", "")
            if rid.lower() == disease_id_lower:
                best = row
                break
        # If no exact match, take the highest-scoring row that's remotely relevant
        if not best and rows:
            best = max(rows, key=lambda r: r.get("score", 0))

        if not best:
            return None

        # Parse datatype scores
        dt_scores = {d["id"]: d["score"] for d in best.get("datatypeScores", [])}
        return OpenTargetsEvidence(
            gene=gene,
            disease_name=best.get("disease", {}).get("name", ""),
            disease_id=best.get("disease", {}).get("id", ""),
            overall_score=best.get("score", 0.0),
            genetic_association=dt_scores.get("genetic_association", 0.0),
            known_drug=dt_scores.get("known_drug", 0.0),
            literature=dt_scores.get("literature", 0.0),
            animal_model=dt_scores.get("animal_model", 0.0),
            affected_pathway=dt_scores.get("affected_pathway", 0.0),
        )
    except Exception as exc:
        log.warning(f"Open Targets association query failed for {gene}: {exc}")
    return None


def _fetch_drugs(ensembl_id: str, gene: str) -> List[Dict]:
    """Fetch known drugs targeting a gene."""
    query = """
    query drugs($ensemblId: String!) {
      target(ensemblId: $ensemblId) {
        drugAndClinicalCandidates {
          rows {
            drug { id name mechanismsOfAction { rows { actionType } } }
            maxClinicalStage
            diseases { disease { id name } }
          }
        }
      }
    }
    """
    try:
        resp = requests.post(
            GRAPHQL_URL,
            json={"query": query, "variables": {"ensemblId": ensembl_id}},
            timeout=15,
        )
        resp.raise_for_status()
        rows = (resp.json().get("data", {}).get("target", {})
                .get("drugAndClinicalCandidates", {}).get("rows", []))
        drugs = []
        for r in rows:
            drug_info = r.get("drug", {})
            moa_rows = drug_info.get("mechanismsOfAction", {}).get("rows", [])
            mechanism = moa_rows[0].get("actionType", "") if moa_rows else ""
            diseases = r.get("diseases", [])
            disease_name = ""
            if diseases:
                disease_name = diseases[0].get("disease", {}).get("name", "")
            drugs.append({
                "drug_id": drug_info.get("id", ""),
                "name": drug_info.get("name", ""),
                "mechanism": mechanism,
                "phase": str(r.get("maxClinicalStage", "")),
                "status": "",
                "disease": disease_name,
            })
        return drugs
    except Exception as exc:
        log.warning(f"Drug query failed for {gene}: {exc}")
    return []


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def fetch_opentargets_evidence(
    disease: str, genes: List[str],
) -> Dict[str, OpenTargetsEvidence]:
    """
    Query Open Targets for each gene's association with the disease.
    Returns dict: gene -> OpenTargetsEvidence (or empty dict entry if none).
    """
    results: Dict[str, OpenTargetsEvidence] = {}

    disease_id = _search_disease_id(disease)
    if not disease_id:
        log.warning(f"Could not resolve disease '{disease}' in Open Targets — trying broad search")
        # Try just the key words
        words = [w for w in disease.split() if len(w) > 3]
        for w in words:
            disease_id = _search_disease_id(w)
            if disease_id:
                break
    if not disease_id:
        log.warning("Open Targets: no disease ID found, skipping")
        return results

    log.info(f"Open Targets disease ID: {disease_id}")

    for gene in genes:
        ensembl_id = _symbol_to_ensembl(gene)
        if not ensembl_id:
            log.info(f"  {gene}: no Ensembl ID found, skipping")
            continue

        ev = _fetch_association(ensembl_id, disease_id, gene)
        if ev:
            # Also fetch drugs
            drugs = _fetch_drugs(ensembl_id, gene)
            ev.drugs = drugs
            results[gene] = ev
            log.info(f"  {gene}: score={ev.overall_score:.3f}, "
                     f"drugs={len(drugs)}, disease={ev.disease_name}")
        else:
            log.info(f"  {gene}: no association found")
        time.sleep(0.2)

    log.info(f"Open Targets: {len(results)}/{len(genes)} genes with evidence")
    return results
