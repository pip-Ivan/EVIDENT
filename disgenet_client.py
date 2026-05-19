"""
DisGeNET client for gene–disease association retrieval.

Uses DISGENET_API_KEY from .env.
API endpoint: https://api.disgenet.com/api/v1/gda/summary
"""
from __future__ import annotations

import time
from typing import Dict, List

from models import DiseaseAssociation
from utils import get_logger, safe_get, env_or_none

log = get_logger("disgenet")

BASE_URL = "https://api.disgenet.com/api/v1/gda/summary"
_API_KEY = env_or_none("DISGENET_API_KEY")


def fetch_disease_associations(
    disease: str,
    genes: List[str],
) -> Dict[str, List[DiseaseAssociation]]:
    """
    Query DisGeNET for disease associations for each gene.

    Returns dict mapping gene symbol -> list of DiseaseAssociation.
    Gracefully handles missing API key, rate limits, empty results, and errors.
    """
    if not _API_KEY:
        log.warning("DISGENET_API_KEY not set — skipping disease association lookup")
        return {g: [] for g in genes}

    headers = {
        "Authorization": f"Bearer {_API_KEY}",
        "Accept": "application/json",
    }
    results: Dict[str, List[DiseaseAssociation]] = {}

    for gene in genes:
        log.info(f"DisGeNET lookup: {gene}")
        params = {
            "gene_symbol": gene,
            "source": "CURATED",
        }
        resp = safe_get(BASE_URL, params=params, headers=headers)
        if resp is None:
            log.warning(f"  -> request failed for {gene}")
            results[gene] = []
            continue

        try:
            data = resp.json()
        except Exception:
            log.warning(f"  -> invalid JSON for {gene}")
            results[gene] = []
            continue

        associations = _parse_associations(gene, data)

        # Filter for associations relevant to the target disease
        disease_lower = disease.lower()
        relevant = [a for a in associations
                    if disease_lower in a.disease_name.lower()
                    or _partial_match(disease_lower, a.disease_name.lower())]

        # Keep top associations by score if none match the disease directly
        if not relevant:
            relevant = sorted(associations, key=lambda a: a.score, reverse=True)[:10]

        results[gene] = relevant
        log.info(f"  -> {len(relevant)} associations for {gene}")
        time.sleep(0.3)  # rate limiting

    return results


def _partial_match(disease: str, name: str) -> bool:
    """Check if major words of the disease appear in the association name."""
    disease_words = {w for w in disease.split() if len(w) > 3}
    return any(w in name for w in disease_words)


def _parse_associations(gene: str, data) -> List[DiseaseAssociation]:
    """Parse DisGeNET API v1 JSON response into DiseaseAssociation objects."""
    associations: List[DiseaseAssociation] = []

    # API v1 returns {"status": "OK", "payload": [...], ...}
    # where payload is a list at the top level (sibling of "status", "paging")
    if isinstance(data, dict):
        # The payload is the list items directly in the response
        records = data.get("payload", [])
        # If no "payload" key, the records might be at top-level list
        # (the v1 API returns list items as direct values alongside metadata)
        if not records:
            # Try extracting list items: filter out metadata keys
            records = [v for v in data.values() if isinstance(v, list)
                       and v and isinstance(v[0], dict) and "diseaseName" in v[0]]
            records = records[0] if records else []
            if not records:
                # The API returns records as a top-level list
                # Check if the response itself is the records list
                records = [data] if "diseaseName" in data else []
    elif isinstance(data, list):
        records = data
    else:
        return associations

    for rec in records:
        if not isinstance(rec, dict):
            continue

        disease_name = rec.get("diseaseName", "")
        disease_id = rec.get("diseaseUMLSCUI", "")
        score = float(rec.get("score", 0.0))
        source = "DisGeNET-CURATED"
        num_pmids = rec.get("numPMIDs", 0)
        evidence_level = rec.get("el", "")
        disease_classes = rec.get("diseaseClasses_MSH", [])

        if disease_name:
            assoc = DiseaseAssociation(
                gene=gene,
                disease_name=disease_name,
                disease_id=disease_id,
                score=score,
                source=f"{source} (EL: {evidence_level})" if evidence_level else source,
                pmids=[],  # individual PMIDs not returned in summary endpoint
            )
            associations.append(assoc)

    return associations
