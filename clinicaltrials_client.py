"""
ClinicalTrials.gov client for therapy/trial context.

Uses the public ClinicalTrials.gov REST API v2 (no key required).
Endpoint: https://clinicaltrials.gov/api/v2/studies
"""
from __future__ import annotations

import time
from typing import Dict, List

from models import ClinicalTrialRecord
from utils import get_logger, safe_get

log = get_logger("clinicaltrials")

BASE_URL = "https://clinicaltrials.gov/api/v2/studies"


def _search_trials(
    query: str, max_results: int = 5,
) -> List[ClinicalTrialRecord]:
    """Search ClinicalTrials.gov for studies matching a query."""
    params = {
        "query.term": query,
        "pageSize": str(max_results),
        "format": "json",
        "fields": "NCTId,BriefTitle,OverallStatus,Phase,Condition,InterventionName",
    }
    resp = safe_get(BASE_URL, params=params, timeout=15)
    if resp is None:
        return []

    try:
        data = resp.json()
    except Exception:
        log.warning("Failed to parse ClinicalTrials.gov JSON")
        return []

    records = []
    studies = data.get("studies", [])
    for study in studies:
        proto = study.get("protocolSection", {})
        ident = proto.get("identificationModule", {})
        status_mod = proto.get("statusModule", {})
        design = proto.get("designModule", {})
        cond_mod = proto.get("conditionsModule", {})
        interv_mod = proto.get("armsInterventionsModule", {})

        nct_id = ident.get("nctId", "")
        title = ident.get("briefTitle", "")
        status = status_mod.get("overallStatus", "")

        phases = design.get("phases", [])
        phase = ", ".join(phases) if phases else ""

        conditions = cond_mod.get("conditions", [])

        interventions = []
        for arm in interv_mod.get("interventions", []):
            name = arm.get("name", "")
            if name:
                interventions.append(name)

        if nct_id:
            records.append(ClinicalTrialRecord(
                nct_id=nct_id,
                title=title,
                status=status,
                phase=phase,
                conditions=conditions,
                interventions=interventions,
                url=f"https://clinicaltrials.gov/study/{nct_id}",
            ))

    return records


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def fetch_clinical_trials(
    disease: str,
    genes: List[str],
    max_per_entity: int = 3,
) -> Dict[str, List[ClinicalTrialRecord]]:
    """
    Search ClinicalTrials.gov for each gene + disease combination.
    Returns dict: gene -> list of ClinicalTrialRecord.
    """
    results: Dict[str, List[ClinicalTrialRecord]] = {}

    for gene in genes:
        query = f"{gene} AND {disease}"
        log.info(f"ClinicalTrials.gov: '{query}'")
        trials = _search_trials(query, max_results=max_per_entity)

        if not trials:
            # Broaden: gene-only search
            trials = _search_trials(gene, max_results=max_per_entity)

        for t in trials:
            t.query_entity = gene

        results[gene] = trials
        log.info(f"  -> {len(trials)} trials for {gene}")
        time.sleep(0.3)

    total = sum(len(v) for v in results.values())
    log.info(f"ClinicalTrials.gov: {total} trials across {len(genes)} genes")
    return results
