"""
Diagnostic relevance synthesis using LLM + retrieved evidence.

Produces research-oriented diagnostic assessments (NOT patient diagnoses).
Uses compact structured evidence context — the LLM focuses on reasoning
about diagnostic relevance, not summarizing raw data.
"""
from __future__ import annotations

import json
from typing import List

from openai import OpenAI

from evidence_context import build_evidence_context
from models import DiagnosticRelevance, EntityEvidence, FeatureInputs
from utils import env_or_none, get_logger

log = get_logger("diagnostic")

_OPENAI_KEY = env_or_none("OPENAI_API_KEY")

_SYSTEM_PROMPT = """\
You are a biomedical researcher. Given structured evidence for entities
ranked by a disease-classification ML model, assess each entity's
DIAGNOSTIC RELEVANCE (research-oriented, NOT patient diagnosis).

For each entity you receive:
- Deterministic scores: composite evidence score with feature breakdown
- Database evidence: DisGeNET, Open Targets scores
- Literature: top papers with PMIDs and relevance scores
- Graph structure: neighbor types and cross-view support

YOUR TASK — for each entity, provide:
1. category: one of [established diagnostic relevance, possible stratification
   relevance, exploratory diagnostic relevance, insufficient evidence]
2. rationale: 1-3 sentences explaining WHY, citing specific evidence
3. provenance: list of sources that support the assessment

RULES:
- Only cite PMIDs, database IDs, or scores present in the evidence provided.
- Do NOT invent references. If evidence is sparse, say so.
- Let the composite score guide your confidence, but reason about mechanism.
- Be conservative: "insufficient evidence" is correct when warranted.

Return a JSON object: {"assessments": [...]}.
Each element: {"entity", "entity_type", "category", "rationale",
"provenance": [{"source", "id", "note"}]}"""


def _parse_diagnostic_response(raw: str) -> List[DiagnosticRelevance]:
    """Parse a JSON response into DiagnosticRelevance objects."""
    parsed = json.loads(raw)
    items = parsed
    if isinstance(parsed, dict):
        items = (parsed.get("assessments")
                 or parsed.get("results")
                 or parsed.get("entities")
                 or parsed.get("data", []))
    if not isinstance(items, list):
        items = [items]

    results = []
    for item in items:
        if not isinstance(item, dict):
            continue
        results.append(DiagnosticRelevance(
            entity=item.get("entity", ""),
            entity_type=item.get("entity_type", ""),
            category=item.get("category", "insufficient evidence"),
            rationale=item.get("rationale", ""),
            provenance=item.get("provenance", []),
        ))
    return results


# Maximum entities per LLM call. Keeps context within token limits
# and improves per-entity assessment quality.
_BATCH_SIZE = 10


def synthesize_diagnostic_relevance(
    inputs: FeatureInputs,
    entity_evidence: List[EntityEvidence],
    model: str = "gpt-4o-mini",
    batch_size: int = _BATCH_SIZE,
) -> List[DiagnosticRelevance]:
    """
    Use LLM to assess diagnostic relevance from structured evidence.

    When len(entity_evidence) > batch_size, splits into batches to keep
    context within token limits and improve per-entity quality.
    """
    if not _OPENAI_KEY:
        log.warning("OPENAI_API_KEY not set — skipping diagnostic synthesis")
        return []

    client = OpenAI(api_key=_OPENAI_KEY.strip())
    all_results: List[DiagnosticRelevance] = []

    # Split into batches
    batches = [
        entity_evidence[i:i + batch_size]
        for i in range(0, len(entity_evidence), batch_size)
    ]

    for batch_idx, batch in enumerate(batches):
        context = build_evidence_context(inputs, batch)

        user_prompt = (
            f"Assess diagnostic relevance for **{inputs.disease}**.\n\n"
            f"{context}\n\n"
            f"Return assessments for all {len(batch)} entities."
        )

        log.info(f"Diagnostic synthesis: {model}, batch {batch_idx + 1}/{len(batches)}, "
                 f"{len(batch)} entities, ~{len(context)} chars context")

        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
                max_tokens=8192,
                response_format={"type": "json_object"},
            )
            raw = response.choices[0].message.content or "{}"
            batch_results = _parse_diagnostic_response(raw)
            all_results.extend(batch_results)
            log.info(f"Diagnostic batch {batch_idx + 1}: {len(batch_results)} assessments")

        except Exception as exc:
            log.error(f"Diagnostic synthesis batch {batch_idx + 1} failed: {exc}")

    log.info(f"Diagnostic synthesis total: {len(all_results)} assessments")

    # Completeness check: ensure every entity received an assessment.
    # LLM batches occasionally omit entities; fill gaps with a safe fallback
    # so downstream callers always get a complete list.
    received = {r.entity for r in all_results}
    for ev in entity_evidence:
        if ev.entity not in received:
            log.warning(f"Diagnostic assessment missing for '{ev.entity}' — "
                        f"adding 'insufficient evidence' fallback")
            all_results.append(DiagnosticRelevance(
                entity=ev.entity,
                entity_type=ev.entity_type,
                category="insufficient evidence",
                rationale="Assessment was not returned by the LLM batch.",
            ))

    return all_results
