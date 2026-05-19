"""
Therapeutic relevance synthesis using LLM + retrieved evidence.

Produces research-oriented treatment assessments (NOT patient recommendations).
Uses compact structured evidence context — the LLM focuses on reasoning
about therapeutic potential, not summarizing raw data.
"""
from __future__ import annotations

import json
from typing import List

from openai import OpenAI

from evidence_context import build_evidence_context
from models import EntityEvidence, FeatureInputs, TherapeuticRelevance
from utils import env_or_none, get_logger

log = get_logger("therapeutic")

_OPENAI_KEY = env_or_none("OPENAI_API_KEY")

_SYSTEM_PROMPT = """\
You are a biomedical researcher. Given structured evidence for entities
ranked by a disease-classification ML model, assess each entity's
THERAPEUTIC / TREATMENT RELEVANCE (research-oriented, NOT patient advice).

For each entity you receive:
- Deterministic scores: composite evidence score with feature breakdown
- Database evidence: Open Targets drug scores, DisGeNET
- Clinical trials: NCT IDs, status, phase, interventions
- Literature: top papers with PMIDs
- Graph structure: drug nodes, trial nodes, cross-view support

YOUR TASK — for each entity, provide:
1. category: one of [established therapeutic relevance, emerging clinical
   relevance, preclinical/mechanistic relevance, plausible but weak
   treatment hypothesis, no meaningful treatment evidence]
2. rationale: 1-3 sentences citing specific evidence
3. drugs: drug names FROM the provided evidence only
4. trials: NCT IDs FROM the provided evidence only
5. provenance: sources supporting the assessment

RULES:
- Only cite drugs, trials, and PMIDs that appear in the evidence.
- Do NOT invent drug names or NCT IDs.
- Use Open Targets drug scores and trial phases to calibrate confidence.
- Be conservative: "no meaningful treatment evidence" is fine.

Return a JSON object: {"assessments": [...]}.
Each element: {"entity", "entity_type", "category", "rationale",
"drugs": [], "trials": [], "provenance": [{"source", "id", "note"}]}"""


def _parse_therapeutic_response(raw: str) -> List[TherapeuticRelevance]:
    """Parse a JSON response into TherapeuticRelevance objects."""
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
        results.append(TherapeuticRelevance(
            entity=item.get("entity", ""),
            entity_type=item.get("entity_type", ""),
            category=item.get("category", "no meaningful treatment evidence"),
            rationale=item.get("rationale", ""),
            drugs=item.get("drugs", []),
            trials=item.get("trials", []),
            provenance=item.get("provenance", []),
        ))
    return results


# Maximum entities per LLM call.
_BATCH_SIZE = 10


def synthesize_therapeutic_relevance(
    inputs: FeatureInputs,
    entity_evidence: List[EntityEvidence],
    model: str = "gpt-4o-mini",
    batch_size: int = _BATCH_SIZE,
) -> List[TherapeuticRelevance]:
    """
    Use LLM to assess therapeutic relevance from structured evidence.

    When len(entity_evidence) > batch_size, splits into batches to keep
    context within token limits and improve per-entity quality.
    """
    if not _OPENAI_KEY:
        log.warning("OPENAI_API_KEY not set — skipping therapeutic synthesis")
        return []

    client = OpenAI(api_key=_OPENAI_KEY.strip())
    all_results: List[TherapeuticRelevance] = []

    batches = [
        entity_evidence[i:i + batch_size]
        for i in range(0, len(entity_evidence), batch_size)
    ]

    for batch_idx, batch in enumerate(batches):
        context = build_evidence_context(inputs, batch)

        user_prompt = (
            f"Assess therapeutic / treatment relevance for **{inputs.disease}**.\n\n"
            f"{context}\n\n"
            f"Return assessments for all {len(batch)} entities."
        )

        log.info(f"Therapeutic synthesis: {model}, batch {batch_idx + 1}/{len(batches)}, "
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
            batch_results = _parse_therapeutic_response(raw)
            all_results.extend(batch_results)
            log.info(f"Therapeutic batch {batch_idx + 1}: {len(batch_results)} assessments")

        except Exception as exc:
            log.error(f"Therapeutic synthesis batch {batch_idx + 1} failed: {exc}")

    log.info(f"Therapeutic synthesis total: {len(all_results)} assessments")

    # Completeness check: ensure every entity received an assessment.
    received = {r.entity for r in all_results}
    for ev in entity_evidence:
        if ev.entity not in received:
            log.warning(f"Therapeutic assessment missing for '{ev.entity}' — "
                        f"adding 'no meaningful treatment evidence' fallback")
            all_results.append(TherapeuticRelevance(
                entity=ev.entity,
                entity_type=ev.entity_type,
                category="no meaningful treatment evidence",
                rationale="Assessment was not returned by the LLM batch.",
            ))

    return all_results
