"""
Deterministic post-generation verification.

Checks LLM-generated outputs against retrieved evidence to ensure:
  - Cited PMIDs exist in the retrieved paper set
  - Drug names exist in Open Targets evidence (with normalisation)
  - NCT IDs exist in retrieved clinical trials
  - Claims with unsupported references are downgraded

Verification results are stored in structured VerificationFlags on each
model object. Reader-facing report text is kept clean — full details go
to verification_report.json only.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

from models import (
    BiologicalTheme, DiagnosticRelevance, EntityEvidence,
    EvidenceClaim, NoveltyClassification, TherapeuticRelevance,
    VerificationFlags,
)
from utils import get_logger

log = get_logger("verification")


# ---------------------------------------------------------------------------
# Verification result structures
# ---------------------------------------------------------------------------
@dataclass
class VerificationIssue:
    """A single verification failure."""
    entity: str
    issue_type: str          # "invalid_pmid" | "invalid_drug" | "invalid_trial" | "unsupported_claim"
    detail: str
    source_field: str        # which output field contained the issue


@dataclass
class VerificationResult:
    """Aggregated verification results."""
    total_checks: int = 0
    issues: List[VerificationIssue] = field(default_factory=list)
    pmids_checked: int = 0
    pmids_invalid: int = 0
    drugs_checked: int = 0
    drugs_invalid: int = 0
    trials_checked: int = 0
    trials_invalid: int = 0
    claims_checked: int = 0
    claims_flagged: int = 0

    @property
    def is_clean(self) -> bool:
        return len(self.issues) == 0

    def summary(self) -> str:
        lines = [f"Verification: {self.total_checks} checks, {len(self.issues)} issues"]
        if self.pmids_checked:
            lines.append(f"  PMIDs: {self.pmids_checked} checked, {self.pmids_invalid} invalid")
        if self.drugs_checked:
            lines.append(f"  Drugs: {self.drugs_checked} checked, {self.drugs_invalid} invalid")
        if self.trials_checked:
            lines.append(f"  Trials: {self.trials_checked} checked, {self.trials_invalid} invalid")
        if self.claims_checked:
            lines.append(f"  Claims: {self.claims_checked} checked, {self.claims_flagged} flagged")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Drug name normalisation
# ---------------------------------------------------------------------------
# Common formulation / salt suffixes that should be stripped for matching.
_FORMULATION_SUFFIXES = (
    "hydrochloride", "hcl", "sodium", "potassium", "acetate",
    "maleate", "fumarate", "succinate", "tartrate", "mesylate",
    "besylate", "sulfate", "sulphate", "citrate", "phosphate",
    "calcium", "disodium", "dihydrate", "monohydrate",
    # Multi-word forms (applied after hyphen→space normalisation)
    "extended release", "sustained release",
    "sr", "er", "xr", "cr",
)

_SUFFIX_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(s) for s in _FORMULATION_SUFFIXES) + r")\b",
    re.IGNORECASE,
)


def _normalise_drug_name(name: str) -> str:
    """
    Normalise a drug name for matching.

    Steps:
      1. Unicode normalisation (NFKD) and lowercase
      2. Strip hyphens, punctuation, extra whitespace
      3. Remove common formulation / salt suffixes
      4. Collapse remaining whitespace
    """
    # Unicode normalise and lowercase
    name = unicodedata.normalize("NFKD", name).lower()
    # Replace hyphens, en-dashes, em-dashes with space
    name = re.sub(r"[-–—]", " ", name)
    # Remove non-alphanumeric except spaces
    name = re.sub(r"[^\w\s]", "", name)
    # Remove formulation suffixes
    name = _SUFFIX_PATTERN.sub("", name)
    # Collapse whitespace
    name = re.sub(r"\s+", " ", name).strip()
    return name


def _drug_matches(candidate: str, valid_normalised: Set[str]) -> bool:
    """
    Check if candidate drug name matches any valid drug.

    Uses exact normalised match first, then conservative fuzzy:
    checks if any valid drug name starts with the candidate or
    vice versa (catches abbreviation / truncation variants).
    """
    norm = _normalise_drug_name(candidate)
    if not norm:
        return False
    # Exact normalised match
    if norm in valid_normalised:
        return True
    # Conservative fuzzy: prefix match (min 4 chars to avoid false positives)
    if len(norm) >= 4:
        for valid in valid_normalised:
            if valid.startswith(norm) or norm.startswith(valid):
                return True
    return False


# ---------------------------------------------------------------------------
# Build valid reference sets from retrieved evidence
# ---------------------------------------------------------------------------
def _build_valid_sets(
    entity_evidence: List[EntityEvidence],
) -> Tuple[Set[str], Set[str], Set[str]]:
    """
    Collect all valid PMIDs, drug names, and NCT IDs from retrieved evidence.

    Drug names are stored in normalised form for matching.

    Returns (valid_pmids, valid_drugs_normalised, valid_trials).
    """
    valid_pmids: Set[str] = set()
    valid_drugs: Set[str] = set()
    valid_trials: Set[str] = set()

    for ev in entity_evidence:
        for p in ev.papers:
            if p.pmid:
                valid_pmids.add(p.pmid)
        for da in ev.disease_associations:
            for pmid in da.pmids:
                if pmid:
                    valid_pmids.add(pmid)
        for ot in ev.opentargets_evidence:
            for drug in ot.drugs:
                name = drug.get("name", "").strip()
                if name:
                    valid_drugs.add(_normalise_drug_name(name))
        for ct in ev.clinical_trials:
            if ct.nct_id:
                valid_trials.add(ct.nct_id)

    return valid_pmids, valid_drugs, valid_trials


# ---------------------------------------------------------------------------
# PMID extraction from free text
# ---------------------------------------------------------------------------
_PMID_PATTERN = re.compile(r"PMID[:\s]*(\d{6,9})", re.IGNORECASE)


def _extract_pmids(text: str) -> List[str]:
    """Extract all PMID references from text."""
    return _PMID_PATTERN.findall(text)


# ---------------------------------------------------------------------------
# Verify diagnostic assessments
# ---------------------------------------------------------------------------
def _verify_diagnostic(
    diagnostic: List[DiagnosticRelevance],
    valid_pmids: Set[str],
    result: VerificationResult,
) -> List[DiagnosticRelevance]:
    """Check diagnostic assessments. Store issues in VerificationFlags."""
    verified = []
    for dr in diagnostic:
        flags = VerificationFlags(verified=True)
        invalid = []

        # Check provenance IDs
        for prov in dr.provenance:
            if not isinstance(prov, dict):
                continue
            prov_id = str(prov.get("id", ""))
            pmid_match = _PMID_PATTERN.search(prov_id)
            if pmid_match:
                pmid = pmid_match.group(1)
                result.pmids_checked += 1
                result.total_checks += 1
                if pmid not in valid_pmids:
                    result.pmids_invalid += 1
                    invalid.append(pmid)
                    result.issues.append(VerificationIssue(
                        entity=dr.entity, issue_type="invalid_pmid",
                        detail=f"PMID:{pmid} not in retrieved evidence",
                        source_field="diagnostic.provenance",
                    ))

        # Check PMIDs in rationale text
        for pmid in _extract_pmids(dr.rationale):
            result.pmids_checked += 1
            result.total_checks += 1
            if pmid not in valid_pmids:
                result.pmids_invalid += 1
                if pmid not in invalid:
                    invalid.append(pmid)
                result.issues.append(VerificationIssue(
                    entity=dr.entity, issue_type="invalid_pmid",
                    detail=f"PMID:{pmid} cited in rationale but not in evidence",
                    source_field="diagnostic.rationale",
                ))

        flags.invalid_pmids = invalid
        # Snapshot provenance IDs as returned by the LLM when any are invalid.
        if invalid:
            flags.original_provenance_ids = [
                str(p.get("id", ""))
                for p in dr.provenance
                if isinstance(p, dict) and p.get("id")
            ]
        dr.verification = flags
        verified.append(dr)

    return verified


# ---------------------------------------------------------------------------
# Verify therapeutic assessments
# ---------------------------------------------------------------------------
def _verify_therapeutic(
    therapeutic: List[TherapeuticRelevance],
    valid_pmids: Set[str],
    valid_drugs: Set[str],
    valid_trials: Set[str],
    result: VerificationResult,
) -> List[TherapeuticRelevance]:
    """Check therapeutic assessments. Store issues in VerificationFlags."""
    verified = []
    for tr in therapeutic:
        flags = VerificationFlags(verified=True)

        # Check drug names
        invalid_drugs = []
        for drug in tr.drugs:
            result.drugs_checked += 1
            result.total_checks += 1
            if not _drug_matches(drug, valid_drugs):
                result.drugs_invalid += 1
                invalid_drugs.append(drug)
                result.issues.append(VerificationIssue(
                    entity=tr.entity, issue_type="invalid_drug",
                    detail=f"Drug '{drug}' not in Open Targets evidence",
                    source_field="therapeutic.drugs",
                ))

        # Check NCT IDs
        invalid_trials = []
        for trial_id in tr.trials:
            result.trials_checked += 1
            result.total_checks += 1
            if trial_id not in valid_trials:
                result.trials_invalid += 1
                invalid_trials.append(trial_id)
                result.issues.append(VerificationIssue(
                    entity=tr.entity, issue_type="invalid_trial",
                    detail=f"Trial {trial_id} not in retrieved evidence",
                    source_field="therapeutic.trials",
                ))

        # Check provenance PMIDs
        invalid_pmids = []
        for prov in tr.provenance:
            if not isinstance(prov, dict):
                continue
            prov_id = str(prov.get("id", ""))
            pmid_match = _PMID_PATTERN.search(prov_id)
            if pmid_match:
                pmid = pmid_match.group(1)
                result.pmids_checked += 1
                result.total_checks += 1
                if pmid not in valid_pmids:
                    result.pmids_invalid += 1
                    if pmid not in invalid_pmids:
                        invalid_pmids.append(pmid)
                    result.issues.append(VerificationIssue(
                        entity=tr.entity, issue_type="invalid_pmid",
                        detail=f"PMID:{pmid} not in retrieved evidence",
                        source_field="therapeutic.provenance",
                    ))

        # Check PMIDs in rationale
        for pmid in _extract_pmids(tr.rationale):
            result.pmids_checked += 1
            result.total_checks += 1
            if pmid not in valid_pmids:
                result.pmids_invalid += 1
                if pmid not in invalid_pmids:
                    invalid_pmids.append(pmid)
                result.issues.append(VerificationIssue(
                    entity=tr.entity, issue_type="invalid_pmid",
                    detail=f"PMID:{pmid} cited in rationale but not in evidence",
                    source_field="therapeutic.rationale",
                ))

        flags.invalid_pmids = invalid_pmids
        flags.invalid_drugs = invalid_drugs
        flags.invalid_trials = invalid_trials
        # Snapshot provenance IDs as returned by the LLM when any are invalid.
        if invalid_pmids or invalid_drugs or invalid_trials:
            flags.original_provenance_ids = [
                str(p.get("id", ""))
                for p in tr.provenance
                if isinstance(p, dict) and p.get("id")
            ]
        tr.verification = flags
        verified.append(tr)

    return verified


# ---------------------------------------------------------------------------
# Verify claims table
# ---------------------------------------------------------------------------
def _verify_claims(
    claims: List[EvidenceClaim],
    valid_pmids: Set[str],
    result: VerificationResult,
) -> List[EvidenceClaim]:
    """Check claim references and downgrade unsupported claims."""
    verified = []
    for claim in claims:
        result.claims_checked += 1
        result.total_checks += 1
        flags = VerificationFlags(verified=True)
        invalid_pmids = []

        # Check supporting_refs for PMIDs
        for ref in claim.supporting_refs:
            pmid_match = _PMID_PATTERN.search(ref)
            if pmid_match:
                pmid = pmid_match.group(1)
                result.pmids_checked += 1
                result.total_checks += 1
                if pmid not in valid_pmids:
                    result.pmids_invalid += 1
                    invalid_pmids.append(pmid)
                    result.issues.append(VerificationIssue(
                        entity=", ".join(claim.entities[:2]),
                        issue_type="invalid_pmid",
                        detail=f"PMID:{pmid} in claim ref not in evidence",
                        source_field="claims.supporting_refs",
                    ))

        # Downgrade confidence if refs were invalid.
        # Snapshot the original refs first so the pre-verification state
        # is fully recoverable from report_data.json.
        if invalid_pmids:
            result.claims_flagged += 1
            flags.original_supporting_refs = list(claim.supporting_refs)
            downgrade = {
                "high": "moderate",
                "moderate": "low",
                "low": "speculative",
            }
            original = claim.confidence
            claim.confidence = downgrade.get(claim.confidence, claim.confidence)
            if original != claim.confidence:
                flags.confidence_downgraded = True
                flags.original_confidence = original

        flags.invalid_pmids = invalid_pmids
        claim.verification = flags
        verified.append(claim)

    return verified


# ---------------------------------------------------------------------------
# Verify themes
# ---------------------------------------------------------------------------
def _verify_themes(
    themes: List[BiologicalTheme],
    valid_pmids: Set[str],
    result: VerificationResult,
) -> List[BiologicalTheme]:
    """Check theme evidence sources for valid PMIDs."""
    verified = []
    for theme in themes:
        for src in theme.evidence_sources:
            pmid_match = _PMID_PATTERN.search(src)
            if pmid_match:
                pmid = pmid_match.group(1)
                result.pmids_checked += 1
                result.total_checks += 1
                if pmid not in valid_pmids:
                    result.pmids_invalid += 1
                    result.issues.append(VerificationIssue(
                        entity=theme.theme[:40],
                        issue_type="invalid_pmid",
                        detail=f"PMID:{pmid} in theme source not in evidence",
                        source_field="themes.evidence_sources",
                    ))
        verified.append(theme)

    return verified


# ---------------------------------------------------------------------------
# Verify report markdown (PMIDs in free text)
# ---------------------------------------------------------------------------
def _verify_report_markdown(
    report_md: str,
    valid_pmids: Set[str],
    result: VerificationResult,
) -> Tuple[str, List[str]]:
    """
    Check PMIDs in the report text.

    Returns the report unchanged (no inline annotations) plus a list
    of invalid PMIDs found. Details go to verification_report.json.
    """
    invalid_in_report: List[str] = []

    for match in _PMID_PATTERN.finditer(report_md):
        pmid = match.group(1)
        result.pmids_checked += 1
        result.total_checks += 1
        if pmid not in valid_pmids:
            result.pmids_invalid += 1
            if pmid not in invalid_in_report:
                invalid_in_report.append(pmid)
            result.issues.append(VerificationIssue(
                entity="report",
                issue_type="invalid_pmid",
                detail=f"PMID:{pmid} in report text not in evidence",
                source_field="report_markdown",
            ))

    return report_md, invalid_in_report


# ---------------------------------------------------------------------------
# Main verification entry point
# ---------------------------------------------------------------------------
def verify_outputs(
    entity_evidence: List[EntityEvidence],
    diagnostic: List[DiagnosticRelevance],
    therapeutic: List[TherapeuticRelevance],
    themes: List[BiologicalTheme],
    claims: List[EvidenceClaim],
    report_md: str,
) -> Tuple[
    List[DiagnosticRelevance],
    List[TherapeuticRelevance],
    List[BiologicalTheme],
    List[EvidenceClaim],
    str,
    VerificationResult,
]:
    """
    Run deterministic verification on all LLM outputs.

    Checks cited PMIDs, drug names, and NCT IDs against retrieved evidence.
    Issues are recorded in VerificationFlags on each model object and in
    the aggregated VerificationResult. Reader-facing text is NOT modified
    with inline annotations — those details go to verification_report.json.

    Returns:
        Tuple of (verified_diagnostic, verified_therapeutic,
                  verified_themes, verified_claims,
                  report_md, verification_result)
    """
    valid_pmids, valid_drugs, valid_trials = _build_valid_sets(entity_evidence)
    log.info(f"Verification: {len(valid_pmids)} valid PMIDs, "
             f"{len(valid_drugs)} valid drugs, {len(valid_trials)} valid trials")

    result = VerificationResult()

    v_diagnostic = _verify_diagnostic(diagnostic, valid_pmids, result)
    v_therapeutic = _verify_therapeutic(
        therapeutic, valid_pmids, valid_drugs, valid_trials, result)
    v_themes = _verify_themes(themes, valid_pmids, result)
    v_claims = _verify_claims(claims, valid_pmids, result)
    v_report_md, report_invalid_pmids = _verify_report_markdown(
        report_md, valid_pmids, result)

    if report_invalid_pmids:
        log.warning(f"Report contains {len(report_invalid_pmids)} unverified "
                    f"PMIDs: {report_invalid_pmids[:5]}")

    log.info(result.summary())

    return v_diagnostic, v_therapeutic, v_themes, v_claims, v_report_md, result
