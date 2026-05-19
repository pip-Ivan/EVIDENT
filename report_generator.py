"""
LLM-driven report synthesis + visualizations + interactive HTML report.

Produces:
  - Structured Markdown report with 11 sections (including diagnostic/therapeutic)
  - Interactive HTML report with pop-up evidence cards
  - Knowledge graph visualization (interactive HTML + static PNG)
  - Evidence summary charts
"""
from __future__ import annotations

import html as html_mod
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
from openai import OpenAI
from pyvis.network import Network

from evidence_context import build_evidence_context
from models import (
    BiologicalTheme, DiagnosticRelevance, EntityEvidence, EvidenceClaim,
    EvidenceLevel, FeatureInputs, NoveltyClassification, PipelineMode,
    ReportOutput, TherapeuticRelevance,
)
from utils import env_or_none, get_logger

log = get_logger("report")

_OPENAI_KEY = env_or_none("OPENAI_API_KEY")

llm_model = "gpt-4o-mini"

def _get_client() -> OpenAI:
    if not _OPENAI_KEY:
        raise EnvironmentError(
            "OPENAI_API_KEY is required for report generation. Set it in .env"
        )
    return OpenAI(api_key=_OPENAI_KEY.strip())


# ═══════════════════════════════════════════════════════════════════════════
# VISUALIZATION — GRAPH
# ═══════════════════════════════════════════════════════════════════════════

_COLORS = {
    "disease": "#e74c3c", "gene": "#3498db", "go_term": "#2ecc71",
    "pathway": "#9b59b6", "paper": "#f39c12",
    "therapeutic_target": "#e91e63", "clinical_trial": "#00bcd4",
    "diagnostic_signal": "#ff9800", "evidence_theme": "#607d8b",
}

_LEVEL_COLORS = {
    EvidenceLevel.DIRECT:   "#27ae60",
    EvidenceLevel.PATHWAY:  "#2980b9",
    EvidenceLevel.INFERRED: "#f39c12",
    EvidenceLevel.WEAK:     "#e74c3c",
}


def visualize_knowledge_graph_interactive(
    G: nx.Graph, output_path: str = "output/knowledge_graph.html",
) -> str:
    """Interactive HTML knowledge graph using pyvis."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    net = Network(height="750px", width="100%", bgcolor="#1a1a2e",
                  font_color="white", notebook=False, directed=False)
    net.barnes_hut(gravity=-3000, central_gravity=0.3, spring_length=200)

    for nid, data in G.nodes(data=True):
        etype = data.get("entity_type", "disease")
        label = data.get("label", str(nid))
        color = _COLORS.get(etype, "#95a5a6")
        size = {"disease": 40, "gene": 25, "go_term": 20,
                "pathway": 20, "paper": 12,
                "therapeutic_target": 18, "clinical_trial": 15}.get(etype, 15)
        title = f"<b>{label}</b><br>Type: {etype}"
        if etype == "paper":
            title += f"<br>PMID: {data.get('pmid', 'N/A')}"
            title += f"<br>Score: {data.get('score', 0):.1f}"
        elif etype == "therapeutic_target":
            title += f"<br>Mechanism: {data.get('mechanism', 'N/A')}"
            title += f"<br>Phase: {data.get('phase', 'N/A')}"
        elif etype == "clinical_trial":
            title += f"<br>Status: {data.get('status', 'N/A')}"
            title += f"<br>Phase: {data.get('phase', 'N/A')}"
        display = label[:30] + "..." if len(label) > 30 else label
        net.add_node(str(nid), label=display, title=title, color=color,
                     size=size, font={"size": 10})

    for u, v, data in G.edges(data=True):
        relation = data.get("relation", "related")
        width = max(0.5, min(5.0, data.get("weight", 1.0)))
        edge_color = "#555555"
        if relation == "therapeutic_relevance":
            edge_color = "#e91e63"
        elif relation == "evidence_for":
            edge_color = "#00bcd4"
        net.add_edge(str(u), str(v), title=relation, width=width, color=edge_color)

    net.save_graph(output_path)
    log.info(f"Interactive graph saved: {output_path}")
    return output_path


def visualize_knowledge_graph_static(
    G: nx.Graph, output_path: str = "output/knowledge_graph.png",
) -> str:
    """Static PNG knowledge graph."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(16, 12))
    fig.patch.set_facecolor("#f8f9fa")
    ax.set_facecolor("#f8f9fa")

    pos = nx.spring_layout(G, k=2.5, iterations=60, seed=42)

    for etype, color in _COLORS.items():
        nodes = [n for n, d in G.nodes(data=True)
                 if d.get("entity_type") == etype]
        if not nodes:
            continue
        size = {"disease": 1200, "gene": 600, "go_term": 400,
                "pathway": 400, "paper": 150,
                "therapeutic_target": 300, "clinical_trial": 250}.get(etype, 200)
        nx.draw_networkx_nodes(G, pos, nodelist=nodes, node_color=color,
                               node_size=size, alpha=0.85, ax=ax)

    edge_weights = [G[u][v].get("weight", 1.0) for u, v in G.edges()]
    max_w = max(edge_weights) if edge_weights else 1
    widths = [0.5 + 2.5 * (w / max_w) for w in edge_weights]
    nx.draw_networkx_edges(G, pos, width=widths, alpha=0.3,
                           edge_color="#888888", ax=ax)

    label_nodes = {n: d.get("label", n)[:25]
                   for n, d in G.nodes(data=True)
                   if d.get("entity_type") not in ("paper", "clinical_trial")}
    nx.draw_networkx_labels(G, pos, label_nodes, font_size=7,
                            font_weight="bold", ax=ax)

    handles = [mpatches.Patch(color=c, label=t.replace("_", " ").title())
               for t, c in _COLORS.items() if any(
                   d.get("entity_type") == t for _, d in G.nodes(data=True))]
    ax.legend(handles=handles, loc="upper left", fontsize=9, framealpha=0.9)
    ax.set_title("Biological Knowledge Graph", fontsize=14, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    log.info(f"Static graph saved: {output_path}")
    return output_path


def visualize_evidence_summary(
    entity_evidence: List[EntityEvidence],
    output_path: str = "output/evidence_summary.png",
) -> str:
    """Bar chart of evidence level and best relevance score per entity."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    def _best_sel(ev) -> float:
        return max(
            (p.selection_score if p.selection_score else p.final_score for p in ev.papers),
            default=0,
        )

    entities, scores, colors = [], [], []
    for ev in sorted(entity_evidence, key=_best_sel, reverse=True):
        label = ev.entity[:30] + ("..." if len(ev.entity) > 30 else "")
        entities.append(f"[{ev.entity_type[0].upper()}] {label}")
        scores.append(_best_sel(ev))
        colors.append(_LEVEL_COLORS.get(ev.evidence_level, "#95a5a6"))

    if not entities:
        return output_path

    fig, ax = plt.subplots(figsize=(12, max(4, len(entities) * 0.4)))
    fig.patch.set_facecolor("#f8f9fa")
    ax.barh(range(len(entities)), scores, color=colors, alpha=0.85,
            edgecolor="white", linewidth=0.5)
    ax.set_yticks(range(len(entities)))
    ax.set_yticklabels(entities, fontsize=8)
    ax.set_xlabel("Best Paper Selection Score", fontsize=10)
    ax.set_title("Evidence Strength by Entity", fontsize=13, fontweight="bold")
    ax.invert_yaxis()
    handles = [mpatches.Patch(color=c, label=l.value.replace("_", " ").title())
               for l, c in _LEVEL_COLORS.items()]
    ax.legend(handles=handles, loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()
    log.info(f"Evidence summary chart saved: {output_path}")
    return output_path


def visualize_entity_connections(
    G: nx.Graph, inputs: FeatureInputs,
    output_path: str = "output/entity_connections.png",
) -> str:
    """Bar chart of paper connections per entity, grouped by type."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    groups = {
        "Genes": [n for n in inputs.genes if G.has_node(n)],
        "GO Terms": [f"GO:{g}" for g in inputs.go_terms if G.has_node(f"GO:{g}")],
        "Pathways": [f"PW:{p}" for p in inputs.pathways if G.has_node(f"PW:{p}")],
    }
    grp_colors = {"Genes": "#3498db", "GO Terms": "#2ecc71", "Pathways": "#9b59b6"}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor("#f8f9fa")
    fig.suptitle("Paper Connections per Entity", fontsize=13, fontweight="bold")

    for ax, (gname, node_ids) in zip(axes, groups.items()):
        labels, counts = [], []
        for nid in node_ids:
            pn = [nb for nb in G.neighbors(nid)
                  if G.nodes[nb].get("entity_type") == "paper"]
            labels.append(G.nodes[nid].get("label", nid)[:20])
            counts.append(len(pn))
        ax.barh(range(len(labels)), counts, color=grp_colors[gname], alpha=0.8)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel("# Papers", fontsize=9)
        ax.set_title(gname, fontsize=11, fontweight="bold")
        ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()
    log.info(f"Entity connections chart saved: {output_path}")
    return output_path


# ═══════════════════════════════════════════════════════════════════════════
# LLM REPORT GENERATION — 11-section report
# ═══════════════════════════════════════════════════════════════════════════

_LLM_SYSTEM_PROMPT = """\
You are a senior biomedical scientist. You will receive structured evidence
for entities identified by a disease-classification ML model (parallel
gene / Reactome pathway / GO biological-process branches).

You receive:
- DETERMINISTIC DATA: composite evidence scores, database hits, literature
- YOUR TASK: provide INTERPRETIVE REASONING that machines cannot do

RULES:
- Cite ONLY PMIDs and IDs present in the evidence. Never invent references.
- Only link entities across views when shared literature supports it.
- Use qualifiers for uncertain claims ("may", "suggests", "warrants").
- Be concise. 1-3 sentences per point. No filler."""


def _build_deterministic_sections(
    inputs: FeatureInputs,
    entity_evidence: List[EntityEvidence],
    diagnostic: List[DiagnosticRelevance] | None = None,
    therapeutic: List[TherapeuticRelevance] | None = None,
) -> str:
    """
    Build report sections 1-4, 7-8, 11 deterministically from structured data.

    These sections present retrieved evidence — no LLM interpretation needed.
    """
    diagnostic = diagnostic or []
    therapeutic = therapeutic or []
    lines = [
        f"# Biological Explainability Report: {inputs.disease}\n",
        "## 1. Disease Context\n",
        f"This report presents evidence for the top-ranked biological entities "
        f"identified by a biologically-informed deep learning model for "
        f"**{inputs.disease}**. The model uses parallel Reactome pathway and "
        f"GO biological-process branches. The three ranked views (genes, "
        f"pathways, GO terms) are independent; cross-view connections are "
        f"only reported when supported by external evidence.\n",
    ]

    # Sections 2-4: entity evidence tables
    for section_num, label, etype in [
        (2, "Top Ranked Genes", "gene"),
        (3, "Top Ranked Pathways", "pathway"),
        (4, "Top Ranked GO Biological Processes", "go_term"),
    ]:
        lines.append(f"## {section_num}. {label}\n")
        relevant = [e for e in entity_evidence if e.entity_type == etype]
        for ev in relevant:
            lines.append(f"### {ev.entity}\n")
            level = ev.evidence_level.value
            cs = ""
            if ev.evidence_score:
                s = ev.evidence_score
                cs = f" (composite={s.composite:.3f})"
            lines.append(f"**Evidence level:** {level}{cs}\n")

            if ev.papers:
                best_sel = max(
                    (p.selection_score if p.selection_score else p.final_score
                     for p in ev.papers), default=0)
                lines.append(f"**Literature:** {len(ev.papers)} papers "
                             f"(best selection score: {best_sel:.2f})")
                for p in ev.papers[:3]:
                    pmid = f"PMID:{p.pmid}" if p.pmid else "no-PMID"
                    etype = f" [{p.evidence_type}]" if p.evidence_type else ""
                    lines.append(f"- [{pmid}] {p.title[:80]} "
                                 f"({p.journal}, {p.year}){etype}")
                lines.append("")

            if ev.disease_associations:
                lines.append("**Database associations:** "
                             + "; ".join(f"{a.disease_name} ({a.score:.3f})"
                                        for a in ev.disease_associations[:3]))
            if ev.opentargets_evidence:
                ot = ev.opentargets_evidence[0]
                drug_names = [d.get("name", "?") for d in ot.drugs[:3]]
                drugs_str = f", drugs: {', '.join(drug_names)}" if drug_names else ""
                lines.append(f"**Open Targets:** {ot.disease_name} "
                             f"(score={ot.overall_score:.3f}{drugs_str})")
            if ev.clinical_trials:
                lines.append("**Clinical trials:** "
                             + "; ".join(f"{ct.nct_id} ({ct.status}, {ct.phase})"
                                        for ct in ev.clinical_trials[:3]))
            if ev.graph_neighbors:
                lines.append(f"**Graph neighbors:** "
                             + ", ".join(ev.graph_neighbors[:5]))
            lines.append("")

    # Section 7: Diagnostic (from structured assessments)
    lines.append("## 7. Diagnostic Relevance (Research-Oriented)\n")
    if diagnostic:
        for dr in diagnostic:
            lines.append(f"**{dr.entity}** ({dr.entity_type}): {dr.category}")
            lines.append(f"- {dr.rationale}")
            if dr.provenance:
                refs = ", ".join(p.get("id", "?") for p in dr.provenance[:3]
                                if isinstance(p, dict))
                if refs:
                    lines.append(f"- Sources: {refs}")
            lines.append("")
    else:
        lines.append("*No diagnostic assessments available.*\n")

    # Section 8: Therapeutic (from structured assessments)
    lines.append("## 8. Therapeutic / Treatment Relevance (Research-Oriented)\n")
    if therapeutic:
        for tr in therapeutic:
            drugs_str = f" — Drugs: {', '.join(tr.drugs[:3])}" if tr.drugs else ""
            trials_str = f" — Trials: {', '.join(tr.trials[:3])}" if tr.trials else ""
            lines.append(f"**{tr.entity}** ({tr.entity_type}): "
                         f"{tr.category}{drugs_str}{trials_str}")
            lines.append(f"- {tr.rationale}")
            lines.append("")
    else:
        lines.append("*No therapeutic assessments available.*\n")

    # Section 11: Summary table
    lines.append("## 11. Final Summary\n")
    lines.append("| Entity | Type | Level | Composite | Papers | DB |")
    lines.append("|--------|------|-------|-----------|--------|----|")
    for ev in entity_evidence:
        n_p = len(ev.papers)
        n_db = len(ev.disease_associations) + len(ev.opentargets_evidence)
        cs = f"{ev.evidence_score.composite:.3f}" if ev.evidence_score else "—"
        lines.append(f"| {ev.entity[:28]} | {ev.entity_type} | "
                     f"{ev.evidence_level.value} | {cs} | {n_p} | {n_db} |")
    lines.append("")

    # Section 12: Full paper evidence table (all fields, one row per paper)
    lines.append("## 12. Literature Evidence Table\n")
    lines.append(
        "| PMID | Title | Year | Journal | Evidence Type "
        "| Rel | Qual | Sim | Final | Sel | Tier | Entity | Query |"
    )
    lines.append(
        "|------|-------|------|---------|---------------|"
        "-----|------|-----|-------|-----|------|--------|-------|"
    )
    for ev in entity_evidence:
        for p in ev.papers:
            pmid = p.pmid or "—"
            title = p.title[:50].replace("|", "/") + ("…" if len(p.title) > 50 else "")
            journal = (p.journal[:20] if p.journal else "—").replace("|", "/")
            etype = p.evidence_type or "—"
            sel = p.selection_score if p.selection_score else p.final_score
            query_short = (p.query_string[:40].replace("|", "/")
                           + ("…" if len(p.query_string) > 40 else ""))
            lines.append(
                f"| {pmid} | {title} | {p.year or '—'} | {journal} "
                f"| {etype} "
                f"| {p.relevance_score:.1f} | {p.quality_score:.2f} "
                f"| {p.similarity_score:.3f} | {p.final_score:.2f} "
                f"| {sel:.2f} | {p.query_tier} "
                f"| {ev.entity[:20]} | {query_short} |"
            )
    lines.append("")

    return "\n".join(lines)


def _generate_interpretive_sections(
    inputs: FeatureInputs,
    entity_evidence: List[EntityEvidence],
    model: str = llm_model,
) -> str:
    """
    LLM generates ONLY the interpretive sections (5, 6, 9, 10).

    These require reasoning the pipeline cannot do deterministically:
    discovering cross-view themes, evaluating mechanistic strength,
    assessing novelty, and identifying gaps.
    """
    client = _get_client()
    evidence_ctx = build_evidence_context(inputs, entity_evidence)

    prompt = f"""\
Given evidence for **{inputs.disease}**, write ONLY these 4 sections:

## 5. Cross-View Biological Themes
Identify biological themes that span genes, pathways, and GO terms.
Only connect entities when shared literature (by PMID) supports it.

## 6. Strongest Supported Mechanistic Evidence
Which entities have the strongest multi-source mechanistic support?
Cite specific PMIDs and database scores. Be precise.

## 9. Well-Established vs Potentially Novel Signals
For each entity: is it well-established in disease literature, emerging,
or a potentially novel finding by the ML model? Use the composite scores
and paper counts to calibrate.

## 10. Contradictions, Uncertainty, and Evidence Gaps
What evidence is missing or contradictory? Which entities warrant further
investigation? Which have weak composite scores?

Evidence:
{evidence_ctx}

Write concise Markdown. Cite PMIDs. Do not repeat entity listings."""

    log.info(f"Generating interpretive sections with {model} "
             f"(~{len(evidence_ctx)} chars context)")

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _LLM_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=4096,
        )
        result = response.choices[0].message.content or ""
        log.info(f"Interpretive sections: {len(result)} chars")
        return result
    except Exception as exc:
        log.error(f"Interpretive section generation failed: {exc}")
        return ("## 5. Cross-View Biological Themes\n*Generation failed.*\n\n"
                "## 6. Strongest Supported Mechanistic Evidence\n*Generation failed.*\n\n"
                "## 9. Well-Established vs Potentially Novel Signals\n*Generation failed.*\n\n"
                "## 10. Contradictions, Uncertainty, and Evidence Gaps\n*Generation failed.*\n")


def generate_report_markdown(
    inputs: FeatureInputs,
    entity_evidence: List[EntityEvidence],
    diagnostic: List[DiagnosticRelevance] | None = None,
    therapeutic: List[TherapeuticRelevance] | None = None,
    model: str = llm_model,
) -> str:
    """
    Assemble the 11-section report from deterministic + LLM components.

    Sections 1-4, 7-8, 11: built deterministically from structured data.
    Sections 5, 6, 9, 10: generated by LLM (interpretive reasoning).
    """
    det = _build_deterministic_sections(
        inputs, entity_evidence, diagnostic, therapeutic)
    interp = _generate_interpretive_sections(
        inputs, entity_evidence, model)

    # Split deterministic into before/after the interpretive sections
    # Sections 1-4 come before 5, sections 7-8 come after 6, section 11 at end
    parts = det.split("## 7. Diagnostic Relevance")
    before_diag = parts[0].rstrip()  # sections 1-4
    after_and_diag = "## 7. Diagnostic Relevance" + parts[1] if len(parts) > 1 else ""

    report = f"{before_diag}\n\n{interp}\n\n{after_and_diag}"
    log.info(f"Report assembled: {len(report)} chars "
             f"(deterministic={len(det)}, interpretive={len(interp)})")
    return report


# ═══════════════════════════════════════════════════════════════════════════
# LLM: THEME / NOVELTY / CLAIM TABLE EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════

def extract_themes_novelty_claims(
    inputs: FeatureInputs,
    entity_evidence: List[EntityEvidence],
    diagnostic: List[DiagnosticRelevance] | None = None,
    therapeutic: List[TherapeuticRelevance] | None = None,
    model: str = llm_model,
) -> tuple[List[BiologicalTheme], List[NoveltyClassification], List[EvidenceClaim]]:
    """Extract structured themes, novelty, and claims from evidence."""
    if not _OPENAI_KEY:
        log.warning("OPENAI_API_KEY not set — themes/novelty/claims will be empty")
        return [], [], []

    client = _get_client()
    evidence_ctx = build_evidence_context(inputs, entity_evidence)

    prompt = f"""\
Analyze evidence for **{inputs.disease}**. Return JSON with three keys:

"themes": biological themes spanning ranked views.
  Each: {{"theme", "description", "supporting_entities": [], "evidence_sources": ["PMID:xxx"]}}

"novelty": per-entity novelty classification.
  Each: {{"entity", "classification": "well-established|emerging|potentially_novel|uncertain", "rationale"}}

"claims": evidence-grounded claims.
  Each: {{"claim", "entities": [], "evidence_level": "direct|pathway_level|inferred|weak", "supporting_refs": ["PMID:xxx"], "confidence": "high|moderate|low|speculative"}}

RULES: Only cite PMIDs present in the evidence. Use composite scores to
calibrate confidence. Be concise.

Evidence:
{evidence_ctx}"""

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _LLM_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=4096,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content or "{}"
        data = json.loads(raw)

        themes = [BiologicalTheme(**t) for t in data.get("themes", [])
                  if isinstance(t, dict)]
        novelty = [NoveltyClassification(**n) for n in data.get("novelty", [])
                   if isinstance(n, dict)]
        claims = [EvidenceClaim(**c) for c in data.get("claims", [])
                  if isinstance(c, dict)]

        log.info(f"Extracted {len(themes)} themes, "
                 f"{len(novelty)} novelty, {len(claims)} claims")
        return themes, novelty, claims
    except Exception as exc:
        log.error(f"Theme/novelty/claims extraction failed: {exc}")
        return [], [], []


# ═══════════════════════════════════════════════════════════════════════════
# RULE-BASED REPORT (no LLM) — for ablation modes
# ═══════════════════════════════════════════════════════════════════════════

def generate_rules_based_report(
    inputs: FeatureInputs,
    entity_evidence: List[EntityEvidence],
    mode: PipelineMode,
    diagnostic: List[DiagnosticRelevance] | None = None,
    therapeutic: List[TherapeuticRelevance] | None = None,
) -> str:
    """
    Generate a structured Markdown report without LLM calls.

    Follows the same 11-section structure as the LLM report but uses
    template-based content from retrieved evidence. Useful for ablation
    comparison: what does retrieval + rules give you without LLM synthesis?
    """
    diagnostic = diagnostic or []
    therapeutic = therapeutic or []
    lines = [
        f"# Biological Explainability Report: {inputs.disease}",
        f"\n**Pipeline mode:** `{mode.value}`\n",
        f"**Entities:** {len(inputs.genes)} genes, "
        f"{len(inputs.go_terms)} GO terms, {len(inputs.pathways)} pathways\n",
    ]

    # Section 1: Disease context
    lines.append("## 1. Disease Context\n")
    lines.append(f"This report summarises evidence retrieved for **{inputs.disease}** "
                 f"using a biologically-informed ML model with parallel Reactome "
                 f"pathway and GO biological-process branches.\n")
    lines.append(f"Mode `{mode.value}` — LLM synthesis is **disabled**; "
                 f"evidence is presented as retrieved and rule-classified.\n")

    # Sections 2-4: Entity listings
    for section_num, label, entities, etype in [
        (2, "Top Ranked Genes", inputs.genes, "gene"),
        (3, "Top Ranked Pathways", inputs.pathways, "pathway"),
        (4, "Top Ranked GO Biological Processes", inputs.go_terms, "go_term"),
    ]:
        lines.append(f"## {section_num}. {label}\n")
        relevant = [e for e in entity_evidence if e.entity_type == etype]
        if not relevant:
            lines.append("*No entities in this category.*\n")
            continue
        for ev in relevant:
            lines.append(f"### {ev.entity}\n")
            lines.append(f"- **Evidence level:** {ev.evidence_level.value}")
            if ev.evidence_score:
                s = ev.evidence_score
                lines.append(f"- **Composite score:** {s.composite:.3f} "
                             f"(lit={s.lit_max_relevance:.2f}, "
                             f"dg={s.disgenet_score:.2f}, "
                             f"ot={s.opentargets_score:.2f}, "
                             f"graph={s.graph_degree:.2f})"
                             f"{' ⚠ WEAK' if s.is_weak else ''}")
            lines.append("")
            if ev.papers:
                best_sel = max(
                    (p.selection_score if p.selection_score else p.final_score
                     for p in ev.papers), default=0)
                lines.append(f"- **Papers:** {len(ev.papers)} "
                             f"(best selection score: {best_sel:.2f})")
                for p in ev.papers[:3]:
                    pmid = f"PMID:{p.pmid}" if p.pmid else "no-PMID"
                    sel = p.selection_score if p.selection_score else p.final_score
                    etype = f", {p.evidence_type}" if p.evidence_type else ""
                    lines.append(f"  - [{pmid}] {p.title[:80]} "
                                 f"({p.journal}, {p.year}, "
                                 f"sel={sel:.2f}, rel={p.relevance_score:.1f}{etype})")
            if ev.disease_associations:
                lines.append(f"- **DisGeNET:** "
                             + ", ".join(f"{a.disease_name} ({a.score:.3f})"
                                        for a in ev.disease_associations[:3]))
            if ev.opentargets_evidence:
                for ot in ev.opentargets_evidence[:1]:
                    lines.append(f"- **Open Targets:** {ot.disease_name} "
                                 f"(score={ot.overall_score:.3f}, "
                                 f"drugs={len(ot.drugs)})")
            if ev.clinical_trials:
                lines.append(f"- **Clinical trials:** "
                             + ", ".join(f"{ct.nct_id} ({ct.status})"
                                        for ct in ev.clinical_trials[:3]))
            if ev.graph_neighbors:
                lines.append(f"- **Graph neighbors:** "
                             + ", ".join(ev.graph_neighbors[:6]))
            lines.append("")

    # Sections 5-6: Cross-view themes / mechanistic (template)
    lines.append("## 5. Cross-View Biological Themes\n")
    lines.append("*Requires LLM synthesis (not available in this mode).*\n")
    lines.append("## 6. Strongest Supported Mechanistic Evidence\n")
    # List entities with DIRECT evidence
    direct = [e for e in entity_evidence
              if e.evidence_level == EvidenceLevel.DIRECT]
    if direct:
        for ev in direct:
            lines.append(f"- **{ev.entity}** ({ev.entity_type}): "
                         f"direct evidence from {len(ev.papers)} papers, "
                         f"{len(ev.disease_associations)} database associations")
    else:
        lines.append("*No entities with DIRECT evidence level.*")
    lines.append("")

    # Section 7: Diagnostic
    lines.append("## 7. Diagnostic Relevance (Research-Oriented)\n")
    if diagnostic:
        for dr in diagnostic:
            lines.append(f"- **{dr.entity}** ({dr.entity_type}): "
                         f"{dr.category} — {dr.rationale[:150]}")
    else:
        lines.append("*Diagnostic synthesis not available in this mode.*")
    lines.append("")

    # Section 8: Therapeutic
    lines.append("## 8. Therapeutic / Treatment Relevance (Research-Oriented)\n")
    if therapeutic:
        for tr in therapeutic:
            drugs = ", ".join(tr.drugs[:3]) if tr.drugs else "none"
            lines.append(f"- **{tr.entity}** ({tr.entity_type}): "
                         f"{tr.category} — drugs: {drugs}")
    else:
        lines.append("*Therapeutic synthesis not available in this mode.*")
    lines.append("")

    # Section 9: Novelty
    lines.append("## 9. Well-Established vs Potentially Novel Signals\n")
    lines.append("*Requires LLM synthesis (not available in this mode).*\n")

    # Section 10: Gaps — use composite score for detection
    lines.append("## 10. Contradictions, Uncertainty, and Evidence Gaps\n")
    weak = [e for e in entity_evidence
            if (e.evidence_score and e.evidence_score.is_weak)
            or e.evidence_level == EvidenceLevel.WEAK]
    if weak:
        lines.append("Entities with **weak or sparse** evidence:")
        for ev in weak:
            cs = f" (composite={ev.evidence_score.composite:.3f})" if ev.evidence_score else ""
            lines.append(f"- {ev.entity} ({ev.entity_type}){cs}")
    else:
        lines.append("All entities have at least some supporting evidence.")
    lines.append("")

    # Section 11: Summary table with composite scores
    lines.append("## 11. Final Summary\n")
    lines.append("| Entity | Type | Level | Composite | Papers | DB Assoc |")
    lines.append("|--------|------|-------|-----------|--------|----------|")
    for ev in entity_evidence:
        n_papers = len(ev.papers)
        n_db = len(ev.disease_associations) + len(ev.opentargets_evidence)
        cs = f"{ev.evidence_score.composite:.3f}" if ev.evidence_score else "—"
        lines.append(f"| {ev.entity[:30]} | {ev.entity_type} | "
                     f"{ev.evidence_level.value} | {cs} | {n_papers} | {n_db} |")
    lines.append("")

    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════
# INTERACTIVE HTML REPORT
# ═══════════════════════════════════════════════════════════════════════════

def _esc(text: str) -> str:
    return html_mod.escape(str(text))


def generate_html_report(
    inputs: FeatureInputs,
    entity_evidence: List[EntityEvidence],
    report_md: str,
    output_path: str = "output/report.html",
    diagnostic: List[DiagnosticRelevance] | None = None,
    therapeutic: List[TherapeuticRelevance] | None = None,
    themes: List[BiologicalTheme] | None = None,
    graph_html: Optional[str] = None,
    mode: Optional[PipelineMode] = None,
) -> str:
    """Generate interactive HTML report with diagnostic/therapeutic tabs."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    diagnostic = diagnostic or []
    therapeutic = therapeutic or []
    themes = themes or []
    log.info(f"generate_html_report: diagnostic={len(diagnostic)}, "
             f"therapeutic={len(therapeutic)}, themes={len(themes)}, "
             f"graph_html={'yes' if graph_html else 'no'}")

    # Build evidence card data for pop-ups
    evidence_data = {}
    for ev in entity_evidence:
        papers_html = ""
        for p in ev.papers[:5]:
            pmid_link = (f'<a href="https://pubmed.ncbi.nlm.nih.gov/{p.pmid}/" '
                         f'target="_blank">PMID:{_esc(p.pmid)}</a>' if p.pmid else "no-PMID")
            sel = p.selection_score if p.selection_score else p.final_score
            etype_str = (f' | <span title="Evidence type">{_esc(p.evidence_type)}</span>'
                         if p.evidence_type else "")
            papers_html += (
                f'<div class="paper-card">'
                f'<div class="paper-title">{_esc(p.title)}</div>'
                f'<div class="paper-meta">{pmid_link} | {_esc(p.journal)} ({p.year})'
                f' | Sel: {sel:.2f} | Rel: {p.relevance_score:.1f}'
                f'{etype_str}</div>'
                f'<div class="paper-abstract">{_esc(p.abstract[:250])}...</div>'
                f'</div>'
            )
        assocs_html = ""
        for da in ev.disease_associations[:5]:
            assocs_html += (
                f'<div class="assoc-item">{_esc(da.disease_name)} '
                f'(score: {da.score:.3f})</div>'
            )
        ot_html = ""
        for ot in ev.opentargets_evidence[:2]:
            ot_html += (
                f'<div class="assoc-item">OpenTargets: {_esc(ot.disease_name)} '
                f'(score: {ot.overall_score:.3f}, drugs: {len(ot.drugs)})</div>'
            )
        ct_html = ""
        for ct in ev.clinical_trials[:3]:
            ct_html += (
                f'<div class="assoc-item">'
                f'<a href="{_esc(ct.url)}" target="_blank">{_esc(ct.nct_id)}</a>: '
                f'{_esc(ct.title[:60])} ({_esc(ct.status)}, {_esc(ct.phase)})</div>'
            )
        # Diagnostic/therapeutic for this entity
        diag_html = ""
        for dr in diagnostic:
            if dr.entity == ev.entity:
                diag_html = (f'<div class="assoc-item" style="border-left:3px solid var(--inferred)">'
                             f'<strong>Diagnostic:</strong> {_esc(dr.category)}<br>'
                             f'{_esc(dr.rationale[:200])}</div>')
        ther_html = ""
        for tr in therapeutic:
            if tr.entity == ev.entity:
                drugs_str = ", ".join(tr.drugs[:3]) if tr.drugs else "none identified"
                ther_html = (f'<div class="assoc-item" style="border-left:3px solid var(--pathway)">'
                             f'<strong>Therapeutic:</strong> {_esc(tr.category)}<br>'
                             f'{_esc(tr.rationale[:200])}<br>'
                             f'Drugs: {_esc(drugs_str)}</div>')

        evidence_data[ev.entity] = {
            "type": ev.entity_type,
            "level": ev.evidence_level.value,
            "papers_html": papers_html,
            "assocs_html": assocs_html,
            "ot_html": ot_html,
            "ct_html": ct_html,
            "diag_html": diag_html,
            "ther_html": ther_html,
            "neighbors": ev.graph_neighbors[:8],
        }

    evidence_json = json.dumps(evidence_data)

    # Build diagnostic summary table
    diag_table_html = ""
    if diagnostic:
        diag_table_html = '<table><tr><th>Entity</th><th>Type</th><th>Category</th><th>Rationale</th></tr>'
        for dr in diagnostic:
            diag_table_html += (f'<tr><td>{_esc(dr.entity)}</td><td>{_esc(dr.entity_type)}</td>'
                                f'<td>{_esc(dr.category)}</td><td>{_esc(dr.rationale[:120])}</td></tr>')
        diag_table_html += '</table>'

    # Build therapeutic summary table
    ther_table_html = ""
    if therapeutic:
        ther_table_html = '<table><tr><th>Entity</th><th>Type</th><th>Category</th><th>Drugs</th><th>Rationale</th></tr>'
        for tr in therapeutic:
            drugs = ", ".join(tr.drugs[:3]) if tr.drugs else "-"
            ther_table_html += (f'<tr><td>{_esc(tr.entity)}</td><td>{_esc(tr.entity_type)}</td>'
                                f'<td>{_esc(tr.category)}</td><td>{_esc(drugs)}</td>'
                                f'<td>{_esc(tr.rationale[:120])}</td></tr>')
        ther_table_html += '</table>'

    # Build literature evidence table HTML (all paper fields, one row per paper)
    lit_table_html = (
        '<table style="font-size:0.78em;width:100%;border-collapse:collapse">'
        '<tr>'
        '<th>PMID</th><th>Title</th><th>Year</th><th>Journal</th>'
        '<th>Evidence Type</th>'
        '<th title="Lexical relevance (0–~20)">Rel</th>'
        '<th title="Quality score (0–~4)">Qual</th>'
        '<th title="Semantic similarity (0–1)">Sim</th>'
        '<th title="Combined ranking score">Final</th>'
        '<th title="Set on diversity-selected papers">Sel</th>'
        '<th>Tier</th><th>Entity</th><th>Query</th>'
        '</tr>'
    )
    for ev in entity_evidence:
        for p in ev.papers:
            pmid_cell = (
                f'<a href="https://pubmed.ncbi.nlm.nih.gov/{_esc(p.pmid)}/" '
                f'target="_blank">{_esc(p.pmid)}</a>'
                if p.pmid else "—"
            )
            sel = p.selection_score if p.selection_score else p.final_score
            lit_table_html += (
                f'<tr>'
                f'<td>{pmid_cell}</td>'
                f'<td title="{_esc(p.title)}">{_esc(p.title[:55])}{"…" if len(p.title) > 55 else ""}</td>'
                f'<td>{p.year or "—"}</td>'
                f'<td>{_esc(p.journal[:22] if p.journal else "—")}</td>'
                f'<td><span class="badge">{_esc(p.evidence_type or "—")}</span></td>'
                f'<td>{p.relevance_score:.1f}</td>'
                f'<td>{p.quality_score:.2f}</td>'
                f'<td>{p.similarity_score:.3f}</td>'
                f'<td>{p.final_score:.2f}</td>'
                f'<td>{"✓ " if p.selection_score else ""}{sel:.2f}</td>'
                f'<td>{p.query_tier}</td>'
                f'<td title="{_esc(ev.entity)}">{_esc(ev.entity[:18])}</td>'
                f'<td title="{_esc(p.query_string)}">{_esc(p.query_string[:35])}{"…" if len(p.query_string) > 35 else ""}</td>'
                f'</tr>'
            )
    lit_table_html += '</table>'

    # Build themes section
    themes_html = ""
    if themes:
        for t in themes:
            entities_str = ", ".join(t.supporting_entities[:5])
            themes_html += (f'<div class="collapsible open"><div class="collapsible-header" '
                            f'onclick="toggleCollapsible(this)">{_esc(t.theme)} '
                            f'<span class="arrow">▶</span></div>'
                            f'<div class="collapsible-body"><p>{_esc(t.description)}</p>'
                            f'<p style="color:var(--text-dim)">Entities: {_esc(entities_str)}</p>'
                            f'</div></div>')

    # Mode-aware empty-state messages
    _llm_note = (
        "Requires a graph+LLM mode (<code>retrieval_graph_llm</code> or higher) "
        "and a valid <code>OPENAI_API_KEY</code>."
    )
    _graph_note = (
        "Requires a graph-enabled mode (<code>retrieval_graph_rules</code> or higher)."
    )
    diag_empty = (
        f'<p style="color:var(--text-dim)">No diagnostic assessments. {_llm_note}</p>'
        if not diagnostic else ""
    )
    ther_empty = (
        f'<p style="color:var(--text-dim)">No therapeutic assessments. {_llm_note}</p>'
        if not therapeutic else ""
    )
    themes_empty = (
        f'<p style="color:var(--text-dim)">No biological themes extracted. {_llm_note}</p>'
        if not themes else ""
    )

    # Embed graph HTML inline as srcdoc so the report works from any file path
    # (file:// iframes are blocked by browsers when src points to a local file).
    if graph_html:
        # Escape double-quotes for the srcdoc attribute
        srcdoc = graph_html.replace("&", "&amp;").replace('"', "&quot;")
        graph_frame_html = f'<iframe srcdoc="{srcdoc}" class="graph-frame"></iframe>'
    else:
        graph_frame_html = (
            '<p style="color:var(--text-dim)">'
            'Knowledge graph not available — run in a graph-enabled mode '
            '(retrieval_graph_rules or higher).</p>'
        )

    report_html_body = _md_to_html(report_md)

    html_content = f"""\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Explainability Report: {_esc(inputs.disease)}</title>
<style>
  :root {{
    --bg: #0f0f1a;
    --surface: #1a1a2e;
    --surface2: #222240;
    --text: #e0e0e0;
    --text-dim: #8888aa;
    --accent: #4fc3f7;
    --direct: #27ae60;
    --pathway: #2980b9;
    --inferred: #f39c12;
    --weak: #e74c3c;
    --gene: #3498db;
    --go: #2ecc71;
    --pw: #9b59b6;
    --therapeutic: #e91e63;
    --trial: #00bcd4;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.6;
  }}
  .container {{ max-width: 1200px; margin: 0 auto; padding: 20px; }}
  .report-header {{
    background: linear-gradient(135deg, var(--surface) 0%, var(--surface2) 100%);
    border-radius: 12px; padding: 40px; margin-bottom: 30px; border: 1px solid #333355;
  }}
  .report-header h1 {{ color: var(--accent); font-size: 1.8em; margin-bottom: 8px; }}
  .report-header .subtitle {{ color: var(--text-dim); font-size: 1.1em; }}
  .tabs {{ display: flex; gap: 8px; margin-bottom: 20px; flex-wrap: wrap; }}
  .tab {{
    padding: 10px 20px; background: var(--surface); border: 1px solid #333355;
    border-radius: 8px; cursor: pointer; color: var(--text-dim); transition: all 0.2s;
  }}
  .tab:hover, .tab.active {{ background: var(--surface2); color: var(--accent); border-color: var(--accent); }}
  .tab-content {{ display: none; }}
  .tab-content.active {{ display: block; }}
  .entity-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 15px; margin-bottom: 20px; }}
  .entity-card {{
    background: var(--surface); border: 1px solid #333355; border-radius: 10px;
    padding: 18px; cursor: pointer; transition: all 0.2s;
  }}
  .entity-card:hover {{ border-color: var(--accent); transform: translateY(-2px); box-shadow: 0 4px 20px rgba(79,195,247,0.15); }}
  .entity-header {{ display: flex; align-items: center; gap: 10px; margin-bottom: 8px; }}
  .entity-icon {{ font-size: 1.3em; }}
  .entity-name {{ font-weight: 600; flex: 1; font-size: 0.95em; }}
  .entity-stats {{ color: var(--text-dim); font-size: 0.85em; }}
  .badge {{ padding: 3px 10px; border-radius: 12px; font-size: 0.75em; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }}
  .badge-direct {{ background: var(--direct); color: white; }}
  .badge-pathway {{ background: var(--pathway); color: white; }}
  .badge-inferred {{ background: var(--inferred); color: #333; }}
  .badge-weak {{ background: var(--weak); color: white; }}
  .popup-overlay {{
    display: none; position: fixed; top: 0; left: 0; right: 0; bottom: 0;
    background: rgba(0,0,0,0.7); z-index: 1000; justify-content: center; align-items: center;
  }}
  .popup-overlay.show {{ display: flex; }}
  .popup {{
    background: var(--surface); border: 1px solid #444466; border-radius: 14px;
    padding: 30px; max-width: 750px; width: 90%; max-height: 85vh; overflow-y: auto; position: relative;
  }}
  .popup-close {{ position: absolute; top: 12px; right: 16px; font-size: 1.5em; cursor: pointer; color: var(--text-dim); background: none; border: none; }}
  .popup-close:hover {{ color: var(--accent); }}
  .popup h2 {{ color: var(--accent); margin-bottom: 15px; font-size: 1.3em; }}
  .popup h3 {{ color: var(--text); margin: 15px 0 8px; font-size: 1.05em; }}
  .paper-card {{ background: var(--surface2); border-radius: 8px; padding: 12px; margin-bottom: 10px; border-left: 3px solid var(--accent); }}
  .paper-title {{ font-weight: 600; font-size: 0.9em; margin-bottom: 5px; }}
  .paper-meta {{ font-size: 0.8em; color: var(--text-dim); margin-bottom: 5px; }}
  .paper-meta a {{ color: var(--accent); }}
  .paper-abstract {{ font-size: 0.82em; color: var(--text-dim); font-style: italic; }}
  .badge {{ display:inline-block; font-size:0.72em; padding:1px 6px; border-radius:4px;
            background:var(--surface2); color:var(--accent); border:1px solid #333366;
            white-space:nowrap; }}
  .assoc-item {{ padding: 6px 12px; background: var(--surface2); border-radius: 6px; margin-bottom: 5px; font-size: 0.9em; }}
  .report-text {{ background: var(--surface); border-radius: 12px; padding: 30px 35px; border: 1px solid #333355; line-height: 1.8; }}
  .report-text h1 {{ color: var(--accent); font-size: 1.5em; margin: 25px 0 12px; }}
  .report-text h2 {{ color: var(--accent); font-size: 1.25em; margin: 22px 0 10px; border-bottom: 1px solid #333355; padding-bottom: 5px; }}
  .report-text h3 {{ color: #ccc; font-size: 1.05em; margin: 15px 0 8px; }}
  .report-text p {{ margin-bottom: 12px; }}
  .report-text ul, .report-text ol {{ padding-left: 25px; margin-bottom: 12px; }}
  .report-text li {{ margin-bottom: 5px; }}
  .report-text table {{ border-collapse: collapse; width: 100%; margin: 15px 0; }}
  .report-text th, .report-text td {{ border: 1px solid #444466; padding: 8px 12px; text-align: left; font-size: 0.9em; }}
  .report-text th {{ background: var(--surface2); color: var(--accent); }}
  .graph-frame {{ width: 100%; height: 600px; border: 1px solid #333355; border-radius: 12px; background: var(--surface); }}
  .chart-img {{ max-width: 100%; border-radius: 10px; margin: 15px 0; border: 1px solid #333355; }}
  .collapsible {{ background: var(--surface); border: 1px solid #333355; border-radius: 10px; margin-bottom: 12px; overflow: hidden; }}
  .collapsible-header {{ padding: 15px 20px; cursor: pointer; display: flex; justify-content: space-between; align-items: center; font-weight: 600; }}
  .collapsible-header:hover {{ background: var(--surface2); }}
  .collapsible-body {{ display: none; padding: 0 20px 20px; }}
  .collapsible.open .collapsible-body {{ display: block; }}
  .collapsible .arrow {{ transition: transform 0.2s; }}
  .collapsible.open .arrow {{ transform: rotate(90deg); }}
  table {{ border-collapse: collapse; width: 100%; margin: 15px 0; }}
  th, td {{ border: 1px solid #444466; padding: 8px 12px; text-align: left; font-size: 0.88em; }}
  th {{ background: var(--surface2); color: var(--accent); }}
  .section-card {{ background: var(--surface); border: 1px solid #333355; border-radius: 12px; padding: 25px; margin-bottom: 20px; }}
  .section-card h2 {{ color: var(--accent); margin-bottom: 12px; }}
</style>
</head>
<body>
<div class="container">
  <div class="report-header">
    <h1>Biological Explainability Report</h1>
    <div class="subtitle">Disease: <strong>{_esc(inputs.disease)}</strong> |
      {len(inputs.genes)} genes | {len(inputs.go_terms)} GO terms | {len(inputs.pathways)} pathways
    </div>
  </div>
  <div class="tabs">
    <div class="tab active" onclick="switchTab('overview')">Overview</div>
    <div class="tab" onclick="switchTab('report')">Full Report</div>
    <div class="tab" onclick="switchTab('diagnostic')">Diagnostic</div>
    <div class="tab" onclick="switchTab('therapeutic')">Therapeutic</div>
    <div class="tab" onclick="switchTab('themes')">Themes</div>
    <div class="tab" onclick="switchTab('literature')">Literature Table</div>
    <div class="tab" onclick="switchTab('graph')">Knowledge Graph</div>
    <div class="tab" onclick="switchTab('charts')">Charts</div>
  </div>

  <!-- Overview -->
  <div id="tab-overview" class="tab-content active">
    <h2 style="color:var(--accent);margin-bottom:15px;">Entity Evidence Cards</h2>
    <p style="color:var(--text-dim);margin-bottom:15px;">Click any card for detailed evidence.</p>
    <h3 style="color:var(--gene);margin:20px 0 10px;">Genes</h3>
    {_filter_cards(entity_evidence, "gene")}
    <h3 style="color:var(--pw);margin:20px 0 10px;">Pathways</h3>
    {_filter_cards(entity_evidence, "pathway")}
    <h3 style="color:var(--go);margin:20px 0 10px;">GO Terms</h3>
    {_filter_cards(entity_evidence, "go_term")}
  </div>

  <!-- Full Report -->
  <div id="tab-report" class="tab-content">
    <div class="report-text">{report_html_body}</div>
  </div>

  <!-- Diagnostic -->
  <div id="tab-diagnostic" class="tab-content">
    <div class="section-card">
      <h2>Diagnostic Relevance Assessment</h2>
      <p style="color:var(--text-dim);margin-bottom:15px;">
        Research-oriented assessment of diagnostic relevance. NOT a patient diagnosis.
      </p>
      {diag_table_html if diag_table_html else diag_empty}
    </div>
  </div>

  <!-- Therapeutic -->
  <div id="tab-therapeutic" class="tab-content">
    <div class="section-card">
      <h2>Therapeutic Relevance Assessment</h2>
      <p style="color:var(--text-dim);margin-bottom:15px;">
        Research-oriented assessment of treatment relevance. NOT patient recommendations.
      </p>
      {ther_table_html if ther_table_html else ther_empty}
    </div>
  </div>

  <!-- Themes -->
  <div id="tab-themes" class="tab-content">
    <div class="section-card">
      <h2>Biological Themes Across Views</h2>
      {themes_html if themes_html else themes_empty}
    </div>
  </div>

  <!-- Literature Evidence Table -->
  <div id="tab-literature" class="tab-content">
    <div class="section-card">
      <h2>Literature Evidence Table</h2>
      <p style="color:var(--text-dim);margin-bottom:12px;">
        All selected papers with full score breakdown.
        <strong>Rel</strong> = lexical relevance (0–~20) &nbsp;
        <strong>Qual</strong> = quality prior (0–~4) &nbsp;
        <strong>Sim</strong> = semantic similarity (0–1) &nbsp;
        <strong>Final</strong> = combined ranking score &nbsp;
        <strong>Sel ✓</strong> = diversity-selected paper
      </p>
      {lit_table_html}
    </div>
  </div>

  <!-- Knowledge Graph -->
  <div id="tab-graph" class="tab-content">
    <h2 style="color:var(--accent);margin-bottom:15px;">Interactive Knowledge Graph</h2>
    <p style="color:var(--text-dim);margin-bottom:15px;">Hover for details. Drag to rearrange. Scroll to zoom.</p>
    {graph_frame_html}
  </div>

  <!-- Charts -->
  <div id="tab-charts" class="tab-content">
    <div class="collapsible open">
      <div class="collapsible-header" onclick="toggleCollapsible(this)">Evidence Strength by Entity <span class="arrow">▶</span></div>
      <div class="collapsible-body"><img src="evidence_summary.png" class="chart-img" alt="Evidence summary"></div>
    </div>
    <div class="collapsible">
      <div class="collapsible-header" onclick="toggleCollapsible(this)">Paper Connections per Entity <span class="arrow">▶</span></div>
      <div class="collapsible-body"><img src="entity_connections.png" class="chart-img" alt="Entity connections"></div>
    </div>
    <div class="collapsible">
      <div class="collapsible-header" onclick="toggleCollapsible(this)">Static Knowledge Graph <span class="arrow">▶</span></div>
      <div class="collapsible-body"><img src="knowledge_graph.png" class="chart-img" alt="Knowledge graph"></div>
    </div>
  </div>
</div>

<!-- Pop-up overlay -->
<div class="popup-overlay" id="popupOverlay" onclick="closePopup(event)">
  <div class="popup" onclick="event.stopPropagation()">
    <button class="popup-close" onclick="closePopup()">&times;</button>
    <div id="popupContent"></div>
  </div>
</div>

<script>
const evidenceData = {evidence_json};

function switchTab(name) {{
  document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(el => el.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  event.target.classList.add('active');
}}

function toggleCollapsible(header) {{
  header.parentElement.classList.toggle('open');
}}

function showPopup(entity) {{
  const data = evidenceData[entity];
  if (!data) return;
  const levelBadge = {{
    'direct': '<span class="badge badge-direct">Direct</span>',
    'pathway_level': '<span class="badge badge-pathway">Pathway Level</span>',
    'inferred': '<span class="badge badge-inferred">Inferred</span>',
    'weak_or_missing': '<span class="badge badge-weak">Weak / Missing</span>',
  }}[data.level] || '';

  let html = `<h2>${{entity}} ${{levelBadge}}</h2>`;
  html += `<div style="color:var(--text-dim);margin-bottom:10px;">Type: ${{data.type}}</div>`;

  if (data.diag_html) {{ html += '<h3>Diagnostic Relevance</h3>' + data.diag_html; }}
  if (data.ther_html) {{ html += '<h3>Therapeutic Relevance</h3>' + data.ther_html; }}
  if (data.assocs_html) {{ html += '<h3>Disease Associations (DisGeNET)</h3>' + data.assocs_html; }}
  if (data.ot_html) {{ html += '<h3>Open Targets Evidence</h3>' + data.ot_html; }}
  if (data.ct_html) {{ html += '<h3>Clinical Trials</h3>' + data.ct_html; }}
  if (data.papers_html) {{ html += '<h3>Supporting Papers</h3>' + data.papers_html; }}
  if (data.neighbors && data.neighbors.length > 0) {{
    html += '<h3>Graph Neighbors</h3><div style="color:var(--text-dim);font-size:0.9em;">'
         + data.neighbors.join(', ') + '</div>';
  }}

  document.getElementById('popupContent').innerHTML = html;
  document.getElementById('popupOverlay').classList.add('show');
}}

function closePopup(e) {{
  if (!e || e.target === document.getElementById('popupOverlay')) {{
    document.getElementById('popupOverlay').classList.remove('show');
  }}
}}

document.addEventListener('keydown', function(e) {{ if (e.key === 'Escape') closePopup(); }});
</script>
</body>
</html>
"""

    Path(output_path).write_text(html_content, encoding="utf-8")
    log.info(f"Interactive HTML report saved: {output_path}")
    return output_path


def _filter_cards(evidence: List[EntityEvidence], etype: str) -> str:
    """Generate entity cards for a specific type."""
    cards = ""
    for ev in evidence:
        if ev.entity_type != etype:
            continue
        level = ev.evidence_level.value.replace("_", " ").title()
        badge_class = {
            "direct": "badge-direct", "pathway_level": "badge-pathway",
            "inferred": "badge-inferred", "weak_or_missing": "badge-weak",
        }.get(ev.evidence_level.value, "badge-weak")
        n_papers = len(ev.papers)
        n_assocs = len(ev.disease_associations)
        n_ot = len(ev.opentargets_evidence)
        n_ct = len(ev.clinical_trials)
        type_icon = {"gene": "&#x1F9EC;", "go_term": "&#x1F52C;", "pathway": "&#x1F517;"}.get(ev.entity_type, "&#x1F4C4;")
        stats_parts = [f"{n_papers} paper{'s' if n_papers != 1 else ''}"]
        if n_assocs:
            stats_parts.append(f"{n_assocs} assoc")
        if n_ot:
            stats_parts.append(f"{n_ot} OT")
        if n_ct:
            stats_parts.append(f"{n_ct} trial{'s' if n_ct != 1 else ''}")
        stats = " &middot; ".join(stats_parts)
        cards += f"""
        <div class="entity-card" onclick="showPopup('{_esc(ev.entity)}')" data-entity="{_esc(ev.entity)}">
            <div class="entity-header">
                <span class="entity-icon">{type_icon}</span>
                <span class="entity-name">{_esc(ev.entity)}</span>
                <span class="badge {badge_class}">{level}</span>
            </div>
            <div class="entity-stats">{stats}</div>
        </div>
        """
    return f'<div class="entity-grid">{cards}</div>'


def _md_to_html(md: str) -> str:
    """Minimal Markdown-to-HTML conversion (headers, paragraphs, lists, tables)."""
    import re
    lines = md.split("\n")
    html_lines = []
    in_list = False
    in_table = False

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("# "):
            level = len(stripped) - len(stripped.lstrip("#"))
            text = stripped.lstrip("#").strip()
            html_lines.append(f"<h{level}>{_esc(text)}</h{level}>")
            continue

        if "|" in stripped and stripped.startswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if all(set(c) <= set("- :|") for c in cells):
                continue
            if not in_table:
                html_lines.append("<table>")
                in_table = True
            tag = "th" if not in_table or html_lines[-1] == "<table>" else "td"
            row = "".join(f"<{tag}>{_esc(c)}</{tag}>" for c in cells)
            html_lines.append(f"<tr>{row}</tr>")
            continue
        elif in_table:
            html_lines.append("</table>")
            in_table = False

        if stripped.startswith("- ") or stripped.startswith("* "):
            if not in_list:
                html_lines.append("<ul>")
                in_list = True
            html_lines.append(f"<li>{_esc(stripped[2:])}</li>")
            continue
        elif re.match(r"^\d+\.\s", stripped):
            if not in_list:
                html_lines.append("<ol>")
                in_list = True
            text = re.sub(r"^\d+\.\s", "", stripped)
            html_lines.append(f"<li>{_esc(text)}</li>")
            continue
        elif in_list:
            html_lines.append("</ul>")
            in_list = False

        if stripped:
            processed = stripped
            processed = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", processed)
            processed = re.sub(r"__(.+?)__", r"<strong>\1</strong>", processed)
            html_lines.append(f"<p>{processed}</p>")
        else:
            html_lines.append("")

    if in_list:
        html_lines.append("</ul>")
    if in_table:
        html_lines.append("</table>")

    return "\n".join(html_lines)


# ═══════════════════════════════════════════════════════════════════════════
# FULL OUTPUT ASSEMBLY
# ═══════════════════════════════════════════════════════════════════════════
def generate_explainability_report(
    inputs: FeatureInputs,
    entity_evidence: List[EntityEvidence],
    graph_nodes: list,
    graph_edges: list,
    all_papers: list,
    filtered_papers: list,
    disease_associations: list,
    G: Optional[nx.Graph] = None,
    model: str = llm_model,
    output_dir: str = "output",
    diagnostic: List[DiagnosticRelevance] | None = None,
    therapeutic: List[TherapeuticRelevance] | None = None,
    opentargets_results: list | None = None,
    clinical_trials: list | None = None,
    mode: PipelineMode = PipelineMode.RETRIEVAL_GRAPH_LLM,
) -> ReportOutput:
    """Produce the complete output, adapting to pipeline mode."""
    diagnostic = diagnostic or []
    therapeutic = therapeutic or []
    themes: List[BiologicalTheme] = []
    novelty: List[NoveltyClassification] = []
    claims: List[EvidenceClaim] = []

    # --- Report generation: LLM or rules-based ---
    if mode.uses_llm:
        report_md = generate_report_markdown(
            inputs, entity_evidence, diagnostic, therapeutic, model,
        )
        themes, novelty, claims = extract_themes_novelty_claims(
            inputs, entity_evidence, diagnostic, therapeutic, model,
        )
    else:
        report_md = generate_rules_based_report(
            inputs, entity_evidence, mode, diagnostic, therapeutic,
        )

    log.info(f"Report inputs: diagnostic={len(diagnostic)}, "
             f"therapeutic={len(therapeutic)}, themes={len(themes)}, "
             f"entity_evidence={len(entity_evidence)}")

    # --- Visualizations: graph only when available ---
    graph_html: Optional[str] = None
    if G is not None and mode.uses_graph:
        log.info(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        kg_path = f"{output_dir}/knowledge_graph.html"
        visualize_knowledge_graph_interactive(G, kg_path)
        visualize_knowledge_graph_static(
            G, f"{output_dir}/knowledge_graph.png")
        visualize_entity_connections(
            G, inputs, f"{output_dir}/entity_connections.png")
        # Read the generated pyvis HTML so it can be embedded inline in
        # report.html (file:// iframes are blocked by browsers when the src
        # points to another local file, making the graph tab appear empty).
        try:
            graph_html = Path(kg_path).read_text(encoding="utf-8")
            log.info(f"Graph HTML loaded: {len(graph_html)} chars")
        except Exception as exc:
            log.warning(f"Could not read knowledge_graph.html for embedding: {exc}")
    else:
        log.info("Graph not built — no graph visualization")

    # Evidence summary chart — always useful
    visualize_evidence_summary(
        entity_evidence, f"{output_dir}/evidence_summary.png")

    # Interactive HTML report
    generate_html_report(
        inputs, entity_evidence, report_md,
        f"{output_dir}/report.html",
        diagnostic=diagnostic,
        therapeutic=therapeutic,
        themes=themes,
        graph_html=graph_html,
        mode=mode,
    )

    # Save markdown
    md_path = Path(output_dir) / "report.md"
    md_path.write_text(report_md, encoding="utf-8")
    log.info(f"Markdown report saved: {md_path}")

    return ReportOutput(
        pipeline_mode=mode.value,
        inputs=inputs,
        retrieved_papers=all_papers,
        filtered_papers=filtered_papers,
        disease_associations=disease_associations,
        opentargets_results=opentargets_results or [],
        clinical_trials=clinical_trials or [],
        graph_nodes=graph_nodes,
        graph_edges=graph_edges,
        entity_evidence=entity_evidence,
        biological_themes=themes,
        diagnostic_relevance=diagnostic,
        therapeutic_relevance=therapeutic,
        novelty_classifications=novelty,
        claim_table=claims,
        report_markdown=report_md,
    )
