# EVIDENT

**Evidence-Integrated Disease Entity raNking with Transparent synthesis**

EVIDENT is a post-hoc explainability pipeline for biologically-informed deep learning classifiers. Given the top-ranked genes, GO terms, and Reactome pathways produced by an ML model, it retrieves, scores, and synthesises multi-source biomedical evidence — literature, databases, clinical trials, and a heterogeneous knowledge graph — into a structured, interactive report that makes the model's reasoning transparent and auditable.

> **Disease focus (latest run):** Neurocognitive Disorders  
> **Pipeline mode:** `retrieval_graph_llm` · **Date:** 17 May 2026

---

## Interactive Reports

| Report | Description |
|--------|-------------|
| [**Full Explainability Report**](https://pip-ivan.github.io/EVIDENT/report.html) | Interactive HTML · entity cards · diagnostic & therapeutic tabs · literature evidence table |
| [**Knowledge Graph**](https://pip-ivan.github.io/EVIDENT/knowledge_graph.html)| Heterogeneous graph: genes · GO terms · pathways · papers · drugs · trials |

> Open the HTML files directly in a browser — no server required.

---

## Pipeline Overview

```
ML Model Output
  ├── Top-k Genes         ─┐
  ├── Top-k GO Terms      ─┼─► PubMed Retrieval (all-tier, tiered queries)
  └── Top-k Pathways      ─┘         │
                                      ▼
                           Multi-criteria Ranking
                           rel · qual · similarity · evidence_type
                                      │
                    ┌─────────────────┴──────────────────┐
                    ▼                                      ▼
             Database Evidence                    Knowledge Graph
             DisGeNET · OpenTargets               Nodes: disease · gene
             ClinicalTrials.gov                         GO · pathway · paper
                    │                                    drug · trial
                    └──────────────┬─────────────────────┘
                                   ▼
                        Composite Evidence Scoring
                        8 normalised features · weighted sum
                                   │
                         Weak-entity detection
                         Second-pass retrieval
                                   │
                    ┌──────────────┴──────────────┐
                    ▼                              ▼
             LLM Synthesis                  Verification Pass
             Diagnostic relevance           PMID / drug / trial
             Therapeutic relevance          cross-check
             Themes · Claims                Confidence downgrade
                    │
                    ▼
             Interactive HTML Report
             Markdown Report · JSON
             Evaluation CSVs
```

### Five Ablation Modes

| Mode | Components |
|------|-----------|
| `retrieval_only` | PubMed retrieval |
| `retrieval_rules` | + rule-based evidence scoring |
| `retrieval_graph_rules` | + knowledge graph |
| `retrieval_graph_llm` | + LLM synthesis *(default)* |
| `retrieval_graph_llm_verification` | + deterministic verification |

---

## Latest Results — Neurocognitive Disorders (May 2026)

### Run Summary

| Metric | Value |
|--------|-------|
| Entities analysed | 30 (10 genes · 10 GO terms · 10 pathways) |
| Papers retrieved | 509 |
| Papers kept after ranking | 126 |
| Unique PMIDs | 126 |
| Knowledge graph nodes | 168 |
| Knowledge graph edges | 168 |
| Entities with DisGeNET hits | 9 |
| Entities with Open Targets hits | 10 |
| Entities with clinical trials | 7 |
| Mean composite evidence score | 0.316 |
| Entities with **direct** evidence | 5 |
| Entities with **pathway-level** evidence | 8 |
| Diagnostic assessments | 30 |
| Therapeutic assessments | 30 |
| Biological themes extracted | 3 |
| Evidence claims | 7 |

### Top-Ranked Genes

| Gene | Evidence Level | Composite | Papers | Top Evidence Types | DisGeNET Score | OT Score |
|------|---------------|-----------|--------|--------------------|---------------|---------|
| **TCF4** | Direct | 0.685 | 5 | genetic_association, meta-analysis | 0.95 | 0.849 |
| **SETBP1** | Direct | 0.631 | 5 | genetic_association | 0.65 | 0.815 |
| **PRODH** | Direct | 0.605 | 5 | meta-analysis, genetic_association | 0.95 | 0.818 |
| **KANSL1** | Direct | 0.598 | 5 | genetic_association, expression | 1.00 | 0.815 |
| **CSMD1** | Direct | 0.533 | 5 | genetic_association, meta-analysis | 0.60 | 0.503 |
| **DLGAP2** | Pathway-level | 0.485 | 5 | genetic_association | 0.70 | 0.330 |
| **ZDHHC8** | Pathway-level | 0.465 | 5 | genetic_association, clinical | 0.75 | 0.370 |
| **ZDHHC2** | Pathway-level | 0.446 | 5 | genetic_association | 0.60 | 0.455 |
| **OTUD7A** | Pathway-level | 0.437 | 5 | genetic_association, clinical | 0.40 | 0.462 |
| **DOK6** | Pathway-level | 0.375 | 5 | genetic_association, clinical | — | 0.319 |

### Top-Ranked Pathways

| Pathway | Evidence Level | Composite | Papers |
|---------|---------------|-----------|--------|
| Axon guidance | Inferred | 0.296 | 5 |
| Neuronal System | Inferred | 0.262 | 5 |
| Transmission across Chemical Synapses | Inferred | 0.261 | 5 |
| Postsynaptic nicotinic acetylcholine receptors | Inferred | 0.237 | 5 |
| Neurotransmitter receptors and postsynaptic signal transmission | Inferred | 0.139 | 2 |

### Evidence Strength by Entity

![Evidence Summary](docs/assets/evidence_summary.png)

### Entity Connection Network

![Entity Connections](docs/assets/entity_connections.png)

### Knowledge Graph

Explore the interactive EVIDENT knowledge graph here:

[Open Interactive Knowledge Graph](https://pip-ivan.github.io/EVIDENT/knowledge_graph.html)

Static preview:

![Knowledge Graph](docs/assets/knowledge_graph.png)

---

## Evidence Scoring

Each entity receives a **composite score** (0–1) computed from 8 normalised features:

| Feature | Weight | Description |
|---------|--------|-------------|
| `lit_count` | 0.10 | min(paper_count / 5, 1) |
| `lit_max_relevance` | 0.20 | max lexical relevance / 20 |
| `lit_mean_relevance` | 0.10 | mean lexical relevance / 20 |
| `disgenet_score` | 0.15 | best DisGeNET GDA score |
| `opentargets_score` | 0.15 | Open Targets overall score |
| `clinical_trial` | 0.10 | min(trial_count / 3, 1) |
| `graph_degree` | 0.10 | normalised node degree |
| `cross_view_support` | 0.10 | co-occurrence edges across entity types |

Evidence levels: **Direct** ≥ 0.50 · **Pathway-level** ≥ 0.30 · **Inferred** ≥ 0.10 · **Weak** < 0.10

### Paper Scoring Pipeline

Each retrieved paper is scored across four transparent, independently interpretable dimensions:

| Score | Range | Meaning |
|-------|-------|---------|
| `relevance_score` | 0 – ~20 | Lexical relevance (entity/disease mention, recency, study type, mechanistic depth) |
| `quality_score` | 0 – ~4 | Intrinsic quality (journal tier, abstract depth, study design) |
| `similarity_score` | 0 – 1 | Semantic similarity via S-PubMedBert-MS-MARCO |
| `final_score` | combined | `relevance + 0.3·quality + 2.0·similarity` |
| `selection_score` | = final | Set on diversity-selected papers; others remain 0 |

Papers are additionally classified into biological evidence types:

`genetic_association` · `expression_evidence` · `mechanistic_pathway` · `clinical_biomarker` · `animal_model` · `cell_line` · `meta_analysis_or_systematic_review` · `review_only` · `indirect_or_weak`

---

## Repository Structure

```
EVIDENT/
├── README.md
│
├── docs/                          # Interactive reports (open in browser)
│   ├── report.html                #   Full explainability report
│   ├── knowledge_graph.html       #   Interactive knowledge graph
│   └── assets/
│       ├── evidence_summary.png
│       ├── entity_connections.png
│       └── knowledge_graph.png
│
├── results/                       # Evaluation outputs (latest run)
│   ├── evaluation_summary.csv     #   Mode-level aggregate metrics
│   └── entity_metrics.csv         #   Per-entity scores and features
│
├── models.py                      # Pydantic data models
├── pubmed_client.py               # PubMed retrieval + multi-criteria ranking
├── graph_builder.py               # Knowledge graph + composite evidence scoring
├── evidence_context.py            # Compact LLM context builder
├── diagnostic_evidence.py         # LLM diagnostic synthesis
├── therapeutic_evidence.py        # LLM therapeutic synthesis
├── report_generator.py            # HTML + Markdown + visualisations
├── verification.py                # Deterministic PMID/drug/trial verification
├── evaluation.py                  # Ablation evaluation metrics
├── main.py                        # Main pipeline entry point
├── run_ablation.py                # Five-mode ablation runner
├── data_loader.py                 # Input feature loader
├── disgenet_client.py             # DisGeNET API client
├── opentargets_client.py          # Open Targets API client
├── clinicaltrials_client.py       # ClinicalTrials.gov API client
└── utils.py                       # Logging, HTTP helpers
```

---

## Quick Start

```bash
# Install dependencies
pip install openai sentence-transformers networkx pyvis matplotlib \
            pandas openpyxl requests pydantic numpy

# Set API keys
export OPENAI_API_KEY="sk-..."       # required for LLM synthesis
export NCBI_API_KEY="..."            # recommended — higher PubMed rate limits
export DISGENET_API_KEY="..."        # optional — DisGeNET associations

# Run default pipeline (retrieval_graph_llm)
python main.py --data Neurocognitive --disease "neurocognitive disorders"

# Run a specific ablation mode
python main.py --mode retrieval_graph_llm_verification --top-k 10

# Run full five-mode ablation
python run_ablation.py --data Neurocognitive
```

### CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--data` | `Neurocognitive` | Folder with `Genes.xlsx`, `GO.xlsx`, `Reactome.xlsx` |
| `--disease` | folder name | Disease label for queries and report |
| `--mode` | `retrieval_graph_llm` | Pipeline mode |
| `--top-k` | 10 | Entities per view |
| `--papers-per-entity` | 10 | Max PubMed papers per entity |
| `--papers-keep` | 5 | Papers kept after ranking |
| `--model` | `gpt-4o-mini` | OpenAI model for LLM synthesis |
| `--output` | `output/` | Output directory |

---

## Data Sources

| Source | Usage |
|--------|-------|
| [PubMed / NCBI E-utilities](https://www.ncbi.nlm.nih.gov/home/develop/api/) | Primary literature retrieval |
| [DisGeNET](https://www.disgenet.com/) | Gene–disease associations |
| [Open Targets Platform](https://platform.opentargets.org/) | Target–disease evidence and drugs |
| [ClinicalTrials.gov](https://clinicaltrials.gov/) | Clinical trial records |
| [Reactome](https://reactome.org/) | Pathway annotations (input) |
| [Gene Ontology](http://geneontology.org/) | Biological process annotations (input) |

---

## Disclaimer

EVIDENT is a research tool. All outputs are intended for scientific analysis only and do not constitute clinical advice, diagnosis, or patient recommendations.
