"""
Run all pipeline modes against the same inputs for ablation analysis.

Produces per-mode outputs in separate subdirectories, plus combined
comparison files in the ablation root directory.

Usage:
    python run_ablation.py                                  # defaults
    python run_ablation.py --data Neurocognitive --top-k 5
    python run_ablation.py --modes retrieval_only retrieval_rules
    python run_ablation.py --output ablation_results

Output structure:
    <output>/
        retrieval_only/          (per-mode report + metrics)
        retrieval_rules/
        retrieval_graph_rules/
        retrieval_graph_llm/
        retrieval_graph_llm_verification/
        ablation_summary.csv     (one row per mode — paper table)
        ablation_summary.json    (same, machine-readable)
        ablation_entity_metrics.csv  (all entities × all modes)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List

from evaluation import evaluate_ablation
from main import run_pipeline
from models import PipelineMode, ReportOutput
from utils import get_logger

log = get_logger("ablation")


def run_ablation(
    data_dir: str = "Neurocognitive",
    disease: str | None = None,
    top_k: int = 10,
    papers_per_entity: int = 20,
    papers_keep: int = 10,
    model: str = "gpt-4o-mini",
    output_dir: str = "ablation_output",
    modes: List[str] | None = None,
) -> Dict[str, ReportOutput]:
    """
    Run the pipeline in each specified mode and collect results.

    Args:
        modes: list of mode names to run. Defaults to all 5 modes.

    Returns:
        Dict mapping mode name to its ReportOutput.
    """
    if modes is None:
        mode_list = list(PipelineMode)
    else:
        mode_list = [PipelineMode(m) for m in modes]

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    results: Dict[str, ReportOutput] = {}
    timings: Dict[str, float] = {}

    log.info("=" * 60)
    log.info("ABLATION STUDY")
    log.info(f"Modes: {[m.value for m in mode_list]}")
    log.info(f"Output: {out_root.resolve()}")
    log.info("=" * 60)

    for mode in mode_list:
        mode_dir = str(out_root / mode.value)
        log.info(f"\n{'─' * 60}")
        log.info(f"Running mode: {mode.value}")
        log.info(f"{'─' * 60}")

        t0 = time.time()
        try:
            result = run_pipeline(
                data_dir=data_dir,
                disease=disease,
                top_k=top_k,
                papers_per_entity=papers_per_entity,
                papers_keep=papers_keep,
                model=model,
                output_dir=mode_dir,
                mode=mode,
            )
            results[mode.value] = result
            elapsed = time.time() - t0
            timings[mode.value] = elapsed
            log.info(f"Mode {mode.value} completed in {elapsed:.1f}s")

        except Exception as exc:
            elapsed = time.time() - t0
            timings[mode.value] = elapsed
            log.error(f"Mode {mode.value} failed after {elapsed:.1f}s: {exc}")

    # Produce combined evaluation outputs
    if results:
        log.info(f"\n{'═' * 60}")
        log.info("Generating ablation comparison...")
        evaluate_ablation(results, out_root)

    # Print timing summary
    print(f"\n{'=' * 60}")
    print("TIMING SUMMARY")
    print(f"{'=' * 60}")
    for mode_name, t in timings.items():
        status = "OK" if mode_name in results else "FAILED"
        print(f"  {mode_name:45s} {t:7.1f}s  [{status}]")
    total = sum(timings.values())
    print(f"  {'TOTAL':45s} {total:7.1f}s")
    print(f"{'=' * 60}")

    print(f"\nAblation outputs in: {out_root.resolve()}")
    print(f"  - ablation_summary.csv")
    print(f"  - ablation_summary.json")
    print(f"  - ablation_entity_metrics.csv")
    for mode_name in results:
        print(f"  - {mode_name}/  (full mode output)")

    return results


def main():
    all_modes = [m.value for m in PipelineMode]

    parser = argparse.ArgumentParser(
        description="Run ablation study across pipeline modes"
    )
    parser.add_argument(
        "--data", default="Neurocognitive",
        help="Directory containing Genes.xlsx, GO.xlsx, Reactome.xlsx",
    )
    parser.add_argument(
        "--disease", default=None,
        help="Disease name (defaults to folder name)",
    )
    parser.add_argument(
        "--top-k", type=int, default=10,
        help="Number of top features to load from each file",
    )
    parser.add_argument(
        "--papers-per-entity", type=int, default=10,
        help="Max PubMed papers to retrieve per entity",
    )
    parser.add_argument(
        "--papers-keep", type=int, default=5,
        help="Top-k papers to keep after ranking per entity",
    )
    parser.add_argument(
        "--model", default="gpt-4o-mini",
        help="LLM model for report generation",
    )
    parser.add_argument(
        "--output", default="ablation_output",
        help="Root output directory for ablation results",
    )
    parser.add_argument(
        "--modes", nargs="+", default=None,
        choices=all_modes,
        help=f"Modes to run (default: all). Choices: {', '.join(all_modes)}",
    )
    args = parser.parse_args()

    run_ablation(
        data_dir=args.data,
        disease=args.disease,
        top_k=args.top_k,
        papers_per_entity=args.papers_per_entity,
        papers_keep=args.papers_keep,
        model=args.model,
        output_dir=args.output,
        modes=args.modes,
    )


if __name__ == "__main__":
    main()
