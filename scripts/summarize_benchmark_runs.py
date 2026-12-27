"""Aggregate repeated benchmark runs without modifying application code."""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "benchmark_results" / "repeated_runs"
SUMMARY_OUTPUT = RUN_ROOT / "repeated_run_summary.csv"
REPORT_PATH = ROOT / "benchmark_results" / "benchmark_comparison.md"
MARKER = "## Repeated-run results"


METRIC_COLUMNS = [
    "chunking_seconds",
    "embedding_seconds",
    "mean_retrieval_seconds",
    "mean_precision_at_k",
    "mean_recall_at_k",
    "mrr",
]


def load_runs() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for run_dir in sorted(RUN_ROOT.glob("run_*")):
        summary = run_dir / "benchmark_summary.csv"
        if summary.is_file():
            with summary.open(newline="", encoding="utf-8") as handle:
                rows.extend(csv.DictReader(handle))
    return rows


def main() -> None:
    rows = load_runs()
    if len(rows) != 6:
        raise AssertionError(f"Expected 6 strategy-run rows, found {len(rows)}")

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["strategy"]].append(row)

    aggregate_rows: list[dict[str, object]] = []
    for strategy in ("fixed", "recursive"):
        strategy_rows = grouped[strategy]
        if len(strategy_rows) != 3:
            raise AssertionError(
                f"Expected 3 runs for {strategy}, found {len(strategy_rows)}"
            )
        row: dict[str, object] = {"strategy": strategy}
        for column in METRIC_COLUMNS:
            values = [float(item[column]) for item in strategy_rows]
            row[f"{column}_mean"] = statistics.mean(values)
            row[f"{column}_stddev"] = (
                statistics.stdev(values) if len(values) > 1 else 0.0
            )
        aggregate_rows.append(row)

    with SUMMARY_OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregate_rows[0].keys()))
        writer.writeheader()
        writer.writerows(aggregate_rows)

    original = REPORT_PATH.read_text(encoding="utf-8")
    if MARKER in original:
        original = original.split(MARKER, 1)[0].rstrip() + "\n"

    lines = [
        "",
        MARKER,
        "",
        "Three independent runs were executed with the identical configuration",
        "and separate run-specific Chroma directories. Standard deviations below",
        "are sample standard deviations (n-1).",
        "",
        "| Strategy | Chunking mean (s) | Chunking SD | Embedding mean (s) | "
        "Embedding SD | Retrieval mean (s) | Retrieval SD | Precision@3 mean | "
        "Precision@3 SD | Recall@3 mean | Recall@3 SD | MRR mean | MRR SD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate_rows:
        lines.append(
            "| {strategy} | {chunking_seconds_mean:.6f} | "
            "{chunking_seconds_stddev:.6f} | {embedding_seconds_mean:.6f} | "
            "{embedding_seconds_stddev:.6f} | "
            "{mean_retrieval_seconds_mean:.6f} | "
            "{mean_retrieval_seconds_stddev:.6f} | "
            "{mean_precision_at_k_mean:.6f} | "
            "{mean_precision_at_k_stddev:.6f} | "
            "{mean_recall_at_k_mean:.6f} | "
            "{mean_recall_at_k_stddev:.6f} | "
            "{mrr_mean:.6f} | {mrr_stddev:.6f} |".format(**row)
        )
    lines.extend([
        "",
        "Individual repeated-run summaries are stored under "
        "`benchmark_results/repeated_runs/run_1`, `run_2`, and `run_3`. "
        "The original single-run table remains above this section.",
        "",
    ])
    REPORT_PATH.write_text(original + "\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
