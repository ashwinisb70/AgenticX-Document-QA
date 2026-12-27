"""Reproducible fixed-versus-recursive chunking benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embeddings import load_embedding_model
from src.pdf_processor import extract_pdf_text
from src.retriever import SemanticRetriever
from src.text_splitter import split_pages_into_chunks
from src.vector_store import PersistentVectorStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="scripts/benchmark_config.json",
        help="Benchmark JSON configuration.",
    )
    parser.add_argument(
        "--output-dir",
        default="benchmark_results",
        help="Directory for CSV and Markdown output.",
    )
    parser.add_argument(
        "--run-label",
        default="",
        help="Optional label recorded in repeated-run outputs.",
    )
    return parser.parse_args()


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def relevant_chunk(
    chunk: dict[str, Any],
    source: str,
    page_number: int,
    passage: str,
) -> bool:
    source_matches = chunk.get("source") == source
    page_matches = chunk.get("page_number") == page_number
    passage_matches = normalize(passage) in normalize(str(chunk.get("text", "")))
    return source_matches and page_matches and passage_matches


def evaluate_retrieval(
    retrieved: list[dict[str, Any]],
    source: str,
    relevant_pages: list[int],
    passages: list[str],
    k: int,
) -> tuple[float, float, float, list[bool]]:
    top = retrieved[:k]
    relevant_flags = [
        any(
            relevant_chunk(chunk, source, page_number, passage)
            for page_number in relevant_pages
            for passage in passages
        )
        for chunk in top
    ]
    precision = sum(relevant_flags) / k if k else 0.0

    passage_matches = [
        any(
            relevant_chunk(chunk, source, page_number, passage)
            for chunk in top
            for page_number in relevant_pages
        )
        for passage in passages
    ]
    recall = (
        sum(passage_matches) / len(passages) if passages else 0.0
    )
    reciprocal_rank = 0.0
    for rank, flag in enumerate(relevant_flags, start=1):
        if flag:
            reciprocal_rank = 1.0 / rank
            break
    return precision, recall, reciprocal_rank, relevant_flags


def main() -> None:
    args = parse_args()
    root = PROJECT_ROOT
    config_path = (root / args.config).resolve()
    output_dir = (root / args.output_dir).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    questions_path = root / config.get(
        "questions_file",
        "benchmark_results/benchmark_questions.json",
    )
    dataset = json.loads(questions_path.read_text(encoding="utf-8"))
    if len(dataset) != 20:
        raise ValueError(f"Expected 20 benchmark questions, found {len(dataset)}")

    questions = [
        {
            "question_id": item["question_id"],
            "question": item["question"],
            "source": item["source_filename"],
            "pages": item["page_numbers"],
            "passages": [item["supporting_passage"]],
        }
        for item in dataset
    ]
    config["questions"] = [
        {
            "question_id": item["question_id"],
            "question": item["question"],
        }
        for item in questions
    ]

    seed = int(config["random_seed"])
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass

    pdf_paths = [root / path for path in config["pdf_documents"]]
    missing = [str(path) for path in pdf_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing benchmark PDFs: {', '.join(missing)}")

    pages: list[dict[str, Any]] = []
    for pdf_path in pdf_paths:
        for page in extract_pdf_text(pdf_path):
            page["source"] = pdf_path.name
            pages.append(page)

    model = load_embedding_model(config["embedding_model"])
    output_dir.mkdir(parents=True, exist_ok=True)
    chroma_dir = output_dir / "chroma"
    shutil.rmtree(chroma_dir, ignore_errors=True)
    chroma_dir.mkdir(parents=True)

    summary_rows: list[dict[str, Any]] = []
    retrieval_rows: list[dict[str, Any]] = []

    for strategy in ("fixed", "recursive"):
        chunk_start = time.perf_counter()
        chunks = split_pages_into_chunks(
            pages,
            chunk_size=int(config["chunk_size"]),
            overlap=int(config["overlap"]),
            strategy=strategy,
        )
        chunking_time = time.perf_counter() - chunk_start

        embedding_start = time.perf_counter()
        embedded_chunks = []
        if chunks:
            embeddings = model.encode(
                [chunk["text"] for chunk in chunks],
                batch_size=32,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            embedded_chunks = [
                {**chunk, "embedding": embedding.tolist()}
                for chunk, embedding in zip(chunks, embeddings)
            ]
        embedding_time = time.perf_counter() - embedding_start

        store = PersistentVectorStore(
            persist_directory=chroma_dir,
            collection_name=f"benchmark_{strategy}",
            embedding_model=model,
            distance_metric=config.get("distance_metric", "l2"),
        )
        if embedded_chunks:
            store.add_chunks(embedded_chunks, upsert=True)

        retriever = SemanticRetriever(store, top_k=int(config["top_k"]), embedding_model=model)
        precisions: list[float] = []
        recalls: list[float] = []
        reciprocal_ranks: list[float] = []
        retrieval_times: list[float] = []
        missing_result_counts: list[int] = []
        duplicate_result_counts: list[int] = []

        for question in questions:
            retrieval_start = time.perf_counter()
            results = retriever.retrieve(question["question"], top_k=int(config["top_k"]))
            deduplicated_results: list[dict[str, Any]] = []
            seen_results: set[tuple[Any, Any, Any]] = set()
            duplicate_count = 0
            for result in results:
                identity = (
                    result.get("id"),
                    result.get("source"),
                    result.get("page_number"),
                )
                if identity in seen_results:
                    duplicate_count += 1
                    continue
                seen_results.add(identity)
                deduplicated_results.append(result)
            results = deduplicated_results
            missing_result_counts.append(max(0, int(config["top_k"]) - len(results)))
            duplicate_result_counts.append(duplicate_count)
            retrieval_time = time.perf_counter() - retrieval_start
            retrieval_times.append(retrieval_time)
            precision, recall, reciprocal_rank, relevant_flags = evaluate_retrieval(
                results,
                question["source"],
                question["pages"],
                question["passages"],
                int(config["top_k"]),
            )
            precisions.append(precision)
            recalls.append(recall)
            reciprocal_ranks.append(reciprocal_rank)

            for rank, result in enumerate(results, start=1):
                retrieval_rows.append({
                    "strategy": strategy,
                    "run": args.run_label,
                    "question_id": question["question_id"],
                    "question": question["question"],
                    "rank": rank,
                    "source": result.get("source"),
                    "page_number": result.get("page_number"),
                    "chunk_index": result.get("chunk_index"),
                    "text": result.get("text"),
                    "distance": result.get("distance"),
                    "distance_metric": result.get("distance_metric"),
                    "relevant": relevant_flags[rank - 1]
                    if rank - 1 < len(relevant_flags)
                    else False,
                    "retrieval_seconds": retrieval_time,
                })

        summary_rows.append({
            "strategy": strategy,
            "run": args.run_label,
            "total_chunks": len(chunks),
            "average_chunk_length": (
                sum(len(chunk["text"]) for chunk in chunks) / len(chunks)
                if chunks else 0.0
            ),
            "chunking_seconds": chunking_time,
            "embedding_seconds": embedding_time,
            "mean_retrieval_seconds": (
                sum(retrieval_times) / len(retrieval_times) if retrieval_times else 0.0
            ),
            "missing_results": sum(missing_result_counts),
            "duplicate_results": sum(duplicate_result_counts),
            "mean_precision_at_k": sum(precisions) / len(precisions) if precisions else 0.0,
            "mean_recall_at_k": sum(recalls) / len(recalls) if recalls else 0.0,
            "mrr": (
                sum(reciprocal_ranks) / len(reciprocal_ranks)
                if reciprocal_ranks else 0.0
            ),
        })

    summary_path = output_dir / "benchmark_summary.csv"
    retrieval_path = output_dir / "benchmark_retrieval.csv"
    write_csv(summary_path, summary_rows)
    write_csv(retrieval_path, retrieval_rows)
    write_report(output_dir / "benchmark_comparison.md", config, summary_rows)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_report(
    path: Path,
    config: dict[str, Any],
    summary_rows: list[dict[str, Any]],
) -> None:
    lines = [
        "# Chunking Strategy Benchmark",
        "",
        "## Dataset and methodology",
        "",
        f"- PDFs: {', '.join(config['pdf_documents'])}",
        f"- Questions: {len(config['questions'])}",
        f"- Chunk size: {config['chunk_size']}",
        f"- Overlap: {config['overlap']}",
        f"- Embedding model: {config['embedding_model']}",
        f"- Retrieval K: {config['top_k']}",
        f"- Random seed: {config['random_seed']}",
        "- The fixed and recursive runs used separate Chroma collections.",
        "- Relevance passages and source/page labels are manually specified in "
        "`benchmark_results/benchmark_questions.json`; they are not inferred automatically.",
        "",
        f"- Distance metric: {config['distance_metric']}",
        "- Relevant retrieved chunks require exact normalized supporting-passage text "
        "inside the retrieved chunk plus matching source filename and page number.",
        "- Precision@K = relevant retrieved chunks / K.",
        "- Recall@K = relevant manually verified passages represented in top-K "
        "retrieved chunks / manually verified passages.",
        "- MRR uses the reciprocal rank of the first top-K chunk satisfying at least "
        "one supporting passage/page/source relevance match.",
        "- A chunk may satisfy multiple passages and is counted once for chunk-level "
        "Precision@K while it may contribute to recall for each satisfied passage.",
        "",
        "## Results",
        "",
        "| Strategy | Chunks | Avg chunk length | Chunking (s) | Embedding (s) | "
        "Retrieval (s) | Precision@K | Recall@K | MRR | Missing | Duplicates |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            "| {strategy} | {total_chunks} | {average_chunk_length:.2f} | "
            "{chunking_seconds:.6f} | {embedding_seconds:.6f} | "
            "{mean_retrieval_seconds:.6f} | {mean_precision_at_k:.6f} | "
            "{mean_recall_at_k:.6f} | {mrr:.6f} | "
            "{missing_results} | {duplicate_results} |".format(**row)
        )
    lines.extend([
        "",
        "Detailed retrieved passages are in `benchmark_retrieval.csv`; reruns overwrite "
        "the benchmark output directory.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
