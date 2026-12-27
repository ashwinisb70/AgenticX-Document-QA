# Chunking benchmark

Run from the repository root:

```powershell
python scripts/benchmark_chunking.py --config scripts/benchmark_config.json --output-dir benchmark_results
```

The benchmark uses the PDFs, questions, chunk settings, embedding model, K, and random
seed in `benchmark_config.json`. Fixed and recursive runs use separate Chroma collections
under `benchmark_results/chroma/`.

The default corpus is `data/thinkpython2.pdf`, with 20 manually verified questions in
`benchmark_results/benchmark_questions.json`. Relevance requires matching source,
page number, and normalized supporting-passage text; matching the PDF alone is not
relevance. Precision@K is relevant retrieved chunks divided by K; Recall@K is
manually verified passages represented in top-K chunks divided by all verified passages.
MRR uses the reciprocal rank of the first relevant retrieved chunk.

A retrieved chunk may satisfy more than one supporting passage. It is counted once for
chunk-level Precision@K and may contribute once to recall for each passage it satisfies.

The script exports `benchmark_summary.csv`, `benchmark_retrieval.csv`, and
`benchmark_comparison.md`. Timings are wall-clock measurements from the local run and
should not be treated as portable benchmarks.

For independent repetitions, run the benchmark with separate output directories and
labels:

```powershell
python scripts/benchmark_chunking.py --output-dir benchmark_results/repeated_runs/run_1 --run-label run_1
python scripts/benchmark_chunking.py --output-dir benchmark_results/repeated_runs/run_2 --run-label run_2
python scripts/benchmark_chunking.py --output-dir benchmark_results/repeated_runs/run_3 --run-label run_3
python scripts/summarize_benchmark_runs.py
```

The summarizer reports sample standard deviations (n-1) and preserves the original
single-run table in `benchmark_comparison.md`.
