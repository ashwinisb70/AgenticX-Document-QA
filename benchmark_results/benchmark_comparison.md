# Chunking Strategy Benchmark

## Dataset and methodology

- PDFs: data/thinkpython2.pdf
- Questions: 20
- Chunk size: 128
- Overlap: 16
- Embedding model: sentence-transformers/all-MiniLM-L6-v2
- Retrieval K: 3
- Random seed: 42
- The fixed and recursive runs used separate Chroma collections.
- Relevance passages and source/page labels are manually specified in `benchmark_results/benchmark_questions.json`; they are not inferred automatically.

- Distance metric: l2
- Relevant retrieved chunks require exact normalized supporting-passage text inside the retrieved chunk plus matching source filename and page number.
- Precision@K = relevant retrieved chunks / K.
- Recall@K = relevant manually verified passages represented in top-K retrieved chunks / manually verified passages.
- MRR uses the reciprocal rank of the first top-K chunk satisfying at least one supporting passage/page/source relevance match.
- A chunk may satisfy multiple passages and is counted once for chunk-level Precision@K while it may contribute to recall for each satisfied passage.

## Results

| Strategy | Chunks | Avg chunk length | Chunking (s) | Embedding (s) | Retrieval (s) | Precision@K | Recall@K | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed | 4002 | 120.19 | 0.093371 | 51.678897 | 0.029837 | 0.050000 | 0.150000 | 0.091667 |
| recursive | 4582 | 108.11 | 0.119648 | 53.015216 | 0.020668 | 0.083333 | 0.250000 | 0.200000 |

Detailed retrieved passages are in `benchmark_retrieval.csv`; reruns overwrite the benchmark output directory.

## Repeated-run results

Three independent runs were executed with the identical configuration
and separate run-specific Chroma directories. Standard deviations below
are sample standard deviations (n-1).

| Strategy | Chunking mean (s) | Chunking SD | Embedding mean (s) | Embedding SD | Retrieval mean (s) | Retrieval SD | Precision@3 mean | Precision@3 SD | Recall@3 mean | Recall@3 SD | MRR mean | MRR SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed | 0.105148 | 0.019330 | 54.651637 | 3.565517 | 0.021560 | 0.003618 | 0.050000 | 0.000000 | 0.150000 | 0.000000 | 0.091667 | 0.000000 |
| recursive | 0.120929 | 0.021296 | 65.290919 | 15.093344 | 0.023410 | 0.003426 | 0.083333 | 0.000000 | 0.250000 | 0.000000 | 0.200000 | 0.000000 |

Individual repeated-run summaries are stored under `benchmark_results/repeated_runs/run_1`, `run_2`, and `run_3`. The original single-run table remains above this section.
