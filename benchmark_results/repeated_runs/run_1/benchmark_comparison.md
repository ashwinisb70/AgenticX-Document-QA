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

| Strategy | Chunks | Avg chunk length | Chunking (s) | Embedding (s) | Retrieval (s) | Precision@K | Recall@K | MRR | Missing | Duplicates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed | 4002 | 120.19 | 0.126085 | 55.419339 | 0.019419 | 0.050000 | 0.150000 | 0.091667 | 0 | 0 |
| recursive | 4582 | 108.11 | 0.108396 | 81.979744 | 0.019569 | 0.083333 | 0.250000 | 0.200000 | 0 | 0 |

Detailed retrieved passages are in `benchmark_retrieval.csv`; reruns overwrite the benchmark output directory.
