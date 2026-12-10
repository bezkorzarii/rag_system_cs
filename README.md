# Computer Science Research Assistant

**An AI-powered research assistant for semantic search and question answering over scientific publications from arXiv.**

Computer Science Research Assistant is a Retrieval-Augmented Generation (RAG) system designed to help users explore scientific literature in Computer Science. It processes more than one million arXiv papers, retrieves relevant research using semantic search, and generates context-aware answers grounded in scientific abstracts with references to original publications.

The system combines distributed data processing, neural text embeddings, vector similarity search, query enhancement techniques, and local Large Language Models (LLMs) to provide an efficient and source-grounded research experience.

---

## Overview

The project implements a complete RAG pipeline, from raw scientific data processing to interactive question answering.

### Key Features

- **Large-scale data processing:** PySpark pipeline for cleaning, filtering, and deduplicating more than one million scientific publications.
- **Semantic search:** BGE-based dense embeddings and FAISS vector indexes for retrieving relevant research papers.
- **Multiple retrieval strategies:** Flat, HNSW, and IVF-PQ indexes, with configurable retrieval parameters.
- **Query enhancement:** Hypothetical Document Embeddings (HyDE), query translation, and cross-encoder reranking.
- **Context-aware generation:** Local LLM inference using Qwen3 through Ollama.
- **Source-grounded answers:** Generated responses include references to retrieved arXiv publications.
- **Citation verification:** Semantic similarity checks to identify potentially unsupported statements.
- **Confidence-based refusal:** The system can reject questions outside the knowledge domain or warn users when retrieval confidence is uncertain.
- **Evaluation framework:** Retrieval benchmarks, answer quality evaluation, performance profiling, and comparisons between RAG and non-RAG generation.
- **Interactive interface:** Streamlit web application and command-line interface.

## Architecture

The system consists of several interconnected components:

```text
             arXiv Metadata Dataset
                       |
                       v
              Data Processing
                  (PySpark)
                       |
                       v
              Cleaned Corpus
                       |
                       v
              Embedding Generation
                  (BGE)
                       |
                       v
                FAISS Index
                 (HNSW)
                       |
                       |
User Query ------------+
       |
       v
 Query Processing
 (Translation / HyDE)
       |
       v
 Semantic Retrieval
       |
       v
 Cross-Encoder Reranking
       |
       v
 Confidence Threshold
       |
       v
 Context Construction
       |
       v
 Local LLM (Qwen3)
       |
       v
 Citation Verification
       |
       v
 Generated Answer
 + References
       |
       v
 Streamlit / CLI
```

### Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Distributed Processing | Apache Spark, PySpark |
| Data Storage | Parquet, SQLite |
| Embedding Models | BAAI/bge-small-en-v1.5, all-MiniLM-L6-v2 |
| Vector Search | FAISS |
| Approximate Nearest Neighbors | HNSW, IVF-PQ |
| Reranking | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| LLM | Qwen3 |
| Local Inference | Ollama |
| Interface | Streamlit, CLI |
| Data Processing | NumPy, Pandas |
| Evaluation | Custom benchmarking and evaluation modules |

---

## Dataset and Data Processing

The system uses the arXiv metadata dataset containing scientific publications across multiple research domains.

The corpus is restricted to Computer Science categories (`cs.*`).

### Data Processing Pipeline

The preprocessing stage is implemented using PySpark and includes:

1. Filtering publications belonging to Computer Science categories.
2. Cleaning and normalizing textual content.
3. Removing duplicate publications using arXiv identifiers and SHA-256 hashes.
4. Combining titles and abstracts into a unified searchable text field.
5. Assigning sequential `row_id` identifiers for consistent alignment between metadata, embeddings, and vector indexes.
6. Exporting the processed dataset into Parquet format.

**Dataset statistics:**

| Metric | Value |
|---|---:|
| Processed publications | 1,058,983 |
| Output format | Parquet |
| Number of output files | 12 |
| Unique identifiers | Yes |

The full dataset is stored externally because of its size.

- [Processed arXiv dataset](https://drive.google.com/drive/folders/1UIKPv4BlmjIRcoqzPf2z3tS_hA48XqxL?usp=sharing)
- [Full embeddings and indexes](https://drive.google.com/drive/folders/1QDzrS4a2GRpZ4bLF4rbdsyWp31pT6vpH?usp=sharing)

---

## Embedding Generation and Vector Indexing

### Embedding Models

The embedding layer transforms scientific abstracts into dense vector representations, enabling semantic similarity search.

The following models were evaluated:

- `all-MiniLM-L6-v2`
- `BAAI/bge-small-en-v1.5`
- `intfloat/multilingual-e5-small` (optional multilingual configuration)

Both primary English encoders generate 384-dimensional embeddings.

BGE was selected for the main retrieval pipeline based on its performance in the development evaluation.

The model applies a retrieval-specific instruction to queries, while document embeddings are generated from the scientific text.

Embeddings are normalized and stored in FP16 NumPy shards to reduce storage requirements.

### Vector Indexes

Three FAISS index types were implemented and benchmarked:

| Index | Description |
|---|---|
| Flat | Exact similarity search across all vectors |
| HNSW | Graph-based approximate nearest neighbor search |
| IVF-PQ | Compressed vector search using clustering and product quantization |

**Full-corpus index comparison:**

| Metric | Flat | HNSW | IVF-PQ |
|---|---:|---:|---:|
| Recall@10 vs. Flat | 100% | 99% | 49% |
| Mean search latency | 36 ms | 0.9 ms | — |
| Index size | — | ~1.8 GB | ~65 MB |

HNSW was selected for the main application because it provides a strong balance between retrieval accuracy, search speed, and memory consumption.

---

## Retrieval and Query Enhancement

The retrieval pipeline incorporates several techniques to improve search relevance, especially when user questions differ significantly from the wording used in scientific abstracts.

### Semantic Search

User queries are converted into dense embeddings using the selected BGE encoder.

FAISS retrieves the most similar scientific publications based on vector similarity.

### Query Translation

The system supports questions in languages other than English.

Non-English queries containing Cyrillic characters are translated into English using Qwen3 before retrieval. The final answer is generated in the original language of the question.

### Hypothetical Document Embeddings (HyDE)

HyDE generates a hypothetical scientific abstract based on the user's question.

The system then combines the embeddings of the original question and the generated hypothetical document to improve semantic matching.

This approach is particularly useful for questions expressed using terminology different from the original publication.

### Cross-Encoder Reranking

The initial retrieval stage returns up to 50 candidate publications.

A cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) evaluates query-document relevance and reranks the candidates, selecting the most relevant publications for the final context.

### Confidence-Based Refusal

The system uses two similarity thresholds to determine whether retrieved information is sufficiently relevant.

- **Below the low threshold:** The system refuses to generate an answer.
- **Between the thresholds:** The system generates an answer with an uncertainty warning.
- **Above the high threshold:** The system proceeds with a regular response.

Thresholds are calibrated using questions both inside and outside the indexed corpus.

This mechanism helps prevent the LLM from generating answers based on loosely related scientific publications.

---

## Retrieval-Augmented Generation

The generation pipeline combines retrieved scientific publications with a local Large Language Model.

### Generation Workflow

1. Retrieve relevant scientific publications.
2. Optionally rerank the retrieved documents.
3. Apply confidence-based filtering.
4. Construct a context containing publication titles and abstracts.
5. Pass the context and user question to Qwen3.
6. Generate an answer supported by the retrieved sources.
7. Verify references and identify potentially unsupported statements.

### Language Model

The system uses locally hosted Qwen3 models through Ollama:

- `qwen3:4b-instruct`
- `qwen3:0.6b`

The 4B model is used as the primary generation model because of its better answer quality and citation behavior.

Local inference allows the system to operate without relying on external LLM API services.

### Citation Verification

Generated answers include numbered references such as `[1]`, `[2]`, and `[3]`.

The citation verification module evaluates the semantic similarity between individual answer sentences and their corresponding cited abstracts.

Each sentence receives one of the following statuses:

- `ok` — sufficient semantic similarity.
- `no_citation` — no source reference.
- `bad_index` — invalid reference.
- `low_similarity` — potentially unsupported statement.

This mechanism provides an additional layer of transparency and helps users identify statements that may require further verification.

It is important to note that semantic similarity is not equivalent to logical entailment.

---

## Evaluation and Experimental Results

The system was evaluated on both a 1,000-paper development sample and the full corpus of 1,058,983 publications.

The experiments cover retrieval quality, index performance, answer generation, citation verification, and the impact of query enhancement techniques.

### 1. Embedding Model Comparison

Two primary embedding models were compared using 18 development questions with known relevant publications.

| Model | Target ranked first | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|
| MiniLM | 14/18 | 100% | 100% | 0.8889 |
| BGE | 15/18 | 100% | 100% | 0.9167 |

BGE demonstrated better ranking performance and was selected for the main retrieval pipeline.

### 2. Retrieval Performance on the Full Corpus

The following experiment compares four retrieval configurations:

- Base semantic search.
- Semantic search with reranking.
- HyDE-enhanced search.
- HyDE combined with reranking.

| Configuration | Manual MRR@5 | Synthetic MRR@5 |
|---|---:|---:|
| Base | — | — |
| + Reranker | — | — |
| + HyDE | — | — |
| + HyDE + Reranker | — | — |

The full evaluation results are available in `results/full/eval_modes.csv`.

For the main evaluation, the following retrieval results were obtained:

| Configuration | Manual R@1 | Manual R@5 | Synthetic R@1 | Synthetic R@5 |
|---|---:|---:|---:|---:|
| Base | 6/18 | 10/18 | 73/100 | 83/100 |
| + Reranker | 7/18 | 14/18 | 86/100 | 96/100 |
| + HyDE | 8/18 | 11/18 | 70/100 | 85/100 |
| + HyDE + Reranker | 8/18 | 14/18 | 87/100 | 94/100 |

The results demonstrate that reranking improves retrieval quality across both evaluation datasets.

HyDE provides additional benefits for manually paraphrased questions, while its impact on synthetic questions is less consistent.

### 3. Answer Generation Evaluation

Three generation configurations were compared using 167 questions.

| Configuration | Answered | Correct paper cited | Supported sentences | Out-of-domain refusal |
|---|---:|---:|---:|---:|
| Qwen3 4B | 87% | 77% | 70% | 90% |
| Qwen3 4B + Reranker | 96% | 92% | 74% | 86% |
| Qwen3 0.6B + Reranker | 79% | 64% | 48% | 84% |

The combination of Qwen3 4B and reranking demonstrated the best overall performance.

Reranking improved not only document retrieval but also the quality of generated answers by increasing the probability that the correct publication was included in the final context.

### 4. RAG vs. Non-RAG Comparison

An additional experiment compared Qwen3 4B with and without retrieval augmentation on 30 questions.

| Result | With RAG | Without RAG |
|---|---:|---:|
| Substantively correct answers | 26 | 3 |
| Generic answers | 0 | 18 |
| Incorrect or fabricated facts | 1 | 9 |
| Refusals | 3 | 0 |

The experiment demonstrates the importance of grounding LLM responses in retrieved scientific publications.

Without retrieval augmentation, the model frequently produces generic answers or unsupported claims.

With RAG, answers are more specific and directly connected to scientific sources.

### 5. Retrieval Precision@5

Three retrieval approaches were evaluated on 100 independent questions using relevance labels.

| Retrieval Method | Precision@5 (same task) | Precision@5 (same topic) |
|---|---:|---:|
| BM25 | 0.42 | 0.75 |
| BGE | 0.42 | 0.82 |
| BGE + Reranker | 0.51 | 0.85 |

The reranker achieved the best performance, increasing the proportion of relevant publications in the top-five results.

The experiment also suggests that combining lexical and semantic retrieval could be a promising direction for further development.

### 6. Performance Profiling

Average processing time per question on the full corpus:

| Configuration | Average latency |
|---|---:|
| Base | 3.5 s |
| + Reranker | 8.3 s |
| + HyDE | 10.0 s |
| + HyDE + Reranker | 12.4 s |

Vector search itself takes only milliseconds. Most processing time is spent on LLM inference and reranking.

These measurements demonstrate the trade-off between retrieval quality and response latency.

---

## Project Structure

```text
Computer-Science-Research-Assistant/
│
├── data/
│   └── sample_1k.parquet
│
├── artifacts/
│   ├── sample/
│   └── full/
│
├── eval/
│   ├── sample_dev.json
│   ├── dev_full.json
│   ├── benchmark_questions_100.json
│   └── offtopic.json
│
├── results/
│   ├── sample/
│   ├── full/
│   └── figures/
│
├── notebooks/
│   └── student2_kaggle.ipynb
│
├── src/
│   ├── prepare_data.py
│   ├── corpus.py
│   ├── embed.py
│   ├── build_index.py
│   ├── retriever.py
│   ├── query.py
│   ├── generator.py
│   ├── llm.py
│   ├── citations.py
│   ├── timings.py
│   ├── cli.py
│   ├── app.py
│   │
│   └── evaluation/
│       ├── compare_models.py
│       ├── benchmark.py
│       ├── profiling.py
│       ├── calibrate.py
│       ├── eval_modes.py
│       ├── eval_answers.py
│       ├── precision_at_k.py
│       ├── rag_vs_norag.py
│       └── figures.py
│
├── tests/
├── requirements.txt
└── README.md
```

Generated embeddings, indexes, and full-corpus data are excluded from Git because of their size.

---

## Installation and Setup

### Requirements

- Python 3.11 or 3.12.
- Git.
- Ollama.
- Sufficient RAM for the selected vector index.
- Access to the processed dataset and full index files for full-corpus operation.

### 1. Clone the Repository

```bash
git clone https://github.com/bezkorzarii/rag_system_cs.git

cd rag_system_cs
```

### 2. Create a Virtual Environment

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Install Ollama Models

```bash
ollama pull qwen3:4b-instruct
ollama pull qwen3:0.6b
```

Ensure that the Ollama service is running before launching the application.

---

## Usage

### Command-Line Interface

Run a question through the RAG pipeline:

```bash
python -m src.cli "How can neighboring sensors conserve battery power?" --rerank
```

Available options include:

- `--rerank` — enable cross-encoder reranking.
- `--hyde` — enable hypothetical document generation.
- `--no-translate` — disable query translation.
- `--style detailed` — generate a more detailed response.

### Streamlit Application

Launch the interactive web interface:

```bash
streamlit run src/app.py
```

The interface supports:

- Natural-language research questions.
- Configurable retrieval parameters.
- Model selection.
- HyDE and reranking options.
- Source references and similarity scores.
- Short and detailed answer formats.
- Warnings for uncertain or unsupported answers.

### Full Corpus Configuration

For full-corpus operation, download the prepared index and metadata files from the project storage.

Configure the environment:

```bash
export RAG_WORK="$PWD/artifacts/full"
export RAG_MODEL=bge
export RAG_INDEX=hnsw
```

On Windows PowerShell:

```powershell
$env:RAG_WORK = "artifacts/full"
$env:RAG_MODEL = "bge"
$env:RAG_INDEX = "hnsw"
```

The full HNSW index and `catalog.sqlite` must be available in the configured directory structure.

---

## Evaluation Tools

The project includes a dedicated evaluation framework for reproducing experiments and measuring system performance.

| Module | Purpose |
|---|---|
| `compare_models.py` | Compare embedding models |
| `benchmark.py` | Benchmark vector indexes |
| `profiling.py` | Measure pipeline execution time |
| `calibrate.py` | Calibrate confidence thresholds |
| `eval_modes.py` | Compare retrieval configurations |
| `eval_answers.py` | Evaluate generated answers |
| `precision_at_k.py` | Measure retrieval precision |
| `rag_vs_norag.py` | Compare RAG and non-RAG generation |
| `figures.py` | Generate evaluation visualizations |

Run the test suite:

```bash
python -m unittest discover -s tests -v
```

---

## Limitations and Future Improvements

Despite promising experimental results, several limitations remain.

### Current Limitations

- **Language dependency:** The primary embedding model and reranker are optimized for English. Non-English queries require translation.
- **Citation verification:** Semantic similarity cannot guarantee factual correctness or logical entailment.
- **Inference latency:** HyDE and cross-encoder reranking introduce additional processing time.
- **Hardware requirements:** The full HNSW index requires approximately 1.8 GB of memory, excluding the runtime overhead of the application.
- **Evaluation limitations:** Some relevance labels are generated by LLM judges and require additional human verification.
- **Corpus coverage:** The system is limited to the indexed arXiv Computer Science publications and their available metadata.

### Potential Improvements

- Implement hybrid retrieval combining BM25 and dense semantic search.
- Evaluate multilingual embedding models to eliminate translation dependency.
- Introduce more advanced reranking models.
- Improve citation verification using entailment-based methods.
- Optimize LLM inference and reduce response latency.
- Expand the indexed corpus and support additional scientific domains.
- Introduce more comprehensive human-labeled evaluation datasets.

---

## References

- [arXiv](https://arxiv.org/) — Scientific publication repository.
- [Apache Spark](https://spark.apache.org/) — Distributed data processing.
- [FAISS](https://github.com/facebookresearch/faiss) — Efficient similarity search and clustering.
- [BGE Embeddings](https://huggingface.co/BAAI/bge-small-en-v1.5) — Dense text embeddings.
- [Sentence Transformers](https://www.sbert.net/) — Embedding and reranking models.
- [Ollama](https://ollama.com/) — Local LLM inference.
- [Qwen](https://github.com/QwenLM/Qwen3) — Large Language Models.
- [Streamlit](https://streamlit.io/) — Interactive application framework.

---

**Computer Science Research Assistant** — combining large-scale scientific data processing, semantic information retrieval, and generative AI to make academic research more accessible.