# ASQA Topic-Partitioned CRAG

Topic-partitioned corrective RAG evaluation on the ASQA dev set from Google Research ASQA.

This repo contains only the TP-CRAG variant. It combines the CRAG control flow from [`HuskyInSalt/CRAG`](https://github.com/HuskyInSalt/CRAG) with Kiraffe-style topic partitioning from [`Kiraffe1206/BERTopic-for-RAG`](https://github.com/Kiraffe1206/BERTopic-for-RAG). Each ASQA question is routed to likely Wikipedia topics, retrieved evidence is classified as correct/ambiguous/incorrect, and weak evidence triggers fallback retrieval over the full Wikipedia index.

## Result

Dataset: ASQA dev split, 948 ambiguous questions.

| Method | R-L | Faith. | Rel. | G-Sem | EM/DR | Tok |
|---|---:|---:|---:|---:|---:|---:|
| TP-CRAG | 32.68 | 65.61 | 58.16 | 48.70 | 21.00/26.68 | 81.84 |

LaTeX row:

```latex
TP-CRAG & 32.68 & 65.61 & 58.16 & 48.70 & 21.00/26.68 & 81.84
```

CRAG branch counts:

```text
correct: 276
ambiguous: 345
incorrect: 327
```

## Modifications / Adaptations

The official ASQA dataset is used without changing the questions, disambiguated QA pairs, or long-answer references. The changes in this repo are only for the RAG experiment setup:

- Used the public ASQA dev split from `ASQA.json` because the official test set is not released.
- Added topic routing before retrieval using the prebuilt full-Wikipedia BERTopic partition.
- Followed CRAG's correct/ambiguous/incorrect branch logic and decompose/recompose knowledge preparation.
- Replaced CRAG's web-search branch with deterministic fallback retrieval over the same full Wikipedia index to avoid external search API drift.
- Used `gemma2:2b` locally through Ollama for knowledge-point extraction, answer generation, and judge-based metrics.
- Added local judge-based `Faith.`, `Rel.`, and `G-Sem` scoring to match the long-form table metrics.
- Reported `EM/DR` as `STR-EM/DR`: `STR-EM` follows ASQA short-answer exact-presence scoring, while `DR` follows the official `sqrt(rougeLsum * QA-F1)` form with `QA-F1` approximated from short-answer presence/F1 because the heavyweight RoBERTa SQuAD inference stage was not run.
- Logged selected topics, CRAG branch outputs, retrieved contexts, and raw judge outputs in `results/records.jsonl` for auditability.

## Metrics

- `R-L`: official-style ROUGE-Lsum F1 against the best ASQA long-answer reference.
- `Faith.`: local Gemma judge score for support by retrieved Wikipedia excerpts.
- `Rel.`: local Gemma judge score for relevance/completeness to the ambiguous question.
- `G-Sem`: local Gemma semantic-equivalence judge score against the reference answer.
- `EM/DR`: `STR-EM / DR`, where DR uses the ASQA combined score formula.
- `Tok`: average normalized output-token count.

## Files

- `evaluate_asqa_tp_crag.py`: ASQA TP-CRAG evaluator.
- `evaluate_asqa_naive_rag.py`: shared ASQA metric helpers used by the evaluator.
- `crag_topic_rag/`: CRAG branch logic and topic router helpers.
- `naive_rag/`: index and Ollama/OpenAI-compatible LLM client helpers.
- `raw/ASQA.json`: official ASQA train/dev data.
- `results/summary.json`: final metrics.
- `results/predictions.json`: ASQA-format prediction dictionary.
- `results/predictions.csv`: generated predictions.
- `results/records.jsonl`: full per-example records with selected topics, CRAG state, retrieved contexts, and judge outputs.

The full topic-aware Wikipedia index is not committed because it is several GB. Place or symlink it at `result/crag_topic_rag/topic_index/` and the topic info CSV at `result/crag_topic_rag/topic_partition/topic_info_40.csv`.

## Reproduce

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt rouge-score nltk
ollama serve
ollama pull gemma2:2b

python evaluate_asqa_tp_crag.py \
  --asqa-file raw/ASQA.json \
  --index-dir result/crag_topic_rag/topic_index \
  --topic-info result/crag_topic_rag/topic_partition/topic_info_40.csv \
  --output-dir results \
  --model gemma2:2b \
  --resume
```
