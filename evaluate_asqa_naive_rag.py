#!/usr/bin/env python3
"""Evaluate Naive RAG on ASQA with long-form and ASQA metrics."""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import string
import time
from pathlib import Path
from typing import Any

import numpy as np
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer

from naive_rag.index_io import l2_normalize_vector, load_json, read_jsonl
from naive_rag.llm_client import call_chat_completion, load_default_env_files, resolve_llm_settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Naive RAG on ASQA dev.")
    parser.add_argument("--asqa-file", type=Path, default=Path("datasets/asqa/raw/ASQA.json"))
    parser.add_argument("--split", default="dev")
    parser.add_argument("--index-dir", type=Path, default=Path("result/naive_rag"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/asqa/naive_rag/reference_naive_fullwiki"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device")
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--answer-temperature", type=float, default=0.0)
    parser.add_argument("--answer-max-tokens", type=int, default=160)
    parser.add_argument("--judge-temperature", type=float, default=0.0)
    parser.add_argument("--judge-max-tokens", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-save-prompts", action="store_true")
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--sleep-sec", type=float, default=0.0)
    return parser.parse_args()


def normalize_answer(text: Any) -> str:
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def word_tokens(text: Any) -> list[str]:
    normalized = normalize_answer(text)
    return normalized.split() if normalized else []


def sentence_join(text: str) -> str:
    parts = re.split(r"(?<=[.!?])\s+", str(text).lower().strip())
    return "\n".join(part.strip() for part in parts if part.strip())


def exact_presence(short_answers: list[str], context: str) -> bool:
    normalized_context = normalize_answer(context)
    return any(normalize_answer(answer) in normalized_context for answer in short_answers)


def compute_f1(gold: str, pred: str) -> float:
    gold_toks = word_tokens(gold)
    pred_toks = word_tokens(pred)
    common = collections.Counter(gold_toks) & collections.Counter(pred_toks)
    num_same = sum(common.values())
    if not gold_toks or not pred_toks:
        return float(gold_toks == pred_toks)
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return 2 * precision * recall / (precision + recall)


def asqa_short_answer_scores(prediction: str, qa_pairs: list[dict[str, Any]]) -> dict[str, float]:
    if not qa_pairs:
        return {"STR-EM": 0.0, "QA-F1-proxy": 0.0, "QA-Hit-proxy": 0.0}
    str_hits = []
    f1s = []
    for pair in qa_pairs:
        answers = [str(answer) for answer in pair.get("short_answers", [])]
        str_hits.append(float(exact_presence(answers, prediction)))
        if exact_presence(answers, prediction):
            f1s.append(1.0)
        else:
            f1s.append(max((compute_f1(answer, prediction) for answer in answers), default=0.0))
    return {
        "STR-EM": float(np.mean(str_hits)),
        "QA-F1-proxy": float(np.mean(f1s)),
        "QA-Hit-proxy": float(all(hit == 1.0 for hit in str_hits)),
    }


def rouge_lsum(prediction: str, references: list[str]) -> float:
    scorer = rouge_scorer.RougeScorer(["rougeLsum"], use_stemmer=True)
    pred = sentence_join(prediction)
    scores = [scorer.score(sentence_join(ref), pred)["rougeLsum"].fmeasure for ref in references if str(ref).strip()]
    return max(scores, default=0.0)


def semantic_similarity(model: SentenceTransformer, prediction: str, reference: str) -> float:
    pred = normalize_answer(prediction)
    ref = normalize_answer(reference)
    if not pred or not ref:
        return float(pred == ref)
    embeddings = model.encode([pred, ref], convert_to_numpy=True, show_progress_bar=False)
    left = l2_normalize_vector(np.asarray(embeddings[0], dtype=np.float32))
    right = l2_normalize_vector(np.asarray(embeddings[1], dtype=np.float32))
    return float(left @ right)


def load_examples(path: Path, split: str) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))[split]
    examples = []
    for key, item in data.items():
        references = [ann.get("long_answer", "") for ann in item.get("annotations", []) if ann.get("long_answer")]
        examples.append(
            {
                "id": str(key),
                "question": item["ambiguous_question"],
                "qa_pairs": item.get("qa_pairs", []),
                "references": references,
                "wikipages": item.get("wikipages", []),
            }
        )
    return examples


def load_index(index_dir: Path) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any]]:
    index_dir = index_dir.resolve()
    manifest = load_json(index_dir / "manifest.json")
    chunks_path = Path(manifest["chunks_path"])
    embeddings_path = Path(manifest["embeddings_path"])
    if not chunks_path.is_absolute():
        chunks_path = index_dir / chunks_path.name
    if not embeddings_path.is_absolute():
        embeddings_path = index_dir / embeddings_path.name
    chunks = read_jsonl(chunks_path)
    embeddings = np.load(embeddings_path, mmap_mode="r")
    return chunks, embeddings, manifest


def retrieve(chunks: list[dict[str, Any]], embeddings: np.ndarray, query: str, model: SentenceTransformer, top_k: int) -> list[dict[str, Any]]:
    query_vec = model.encode([query], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)[0].astype(np.float32)
    scores = embeddings @ query_vec
    top_indices = np.argsort(scores)[::-1][:top_k]
    contexts = []
    for rank, idx in enumerate(top_indices, 1):
        chunk = chunks[int(idx)]
        contexts.append(
            {
                "rank": rank,
                "score": float(scores[int(idx)]),
                "title": chunk.get("title") or chunk.get("article_title"),
                "chunk_id": chunk.get("chunk_id"),
                "article_id": chunk.get("article_id"),
                "text": chunk.get("text", ""),
            }
        )
    return contexts


def answer_prompt(question: str, contexts: list[dict[str, Any]]) -> list[dict[str, str]]:
    context_text = "\n\n".join(f"[{ctx['rank']}] {ctx.get('title') or ''}\n{ctx['text']}" for ctx in contexts)
    return [
        {
            "role": "system",
            "content": (
                "You answer ASQA ambiguous factoid questions. Use only the provided Wikipedia excerpts. "
                "Write a concise long-form answer that resolves the main possible interpretations. "
                "Include the short factual answers explicitly when supported."
            ),
        },
        {"role": "user", "content": f"Question: {question}\n\nWikipedia excerpts:\n{context_text}\n\nAnswer:"},
    ]


def parse_score(text: str) -> float:
    score_match = re.search(r"SCORE\s*=\s*<?((?:0(?:\.\d+)?)|(?:1(?:\.0+)?))>?", text, flags=re.IGNORECASE)
    if score_match:
        return max(0.0, min(1.0, float(score_match.group(1))))
    stripped = text.strip().strip("<>")
    if re.fullmatch(r"(?:0(?:\.\d+)?)|(?:1(?:\.0+)?)", stripped):
        return max(0.0, min(1.0, float(stripped)))
    bare_match = re.search(r"<((?:0(?:\.\d+)?)|(?:1(?:\.0+)?))>", text)
    if bare_match:
        return max(0.0, min(1.0, float(bare_match.group(1))))
    return 0.0


def judge_score(metric: str, question: str, answer: str, reference: str, contexts: list[dict[str, Any]], base_url: str, model_name: str, api_key: str, temperature: float, max_tokens: int) -> tuple[float, str]:
    context_text = "\n\n".join(ctx["text"] for ctx in contexts)
    if metric == "faithfulness":
        instruction = "Score whether the answer is faithful to the provided Wikipedia excerpts. Output only SCORE=<decimal between 0 and 1>."
        body = f"Wikipedia excerpts:\n{context_text}\n\nAnswer:\n{answer}\n\nOutput exactly SCORE=<decimal between 0 and 1> and nothing else."
    elif metric == "relevance":
        instruction = "Score whether the answer directly and completely answers the ambiguous question. Output only SCORE=<decimal between 0 and 1>."
        body = f"Question:\n{question}\n\nAnswer:\n{answer}\n\nReference answer:\n{reference}\n\nOutput exactly SCORE=<decimal between 0 and 1> and nothing else."
    elif metric == "g_sem":
        instruction = "Score whether the generated answer has the same meaning and coverage as the reference answer. Output only SCORE=<decimal between 0 and 1>."
        body = f"Generated answer:\n{answer}\n\nReference answer:\n{reference}\n\nOutput exactly SCORE=<decimal between 0 and 1> and nothing else."
    else:
        raise ValueError(metric)
    response = call_chat_completion(
        [{"role": "system", "content": instruction}, {"role": "user", "content": body}],
        base_url=base_url,
        model_name=model_name,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return parse_score(response), response


def load_completed(path: Path) -> set[str]:
    if not path.exists():
        return set()
    completed = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                completed.add(json.loads(line)["id"])
    return completed


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"R-L": 0.0, "Faith.": 0.0, "Rel.": 0.0, "G-Sem": 0.0, "STR-EM": 0.0, "DR": 0.0, "EM/DR": "0.00/0.00", "Tok": 0.0}
    metrics = [record["metrics"] for record in records]
    rouge = 100 * float(np.mean([m["R-L"] for m in metrics]))
    qa_f1 = 100 * float(np.mean([m["QA-F1-proxy"] for m in metrics]))
    str_em = 100 * float(np.mean([m["STR-EM"] for m in metrics]))
    dr = float(np.sqrt(rouge * qa_f1))
    return {
        "R-L": rouge,
        "Faith.": 100 * float(np.mean([m["Faith."] for m in metrics])),
        "Rel.": 100 * float(np.mean([m["Rel."] for m in metrics])),
        "G-Sem": 100 * float(np.mean([m["G-Sem"] for m in metrics])),
        "STR-EM": str_em,
        "QA-F1-proxy": qa_f1,
        "DR": dr,
        "EM/DR": f"{str_em:.2f}/{dr:.2f}",
        "Tok": float(np.mean([m["Tok"] for m in metrics])),
    }


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / "records.jsonl"
    predictions_path = args.output_dir / "predictions.csv"
    predictions_json_path = args.output_dir / "predictions.json"
    summary_path = args.output_dir / "summary.json"

    load_default_env_files(args.env_file)
    base_url, model_name, api_key = resolve_llm_settings(args.base_url, args.model)

    examples = load_examples(args.asqa_file, args.split)[args.start :]
    if args.limit is not None:
        examples = examples[: args.limit]

    embedder = SentenceTransformer(args.embedding_model, device=args.device)
    chunks, embeddings, manifest = load_index(args.index_dir)

    completed = load_completed(records_path) if args.resume else set()
    mode = "a" if args.resume else "w"
    all_records = []
    if args.resume and records_path.exists():
        with records_path.open("r", encoding="utf-8") as f:
            all_records = [json.loads(line) for line in f if line.strip()]

    with records_path.open(mode, encoding="utf-8") as out:
        for example in examples:
            if example["id"] in completed:
                continue
            contexts = retrieve(chunks, embeddings, example["question"], embedder, args.top_k)
            messages = answer_prompt(example["question"], contexts)
            prediction = call_chat_completion(messages, base_url, model_name, api_key, args.answer_temperature, args.answer_max_tokens)
            reference = example["references"][0] if example["references"] else ""
            r_l = rouge_lsum(prediction, example["references"])
            short_scores = asqa_short_answer_scores(prediction, example["qa_pairs"])
            faith, faith_raw = judge_score("faithfulness", example["question"], prediction, reference, contexts, base_url, model_name, api_key, args.judge_temperature, args.judge_max_tokens)
            rel, rel_raw = judge_score("relevance", example["question"], prediction, reference, contexts, base_url, model_name, api_key, args.judge_temperature, args.judge_max_tokens)
            g_sem, g_sem_raw = judge_score("g_sem", example["question"], prediction, reference, contexts, base_url, model_name, api_key, args.judge_temperature, args.judge_max_tokens)
            tok = len(word_tokens(prediction))
            record = {
                "id": example["id"],
                "question": example["question"],
                "references": example["references"],
                "qa_pairs": example["qa_pairs"],
                "prediction": prediction,
                "retrieved_contexts": contexts,
                "metrics": {"R-L": r_l, "Faith.": faith, "Rel.": rel, "G-Sem": g_sem, "Tok": tok, **short_scores},
                "judge_outputs": {"Faith.": faith_raw, "Rel.": rel_raw, "G-Sem": g_sem_raw},
            }
            if not args.no_save_prompts:
                record["answer_prompt"] = messages
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            all_records.append(record)
            if args.sleep_sec:
                time.sleep(args.sleep_sec)
            if args.progress_every and len(all_records) % args.progress_every == 0:
                metrics = aggregate(all_records)
                print(
                    f"{len(all_records)}/{len(examples)} examples | R-L {metrics['R-L']:.2f} "
                    f"Faith. {metrics['Faith.']:.2f} Rel. {metrics['Rel.']:.2f} G-Sem {metrics['G-Sem']:.2f} "
                    f"EM/DR {metrics['EM/DR']} Tok {metrics['Tok']:.2f}",
                    flush=True,
                )

    metrics = aggregate(all_records)
    predictions = {record["id"]: record["prediction"] for record in all_records}
    predictions_json_path.write_text(json.dumps(predictions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with predictions_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "question", "prediction"])
        writer.writeheader()
        for record in all_records:
            writer.writerow({"id": record["id"], "question": record["question"], "prediction": record["prediction"]})
    summary = {
        "count": len(all_records),
        "config": {
            "dataset": "asqa",
            "source": "google-research/language/language/asqa + gs://gresearch/ASQA/data/ASQA.json",
            "split": args.split,
            "rag": "naive",
            "index_dir": str(args.index_dir),
            "top_k": args.top_k,
            "model_name": model_name,
            "embedding_model": args.embedding_model,
            "index_manifest": {k: manifest.get(k) for k in ["chunk_count", "embedding_model", "index_type"]},
            "metrics": ["R-L", "Faith.", "Rel.", "G-Sem", "EM/DR", "Tok"],
            "em_dr_note": "EM/DR is reported as STR-EM/DR. DR uses official sqrt(rougeLsum * QA-F1) form with QA-F1 approximated from short-answer presence/F1 because the heavyweight RoBERTa QA stage was not run.",
        },
        "metrics": metrics,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Records: {records_path}")
    print(f"Predictions CSV: {predictions_path}")
    print(f"Predictions JSON: {predictions_json_path}")
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
