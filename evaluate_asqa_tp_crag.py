#!/usr/bin/env python3
"""Evaluate topic-partitioned CRAG on ASQA with long-form and ASQA metrics."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from crag_topic_rag.crag import combine_ambiguous_knowledge, evaluate_retrieval, prepare_knowledge
from crag_topic_rag.topic_router import SemanticTopicRouter, extract_knowledge_points, load_topic_profiles
from evaluate_asqa_naive_rag import (
    aggregate,
    answer_prompt,
    asqa_short_answer_scores,
    judge_score,
    load_completed,
    load_examples,
    load_index,
    rouge_lsum,
    word_tokens,
)
from naive_rag.llm_client import call_chat_completion, load_default_env_files, resolve_llm_settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run topic-partitioned CRAG on ASQA dev.")
    parser.add_argument("--asqa-file", type=Path, default=Path("datasets/asqa/raw/ASQA.json"))
    parser.add_argument("--split", default="dev")
    parser.add_argument("--index-dir", type=Path, default=Path("result/crag_topic_rag/topic_index"))
    parser.add_argument("--topic-info", type=Path, default=Path("result/crag_topic_rag/topic_partition/topic_info_40.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/asqa/topic_crag/reference_tp_crag_fullwiki"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--fallback-top-k", type=int, default=5)
    parser.add_argument("--router-top-topics", type=int, default=5)
    parser.add_argument("--router-max-knowledge-points", type=int, default=6)
    parser.add_argument("--router-max-keywords", type=int, default=12)
    parser.add_argument("--include-outlier-topic", action="store_true")
    parser.add_argument("--upper-threshold", type=float, default=0.60)
    parser.add_argument("--lower-threshold", type=float, default=0.45)
    parser.add_argument("--decompose-mode", choices=["selection", "excerption", "fixed_num"], default="selection")
    parser.add_argument("--internal-top-n", type=int, default=3)
    parser.add_argument("--external-top-n", type=int, default=5)
    parser.add_argument("--device")
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--router-temperature", type=float, default=0.0)
    parser.add_argument("--answer-temperature", type=float, default=0.0)
    parser.add_argument("--answer-max-tokens", type=int, default=160)
    parser.add_argument("--judge-temperature", type=float, default=0.0)
    parser.add_argument("--judge-max-tokens", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-save-prompts", action="store_true")
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--sleep-sec", type=float, default=0.0)
    return parser.parse_args()


def build_topic_index(chunks: list[dict[str, Any]]) -> dict[int, list[int]]:
    topic_index: dict[int, list[int]] = {}
    for index, chunk in enumerate(chunks):
        topic_id = chunk.get("topic_id")
        if topic_id is not None:
            topic_index.setdefault(int(topic_id), []).append(index)
    return topic_index


def retrieve_from_indices(chunks: list[dict[str, Any]], embeddings: np.ndarray, query_vec: np.ndarray, indices: list[int], top_k: int) -> list[dict[str, Any]]:
    if not indices:
        return []
    candidate_indices = np.asarray(indices, dtype=np.int64)
    scores = embeddings[candidate_indices] @ query_vec
    top_k = min(top_k, len(candidate_indices))
    local = np.argsort(scores)[::-1][:top_k]
    rows = []
    for rank, local_idx in enumerate(local, 1):
        idx = int(candidate_indices[int(local_idx)])
        chunk = dict(chunks[idx])
        chunk["rank"] = rank
        chunk["score"] = float(scores[int(local_idx)])
        rows.append(chunk)
    return rows


def retrieve_from_topics(chunks: list[dict[str, Any]], embeddings: np.ndarray, topic_index: dict[int, list[int]], query_vec: np.ndarray, topic_ids: list[int], top_k: int) -> list[dict[str, Any]]:
    indices = [idx for topic_id in topic_ids for idx in topic_index.get(int(topic_id), [])]
    return retrieve_from_indices(chunks, embeddings, query_vec, indices, top_k)


def retrieve_full(chunks: list[dict[str, Any]], embeddings: np.ndarray, query_vec: np.ndarray, top_k: int) -> list[dict[str, Any]]:
    return retrieve_from_indices(chunks, embeddings, query_vec, list(range(len(chunks))), top_k)


def crag_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    counts = {"correct": 0, "ambiguous": 0, "incorrect": 0}
    for record in records:
        state = str(record.get("crag_eval", {}).get("state", "incorrect"))
        counts[state if state in counts else "incorrect"] += 1
    return counts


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
    topic_profiles = load_topic_profiles(args.topic_info, args.router_max_keywords, args.include_outlier_topic)
    router = SemanticTopicRouter(topic_profiles, embedder, args.router_top_topics)
    topic_index = build_topic_index(chunks)
    if not topic_index:
        raise ValueError("The ASQA TP-CRAG index has no topic_id assignments.")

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
            query_vec = embedder.encode([example["question"]], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)[0].astype(np.float32)
            knowledge_points = extract_knowledge_points(
                example["question"], base_url=base_url, model_name=model_name, api_key=api_key,
                max_knowledge_points=args.router_max_knowledge_points, temperature=args.router_temperature,
            )
            ranked_topics = router.rank(knowledge_points)
            selected_topic_ids = [int(topic["topic_id"]) for topic in ranked_topics]
            topic_contexts = retrieve_from_topics(chunks, embeddings, topic_index, query_vec, selected_topic_ids, args.top_k)
            crag_eval = evaluate_retrieval(
                example["question"], query_vec, topic_contexts, embedder,
                upper_threshold=args.upper_threshold, lower_threshold=args.lower_threshold,
            )
            internal, internal_evidence = prepare_knowledge(
                example["question"], query_vec, topic_contexts, embedder,
                decompose_mode=args.decompose_mode, top_n=args.internal_top_n, knowledge_source="internal",
            )
            external_contexts = []
            external = []
            external_evidence = []
            if crag_eval["state"] in {"ambiguous", "incorrect"}:
                external_contexts = retrieve_full(chunks, embeddings, query_vec, args.fallback_top_k)
                external, external_evidence = prepare_knowledge(
                    example["question"], query_vec, external_contexts, embedder,
                    decompose_mode=args.decompose_mode, top_n=args.external_top_n, knowledge_source="external_fullwiki",
                )
            if crag_eval["state"] == "correct":
                contexts = internal
            elif crag_eval["state"] == "ambiguous":
                contexts = combine_ambiguous_knowledge(internal, external)
            else:
                contexts = external
            evidence = internal_evidence + external_evidence
            if not contexts:
                contexts = topic_contexts or external_contexts
            messages = answer_prompt(example["question"], contexts)
            prediction = call_chat_completion(messages, base_url, model_name, api_key, args.answer_temperature, args.answer_max_tokens)
            reference = example["references"][0] if example["references"] else ""
            r_l = rouge_lsum(prediction, example["references"])
            short_scores = asqa_short_answer_scores(prediction, example["qa_pairs"])
            faith, faith_raw = judge_score("faithfulness", example["question"], prediction, reference, contexts, base_url, model_name, api_key, args.judge_temperature, args.judge_max_tokens)
            rel, rel_raw = judge_score("relevance", example["question"], prediction, reference, contexts, base_url, model_name, api_key, args.judge_temperature, args.judge_max_tokens)
            g_sem, g_sem_raw = judge_score("g_sem", example["question"], prediction, reference, contexts, base_url, model_name, api_key, args.judge_temperature, args.judge_max_tokens)
            record = {
                "id": example["id"],
                "question": example["question"],
                "references": example["references"],
                "qa_pairs": example["qa_pairs"],
                "prediction": prediction,
                "knowledge_points": knowledge_points,
                "ranked_topics": ranked_topics,
                "selected_topic_ids": selected_topic_ids,
                "crag_eval": crag_eval,
                "crag_evidence": evidence,
                "retrieved_contexts": contexts,
                "topic_retrieved_contexts": topic_contexts,
                "external_retrieved_contexts": external_contexts,
                "metrics": {"R-L": r_l, "Faith.": faith, "Rel.": rel, "G-Sem": g_sem, "Tok": len(word_tokens(prediction)), **short_scores},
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
    predictions_json_path.write_text(json.dumps({r["id"]: r["prediction"] for r in all_records}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with predictions_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "question", "prediction"])
        writer.writeheader()
        for record in all_records:
            writer.writerow({key: record[key] for key in writer.fieldnames})
    summary = {
        "count": len(all_records),
        "config": {
            "dataset": "asqa",
            "source": "google-research/language/language/asqa + gs://gresearch/ASQA/data/ASQA.json",
            "split": args.split,
            "rag": "topic_partitioned_crag",
            "retrieval_scope": "fullwiki_topic_partition_with_fullwiki_fallback",
            "index_dir": str(args.index_dir),
            "topic_info": str(args.topic_info),
            "top_k": args.top_k,
            "fallback_top_k": args.fallback_top_k,
            "router_top_topics": args.router_top_topics,
            "upper_threshold": args.upper_threshold,
            "lower_threshold": args.lower_threshold,
            "decompose_mode": args.decompose_mode,
            "internal_top_n": args.internal_top_n,
            "external_top_n": args.external_top_n,
            "model_name": model_name,
            "embedding_model": args.embedding_model,
            "index_manifest": {k: manifest.get(k) for k in ["chunk_count", "embedding_model", "index_type", "topic_aware", "topic_assigned_chunk_count"]},
            "metrics": ["R-L", "Faith.", "Rel.", "G-Sem", "EM/DR", "Tok"],
            "em_dr_note": "EM/DR is reported as STR-EM/DR. DR uses official sqrt(rougeLsum * QA-F1) form with QA-F1 approximated from short-answer presence/F1 because the heavyweight RoBERTa QA stage was not run.",
        },
        "metrics": metrics,
        "crag": crag_counts(all_records),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Records: {records_path}")
    print(f"Predictions CSV: {predictions_path}")
    print(f"Predictions JSON: {predictions_json_path}")
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
