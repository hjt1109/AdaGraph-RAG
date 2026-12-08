import argparse
import json
import logging
import os
from statistics import mean

from agents import DynamicKGUpdater, KGStepReasoner, SubquestionDecomposer, SubquestionRetriever, fill_placeholders
from config import Config
from dataset_adapter import DATASET_DEFAULTS, load_dataset, resolve_dataset_paths
from dynamic_kg import DynamicKnowledgeGraph
from evaluator import answer_metrics_with_aliases, set_metrics, supporting_fact_metrics, supporting_idx_metrics
from hotpot import likely_titles_from_question
from llm_client import LLMClient
from models import LocalModels


def parse_args():
    cfg = Config()
    parser = argparse.ArgumentParser(description="Subquestion-driven Dynamic KG RAG for multi-hop QA datasets.")
    parser.add_argument("--dataset", choices=sorted(DATASET_DEFAULTS), default=cfg.dataset)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--kg-dir", default=None)
    parser.add_argument("--embed-model-path", default=cfg.embed_model_path)
    parser.add_argument("--reranker-model-path", default=cfg.reranker_model_path)
    parser.add_argument("--device", default=cfg.device)
    parser.add_argument("--base-url", default=cfg.base_url)
    parser.add_argument("--api-key", default=cfg.api_key)
    parser.add_argument("--model", default=cfg.model)
    parser.add_argument("--max-samples", type=int, default=cfg.max_samples)
    parser.add_argument("--max-subquestions", type=int, default=cfg.max_subquestions)
    parser.add_argument("--retrieve-top-k", type=int, default=cfg.retrieve_top_k)
    parser.add_argument("--rerank-top-k", type=int, default=cfg.rerank_top_k)
    parser.add_argument("--graph-context-top-k", type=int, default=cfg.graph_context_top_k)
    parser.add_argument("--final-base-context-top-k", type=int, default=cfg.final_base_context_top_k)
    parser.add_argument("--max-kg-extract-rows-per-step", type=int, default=cfg.max_kg_extract_rows_per_step)
    parser.add_argument("--include-original-retrieval-step", action=argparse.BooleanOptionalAction, default=cfg.include_original_retrieval_step)
    parser.add_argument("--entity-filter-mode", choices=["strict", "lenient_keep_graph"], default=cfg.entity_filter_mode)
    parser.add_argument("--final-context-mode", choices=["with_triples", "documents_only"], default=cfg.final_context_mode)
    parser.add_argument("--ngram-threshold", type=float, default=cfg.ngram_threshold)
    parser.add_argument("--entity-sim-threshold", type=float, default=cfg.entity_sim_threshold)
    parser.add_argument("--output-dir", default=cfg.output_dir)
    parser.add_argument("--request-timeout", type=int, default=cfg.request_timeout)
    parser.add_argument("--temperature", type=float, default=cfg.temperature)
    parser.add_argument("--prediction-detail", choices=["compact", "full"], default="compact")
    parser.add_argument("--trace-top-k", type=int, default=3)
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--no-reranker", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def setup_logging(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "run.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler()],
    )
    return log_path


def main():
    args = parse_args()
    args.data_path, args.kg_dir = resolve_dataset_paths(args.dataset, args.data_path, args.kg_dir)
    log_path = setup_logging(args.output_dir)
    logging.info("Loading local embedding/reranker models...")
    models = LocalModels(args.embed_model_path, args.reranker_model_path, use_reranker=not args.no_reranker, device=args.device)
    llm = None if args.no_llm else LLMClient(args.base_url, args.api_key, args.model, timeout=args.request_timeout, temperature=args.temperature)

    data = load_dataset(args.dataset, args.data_path, args.max_samples)
    decomposer = SubquestionDecomposer(
        llm=llm,
        max_subquestions=args.max_subquestions,
    )
    retriever = SubquestionRetriever(
        models,
        retrieve_top_k=args.retrieve_top_k,
        rerank_top_k=args.rerank_top_k,
        kg_dir=args.kg_dir,
    )
    kg_updater = DynamicKGUpdater(
        args.kg_dir,
        llm=llm,
        models=models,
        max_extract_rows_per_step=args.max_kg_extract_rows_per_step,
        entity_filter_mode=args.entity_filter_mode,
        ngram_threshold=args.ngram_threshold,
        entity_sim_threshold=args.entity_sim_threshold,
    )
    reasoner = KGStepReasoner(llm=llm, final_context_mode=args.final_context_mode, models=models)

    pred_path = os.path.join(args.output_dir, "predictions.jsonl")
    metrics_path = os.path.join(args.output_dir, "metrics.json")
    records = read_jsonl(pred_path) if args.resume else []
    done_ids = {record.get("id") for record in records if record.get("id")}
    mode = "a" if args.resume else "w"

    with open(pred_path, mode, encoding="utf-8") as out:
        for idx, sample in enumerate(data, 1):
            if sample.get("_id") in done_ids:
                continue
            logging.info("[%d/%d] %s", idx, len(data), sample["question"])
            record = run_one(sample, decomposer, retriever, kg_updater, reasoner, args)
            records.append(record)
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            logging.info(
                "answer_f1=%.3f em=%d ret_f1=%.3f sf_recall=%.3f sf_f1=%.3f triples=%d",
                record["answer_metrics"]["f1"],
                record["answer_metrics"]["em"],
                record["retrieval_title_metrics"]["f1"],
                record["supporting_fact_recall"],
                record["supporting_fact_f1"],
                record.get("graph_stats", {}).get("triple_count", len(record.get("reasoning_chain", []))),
            )

    summary = summarize(records, args, pred_path, log_path)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logging.info("Saved %s", pred_path)
    logging.info("Saved %s", metrics_path)
    logging.info("Averages: %s", json.dumps(summary["averages"], ensure_ascii=False))


def run_one(sample, decomposer, retriever, kg_updater, reasoner, args):
    kg = DynamicKnowledgeGraph()
    plan = decomposer.run(sample["question"], sample["context"], sample=sample)
    subquestions = plan.get("subquestions", [sample["question"]])[: args.max_subquestions]
    answer_subquestions = should_answer_subquestions(sample["question"], subquestions)
    title_hints = likely_titles_from_question(sample["question"], sample["context"])
    title_pool = [title for title, _ in sample["context"]]
    step_answers = []
    step_records = []
    graph_step = 0

    if args.include_original_retrieval_step and should_add_original_retrieval_step(sample["question"], subquestions):
        graph_step += 1
        retrieved = retriever.run(
            sample["question"],
            sample["context"],
            previous_answers=[],
            original_question=sample["question"],
            title_hints=title_hints,
        )
        kg_updater.update(
            kg,
            graph_step,
            retrieved,
            query=sample["question"],
            original_question=sample["question"],
            extract_triples=False,
            title_pool=title_pool,
        )
        step_records.append(
            {
                "step": graph_step,
                "raw_subquestion": sample["question"],
                "subquestion": sample["question"],
                "step_answer": "",
                "retrieval_only": True,
                "retrieved_sentences": format_retrieved_rows(retrieved),
                "kg_triples": kg.triples_for_step(graph_step, top_k=12),
            }
        )

    for answer_step, raw_subq in enumerate(subquestions, 1):
        graph_step += 1
        subq = fill_placeholders(raw_subq, step_answers)
        if len(subquestions) == 1 and subq.strip() == sample["question"].strip():
            current_title_hints = title_hints
        else:
            current_title_hints = likely_titles_from_question(subq, sample["context"])
        retrieved = retriever.run(
            subq,
            sample["context"],
            previous_answers=step_answers,
            original_question=sample["question"],
            title_hints=current_title_hints,
        )
        kg_updater.update(kg, graph_step, retrieved, query=subq, original_question=sample["question"], title_pool=title_pool)
        triples = kg.triples_for_step(graph_step, top_k=12)
        if answer_subquestions:
            answer = reasoner.answer_subquestion(subq, triples, retrieved)
        else:
            answer = reasoner.fallback_answer(subq, triples, retrieved)
        step_answers.append(answer)
        step_records.append(
            {
                "step": graph_step,
                "raw_subquestion": raw_subq,
                "subquestion": subq,
                "step_answer": answer,
                "retrieval_only": False,
                "retrieved_sentences": format_retrieved_rows(retrieved),
                "kg_triples": kg.triples_for_step(graph_step, top_k=12),
            }
        )

    final_evidence = reasoner.final_evidence(
        sample["question"],
        kg,
        graph_context_top_k=args.graph_context_top_k,
        base_context_top_k=args.final_base_context_top_k,
    )
    prediction = reasoner.final_answer(
        sample["question"],
        step_answers,
        kg,
        question_type=plan.get("question_type"),
        final_evidence=final_evidence,
        graph_context_top_k=args.graph_context_top_k,
        base_context_top_k=args.final_base_context_top_k,
        use_step_answer_fallback=answer_subquestions,
        step_records=step_records,
    )
    evidence = enrich_evidence(final_evidence, sample)
    retrieved_titles = sorted({item["title"] for item in evidence})
    gold_titles = sorted({title for title, _ in sample["supporting_facts"]})
    support_metric = (
        supporting_idx_metrics(evidence, sample.get("gold_support_idxs"))
        if sample.get("dataset") == "musique"
        else supporting_fact_metrics(evidence, sample["supporting_facts"])
    )
    answer_metric = answer_metrics_with_aliases(prediction, sample["answer"], sample.get("answer_aliases"))
    record = {
        "id": sample.get("_id"),
        "dataset": sample.get("dataset", args.dataset),
        "question": sample["question"],
        "question_type": plan.get("question_type"),
        "title_hints": title_hints,
        "subquestions": subquestions,
        "step_records": step_records,
        "step_answers": step_answers,
        "prediction": prediction,
        "question_relevant_summary": getattr(reasoner, "last_question_relevant_summary", ""),
        "question_relevant_sentence_ids": getattr(reasoner, "last_question_relevant_sentence_ids", []),
        "question_relevant_answer_hint": getattr(reasoner, "last_question_relevant_answer_hint", ""),
        "question_relevant_analysis": getattr(reasoner, "last_question_relevant_analysis", {}),
        "gold_answer": sample["answer"],
        "answer_aliases": sample.get("answer_aliases", []),
        "answer_metrics": answer_metric,
        "retrieved_titles": retrieved_titles,
        "gold_titles": gold_titles,
        "retrieval_title_metrics": set_metrics(retrieved_titles, gold_titles),
        "supporting_facts": sample["supporting_facts"],
        "gold_support_idxs": sample.get("gold_support_idxs"),
        "supporting_fact_metrics": support_metric,
        "supporting_fact_precision": support_metric["precision"],
        "supporting_fact_recall": support_metric["recall"],
        "supporting_fact_f1": support_metric["f1"],
        "evidence_sentences": evidence,
        "reasoning_chain": kg.reasoning_chain(),
        "graph_stats": kg.stats(),
        "doc_to_index": kg.doc_to_index,
        "triple_provenance": kg.triple_provenance,
        "entity_mapping_records": kg.entity_mapping_records,
    }
    if args.prediction_detail == "full":
        return record
    return compact_prediction_record(record, top_k=args.trace_top_k)


def summarize(records, args, pred_path, log_path):
    def avg(path):
        values = []
        for record in records:
            cur = record
            for key in path:
                cur = cur[key]
            values.append(cur)
        return mean(values) if values else 0.0

    mapping_counts = {}
    for record in records:
        per_record = record.get("entity_mapping_counts") or record.get("graph_stats", {}).get("entity_mapping_counts") or {}
        if per_record:
            for status, count in per_record.items():
                mapping_counts[status] = mapping_counts.get(status, 0) + int(count)
        else:
            for item in record.get("entity_mapping_records", []):
                status = item.get("mapping_status") or "unknown"
                mapping_counts[status] = mapping_counts.get(status, 0) + 1

    return {
        "config": vars(args),
        "num_samples": len(records),
        "outputs": {"predictions": pred_path, "log": log_path},
        "mapping_counts": mapping_counts,
        "averages": {
            "answer_em": avg(["answer_metrics", "em"]),
            "answer_precision": avg(["answer_metrics", "precision"]),
            "answer_recall": avg(["answer_metrics", "recall"]),
            "answer_f1": avg(["answer_metrics", "f1"]),
            "retrieval_title_precision": avg(["retrieval_title_metrics", "precision"]),
            "retrieval_title_recall": avg(["retrieval_title_metrics", "recall"]),
            "retrieval_title_f1": avg(["retrieval_title_metrics", "f1"]),
            "supporting_fact_precision": avg(["supporting_fact_precision"]),
            "supporting_fact_recall": avg(["supporting_fact_recall"]),
            "supporting_fact_f1": avg(["supporting_fact_f1"]),
        },
    }


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def compact_prediction_record(record, top_k=3):
    top_k = max(1, int(top_k or 3))
    compact = {
        "schema": "subq_dykg_compact_v1",
        "id": record["id"],
        "dataset": record["dataset"],
        "question": record["question"],
        "question_type": record.get("question_type"),
        "subquestions": record.get("subquestions", []),
        "step_answers": record.get("step_answers", []),
        "prediction": record.get("prediction", ""),
        "question_relevant_summary": record.get("question_relevant_summary", ""),
        "question_relevant_sentence_ids": record.get("question_relevant_sentence_ids", []),
        "question_relevant_answer_hint": record.get("question_relevant_answer_hint", ""),
        "question_relevant_analysis": record.get("question_relevant_analysis", {}),
        "gold_answer": record.get("gold_answer", ""),
        "answer_metrics": record.get("answer_metrics", {}),
        "retrieved_titles": record.get("retrieved_titles", []),
        "gold_titles": record.get("gold_titles", []),
        "retrieval_title_metrics": record.get("retrieval_title_metrics", {}),
        "supporting_facts": record.get("supporting_facts", []),
        "supporting_fact_metrics": record.get("supporting_fact_metrics", {}),
        "supporting_fact_precision": record.get("supporting_fact_precision"),
        "supporting_fact_recall": record.get("supporting_fact_recall"),
        "supporting_fact_f1": record.get("supporting_fact_f1"),
        "evidence_sentences": [compact_sentence(row) for row in record.get("evidence_sentences", [])],
        "step_summaries": [compact_step(step, top_k=top_k) for step in record.get("step_records", [])],
        "reasoning_chain": record.get("reasoning_chain", [])[: max(8, top_k * 4)],
        "graph_stats": record.get("graph_stats", {}),
        "entity_mapping_counts": record.get("graph_stats", {}).get("entity_mapping_counts", {}),
        "diagnostic_tags": diagnostic_tags(record),
    }
    if record.get("answer_aliases"):
        compact["answer_aliases"] = record["answer_aliases"]
    if record.get("gold_support_idxs") is not None:
        compact["gold_support_idxs"] = record.get("gold_support_idxs")
    return compact


def compact_step(step, top_k=3):
    rows = step.get("retrieved_sentences", [])
    triples = step.get("kg_triples", [])
    return {
        "step": step.get("step"),
        "raw_subquestion": step.get("raw_subquestion"),
        "subquestion": step.get("subquestion"),
        "step_answer": step.get("step_answer", ""),
        "retrieval_only": bool(step.get("retrieval_only")),
        "retrieved_count": len(rows),
        "kg_triple_count": len(triples),
        "top_evidence": [compact_sentence(row) for row in rows[:top_k]],
        "top_triples": [compact_triple(row) for row in triples[:top_k]],
    }


def compact_sentence(row):
    item = {
        "title": row.get("title"),
        "sent_id": row.get("sent_id"),
        "text": row.get("text"),
        "score": round_float(row.get("score")),
    }
    if row.get("docid"):
        item["docid"] = row.get("docid")
    if row.get("dense_score") is not None:
        item["dense_score"] = round_float(row.get("dense_score"))
    if row.get("rerank_score") is not None:
        item["rerank_score"] = round_float(row.get("rerank_score"))
    for key in ("step", "paragraph_idx", "original_title", "paragraph_seq", "is_supporting"):
        if row.get(key) is not None:
            item[key] = row.get(key)
    return item


def compact_triple(row):
    return {
        "triple": [row.get("head"), row.get("relation"), row.get("tail")],
        "source": [row.get("title"), row.get("sent_id")],
        "score": round_float(row.get("score")),
        "source_type": row.get("source_type"),
        "mapping_status": row.get("mapping_status"),
    }


def diagnostic_tags(record):
    tags = []
    answer_metrics = record.get("answer_metrics", {})
    retrieval_metrics = record.get("retrieval_title_metrics", {})
    if not str(record.get("prediction", "")).strip():
        tags.append("empty_prediction")
    if float(answer_metrics.get("f1", 0.0)) < 1.0:
        tags.append("answer_mismatch")
    if float(retrieval_metrics.get("recall", 0.0)) < 1.0:
        tags.append("missing_gold_title")
    support_recall = record.get("supporting_fact_recall")
    if isinstance(support_recall, (int, float)) and float(support_recall) < 1.0:
        tags.append("missing_support_fact")
    return tags


def round_float(value, digits=6):
    if isinstance(value, (int, float)):
        return round(float(value), digits)
    return value


def should_answer_subquestions(question, subquestions):
    if not subquestions or len(subquestions) <= 1:
        return False
    q_norm = normalize_for_step_compare(question)
    distinct = {normalize_for_step_compare(subq) for subq in subquestions if str(subq or "").strip()}
    return bool(distinct) and not (len(distinct) == 1 and q_norm in distinct)


def should_add_original_retrieval_step(question, subquestions):
    if not subquestions or len(subquestions) <= 1:
        return False
    q_norm = normalize_for_step_compare(question)
    return all(normalize_for_step_compare(subq) != q_norm for subq in subquestions)


def normalize_for_step_compare(text):
    return " ".join(str(text or "").lower().replace("?", "").split())


def format_retrieved_rows(retrieved):
    return [
        {
            "title": r["title"],
            "sent_id": r["sent_id"],
            "docid": r.get("docid"),
            "text": r["text"],
            "score": r["score"],
            "dense_score": r.get("dense_score"),
            "rerank_score": r.get("rerank_score"),
        }
        for r in retrieved
    ]


def enrich_evidence(evidence, sample):
    if sample.get("dataset") != "musique":
        return evidence
    paragraph_map = sample.get("paragraph_map", {})
    enriched = []
    for row in evidence:
        item = dict(row)
        meta = paragraph_map.get(item["title"])
        if meta:
            item["paragraph_idx"] = meta["idx"]
            item["original_title"] = meta["title"]
            item["paragraph_seq"] = meta.get("seq")
            item["is_supporting"] = meta.get("is_supporting")
        enriched.append(item)
    return enriched


if __name__ == "__main__":
    main()
