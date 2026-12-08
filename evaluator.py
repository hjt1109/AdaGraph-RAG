import re
import string
from collections import Counter


def normalize_answer(text):
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def answer_metrics(prediction, gold):
    pred = normalize_answer(prediction)
    target = normalize_answer(gold)
    em = int(pred == target)
    pred_toks = pred.split()
    gold_toks = target.split()
    if not pred_toks or not gold_toks:
        return {"em": em, "precision": 0.0, "recall": 0.0, "f1": float(em)}
    common = Counter(pred_toks) & Counter(gold_toks)
    same = sum(common.values())
    if same == 0:
        return {"em": em, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    precision = same / len(pred_toks)
    recall = same / len(gold_toks)
    return {"em": em, "precision": precision, "recall": recall, "f1": 2 * precision * recall / (precision + recall)}


def answer_metrics_with_aliases(prediction, gold, aliases=None):
    candidates = [gold] + list(aliases or [])
    metrics = [answer_metrics(prediction, item) for item in candidates if item is not None]
    if not metrics:
        return answer_metrics(prediction, gold)
    return max(metrics, key=lambda item: (item["f1"], item["em"], item["recall"]))


def set_metrics(predicted, gold):
    predicted = set(predicted)
    gold = set(gold)
    hit = predicted & gold
    precision = len(hit) / len(predicted) if predicted else 0.0
    recall = len(hit) / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def supporting_fact_metrics(evidence, supporting_facts):
    pred = {(item["title"], item["sent_id"]) for item in evidence}
    gold = {(title, sent_id) for title, sent_id in supporting_facts}
    return set_metrics(pred, gold)


def supporting_fact_recall(evidence, supporting_facts):
    return supporting_fact_metrics(evidence, supporting_facts)["recall"]


def supporting_idx_metrics(evidence, gold_idxs):
    pred = {item.get("paragraph_idx") for item in evidence if item.get("paragraph_idx") is not None}
    gold = set(gold_idxs or [])
    return set_metrics(pred, gold)


def supporting_idx_recall(evidence, gold_idxs):
    return supporting_idx_metrics(evidence, gold_idxs)["recall"]
