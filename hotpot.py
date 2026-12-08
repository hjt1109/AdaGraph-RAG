import json
import os
import re
import string


ENTITY_RE = re.compile(r"(?:[A-Z][\w'’-]+(?:\s+|$)){1,6}")


def load_hotpot(path, max_samples):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)[:max_samples]


def sentence_rows(context):
    rows = []
    for title, sentences in context:
        for sent_id, text in enumerate(sentences):
            rows.append({"title": title, "sent_id": sent_id, "text": text, "doc": f"{title}: {text}"})
    return rows


def safe_title(title):
    return title.replace("/", "_")


def load_offline_triplets(kg_dir, title):
    path = os.path.join(kg_dir, f"{safe_title(title)}.json")
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def extract_entities(text, max_items=20):
    seen = set()
    entities = []
    for match in ENTITY_RE.findall(text or ""):
        ent = match.strip(" ,.;:!?()[]{}\"'")
        if len(ent) < 2:
            continue
        if ent.lower() in {"what", "who", "when", "where", "which", "were", "was", "are", "is"}:
            continue
        key = ent.lower()
        if key not in seen:
            seen.add(key)
            entities.append(ent)
        if len(entities) >= max_items:
            break
    return entities


def lexical_overlap(a, b):
    toks_a = {t.lower() for t in re.findall(r"[A-Za-z0-9]+", a or "")}
    toks_b = {t.lower() for t in re.findall(r"[A-Za-z0-9]+", b or "")}
    return len(toks_a & toks_b) / len(toks_a) if toks_a else 0.0


def ngram_overlap(span, sent, n=3):
    while (len(span) < n) or (len(sent) < n):
        n -= 1
    if n <= 0:
        return 0.0
    span = span.lower()
    sent = sent.lower()
    span_tokens = [token for token in span.split() if token not in string.punctuation]
    span_tokens = "".join(span_tokens)
    sent_tokens = [token for token in sent.split() if token not in string.punctuation]
    sent_tokens = "".join(sent_tokens)
    span_grams = {span_tokens[i : i + n] for i in range(len(span_tokens) - n + 1)}
    sent_grams = {sent_tokens[i : i + n] for i in range(len(sent_tokens) - n + 1)}
    overlap = span_grams.intersection(sent_grams)
    return float((len(overlap) + 0.01) / (len(span_grams) + 0.01))


def tokens(text):
    return [t.lower() for t in re.findall(r"[A-Za-z0-9]+", text or "")]


def normalize_text(text):
    return " ".join(tokens(text))


def context_title_map(context):
    return {title.lower(): title for title, _ in context}


def likely_titles_from_question(question, context):
    q_norm = normalize_text(question)
    q_low = question.lower()
    hits = []
    for title, _ in context:
        title_norm = normalize_text(title)
        title_low = title.lower()
        if title_low in q_low or title_norm in q_norm:
            hits.append(title)
            continue
        title_tokens = [t for t in tokens(title) if len(t) > 2]
        if title_tokens and sum(1 for t in title_tokens if t in q_norm.split()) / len(title_tokens) >= 0.65:
            hits.append(title)
    return hits
