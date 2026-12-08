import json
import math
import re


EXTRACTION_PROMPT = """---Role---
You are a Knowledge Graph Specialist. Extract structured knowledge triples from the input text.

---Goal---
Identify entities and their relationships. Return the result strictly as a valid JSON list.

---Schema---
Each triple must be a JSON object with the following keys:
- "head": The source entity (Subject). Must be a specific noun.
- "relation": The relationship predicate.
- "tail": The target entity (Object). Must be a specific noun.
- "confidence": A float score between 0.0 and 1.0 showing extraction confidence.

---Constraints---
1. Specific entities: do NOT use pronouns, vague words, or placeholders as entities.
2. Atomic facts: break down complex sentences into small facts.
3. Grounded facts only: every triple must be directly supported by the input text.
4. No nulls: if an entity is missing, do NOT include the triple.
5. Output format: output ONLY the JSON list.
6. Extract more than one high-quality triple when the text supports it.

---Example Output---
[
  {{
    "head": "Kiss and Tell",
    "relation": "is",
    "tail": "American comedy film",
    "confidence": 0.95
  }},
  {{
    "head": "Shirley Temple",
    "relation": "portrayed",
    "tail": "Corliss Archer",
    "confidence": 0.95
  }}
]

---Input Text---
{text}
"""


KEYWORDS_EXTRACTION_PROMPT = """---Role---
You are an expert keyword extractor.
Your task is to extract two distinct types of keywords from the user query:

1. "high_level_keywords": Overarching concepts, themes, relations, or intent.
2. "low_level_keywords": Specific entities, proper nouns, names.

---Instructions---
1. Output MUST be a valid JSON object.
2. ALWAYS extract the main subject/noun as a low_level_keyword.

---Real Query---
Query: "{query}"

---Output---
"""


PRONOUNS = {
    "he",
    "she",
    "it",
    "they",
    "them",
    "his",
    "her",
    "its",
    "their",
    "this",
    "that",
    "these",
    "those",
    "who",
    "which",
}

INVALID_VALUES = {"", "none", "null", "unknown", "n/a", "no answer"}


class LLMTripleExtractor:
    def __init__(self, llm=None, max_triples=8, min_confidence=0.25, max_cache_items=20000):
        self.llm = llm
        self.max_triples = max_triples
        self.min_confidence = min_confidence
        self.max_cache_items = max_cache_items
        self.cache = {}

    def extract(self, title, sent_id, sentence, question=None):
        if not self.llm or not sentence or len(sentence.strip()) < 8:
            return []
        key = (title, sent_id, sentence)
        if key in self.cache:
            return self.cache[key]

        text = f"Title: {title}\nSentence: {sentence}"
        if question:
            text = f"Question: {question}\n{text}"
        prompt = EXTRACTION_PROMPT.format(text=text)
        try:
            raw = self.llm.chat(
                "Extract grounded knowledge triples. Return JSON only.",
                prompt,
                max_tokens=500,
            )
        except Exception:
            self._cache_set(key, [])
            return []

        triples = []
        for item in parse_json_list(raw):
            triple = normalize_triple(item)
            if not triple:
                continue
            if not grounded_enough(triple, f"{title} {sentence}"):
                continue
            if triple["confidence"] < self.min_confidence:
                continue
            triples.append(triple)
            if len(triples) >= self.max_triples:
                break
        self._cache_set(key, triples)
        return triples

    def _cache_set(self, key, value):
        if self.max_cache_items and len(self.cache) >= self.max_cache_items:
            try:
                self.cache.pop(next(iter(self.cache)))
            except StopIteration:
                pass
        self.cache[key] = value


def parse_json_list(text):
    cleaned = (text or "").strip()
    cleaned = cleaned.replace("```json", "").replace("```", "").strip()
    if not cleaned:
        return []
    candidates = [cleaned]
    list_match = re.search(r"\[.*\]", cleaned, flags=re.S)
    if list_match:
        candidates.append(list_match.group(0))
    obj_match = re.search(r"\{.*\}", cleaned, flags=re.S)
    if obj_match:
        candidates.append(obj_match.group(0))

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except Exception:
            continue
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            for key in ("triples", "results", "result", "data"):
                if isinstance(data.get(key), list):
                    return data[key]
            return [data]
    return []


def normalize_triple(item):
    if not isinstance(item, dict):
        return None
    head = clean_value(item.get("head") or item.get("subject") or item.get("src") or item.get("source"))
    relation = clean_relation(item.get("relation") or item.get("predicate") or item.get("rel"))
    tail = clean_value(item.get("tail") or item.get("object") or item.get("tgt") or item.get("target"))
    if not head or not relation or not tail:
        return None
    if head.lower() == tail.lower():
        return None
    if is_bad_entity(head) or is_bad_entity(tail):
        return None
    confidence = item.get("confidence", 0.75)
    try:
        confidence = float(confidence)
    except Exception:
        confidence = 0.75
    confidence = min(max(confidence, 0.0), 1.0)
    return {"head": head, "relation": relation, "tail": tail, "confidence": confidence}


def clean_value(value):
    value = str(value or "").strip()
    value = value.strip("<> \n\t*`\"'")
    value = re.sub(r"^(Text:|Sentence:|Title:|Triples?:)", "", value, flags=re.I).strip()
    return value.strip(" .;:,")


def clean_relation(value):
    value = clean_value(value)
    value = re.sub(r"\s+", " ", value)
    return value


def is_bad_entity(value):
    low = value.lower().strip()
    if low in INVALID_VALUES or low in PRONOUNS:
        return True
    if len(value) < 2 or len(value) > 120:
        return True
    if any(token in low for token in ("```", "$$", "triples extracted")):
        return True
    return False


def grounded_enough(triple, text):
    text_low = text.lower()
    head_low = triple["head"].lower()
    tail_low = triple["tail"].lower()
    head_hit = head_low in text_low or any(tok in text_low for tok in content_tokens(head_low))
    tail_hit = tail_low in text_low or any(tok in text_low for tok in content_tokens(tail_low))
    return head_hit and tail_hit


def content_tokens(text):
    return [tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if len(tok) > 3]


def normalized_rerank_score(row):
    if row.get("rerank_norm") is not None:
        return float(row["rerank_norm"])
    raw = row.get("rerank_score")
    if raw is None:
        return 0.0
    raw = float(raw)
    if 0.0 <= raw <= 1.0:
        return raw
    return 1.0 / (1.0 + math.exp(-raw))


def fused_kg_score(row, confidence):
    retrieval_score = float(row.get("score") or 0.0)
    dense_score = float(row.get("dense_score") or retrieval_score)
    rerank_score = normalized_rerank_score(row)
    confidence = float(confidence if confidence is not None else 0.75)
    return 0.40 * retrieval_score + 0.20 * dense_score + 0.25 * rerank_score + 0.15 * confidence
