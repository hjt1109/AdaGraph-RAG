import glob
import json


DATASET_DEFAULTS = {
    "hotpotqa": {
        "data_path": "data/hotpotqa.json",
        "kg_dir": "kgs",
    },
    "trivia_qa": {
        "data_path": "data/triviaqa.json",
        "kg_dir": "kgs",
    },
    "musique": {
        "data_path": "data/musique.jsonl",
        "kg_dir": "kgs",
    },
    "2wikimultihopqa": {
        "data_path": None,
        "data_glob": "data/2Wiki*dev.json",
        "kg_dir": "kgs",
    },
}


def resolve_dataset_paths(dataset, data_path=None, kg_dir=None):
    defaults = DATASET_DEFAULTS[dataset]
    resolved_data_path = data_path or defaults.get("data_path")
    if not resolved_data_path and defaults.get("data_glob"):
        matches = sorted(glob.glob(defaults["data_glob"]))
        if not matches:
            raise FileNotFoundError(f"No dataset file matched {defaults['data_glob']}")
        resolved_data_path = matches[0]
    return resolved_data_path, kg_dir or defaults["kg_dir"]


def load_dataset(dataset, path, max_samples=None):
    if dataset in {"hotpotqa", "trivia_qa", "2wikimultihopqa"}:
        rows = load_json(path)
        samples = [normalize_hotpot_like(item, dataset) for item in rows]
    elif dataset == "musique":
        samples = [normalize_musique(item) for item in load_jsonl(path)]
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    if max_samples is not None:
        return samples[:max_samples]
    return samples


def normalize_hotpot_like(item, dataset):
    sample = dict(item)
    sample["dataset"] = dataset
    sample["_id"] = sample.get("_id") or sample.get("id") or sample.get("question_id")
    sample["answer_aliases"] = sample.get("answer_aliases") or []
    sample["supporting_facts"] = [[title, int(sent_id)] for title, sent_id in sample.get("supporting_facts", [])]
    return sample


def normalize_musique(item):
    sample_id = item["id"]
    context = []
    supporting_facts = []
    paragraph_map = {}

    for paragraph in item.get("paragraphs", []):
        idx = int(paragraph["idx"])
        title = paragraph.get("title") or f"paragraph_{idx}"
        internal_title = musique_internal_title(title, idx)
        text = paragraph.get("paragraph_text", "")
        context.append([internal_title, [text]])
        paragraph_map[internal_title] = {
            "idx": idx,
            "title": title,
            "seq": paragraph.get("seq"),
            "is_supporting": bool(paragraph.get("is_supporting", False)),
        }
        if paragraph.get("is_supporting", False):
            supporting_facts.append([internal_title, 0])

    return {
        "dataset": "musique",
        "_id": sample_id,
        "id": sample_id,
        "question": item["question"],
        "answer": item.get("answer", ""),
        "answer_aliases": item.get("answer_aliases") or [],
        "answerable": item.get("answerable"),
        "question_decomposition": item.get("question_decomposition"),
        "context": context,
        "supporting_facts": supporting_facts,
        "paragraph_map": paragraph_map,
        "gold_support_idxs": [meta["idx"] for meta in paragraph_map.values() if meta["is_supporting"]],
    }


def musique_internal_title(title, idx):
    return f"{title}##pid={idx}"


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows
