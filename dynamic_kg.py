from collections import defaultdict

import networkx as nx


class DynamicKnowledgeGraph:
    def __init__(self):
        self.graph = nx.MultiDiGraph()
        self.evidence = {}
        self.step_triples = defaultdict(list)
        self.doc_to_index = {}
        self.triple_provenance = []
        self.entity_mapping_records = []

    def add_sentence(self, title, sent_id, text, step, score, dense_score=None, rerank_score=None, docid=None):
        docid = docid or make_docid(title, sent_id)
        sid = sentence_id(title, sent_id)
        self.doc_to_index[docid] = {
            "title": title,
            "sent_id": sent_id,
            "text": text,
            "node_id": sid,
        }
        self.graph.add_node(
            sid,
            kind="sentence",
            title=title,
            sent_id=sent_id,
            docid=docid,
            text=text,
            step=step,
            score=score,
            dense_score=dense_score,
            rerank_score=rerank_score,
        )
        self.evidence[(title, sent_id)] = {
            "title": title,
            "sent_id": sent_id,
            "docid": docid,
            "text": text,
            "step": step,
            "score": score,
            "dense_score": dense_score,
            "rerank_score": rerank_score,
        }
        doc = f"doc::{title}"
        self.graph.add_node(doc, kind="document", title=title)
        self.graph.add_edge(doc, sid, relation="contains", weight=score, step=step)
        return sid

    def add_entity(self, name):
        if not name:
            return None
        eid = entity_id(name)
        self.graph.add_node(eid, kind="entity", name=name)
        return eid

    def add_mention(self, entity, title, sent_id, step, score):
        eid = self.add_entity(entity)
        sid = sentence_id(title, sent_id)
        if eid and self.graph.has_node(sid):
            self.graph.add_edge(eid, sid, relation="mentioned_in", weight=score, step=step)
            self.graph.add_edge(sid, eid, relation="mentions", weight=score, step=step)

    def add_triplet(
        self,
        head,
        relation,
        tail,
        title,
        sent_id,
        step,
        score,
        confidence=None,
        retrieval_score=None,
        dense_score=None,
        rerank_score=None,
        source_type="llm",
        docid=None,
        provenance=None,
        entity_mapping=None,
        mapping_status=None,
        kg_query_similarity=None,
    ):
        h = self.add_entity(head)
        t = self.add_entity(tail)
        if not h or not t or h == t:
            return
        sid = sentence_id(title, sent_id)
        docid = docid or make_docid(title, sent_id)
        self.graph.add_edge(
            h,
            t,
            relation=relation,
            weight=max(score, 0.1),
            source=sid,
            docid=docid,
            step=step,
            confidence=confidence,
            retrieval_score=retrieval_score,
            dense_score=dense_score,
            rerank_score=rerank_score,
            source_type=source_type,
            mapping_status=mapping_status,
            kg_query_similarity=kg_query_similarity,
        )
        if self.graph.has_node(sid):
            self.graph.add_edge(h, sid, relation="supported_by", weight=score, step=step)
            self.graph.add_edge(t, sid, relation="supported_by", weight=score, step=step)
        triple_record = {
            "head": head,
            "relation": relation,
            "tail": tail,
            "title": title,
            "sent_id": sent_id,
            "docid": docid,
            "score": score,
            "confidence": confidence,
            "retrieval_score": retrieval_score,
            "dense_score": dense_score,
            "rerank_score": rerank_score,
            "source_type": source_type,
            "mapping_status": mapping_status,
            "entity_mapping": entity_mapping or {},
            "kg_query_similarity": kg_query_similarity,
        }
        self.step_triples[step].append(triple_record)
        self.triple_provenance.append(
            {
                "step": step,
                "triple": [head, relation, tail],
                "title": title,
                "sent_id": sent_id,
                "docid": docid,
                "source_type": source_type,
                "provenance": provenance or {},
            }
        )
        if entity_mapping:
            self.entity_mapping_records.append(
                {
                    "step": step,
                    "triple": [head, relation, tail],
                    "title": title,
                    "sent_id": sent_id,
                    "docid": docid,
                    "mapping_status": mapping_status,
                    "entity_mapping": entity_mapping,
                }
            )

    def triples_for_step(self, step, top_k=12):
        triples = sorted(self.step_triples.get(step, []), key=lambda item: item["score"], reverse=True)
        return triples[:top_k]

    def all_triples(self, top_k=30):
        triples = []
        for items in self.step_triples.values():
            triples.extend(items)
        triples.sort(key=lambda item: item["score"], reverse=True)
        return triples[:top_k]

    def reasoning_chain(self):
        chain = []
        for step in sorted(self.step_triples):
            for triple in self.triples_for_step(step, top_k=5):
                chain.append(
                    {
                        "step": step,
                        "triple": [triple["head"], triple["relation"], triple["tail"]],
                        "source": [triple["title"], triple["sent_id"]],
                        "docid": triple.get("docid"),
                        "score": triple["score"],
                        "confidence": triple.get("confidence"),
                        "source_type": triple.get("source_type"),
                        "mapping_status": triple.get("mapping_status"),
                    }
                )
        return chain

    def selected_evidence(self, max_items=8):
        rows = sorted(self.evidence.values(), key=lambda item: item["score"], reverse=True)
        return rows[:max_items]

    def selected_evidence_covering_titles(self, titles, max_items=8):
        rows = sorted(self.evidence.values(), key=lambda item: item["score"], reverse=True)
        selected = []
        seen = set()
        for title in titles:
            for row in rows:
                key = (row["title"], row["sent_id"])
                if row["title"] == title and key not in seen:
                    selected.append(row)
                    seen.add(key)
                    break
        for row in rows:
            key = (row["title"], row["sent_id"])
            if key not in seen:
                selected.append(row)
                seen.add(key)
            if len(selected) >= max_items:
                break
        return selected[:max_items]

    def stats(self):
        counts = defaultdict(int)
        for _, data in self.graph.nodes(data=True):
            counts[data.get("kind", "unknown")] += 1
        mapping_counts = defaultdict(int)
        for record in self.entity_mapping_records:
            mapping_counts[record.get("mapping_status") or "unknown"] += 1
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "node_types": dict(counts),
            "doc_count": len(self.doc_to_index),
            "triple_count": sum(len(items) for items in self.step_triples.values()),
            "entity_mapping_counts": dict(mapping_counts),
        }


def entity_id(name):
    return f"ent::{name}"


def sentence_id(title, sent_id):
    return f"sent::{title}::{sent_id}"


def make_docid(title, sent_id):
    return f"{title}##{sent_id}"
