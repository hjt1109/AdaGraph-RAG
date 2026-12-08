import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer


class LocalModels:
    def __init__(self, embed_model_path, reranker_model_path, use_reranker=True, device=None):
        self.embedder = SentenceTransformer(embed_model_path, device=device)
        self.reranker = CrossEncoder(reranker_model_path, device=device) if use_reranker else None

    def encode(self, texts):
        if not texts:
            return np.zeros((0, 1))
        return self.embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def similarity(self, query, docs):
        if not docs:
            return []
        q_emb = self.encode([query])
        d_emb = self.encode(docs)
        return (q_emb @ d_emb.T).flatten().tolist()

    def rerank(self, query, docs):
        if not docs:
            return []
        if self.reranker is None:
            return self.similarity(query, docs)
        pairs = [[query, doc] for doc in docs]
        return self.reranker.predict(pairs).tolist()
