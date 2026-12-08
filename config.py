from dataclasses import dataclass
import os


@dataclass
class Config:
    dataset: str = "hotpotqa"
    data_path: str = "data/hotpotqa.json"
    kg_dir: str = "kgs"
    embed_model_path: str = "mixedbread-ai/mxbai-embed-large-v1"
    reranker_model_path: str = "BAAI/bge-reranker-large"
    device: str = None
    base_url: str = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")
    api_key: str = os.environ.get("LLM_API_KEY", "")
    model: str = "llama3:8b"
    max_samples: int = 7405
    max_subquestions: int = 3
    retrieve_top_k: int = 10
    rerank_top_k: int = 5
    graph_context_top_k: int = 5
    final_base_context_top_k: int = 5
    max_kg_extract_rows_per_step: int = 3
    include_original_retrieval_step: bool = True
    entity_filter_mode: str = "strict"
    final_context_mode: str = "documents_only"
    ngram_threshold: float = 0.9
    entity_sim_threshold: float = 0.9
    output_dir: str = "outputs"
    request_timeout: int = 180
    temperature: float = 0.1
