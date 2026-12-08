# AdaGraph-RAG

**AdaGraph-RAG: Adaptive Graph-Guided Retrieval-Augmented Generation for Multi-Hop Question Answering**

AdaGraph-RAG combines sequential subquestion retrieval with a query-specific knowledge graph for multi-hop question answering. Retrieved source evidence is used to update entities and relations, support intermediate reasoning, and construct the context for final answer generation.

The pipeline consists of question decomposition, embedding-based retrieval and cross-encoder reranking, incremental local graph construction, intermediate-answer propagation, and evidence-grounded answer generation.

This repository contains the original method implementation and its data-loading and evaluation utilities, plus [curated aggregate rebuttal results](rebuttal_results/README.md). Datasets, model weights, raw experiment outputs, baseline runners, and shell scripts are not included. Supply your own dataset and model/service configuration. Optional local triple files can be supplied through the KG directory.

Implementation note: this original snapshot supports dataset-provided MuSiQue decompositions when present; it should not be interpreted as an autonomous-planning-only release or a guarantee of reproduction of every paper result.
