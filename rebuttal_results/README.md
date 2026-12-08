# Paired 60-query rebuttal diagnostics

Results associated with **AdaGraph-RAG: Adaptive Graph-Guided Retrieval-Augmented Generation for Multi-Hop Question Answering**.

These are completed diagnostic runs on the same 60 examples per dataset, not full-dataset evaluations. The subsequent 77/200-query development experiments are excluded. Aggregate exports retain source precision; displayed scores below are percentages. Source filenames and SHA-256 hashes are in [provenance.json](provenance.json). Raw datasets, answers, evidence, prompts, credentials and request logs are not published.

## 1. Online KG and selection ablations

[CSV](ablations/metrics.csv) | [JSON](ablations/metrics.json)

| Variant | MuSiQue Answer F1 | 2Wiki Answer F1 |
|---|---:|---:|
| Historical Full | 50.78 | 45.72 |
| Whole_NoKG | 45.62 | 42.87 |
| Graph_score_free (g=b=0) | 50.78 | 45.72 |
| Without_g | 50.78 | 45.72 |
| Without_b | 50.78 | 45.72 |
| Without_MMR | 53.86 | 45.72 |
| Score_order | 49.81 | 47.44 |

**MuSiQue historical Full and these paired ablations use dataset-provided question decompositions. They are not autonomous-planning results.** Whole_NoKG retains the same plan but removes the online graph, potentially changing intermediate reasoning and downstream retrieval. Graph_score_free removes only the final g/b scoring terms, retaining graph-conditioned upstream processing; it is not a completely graph-free pipeline. The exports include paired confidence intervals and evidence-set/order change counts. The pilot does not establish consistent benefits for MMR, ordering, or g/b.

## 2. Original evidence versus extracted triples

[CSV](representation/metrics.csv) | [JSON](representation/metrics.json) | [Paired intervals](representation/paired_comparisons.json)

| Dataset | Sentences_only F1 | Triples_selected_sources F1 | Difference (pp) | 95% paired CI (pp) |
|---|---:|---:|---:|---:|
| MuSiQue | 38.57 | 31.84 | +6.72 | [-6.57, 20.07] |
| 2Wiki | 44.74 | 33.70 | +11.04 | [-0.00033, 22.44] |

Both arms omit auxiliary summaries and intermediate-answer context and use the same source-evidence universe. They are not a token-budget-matched comparison, nor reproductions of RAS or StepChain GraphRAG. Both intervals include zero. These results alone do not establish reduced hallucination or extraction-error causality. MuSiQue uses the historical annotation-assisted upstream plan in this control.

## 3. Autonomous planning and adapted iterative baselines

[CSV](baselines/autonomous_metrics.csv) | [JSON](baselines/autonomous_metrics.json)

| Method | MuSiQue Answer F1 | 2Wiki Answer F1 |
|---|---:|---:|
| Full_autonomous | 41.99 | 45.72 |
| IRCoT_Llama_adapted | 38.38 | 50.96 |
| KG2RAG_Sequential_MMR_adapted | 38.94 | 47.40 |

Use **41.99%, not the annotation-assisted 50.78%**, for the MuSiQue autonomous-baseline comparison. The historical full-set 50.26% is not a result on these 60 examples and is not an autonomous-planning reference score.

The supplement uses llama3:8b (Q4_0), temperature 0, seed 0, context window 8192, and a final output cap of 50 tokens. Comparisons share the final few-shot QA template, summary function and intermediate-context wrapper; realized content and lengths differ. IRCoT and offline KG2RAG are common-backend adaptations to provided document pools and dense retrieval/BGE reranking, not exact original-paper reproductions. IRCoT allows at most four rounds. Offline KG2RAG uses an existing index, sequential retrieval and MMR.

K=10 is a maximum original-evidence-unit count, **not equal token budgets or necessarily ten selected units**. MuSiQue units and support metrics are paragraph-level, not sentence-level SF. Full candidate limits are L=16 for MuSiQue and L=12 for 2Wiki. MuSiQue retrieval units should not be interpreted as sentence-equivalent to 2Wiki.

## 4. Online usage and separately disclosed offline costs

[Online usage CSV](costs/online_llm_usage.csv) | [Online usage JSON](costs/online_llm_usage.json) | [Historical offline accounting](costs/historical_kg2rag.json)

The online file reports per-query mean executed/shared/logical calls, input/output tokens, cumulative LLM request seconds and model-load seconds. Shared upstream computation is allocated to each logical pipeline; summing all arms would double-count shared work. **Request time excludes retrieval/reranking and is not end-to-end latency.** Autonomous usage must not be attached to annotation-assisted Full scores.

| Historical 2Wiki KG2RAG component | Total seconds | Amortized seconds/query |
|---|---:|---:|
| Offline KG construction | 216957 (60h15m57s) | 17.251670 |
| Online prediction loop | 31889 | 2.535703 |
| Combined | 248846 | 19.787373 |

The denominator is 12,576 evaluated queries. This historical run is disclosed separately, not added to the supplemental 60-query KG2RAG+seq+MMR timings or used as a controlled speed comparison. Loop durations exclude model loading/setup; amortization depends on index reuse and query count. Offline call/token telemetry and MuSiQue offline construction time are unavailable (null), not zero. No offline call count is inferred from document counts.

## Interpretation and reproducibility limits

These exports provide the final aggregate metrics underlying the rebuttal, including unfavorable outcomes and uncertainty. Confidence intervals are paired percentile bootstrap intervals with 10,000 replicates and no multiple-comparison adjustment. The repository's original method snapshot does not include every supplemental runner; publishing these aggregates is not a claim of complete reproduction from this checkout alone. Only the specified aggregate files are added; no baseline implementation or raw dataset is included.
