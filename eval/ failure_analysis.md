# Failure Analysis (V2)

- **Retrieval Miss on `__init__` (`1` matching chunk in `nodes.pkl`):** Even though the indexed notes contain `__init__`/`class `, `hybrid_rerank` surfaced variable-naming and built-in function chunks in the UI test, causing the grounded prompt to abstain[span_2](start_span)[span_2](end_span)[span_3](start_span)[span_3](end_span)[span_4](start_span)[span_4](end_span).
- **Latency Observation (`141.70s`):** Recorded in Streamlit with `hybrid_rerank` + `llama3.2` (likely cold-start/CPU generation + cross-encoder scoring); compare against `bm25` and `hybrid`[span_5](start_span)[span_5](end_span)[span_6](start_span)[span_6](end_span)[span_7](start_span)[span_7](end_span)[span_8](start_span)[span_8](end_span).
