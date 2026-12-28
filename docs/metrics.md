# Metric Semantics Reference — superseded

This file has been consolidated into
**[METRIC_DEFINITIONS.md](METRIC_DEFINITIONS.md)**, which is the single source
of truth for every reported metric: formula, denominator rule, edge cases,
implementation pointer, and the call site that wires it.

It is kept as a stable link target. Nothing here is maintained.

| Looking for | Now in `METRIC_DEFINITIONS.md` |
|---|---|
| `benchmark.recall_at_k` | §2.2 Recall@K |
| `benchmark.precision_at_k` | §2.3 Precision@K |
| `benchmark.mrr` | §2.1 Mean Reciprocal Rank |
| `benchmark.ndcg_at_k` | §2.4 NDCG@K |
| `benchmark.contamination_rate` | §2.6 Contamination Rate |
| `benchmark.temporal_accuracy` | §2.7 Temporal Accuracy |
| Aggregation rules | §3.1 Macro-Averaging |
| K propagation | §6a K Propagation |
| Which class actually computes a metric | §6 Implementation Map |

## Version history (retained)

The metric semantics recorded here before consolidation:

| Version | Date | Changes |
|---------|------|---------|
| 2.0 | 2026-07-30 | Precision@K computed independently (standard IR formula). Contamination rate separated. Module weighting active in strategy path. |
| 1.0 | 2026-03-31 | Initial metrics: Recall@K, FPR (contamination), temporal accuracy. |

> Metric *values* measured before 2026-12-16 also predate the normalization and
> leakage fixes, so they are not comparable with current runs. See the protocol
> note on the historical phase tables in the [README](../README.md#existing-multi-phase-tuning-run--locomo-10-conversations-1977-queries-5879-memories).
