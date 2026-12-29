# Decay Configuration Guide

Decay settings change how memory age affects retrieval. A good value depends on the age distribution and relevance of memories in the target dataset; there is no universally correct decay rate. The numeric recall claims and hard-coded dataset profile in older versions of this guide are intentionally removed because they were not tied to a current, reproducible protocol.

## Exponential decay

For exponential decay, the age factor is

$$w(t) = e^{-\lambda t}$$

where $t$ is age in simulated days and $\lambda \ge 0$ is the decay rate. The half-life is

$$t_{1/2} = \frac{\ln 2}{\lambda}$$

For example, these are the raw exponential factors (before retrieval score, memory importance, floors, or pruning are considered):

| $\lambda$ | Half-life | Factor at 90 days |
|---:|---:|---:|
| 0 | No decay | 1.000 |
| 0.001 | 693 days | 0.914 |
| 0.005 | 139 days | 0.638 |
| 0.01 | 69 days | 0.407 |
| 0.02 | 35 days | 0.165 |
| 0.05 | 14 days | 0.011 |

These values are mathematical examples, not measured MemTuner performance results. A factor is not the same as recall: the observed metric also depends on the dataset, retrieval strategy, ranking, memory type, and evaluation scope.

## Other policies and interactions

The study matrix includes exponential, logarithmic, linear, and tiered policies. Some configurations also apply an archival floor or a protected working-memory window. The effective score behavior is therefore not always the raw exponential formula above. See [`benchmark/memory/long_term/base_store.py`](../benchmark/memory/long_term/base_store.py) and [`benchmark/workload/study_matrix.py`](../benchmark/workload/study_matrix.py) for the implementation and study definitions.

Decay and pruning are separate mechanisms: decay adjusts score, while pruning can remove memories below configured thresholds. Review both settings and the effective result rows when interpreting a study.

## Evaluate a decay choice

Use Phase 4 to compare the configured decay policies and rates on the selected dataset. A smoke run can select only that phase; for a final comparison, include the phases needed to establish a strategy/configuration winner and retain the holdout protocol.

```powershell
python scripts/study_runner.py --gold-dataset data/input/locomo10.json --mode custom --phases 4
```

Run `python scripts/study_runner.py --help` for current options. The phase uses the study's configured sweep; the CLI does not provide a general-purpose `--lambda-min/--lambda-max` override.

When reviewing results:

1. Compare decay against a no-decay baseline in the same dataset and query scope.
2. Inspect results by memory type and retrieval strategy, not only an aggregate winner.
3. Check failures, scored query counts, holdout metadata, and the evaluation horizon.
4. Repeat with multiple seeds when a stability estimate is required; keep all protocol settings fixed.
5. Validate any selected setting on an untouched, production-like holdout before using it operationally.

See the [evaluation protocol](EVALUATION_PROTOCOL.md) for comparability requirements and the [runbook](RUNBOOK.md) for setup and full-study execution.
