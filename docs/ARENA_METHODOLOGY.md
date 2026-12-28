# MemTuner Arena Methodology

This document describes the current Arena protocol and the evidence required
before results are presented as publication-ready. The protocol is not a claim
that the outstanding publication gates have passed.

## Comparison protocol

- Run each system with the same dataset, holdout, natural-span horizon, seed,
  and judge configuration. Use the dataset's supported full-history profile;
  do not substitute an Oracle profile for a reported LongMemEval comparison.
- Use a pinned local judge and record its model, endpoint/runtime, prompt,
  generator model, configuration, code revision, and exact command.
- Report judged answer accuracy as the cross-system metric. Gold-ID retrieval
  metrics for external systems are at most provenance-mapped lower bounds.
- Keep the held-out queries separate from tuning. Report sample counts,
  failures/exclusions, query/corpus overlap, latency distribution, and seed
  variability; do not treat repeated identical runs as evidence of seed
  variability or confidence intervals.
- Use locally licensed datasets only after checking each dataset's terms and
  provenance. Do not redistribute data unless its license permits it.

The Arena runner's defaults and current acceptance gates are maintained in
[`ARENA_PLAN.md`](ARENA_PLAN.md). A protocol change after a reported run requires
re-running any affected comparison.

## Optional per-query audit traces

`scripts/arena_runner.py --query-audit` opts in to local JSONL traces, written
under the run output directory as `query_audit_<cell-run-id>.jsonl`. The option
is off by default. Each row contains a schema version, run/cell/scenario
identifiers, query index and task ID, dataset day, retrieval latency, judge
method and scores, raw judge response, and the full generated answer when
available. Raw query text, gold answers, and retrieved context are excluded.

The answer and raw judge response are still content that may be sensitive or
may echo input. Keep traces access-controlled and local, apply the dataset's
handling rules, and do not publish the files without a separate review. The
ordinary metric/report serialization excludes the trace records.

## Limitations and remaining publication evidence

- A single judge can be biased or inconsistent. Compare a second judge on the
  agreed sample and have a maintainer review the required judged answers.
- A small number of seeds or queries is preliminary evidence, not a stable
  estimate. Report sample sizes and uncertainty appropriate to the protocol.
- Retrieval overlap, corpus construction, judge/generator choice, and system
  defaults can affect rankings. A result applies only to the documented data,
  configuration, hardware, and protocol.
- The previously recorded Stage B runs are preliminary: LoCoMo had partial
  judge coverage, the LongMemEval run used the Oracle profile, and the repeated
  seed-labeled native runs do not establish seed variability. These results
  need corrected full-history runs with traces before stronger claims.
- MemoryAgentBench is a candidate complementary benchmark for future work, not
  a measured MemTuner result. It needs an adapter, constituent-data provenance
  and license review, and validation that its tasks fit the memory-retrieval
  question before inclusion.

Publication readiness remains blocked on the checks and decisions in
[`ARENA_PLAN.md`](ARENA_PLAN.md), including full-history runs, judge comparison,
human review, and the required seed/sample evidence.
