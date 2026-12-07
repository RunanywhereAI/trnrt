# Known issues

## Verification status

Checked on one trn2.48xlarge on 24-25 Nov 2026, on release 0.2.0's code plus the serve fixes and `benchmarks/` added
after it. Release 0.3.0 then added the other model families: new modules under `trnrt/models/` and `trnrt/kernels/`, and
a dispatch in `trnrt/models/config.py` and `trnrt/models/loader.py` that GLM-5.3-Flash does not take. They first ran on
Trainium2 on 30 Nov - 1 Dec 2026 ([RESULTS.md](RESULTS.md#the-model-families-on-trainium2)), on the code of pull request
[#63](https://github.com/RunanywhereAI/trnrt/pull/63) before its review fixes, and on that code `tools/graph_equiv.py`
found every graph of GLM-5.3-Flash's three builds equal to 0.2.0's capture
([RESULTS.md](RESULTS.md#glm-53-flash-did-not-move)). The review fixes that followed are in 0.4.0 and have not run on a
device: they change DeepSeek-V4.1-Flash's selection (its graphs move;
[below](#found-in-review-of-the-model-families-not-yet-fixed)) and edit `trnrt/engine/sampler.py` and
`trnrt/models/gqa.py` on the same lines. In 0.4.0 every `pip install` in CI and the image that downloads packages also
reads a hash-locked file, at the same transformers and tokenizers versions (the installs of the local checkout download
nothing). Neither that comparison nor the checks below have been run again on 0.3.0's or 0.4.0's commit:

| Check | Result |
|---|---|
| Graph equivalence (`tools/graph_equiv.py`), ranks 0, 8, 16 and 24 | `balanced` and `throughput` EQUAL against the builds behind 0.2.0's 16-32 user numbers (122 and 110 distinct graphs); `latency` EQUAL against the latency build we serve (269). Controls: without the kernel name map, DIFFER on 36 (`balanced`) and 24 (`throughput`) graph pairs; with one planted constant, DIFFER on 72 |
| Outputs on the device | Greedy output tokens and top-2 logprobs bitwise equal to the served builds' on 72, 144 and 216 requests (`latency`, `balanced`, `throughput`), prompts up to 131,072 tokens, with prefix-cache turns |
| Accuracy (`benchmarks/accuracy/`) | GSM8K strict match 97.50% (`latency`, real acceptance), 97.42% (`balanced`), 97.57% (`throughput`); the needle check 3/3 on each, judged on its answers only (the server exports no host-tier counters, so a restore from the host tier was not observed) |
| Compile from source (`benchmarks/compile.sh`) | 490 graphs, 0 failed, 3 h 55 min; every graph each engine loaded was a hit |
| The benchmark runs | 6 AgentX hours and 15 8K/1K points on 25 Nov 2026, one engine each ([RESULTS.md](RESULTS.md#against-h100-and-h200-inferencex-agentx-and-8k1k)) |
| The README's two-engine serve | End to end on CPU; the device run is pending (the benchmark runs served one engine each) |

The image moved to Neuron SDK 2.34 after those runs (`docker/Dockerfile`: neuronx-cc 2.29, libtorch-neuronx-lite 2.11, nki 0.8,
runtime 2.36). Every measurement in this repository was taken on Neuron SDK 2.32 (neuronx-cc 2.27) and is labelled so; none
has been repeated on 2.34. Qwen3.8-27B stays on the 2.32 image, release 0.4.0's: two of its kernel routes are the
compiler's own nkilib kernels and refuse any compiler version but 2.27.5334.0
(`trnrt/kernels/gqa_decode256.py`, `gqa_prefill256.py`), and the checks above ran on it.

At release 0.1.0, this repository passed these checks against the earlier build of TrnRT that measured the other numbers
in [RESULTS.md](RESULTS.md):

| Check | Result |
|---|---|
| Graph equivalence (`tools/graph_equiv.py`), all 32 ranks, its default batch-12 configuration | EQUAL for all 157 graphs that build compiles |
| Outputs on the device | Byte-identical to that build's on 384 of 384 requests |
| The README's two-engine serve | Passed end to end |

## Qwen3.8-27B: three decode graphs cannot all run in one engine

On one trn2.48xlarge (the `qwen38` build: 8 engines of tensor parallelism 8, bf16; Neuron SDK 2.32: neuronx-cc 2.27,
runtime 2.34), three of Qwen3.8-27B's whole-model decode graphs cannot all
execute in one engine: the 2-row graphs of the 128- and 1,024-page rungs (32,768 and 262,144 tokens) and the 8-row graph
of the 128-page rung. Whichever of the three executes last stalls on its first execution: every rank waits for its
collectives ("missing collectives status", no MODEL_STOP within 31 s, Sequencer BAD_OPCODE) and the engine exits. Loading
the graphs is not enough, they must execute; in any order, any two of them run clean, and every other combination tried
ran clean (the 8-row graphs of the 512- and 1,024-page rungs, the 1-row graphs, the 4-row graphs). Turning off the
head_dim-256 attention's early exit (`trnrt/kernels/gqa_decode256.py`) does not change it.

So the `qwen38` build serves decode buckets 1 and 2 only, with at most 2 requests running per engine (`--max-running`):
16 in flight on a box of 8 engines, the rest waiting. Each engine's warmup executes every graph it serves once, which is
where a stall would show; the build's warmups and long-context checks ran clean.

## Found in review of the model families, not yet fixed

Most of these sit in code that is compiled into device graphs. Each fix waits until it can be shown, on a device host,
to move no other graph, and the DeepSeek-V4.1-Flash one until it is checked on the device.

- **DeepSeek-V4.1-Flash's indexer selection assumes normal floats.** In the sort-free selection
  (`trnrt/models/dsv41_select.py`) a k-th largest score between 0 and the smallest normal fp32 can leave its search a
  few floats wide after its 48 rounds. Indexer scores are sums of products through a ReLU, at normal magnitudes or
  exactly 0. (Its NaN scores are now read at `topk_floor` first, as the top-k form reads them, and its interval split
  keeps a collapsed interval's end, as `trnrt/models/topk.py`'s does; those changes to the `dsv41` build's graphs are
  not yet checked on a device.)
- **Prompt logprobs (`SamplingParams.prompt_logprobs`) are for the engine API only**; the HTTP API refuses the field,
  and the engine refuses them for DeepSeek-V4.1-Flash, whose fp32 vocabulary shards `trnrt/models/plp.py` does not read.
  Their prefill graphs are neither warmed nor captured: the first scored request compiles them, so a scoring run that
  requires cache hits fails on it. The longest-prefix-match order counts cached pages such a request cannot reuse. On a
  model without a vocabulary-parallel head, or at tensor parallelism 1, the target's rank is counted by
  `sampler.score_rows`, a form not yet compiled on a device. The vocabulary-parallel scorer's last top-k reads raw
  values: a NaN row there (none has been seen) could return an id past its row, which the sampler's own top-k guards
  against.
- **The vocabulary-parallel sampler (`TRNRT_VP_SAMPLER`)** asks each shard for its sampling candidates
  (`EngineConfig.sampling_candidates`, 64), so it needs that many vocabulary rows a rank (every family's build has
  thousands). Between exactly tied top logits it can pick another of them than the full-vocabulary sampler does; both
  pick a maximum.
- **`tools/check_mixed.py --compare-plp` files a position under a page rung by its context plus one**, so at a rung's
  last position it names the next rung, and it counts the first output token, which both runs take from the prefill, as
  a comparison. The pooled statistic and its bars are defined with both.
- **GLM-5.3's router with more than one expert group.** A padded row's group score overflows to -inf before the group
  top-k. The index is clamped, so nothing reads out of range, and GLM-5.3 has one group, so its build never takes this
  step.

## Prompt processing: a small share of sparse-attention selections are inexact

In the sparse-attention (DSA) layers each prompt token selects 512 blocks of its earlier context to attend to. The
context is split across the eight ranks of a context-parallel group, so the selection merges each rank's shortlist (its
top 120 blocks, `CP_LOCAL_K` in `trnrt/models/mla.py`) and then checks a certificate: that the merge provably holds the
true top set. Rows that fail it, up to 128 per chunk and row group (`CP_LOCAL_F`), are selected again exactly. Rows
past that keep the merged shortlist: it always contains the true top 120 blocks, but up to 392 of the 512 may differ
from the exact selection.

- **How often.** In a run with real coding agents, none of 13 million selections failed the certificate. On AgentX's
  synthetic prompt content (the runs at 4, 8 and 16 agents), 2.8% of selections failed it and 1.2% kept the merged
  shortlist; in the batch-size runs, 2.8%, 2.9% and 2.5% failed and 1.2%, 1.3% and 1.1% kept it at batch sizes 4, 8
  and 12.
- **Effect on outputs.** AgentX prompts of 48K, 180K and 420K tokens were run through the engine twice: with this
  selection, and with every failed selection redone exactly. Scored on the same text, the merged shortlist moved the
  model's next-token log-probabilities by 0.012 to 0.021 nats on average, and changed the most likely next token at 3
  of 448 positions. Generating 64 tokens greedily, 2 of 6 prompts took a different continuation, from the 6th and 18th
  token on; a greedy continuation can diverge from a single near-tie.
- **Effect on the published times.** The benchmark results in [RESULTS.md](RESULTS.md) ran with this selection. On the
  1.2% of selections that kept the merged shortlist, an exact re-selection would have added an estimated 0.4 to 0.7%
  to total prompt-processing time, and up to 29 to 50% on the worst-affected prompt chunks. Per-request impact was not
  measured, so on requests built from such chunks the first-token and end-to-end times may be optimistic.
- **Watching it.** Each engine counts these rows on rank 0's row group, warmup included: `/metrics` reports
  `trnrt:dsa_local_k_rows_total`, `trnrt:dsa_local_k_failed_rows_total` (rows that failed the certificate) and
  `trnrt:dsa_local_k_inexact_rows_total` (rows past the limit, which kept the merged shortlist), and the engine logs
  the same counts when it closes (stderr), EXACT only if no row went past the limit: at INFO when EXACT, at WARNING
  when NOT EXACT, so `TRNRT_LOG_LEVEL=WARNING` still shows an inexact run.

## Batch 12 beyond 32 agents: the host-side prompt cache fills

Past its peak load, batch size 12 runs into the host-side tier of the prompt cache. In a run at 48 agents, one
instance's host tier was full before the measured hour began (7,339 of 7,340 pages) and had dropped 93,548 pages, so
more of each prompt was processed again: the share read from cache fell from 95% to 88%, and throughput from 3,720 to
2,642 tokens per second per chip. That run was cut at 44 of its 60 minutes, so it is not a valid AgentX submission and
is not in the results. Past that point, cache capacity, not the batch size, sets the limit. The host tier's size is
`--host-cache-gb` (4 GiB per rank by default); a larger tier has not been measured.

## `tests/test_dsa_long.py::test_cp_engine_matches_replicated`: logprobs outside 1e-4

On the CPU test model, context parallelism at tp 2 and 4 is compared with the replicated long path at tp 1. Every greedy
token agrees. The logprobs differ by up to 2.2e-3 at tp 2 and 1.3e-3 at tp 4, against the test's absolute tolerance of
1e-4, on x86 CPUs.

What is known:

- The failure is not new: an earlier version of this code fails the same tests with the same values.
- The difference is spread over nearly every logprob (9 of a request's 10), not concentrated in one token.
- It does not move with the CPU math library's threading or its reproducible mode: 2.17e-3 to 2.19e-3 at tp 2.
- The comparison runs with the FP8 KV cache, which context parallelism requires. Under FP8, a change in summation order
  that moves a cached value across a rounding boundary changes it by a whole FP8 step. The replicated path alone, with only
  its prefill chunk size changed (16 tokens to 12), already moves logprobs by up to 5.7e-4, above the 1e-4 tolerance.

Not shown: that context parallelism adds nothing beyond that ordering noise. Its difference is about 4 times the
chunk-size floor, so the tolerance is not loosened. The test is marked as an expected failure, strict: if a change makes it
pass, the suite fails until this entry and the mark are revisited.

This CPU test does not measure served accuracy. The served engine's accuracy was checked on the device, against a
high-precision reference, with the build the published numbers were measured on. On the device, this repository's
outputs were byte-identical to that build's on 384 of 384 requests ([Verification status](#verification-status)).
