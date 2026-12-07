# Results

GLM-5.3-Flash on one AWS trn2.48xlarge. Except where a section says otherwise, these numbers were measured with an
earlier build of TrnRT, at release 0.1.0's batch presets, which this release's builds replace
([CONFIGURATION.md](CONFIGURATION.md#earlier-preset-names)). At release 0.1.0, the graph-equivalence check
(`tools/graph_equiv.py`) held this repository to compiling the same graphs as that build. It read EQUAL on all 32 ranks,
for all 157 graphs that build compiles in its default batch-12 configuration. Its positive control (one constant changed
in one prefill kernel) read DIFFER on exactly the graphs that kernel builds. On the device, this repository's outputs were
byte-identical to that build's on 384 of 384 requests, and the README's two-engine serve passed end to end. The
[comparison with H100 and H200](#against-h100-and-h200-inferencex-agentx-and-8k1k) is a run of this repository's code
on 25 Nov 2026 (0.2.0 with the serve fixes, before 0.3.0's model families); its checks are in
[KNOWN_ISSUES.md](KNOWN_ISSUES.md#verification-status).

## Serving layout

| Setting | Value |
|---|---|
| Engines per box | 2, each tensor-parallel over 32 logical NeuronCores (8 Trainium2 chips), LNC = 2, behind a session-affine router |
| Decode batch | at most 4, 8 or 12 requests per engine, as each table states; 12 is the default configuration |
| Prefill | chunks of 512 / 1,024 / 2,048 / 4,096 tokens |
| Prefix cache | on; KV cache in FP8, pages of 256 tokens; a host-memory tier of 4 GiB per rank |
| Context | 1,048,576 tokens |
| Weights | FP8, as released |

## AgentX

We measured the box with SemiAnalysis's AgentX benchmark (agentx-harness), which replays the request patterns of real
Claude Code sessions: long, growing prompts with heavy prefix reuse and subagent fan-out. The standard scenario and
public trace set ran unmodified apart from the endpoint's details, at a 1M-token context, one hour per concurrency
point. A point counts only if the harness marks it a valid submission.

### Batch size

Each serving instance decodes at most a fixed number of requests at once: its batch size. Requests beyond it wait for
a slot. We ran AgentX at batch sizes of 4, 8 and 12 per serving instance, and show each at its peak load, the most
agents it serves before throughput stops rising. A batch size counts as saturated when, on each instance, it runs at
least 95% full on average with requests queued at least 90% of the time. If it isn't, we add agents (48, then 64) until
requests a minute rise by less than 5% between steps. Each row below is one batch size at its peak load, 32 concurrent
agents.

| Batch size | Requests / min | Tokens/s per chip (per box) | Peak TPM (per box) | Decode tokens/s per user (p50 / p90) | First token, cold (p50 / p90) | First token, cached (p50 / p90) | $ per M tokens, capacity block, $35.76/h | $ per M tokens, spot, $8.60/h (us-east-2, 3 Nov 2026) |
|---|---|---|---|---|---|---|---|---|
| 4 | 19.3 | 2,454 (39,266) | 2.36M | 46.6 / 34.7 | 82.37 s / 154.81 s | 76.73 s / 141.47 s | $0.253 | $0.061 |
| 8 | 25.2 | 3,147 (50,360) | 3.02M | 29.4 / 20.0 | 31.28 s / 96.69 s | 28.82 s / 77.29 s | $0.197 | $0.047 |
| 12 | 28.9 | 3,720 (59,516) | 3.57M | 22.3 / 14.5 | 15.18 s / 50.27 s | 6.53 s / 37.35 s | $0.167 | $0.040 |

*First token, cold: requests with less than 50% of their prompt read from the prompt cache (74, 91 and 108 requests at
batch sizes 4, 8 and 12, respectively); cached: the rest. Decode tokens/s per user: each request's output tokens after
the first, divided by its time after the first token; p50 is the median request, and p90 the speed that 90% of
requests reach or beat. Spot prices vary by region and hour.*

Batch 4 is the batch-8 configuration with `--max-running 4`. With 32 agents, each instance held about 16 sessions. At
batch sizes 4 and 8 the wait to start was most of a request's time: the median request waited 77 seconds for its first
token, of 95 seconds end to end, at batch size 4, and 29 of 47 seconds at batch size 8. At batch size 12 it waited
7.1 seconds. By AgentX's own per-user measure, which divides each request's whole time, the wait for its first token
included, by the tokens it returns, the P90 user gets 1.0, 2.4 and 4.0 tokens per second at batch sizes 4, 8 and 12.

Beyond its peak, batch size 12 runs into the host-side prompt cache ([KNOWN_ISSUES.md](KNOWN_ISSUES.md)).

### Batch 8 at 4, 8, 16 and 32 agents

At a batch size of 8 per serving instance, we also ran AgentX at 4, 8 and 16 concurrent agents. The 32-agent row is the
batch-size-8 run from the table above.

| Concurrent agents | Requests / min | Tokens/s per chip (per box) | TPM (per box) | Decode tokens/s per user (p50 / p90) | First token, cold (p50 / p90) | First token, cached (p50 / p90) | Prompt-cache hit | $ per request, capacity block, $35.76/h | $ per request, spot, $8.60/h (us-east-2, 3 Nov 2026) |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 5.5 | 913 (14,603) | 0.88M | 63.0 / 43.9 | 4.87 s / 12.39 s | 1.04 s / 2.74 s | 97% | $0.1084 | $0.0261 |
| 8 | 14.4 | 1,754 (28,065) | 1.68M | 48.5 / 33.3 | 7.35 s / 12.25 s | 0.94 s / 2.55 s | 96% | $0.0413 | $0.0099 |
| 16 | 19.1 | 2,580 (41,281) | 2.48M | 35.9 / 24.8 | 6.86 s / 18.83 s | 1.24 s / 5.08 s | 96% | $0.0312 | $0.0075 |
| 32 | 25.2 | 3,147 (50,360) | 3.02M | 29.4 / 20.0 | 31.28 s / 96.69 s | 28.82 s / 77.29 s | 95% | $0.0236 | $0.0057 |

*First token, cold and cached, and decode tokens/s per user: as in the batch-size table; 17, 31, 57 and 91 requests
were cold at 4, 8, 16 and 32 agents, respectively.*

By AgentX's per-user measure the P90 user gets 25.3, 25.3, 16.0 and 2.4 tokens per second at 4, 8, 16 and 32 agents.
It is no higher at 4 agents than at 8 because the slowest tenth of requests, which set the P90, are short answers: at 4
agents their median is 100 output tokens, and the first token takes 2.7 seconds, 60% of the request's time, a wait no
shorter at 4 agents than at 8. Counting only the time after the first token, the P90 user sees 44 tokens per second at
4 agents and 33 at 8. At 16 agents, the capacity-block price comes to $0.241 per million tokens, or $0.0312 per agent
request.

### MTP speculative decoding, one engine

> **Not yet reproduced on this repository.** These numbers were measured on our internal builds of the configurations the
> `mtp-*` presets name ([AGENTX.md](AGENTX.md)). Every number here is [unverified on this tree] until the device check of
> this repository reproduces it; that check is the open item of the pull request that adds them.

The table is the InferenceX AgentX benchmark, run by us with its own harness, for one engine (8 trn2 chips) at each
concurrency, with MTP speculative decoding: 2 draft tokens a step. It is the same workload as above, a different unit
(one engine, not a box of two) and scored with InferenceX's definitions of the metrics, so the columns do not line up with
the earlier tables.

| Concurrency | Configuration | Tokens per $ (millions) | $ per M tokens | Requests / min (per engine) | Output tokens/s per chip | p90 interactivity (tokens/s per user) | First token (p50 / p90) | End to end (p50) | Prefix-cache hit |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `mtp-batch8` | 7.47 | $0.134 | 3.045 | 9.7 | 58.2 | 1.40 s / 4.8 s | 9.6 s | 94.7% |
| 2 | `mtp-always` | 8.17 | $0.122 | 5.243 | 11.5 | 35.6 | 1.17 s / 3.7 s | 4.6 s | 93.8% |
| 4 | `mtp-batch8` | 12.04 | $0.083 | 6.011 | 15.7 | 39.3 | 1.11 s / 3.6 s | 5.5 s | 95.2% |
| 8 | `mtp-batch8` | 19.36 | $0.052 | 13.265 | 21.7 | 23.6 | 1.40 s / 9.4 s | 15.7 s | 94.4% |
| 12 | `mtp-batch12`, 8 GB host cache per core | 21.04 | $0.048 | 13.505 | 25.4 | 17.0 | 1.80 s / 8.7 s | 18.1 s | 93.2% |
| 16 | `mtp-batch12`, 8 GB host cache per core | 19.96 | $0.050 | 12.109 | 25.3 | 15.2 | 11.46 s / 37.7 s | 35.4 s | 90.9% |
| 24 | `mtp-batch24`, 12 GB host cache per core | 21.37 | $0.047 | 15.352 | 24.6 | 7.4 | 13.02 s / 35.3 s | 47.5 s | 89.5% |
| 32 | `mtp-batch24`, 12 GB host cache per core | 18.44 | $0.054 | 13.846 | 20.4 | 5.8 | 78.79 s / 154.8 s | 118.3 s | 84.2% |

Context for every number in the table:

- **Instance and unit:** trn2.48xlarge, one engine of 8 chips (tensor parallel 32 at logical NeuronCore 2). The price is
  SemiAnalysis's rate for trn2, $0.58 per chip-hour, so one engine is $4.64 an hour; it puts these runs on the same footing
  as InferenceX's GPU runs, which use their own rates.
- **Software:** Neuron SDK 2.32, neuronx-cc 2.27.5334.0, libtorch-neuronx-lite 2.11.0.1.0.1284+f49d8626, read from the
  serving host's installed packages.
- **Configuration:** the preset in the table ([CONFIGURATION.md](CONFIGURATION.md#speculative-decoding-the-mtp--presets));
  FP8 weights as released, FP8 KV cache, a 1M-token context, the prefix cache with its host-memory tier.
- **Workload:** agentx-harness 1.0.12, the public dataset `semianalysis_cc_traces_weka_062126`, one 3,600 s profiling window
  per point, scored with InferenceX's definitions ([AGENTX.md](AGENTX.md#run-and-score-a-point)). Tokens per dollar counts input,
  cached input included, and output tokens.
- **Acceptance:** synthetic, at InferenceX's golden acceptance length for 2 draft tokens, 2.519 tokens a step: InferenceX's
  method for speculative decoding, reproduced by the benchmark mode ([AGENTX.md](AGENTX.md#benchmark-mode)). Drafting and
  verification run for real; which positions count as accepted is drawn. The text of such a run is not the model's.
- **Correctness:** GSM8K with MTP on real acceptance (strict exact match, 5-shot, 1,319 problems; the bar is 94%, and H100
  MTP's result is 97.42%) passed on the builds behind the table:
  - the decode-batch-8 build (concurrency 1, 4 and 8) scored 97.42% with the client at concurrency 4 and MTP on every
    decode step (29,553 verify steps, none plain; 0.819 of the draft tokens accepted, a mean acceptance length of about
    2.64 at 2 draft tokens), and 97.65% with 32 requests at once, where it speculates on only 1,260 of 33,840 steps;
  - the always-on build (concurrency 2) scored 97.42%, with MTP on 16,410 of its 16,412 decode steps;
  - the decode-batch-12 build (concurrency 12 and 16) scored 97.65% with 32 requests at once, where it speculates on only
    62 of 21,603 steps (0.29%);
  - the decode-batch-24 build (concurrency 24 and 32) scored 97.35%.

  A build that turns MTP off above 4 decoding users decodes most of a 32-wide GSM8K run without it (MTP on in 0.2% to 4%
  of the steps), so those runs say little about the draft path. The host-tier restore was checked with a needle test.

## Long prompts

Unique prompts with one output token, so the cost is all prompt processing:

- a 1,039,912-token prompt reaches its first token in 190.8 s cold on one engine (half the box), 5,451 prompt tokens per
  second;
- with that context cached, a new question over it (1,040,435 tokens, 1,039,872 cached) answers in 1.84 s (p50 of
  three, 1.93 s max).

A 4,096-token prefill chunk takes 716.9 ms end to end (median of 24 calls, timed on the host).

## Decode step

The served batch-8 decode period (one decode step of 8 requests, host-timed) as the NKI megakernels landed, measured
on trn2.48xlarge with the same 32-way tensor-parallel layout throughout (the 17 October build already ran first versions
of the KDA and MoE kernels):

| Date (2026) | 17 Oct | 24 Oct | 26 Oct | 1 Nov |
|---|---|---|---|---|
| Batch-8 decode step, ms | 32.24 | 25.05 | 24.83 | 24.24 |

## Where a decode step's time goes

A device profile of one batch-8 decode step at 122,880 tokens of context, on the critical core, taken on an earlier
build than the AgentX runs above:

| Part | ms |
|---|---|
| Whole step | 24.22 |
| Memory floor (the step's 2,038 MB of HBM reads at full bandwidth) | 6.07 |
| Engines busy beyond the floor | 9.99 |
| Waits inside kernels (DMA, semaphores, the other core) | 4.60 |
| Exposed collectives (nothing computes while a cross-chip sum runs) | 2.84 |
| Idle | 0.72 |

## Other workloads

Both of these ran at batch size 8.

### Coding agents

OpenCode agents working through 16 fixed coding tasks with a 1M-token client context window, at 1 to 32 concurrent
sessions (C), 300 seconds per level. A level counts only if every agent seat sent a request in it. In this run one
agent sent no successful request for about 10 minutes and changed nothing in its worktree for 32, until the load
generator restarted it, so only C = 1 and C = 4 are valid, and only those are shown. Decode p10 is the speed that 90%
of requests reach or beat, which the AgentX tables call p90.

| C | RPM | TPM in / out | Decode p50 / p10 (tok/s/user) | TTFT p50 / p90 (s) | Prefix hit |
|---|---|---|---|---|---|
| 1 | 2.8 | 0.08M / 3,920 | 73.7 / 73.3 | 0.51 / 1.42 | 88.5% |
| 4 | 30.0 | 2.10M / 10,610 | 63.4 / 42.3 | 0.62 / 1.87 | 96.2% |

A second run of the same shape, on a fresh server start, ended the same way: one agent on a different seat and task sent
no successful request for about 10 minutes and changed nothing in its worktree for 25, so again only C = 1 and C = 4
are valid (C = 4: 28.0 requests per minute, decode p50 63.8 tokens/s per user, TTFT p50 0.62 s). Both stalls are on
the client side: the server kept answering the other seats.

### A different workload: synthetic sessions

Not AgentX: seeded synthetic sessions shaped like coding-agent traffic. One shared system prompt with 12 tools; first
prompts of 80K-150K tokens; each turn extends the previous prompt until 233K tokens, then the seat starts a new
session; every seventh seat runs long sessions (260K-400K tokens at the start, up to 520K); replies p50 258 / p90 834
tokens; think time p50 1.3 s. The client replays it closed-loop and sends each reply the model generated, with its
reasoning, back in the next turn. Load levels C = 12, 24 and 48 concurrent sessions, 900 seconds each, three runs with
different seeds per level. A level counts only if every seat sent a request in it, no request failed and the client
never limited the load; all nine level-runs are valid.

| C | RPM, median run (range) | Decode p50 (tok/s/user), median run (range) | TTFT p50 / p90 (s), median run | Prefix hit (range) |
|---|---|---|---|---|
| 12 | 29.6 (29.3-33.5) | 51.8 (48.4-51.8) | 0.80 / 1.79 | 97.2-97.5% |
| 24 | 51.5 (48.5-53.7) | 34.1 (34.1-35.3) | 1.07 / 3.60 | 98.2-98.4% |
| 48 | 48.2 (47.0-48.9) | 29.1 (28.2-29.1) | 17.41 / 40.33 | 96.7-96.9% |

Box totals over both engines. At C = 24 the median run moved 9.0M tokens a minute, input and output, with 98.3% of
input tokens from the prefix cache; a request averaged 174.5K input tokens, mostly cached, and 384 output. Throughput
peaks near C = 24: the decode batch is capped at 8 per engine, so at C = 48 further sessions wait in the queue, which
is where the TTFT rise comes from. The three runs shared one server start: seed 1 started on empty caches, seeds 2 and
3 on caches holding the earlier runs' sessions. The load client ran on a separate machine and never limited the load
(its run-queue wait share stayed under 0.4%). No device errors occurred and nothing else ran on the serving box. The
mix is synthetic: real agent traffic differs in content and pacing.

## Against H100 and H200: InferenceX AgentX and 8K/1K

Per 8 accelerators: one TrnRT engine (8 Trainium2 chips, half a trn2.48xlarge, tensor-parallel over 32 logical
NeuronCores at LNC 2) against one 8-GPU node (H200: p5e.48xlarge; H100: p5.48xlarge). GLM-5.3-Flash with its released
FP8 weights on every system, scored with InferenceX's definitions. All three are priced on one purchase type, AWS EC2
Capacity Blocks, from AWS's public price list read on 24 Nov 2026: trn2.48xlarge $2.235 per chip-hour ($35.76 per
instance-hour), p5.48xlarge $5.970 and p5e.48xlarge $6.866 per GPU-hour. trn2.48xlarge has no on-demand price in any US
region.

**Every trn2 number in this section was measured on 25 Nov 2026 from this repository's source** (release 0.2.0 plus the
serve fixes and [benchmarks/](../benchmarks/README.md) that follow it), with the recipe in `benchmarks/`:
- the image built from `docker/Dockerfile` as of release 0.4.0 (an AWS Neuron SDK 2.32 image as its base): Neuron SDK 2.32 (neuronx-cc 2.27.5334, libtorch-neuronx-lite 2.11.0.1.0.1284, the
  Neuron runtime 2.34.10);
- the compile cache built from source with `benchmarks/compile.sh` (3 h 55 min on one trn2.48xlarge). Every graph each
  engine loaded was a hit in it;
- one engine per point, started by `benchmarks/serve.sh`;
- the load from `benchmarks/agentx/client.sh` and `benchmarks/fixed_seq/client.sh`.

Each row names the build that measured it ([builds](../benchmarks/README.md#builds)).

- **AgentX:** at the concurrencies both measured, trn2 delivers 1.63-1.89× H200's total tokens per $ at 1-8 users (with
  MTP at InferenceX's golden acceptance, 2.519, not trn2's measured 2.20), 1.09× at 16, 0.87× at 24 and 0.81× at 32. Each
  trn2 user is slower: P90 interactivity is 10.7-66.3 tok/s per user on trn2 against 50.1-272 on H200, and where the two
  ranges overlap (50-66 tok/s), H200 delivers more tokens per $.
- **8K/1K, MTP off on every system:** trn2 delivers 0.89-1.00× H200's tokens per $ at 1-8 users, 0.82× at 16, 0.64× at
  32 and 0.52× at 64. This recipe's prompts share no prefix; its client's warmup sends the first timed prompt, so one
  timed request per run can find it cached.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-agentx-users-dark.png">
  <img alt="AgentX total tokens per dollar by concurrent users, trn2 against H200 and H100 at AWS Capacity Block prices" src="assets/results-agentx-users-light.png" width="788">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-agentx-p90-dark.png">
  <img alt="AgentX total tokens per dollar against P90 interactivity, trn2 against H200 and H100 at AWS Capacity Block prices" src="assets/results-agentx-p90-light.png" width="788">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-8k1k-p90-dark.png">
  <img alt="8K/1K fixed-length, MTP off, total tokens per dollar against P90 interactivity, trn2 against H200 and H100 at AWS Capacity Block prices" src="assets/results-8k1k-p90-light.png" width="788">
</picture>

### AgentX

| Users | trn2 build | P90 tok/s per user: trn2 / H200 / H100 | Total tokens per $ (millions): trn2 / H200 / H100 | trn2 ÷ H200 | trn2 ÷ H100 |
|---|---|---|---|---|---|
| 1 | `latency-golden` | 66.3 / 272 / 243 | 2.08 / 1.20 / 1.30 | 1.73× | 1.60× |
| 4 | `latency-golden` | 51.3 / 235 / 187 | 3.60 / 1.90 / 1.92 | 1.89× | 1.88× |
| 8 | `latency-golden` | 27.6 / 168 / 123 | 5.43 / 3.34 / 2.69 | 1.63× | 2.02× |
| 16 | `balanced` | 14.2 / 87.8 / 25.3 | 6.21 / 5.69 / 1.60 | 1.09× | 3.89× |
| 24 | `throughput` | 11.5 / 78.7 / 18.3 | 8.13 / 9.38 / 1.57 | 0.87× | 5.17× |
| 32 | `throughput` | 10.7 / 50.1 / 14.6 | 8.01 / 9.87 / 1.62 | 0.81× | 4.95× |

*trn2 ÷ GPU compares tokens per $ at the same concurrency. `latency-golden`: MTP speculation (k = 2) at InferenceX's
reference acceptance length, 2.519 (the benchmark mode, `--spec-synth-al`); trn2's real acceptance on SPEED-Bench coding
is 2.20, 0.87 of it (measured for 0.2.0, not re-measured on 25 Nov). H200 runs EAGLE (k = 5) at InferenceX's golden acceptance length, 3.60. trn2 was not measured at 2,
6, 7 or 12 users on this repository.*

### 8K/1K fixed-length, MTP off on every system

| Users | trn2 build | P90 tok/s per user: trn2 / H200 / H100 | Total tokens per $ (millions): trn2 / H200 / H100 | trn2 ÷ H200 | trn2 ÷ H100 |
|---|---|---|---|---|---|
| 1 | `balanced` | 39.9 / 138 / 133 | 0.069 / 0.077 / 0.086 | 0.89× | 0.80× |
| 2 | `balanced` | 37.1 / 123 / 116 | 0.129 / 0.140 / 0.153 | 0.92× | 0.84× |
| 4 | `balanced` | 33.5 / 105 / 97.5 | 0.233 / 0.238 / 0.255 | 0.98× | 0.91× |
| 8 | `balanced` | 27.6 / 85.6 / 78.2 | 0.393 / 0.392 / 0.372 | 1.00× | 1.06× |
| 16 | `balanced` | 17.2 / 65.2 / 59.7 | 0.497 / 0.604 / 0.637 | 0.82× | 0.78× |
| 32 | `throughput` | 12.8 / 46.1 / 42.3 | 0.563 / 0.883 / 0.926 | 0.64× | 0.61× |
| 64 | `throughput` | 13.0 / 22.1 / 25.7 | 0.574 / 1.10 / 1.22 | 0.52× | 0.47× |
| 128 | – | – / 15.8 / – | – / 1.40 / – | – | – |

### 8K/1K fixed-length, MTP on

The GPU runs use synthetic acceptance at length 3.6; H200's draft 5 tokens a step (EAGLE, k = 5). trn2's comparable build
is `latency-golden`, synthetic acceptance at InferenceX's golden length for its k = 2, 2.519. The lengths differ because
the number of draft tokens differs.

| Users | trn2 build | P90 tok/s per user: trn2 / H200 / H100 | Total tokens per $ (millions): trn2 / H200 / H100 | trn2 ÷ H200 | trn2 ÷ H100 |
|---|---|---|---|---|---|
| 1 | `latency-golden` | 125.7 / 313 / 286 | 0.195 / 0.168 / 0.179 | 1.16× | 1.09× |
| 2 | `latency-golden` | 80.6 / 258 / 227 | 0.275 / 0.283 / 0.293 | 0.97× | 0.94× |
| 4 | `latency-golden` | 53.0 / 198 / 176 | 0.366 / 0.434 / 0.451 | 0.84× | 0.81× |
| 8 | `latency-golden` | 30.4 / 136 / 126 | 0.435 / 0.527 / 0.553 | 0.83× | 0.79× |
| 16 | – | – / 97.8 / 90.3 | – / 0.884 / 0.927 | – | – |
| 32 | – | – / 56.7 / 50.9 | – / 1.05 / 1.10 | – | – |
| 64 ‡ | – | – / 45.8 / 43.0 | – / 1.30 / 1.41 | – | – |
| 128 ‡ | – | – / 46.6 / – | – / 1.33 / – | – | – |

*‡: a GPU point capped at 48 running requests, so the requests above 48 queue.*

With trn2's real acceptance (the `latency` build; about 2.2 accepted tokens per step), the same points give:
- 1 user: 0.169M tok/$ (1.01× H200), P90 101.4;
- 2 users: 0.223M (0.79×), P90 64.9;
- 4 users: 0.333M (0.77×), P90 48.3;
- 8 users: 0.403M (0.77×), P90 27.8.

### How these were measured

- **Metric:** total tokens per $ = tokens per second per accelerator × 3,600 ÷ price per accelerator-hour. P90
  interactivity = 1000 ÷ the P90 time per output token in milliseconds, as InferenceX scores it. For AgentX that time is
  AIPerf's inter-token latency, a request's time after its first token ÷ its tokens after the first, so the wait for the
  first token is not in it (`benchmarks/agentx/score.py`; the first-token times are reported on their own).
- **trn2, AgentX:** agentx-harness 1.0.12 (installed with `benchmarks/agentx/constraints.txt`), the canonical workload,
  one hour per point. The harness ran on a separate CPU machine (a c7i.48xlarge), pinned to 48 logical CPUs (24 cores).
  One engine on half the box, with the other half idle and a fresh server per point.
- **trn2, 8K/1K:** InferenceX's fixed-sequence recipe at commit 47cdc9d0 (`benchmarks/fixed_seq/client.sh`): input 8,192
  and output 1,024 tokens, range ratio 0.8, 10 × concurrency prompts, the client on the serving host's spare CPUs. One
  run per concurrency; each build's points ran in order on one server.
- **Accuracy of the measured builds** (`benchmarks/accuracy/`, the same image and compile cache), GSM8K strict match
  (5-shot, 1,319 problems, InferenceX's eval):
  - `latency` (MTP, real acceptance): 97.50%;
  - `balanced`: 97.42%;
  - `throughput`: 97.57%;
  - each passed the needle check, judged on its answers only: the server exports no host-tier counters, so a
    restore from the host tier was not observed.

  `latency-golden` returns text that is not the model's (its drafts are not verified), so it has no accuracy score;
  `latency` is the same build with real acceptance.
- **H200, AgentX:** InferenceX PR #4719, sweep run 42052004518 (2-32 users) and run 41968542163 (1 user).
- **H100, AgentX:** InferenceX PR #4717, run 42026135483 (1-10 users: no KV offload at 1 and 2, HiCache at 4-10) and
  run 41310662894 (12-32 users, the only H100 MTP points past 10 users; prefix-cache hit 7-13% there). Both runs use MTP
  speculation as that PR configures it, at InferenceX's golden acceptance length.
- **KV cache:** FP8 on trn2; the H100 and H200 AgentX recipes keep it in BF16 (`kv-cache-dtype: bfloat16`).
- **GPUs, 8K/1K:** the sweeps of InferenceX PRs #4926 and #4927 (MTP off) and #4913 and #4914 (MTP on).
- GPU numbers are from InferenceX's public runs. This page reports no accuracy score for them, and we did not check them.

## The model families on Trainium2

On one trn2.48xlarge, 30 Nov - 1 Dec 2026: Neuron SDK 2.32 (neuronx-cc 2.27.5334, libtorch-neuronx-lite
2.11.0.1.0.1284), the image from `docker/Dockerfile` as of release 0.4.0 (an AWS Neuron SDK 2.32 image as its base), on the code of pull request
[#63](https://github.com/RunanywhereAI/trnrt/pull/63) before its review fixes
([KNOWN_ISSUES.md](KNOWN_ISSUES.md#verification-status)), real weights at the revisions the code names. Each family runs
its own build ([CONFIGURATION.md](CONFIGURATION.md)); each graph was compiled ahead of time on host CPUs by the capture
and compile of [DEPLOY.md](DEPLOY.md), and every device run loaded them with the cache-hit assertion on. What each
model's status means is in [MODELS.md](MODELS.md).

### How correctness was checked

The device runs bf16. The reference is the same engine on the host CPU in fp32. Two statistics, with their bars fixed
before each run:

- token agreement: greedy free runs of the same prompts, the share of output tokens equal to the reference's (bar 0.95);
- the mean |difference| between the device's and the reference's logprobs of the reference's tokens, up to each prompt's
  first difference (bar 0.05).

At long contexts, where no CPU reference fits, the device is compared with itself: the logprob a decode step gave each
token against the logprob a prefill of the same text gives it (bars: mean 0.03, p99 0.3, no divergence where both top-1
margins exceed 0.5 nat). Accuracy is GSM8K by InferenceX's eval ([accuracy/gsm8k.sh](../benchmarks/accuracy/gsm8k.sh))
and the needle ([accuracy/needle.py](../benchmarks/accuracy/needle.py)).

### Qwen3.8-27B

The `qwen38` build: 8 engines of 8 ranks (`trnrt serve --engines 8`), its Gated DeltaNet decode, head_dim-256 attention,
fp32 head and vocabulary-parallel sampler; decode buckets 1 and 2, at most 2 running per engine
([KNOWN_ISSUES.md](KNOWN_ISSUES.md#qwen38-27b-three-decode-graphs-cannot-all-run-in-one-engine)).

All 64 layers, one engine, 16 prompts of 128-2,048 tokens, 32 new tokens each, 8 in flight, against the CPU in fp32:

| Device build | Agreement | Mean \|dlogprob\| (decode / prefill) | |
|---|---|---|---|
| bf16 vocabulary head (release 0.3.0's form) | 0.926 (474 of 512) | 0.0080 / 0.0045 | agreement below the bar: every divergence an exact tie of the device's bf16 logits |
| fp32 vocabulary head | 0.998 (511 of 512) | 0.0050 / 0.0036 | pass |
| fp32 head and the four kernels (the `qwen38` build's code, 8 rows a step) | 0.979 (501 of 512) | 0.0045 / 0.0034 | pass |

Per prompt length, the 8-in-flight run was no further from the reference than 1 in flight (mean |dlogprob| per band
within 1.05x). The kernels kept the recurrent state as close to fp32 as the torch forms: the median over the 48 Gated
DeltaNet layers of the mean |state - fp32| was 0.999x the torch forms' for the recurrent state and 1.04x for the
convolution window, no layer above 1.1x.

Long contexts, the served decode buckets, real text (this repository's sources), prompts of 512 to 200,000 tokens, 64 new
tokens each:

| Page rung | Positions | Mean | p99 | Max | Divergences |
|---|---|---|---|---|---|
| 128 pages (up to 32,768 tokens) | 192 | 0.0056 | 0.0294 | 0.0372 | 0 |
| 512 pages (up to 131,072) | 192 | 0.0050 | 0.0503 | 0.1689 | 0 |
| 1,024 pages (up to 262,144) | 128 | 0.0032 | 0.0249 | 0.0354 | 0 |
| all | 512 | 0.0048 | 0.0372 | 0.1689 | 0 |

GSM8K (1,319 problems, 5-shot, strict match, thinking at the template's default, up to 16,384 output tokens, 16 in
flight): **97.42%** (± 0.44; flexible extract 97.42%). InferenceX reports 97.04% for Qwen3.8-27B-FP8 on H100. The needle
(its defaults: a 90,327-token document, codes at depths 0.1, 0.5 and 0.9): **3 of 3** right cold and again after 48
churn documents of the same length. The revisit read none of its prompt from the prefix cache (the churn had evicted
it), so it recomputed the document; a restore from the host tier was not exercised.

AgentX on the same serve ([AGENTX.md](AGENTX.md)): agentx-harness 1.0.12 on a separate client (a c7i.48xlarge, the
harness pinned to 48 logical CPUs, 24 cores), the public trace set,
scored with InferenceX's definitions per 16 chips (the whole box). The points ran in the order 32, 16, 8 users, every
engine's prompt cache flushed before each. `--max-context-length 262144` is the model's own context; the harness handles
the trace's longer requests itself.

| Users | Profiled minutes | Requests / min | Tokens/s per chip | P90 tok/s per user | First token p50 / p90 | Prompt read from the cache | Tokens per $ (millions): AWS Capacity Block / SemiAnalysis's rate |
|---|---|---|---|---|---|---|---|
| 32 | 60 (1,532 requests) | 25.3 | 2,297 | 24.2 | 9.9 s / 76.6 s | 93.4% | 3.70 / 14.26 |
| 16 | 60 (1,209 requests) | 20.1 | 1,969 | 25.4 | 1.3 s / 20.7 s | 94.0% | 3.17 / 12.22 |
| 8 | 30 (379 requests) | 12.5 | 1,258 | 24.8 | 1.7 s / 18.2 s | 94.8% | 2.03 / 7.81 |

*Prompt read from the cache: the share of the profiled requests' input tokens the server reported as cached
(`usage.prompt_tokens_details.cached_tokens`). P90 tok/s per user: 1 / the p90 inter-token latency, InferenceX's
interactivity. Tokens per $: total tokens (input, cached input included, and output) at AWS's Capacity Block list price
for trn2.48xlarge, $2.235 per chip-hour (read 24 Nov 2026, the basis of the comparison with H100 and H200 above), and at
SemiAnalysis's rate for trn2, $0.58 per chip-hour (the basis of the MTP table above). With at most 2 running per engine,
a box decodes 16 requests at once; at 32 users the rest wait. Every point is a valid submission by the harness's
own check, with no errors and no request skipped for its length. The 8-user point ran 30 minutes, to end within the
run's time window.*

At 32 users the first-token p90 (77 s) includes the queue for those 16 seats; 4 running per engine is the lever there,
once 4-row decode runs beside the other graphs
([KNOWN_ISSUES.md](KNOWN_ISSUES.md#qwen38-27b-three-decode-graphs-cannot-all-run-in-one-engine)).

### GLM-5.3

The `glm53` build: one engine of 64 ranks, the experts expert-parallel, FP8 KV, 4,096 tokens, every graph at `-O1`. No CPU
reference of the whole model fits a host (about 3 TB in fp32), so the comparison runs the first 4 layers (3 dense, 1
MoE), 4 prompts of 128-2,048 tokens, 32 new tokens:

| Device against | Mean \|dlogprob\| (decode / prefill) | Agreement |
|---|---|---|
| the CPU in fp32 with fp32 KV (the check) | 0.026 / 0.029 | 0.758 |
| the CPU in fp32 with FP8 KV | 0.018 / 0.018 | 0.703 |
| control, no device: the CPU with FP8 KV against fp32 KV | 0.023 / 0.035 | 0.594 |

The logprobs pass. Agreement does not: four layers of GLM-5.3 give a near-uniform next-token distribution (top-1 margins
of 0.005-0.05 nat where runs part), and the CPU alone, differing only in its KV dtype, agrees 0.594, so at this depth the
statistic does not separate the device from rounding. The whole model runs: 16 requests at once, every logprob finite,
coherent text. HBM of the fullest NeuronCore: 20.65 GiB of 24 (18.11 tensors, 0.89 DMA rings, 0.75 shared scratchpad,
0.61 code, 0.14 constants, 0.10 collectives, 0.05 runtime). Decode step, the whole model at its 4,096-token window,
each call's own device time: 84.8 ms at 1 row (p10 84.0, p90 85.3, 32 calls), 366.2 ms at 16 rows (p10 351.2, p90 400.8,
58 calls). No earlier release of GLM-5.3 ran on a device, so there is no release baseline.
GSM8K is pending: at 4,096 tokens a thinking-mode answer is cut short, and a full run at that step time would take about
12 hours.

### DeepSeek-V4.1-Flash

The `dsv41` build: one engine of 64 ranks, 4,096 tokens, the experts on the XLA path, without the released activation
roundings. The first 4 layers, 4 prompts of 128-2,048 tokens, 32 new tokens:

| Against the CPU in fp32 | Mean \|dlogprob\| (decode / prefill) | p99 | Agreement |
|---|---|---|---|
| the device (bf16) | 0.031 / 0.004 | 0.44 | 0.766 |
| control, no device: the CPU in bf16 | 0.067 (decode) | 0.51 | 0.594 |

The logprobs pass. Against the same fp32 reference the CPU in bf16 does worse than the device (p99 0.51 against 0.44,
agreement 0.594 against 0.766), which points to bf16 arithmetic rather than the device for the agreement below the bar;
the device was not compared with the CPU in bf16 position by position. HBM of the fullest NeuronCore: 6.55 GiB at 4 layers. The whole
model waits on the experts' FP8 layout: as bf16 slots they do not fit a rank.

### GLM-5.3-Flash did not move

`tools/graph_equiv.py`, the same code against release 0.2.0's capture, each of the three builds, every graph and
every rank:

| Build | Pairs | Distinct graphs | Differ | Every rank's ordered cache keys |
|---|---|---|---|---|
| balanced | 1,312 | 122 | 0 | identical |
| throughput | 1,216 | 110 | 0 | identical |
| latency | 3,424 | 269 | 0 | identical |

## Methodology

- **Tokens** per second or per minute count input, cached input included, and output, summed over both engines. AgentX
  counts them over the measured requests' span; in the coding-agent and synthetic runs a request counts at a level if
  it starts inside that level's window.
- **Decode speed per user** is the per-request rate of output tokens after the first ÷ (end-to-end time − time to first
  token); p50 is the median request.
- **AgentX's per-user measure** is the P90 of end-to-end time per output token, inverted: it includes the wait for the
  first token.
- **Cost:** $ per million tokens = price per hour ÷ (tokens per second × 3,600) × 10⁶; $ per request = price per hour ÷
  (requests per minute × 60). Prices: AWS's public capacity-block price for trn2.48xlarge, $35.76 per hour, and its
  public spot price in us-east-2 on 3 Nov 2026, $8.60 per hour (spot prices vary by region and hour).
- **Accuracy:** changes that should not move any bits are compared byte for byte. Everything else is checked against a
  high-precision reference on captured intermediates, not just final outputs. The benchmark numbers above ran with the
  sparse-attention selection that [KNOWN_ISSUES.md](KNOWN_ISSUES.md) describes.

## Reproducing

1. Serve the configuration under test ([DEPLOY.md](DEPLOY.md), [CONFIGURATION.md](CONFIGURATION.md)). Except where a
   section names its own build (the comparison with H100 and H200, the model families), the tables here
   were measured with release 0.1.0's presets (`batch8`, `batch12` and the `mtp-*` presets), which later releases map to
   the builds of CONFIGURATION.md; reproduce them on release 0.1.0.
2. Run [AgentX](https://github.com/SemiAnalysisAI/agentx-harness) with its standard scenario and public trace set
   against the router's `/v1` endpoint. Use a 1M-token context, one hour per concurrency point, and a load client on
   a separate machine (the model families' sections give their own context and durations).
3. Count a point only if the harness marks it a valid submission.

A number added to these docs states the instance, Neuron SDK, configuration, workload and shapes, precision, the
baseline it is compared with, and how correctness was checked ([CONTRIBUTING.md](../CONTRIBUTING.md)).

## Known issues

[KNOWN_ISSUES.md](KNOWN_ISSUES.md) covers the sparse-attention selection that is inexact for a small share of prompt
rows, the host-side prompt cache at batch size 12 beyond 32 agents, and one CPU test marked as a strict expected
failure.
