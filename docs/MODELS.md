# Models

| Model | Architecture | Status |
|---|---|---|
| [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) | `Glm5NextForConditionalGeneration` | ✅ Supported: served on `trn2.48xlarge` ([RESULTS.md](RESULTS.md)) |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | `Qwen3_5ForConditionalGeneration`, `Qwen3_5ForCausalLM` | 🔬 Preview: served on `trn2.48xlarge` (`--preset qwen38`), checked against an fp32 reference ([On Trainium2](#on-trainium2)) |
| [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) | `GlmMoeDsaForCausalLM` | 🧪 Experimental: runs on `trn2.48xlarge` at 4,096 tokens (`--preset glm53`) ([On Trainium2](#on-trainium2)) |
| [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | `DeepseekV41ForCausalLM` | 🧪 Experimental: its first 4 layers ran on `trn2.48xlarge` (`--preset dsv41`), before a later fix to its selection ([On Trainium2](#on-trainium2)) |

## What the levels mean

| Level | Meaning | Evidence |
|---|---|---|
| Experimental | The code is in the tree. It parses the released `config.json` through the config and loader dispatch, and on reduced random configurations it matches an upstream reference on CPU. It may run on Trainium2, but has not passed every correctness check fixed in advance there | CPU tests in CI, each stating its dimensions, tensor-parallel degree and tolerance; device runs in [On Trainium2](#on-trainium2) |
| Preview | Real weights run on a `trn2.48xlarge` at a named tensor-parallel degree and pass a correctness check fixed in advance | An entry in [RESULTS.md](RESULTS.md) with the context [AGENTS.md](../AGENTS.md) asks of every number |
| Supported | Served end to end with `python -m trnrt serve` at a named release, with a preset, a compile cache, and measured throughput and latency on a named workload | The same, for that release |

An experimental model's device numbers are reported with the checks they did not pass, never as a served result.

## How the experimental families are built

- **Dispatch.** `config.json`'s first architecture picks the family (`trnrt/models/families.py`), and its module is
  imported only then. GLM-5.3-Flash is tried first, so its configuration and classes are unchanged, and its path imports
  no family module (the HTTP app imports the registry, which imports nothing, after warmup).
- **Decoder.** Each family subclasses `trnrt/models/plain.py`'s `PlainDecoder`, which gives the runner's graph entry
  points and cache contract. By default it is one residual stream per token, with flat layers whose arithmetic reads
  their own tensors, so the runner traces runs of layers as it does for GLM-5.3-Flash. DeepSeek-V4.1-Flash overrides
  both: it keeps its four hyper-connection streams, and its `group_fn` closes over its layers (prefill runs as one
  graph over all of them).
- **Engine.** A model whose every layer attends over its KV cache (GLM-5.3) has no recurrent state. The scheduler
  then resumes the longest cached page-aligned prefix before the prompt's last token and takes no state checkpoints. The host cache tier restores prefixes
  from state checkpoints, so such a model runs without it (the engine logs that it is off).
- **Chat.** Each family names its reasoning and tool-call parsers and its default `--served-model-name`
  (`/model_info` reports the parsers).

## Qwen3.8-27B (`qwen3_5`)

64 layers: 48 Gated DeltaNet layers (16 key and 48 value heads of 128) and 16 gated attention layers (24 query and
4 KV heads of 256, partial rotary of 64 dims, a sigmoid output gate), zero-centred RMSNorms, a dense SwiGLU MLP. BF16.

| | |
|---|---|
| Code | `trnrt/models/qwen3_5.py` (config, decoder, loader), `gdn.py` (Gated DeltaNet), `gqa.py` (gated attention) |
| Reference | transformers 5.17.0 `qwen3_5` |
| Checked on CPU, fp32 | each mixer for chunked prefill, decode and prefill then decode at 2e-5 of the reference's largest value (or absolute, below 1), Gated DeltaNet also for an in-chunk state checkpoint and resume and for prefill chunks of 1 to 3 rows; shards summing to tp 1, at tp 2 for Gated DeltaNet and tp 2, 4 and 8 for attention; one layer at the real head geometry; the whole model's logits at every position at 5e-5; greedy through the engine at tp 1 and 2 equal to transformers; a prefix hit resumed from a state checkpoint equal to cold |
| Checkpoint | the released composite layout (`model.language_model.*`): the released `config.json` parses to 48 + 16 layers; the tensor names the loader reads from a tiny-width text checkpoint with the released layer count, rewritten to the release's `model.language_model.` names, are exactly 851 of the release's 1,199, the other 348 being its 333 vision and 15 MTP tensors (`tests/test_qwen3_5_checkpoint.py`, against the released tensor names); a small composite checkpoint loads through the real `model.language_model.*` prefix |
| Chat | `qwen3` reasoning, `qwen3_coder` tool calls; `reasoning_effort` `xhigh`, `medium` or `low` |
| Not yet | the MTP head, FP8 checkpoints, the vision tower, the MoE variant |
| Device path, opt-in | `TRNRT_QWEN_GDN_KERNEL=1` runs the Gated DeltaNet prefill through the NKI delta-rule kernel (`trnrt/kernels/delta_rule.py`) on a NeuronCore; off by default, never on the CPU; its reference arithmetic is checked against the torch scan |

## GLM-5.3 (`glm_moe_dsa`)

78 layers: multi-head latent attention with RoPE and a DSA lightning indexer (IndexShare: 57 layers reuse the token
selection of the nearest earlier indexer layer), then 3 dense and 75 MoE MLPs (256 experts, top 8, one shared
expert). FP8 with 128 x 128 block scales.

| | |
|---|---|
| Code | `trnrt/models/glm_moe_dsa.py` (config, decoder, MoE, loader), `mla_rope.py` (latent attention, indexer, IndexShare), `topk.py` (the exact top-k mask) |
| Reference | transformers 5.17.0 `glm_moe_dsa` |
| Checked on CPU, fp32 | reduced configuration (hidden 128, 6 layers, 8 experts, `index_topk` 8, so the sparse selection and IndexShare decide the result): each layer's hidden states at 1e-4 over chunked prefill and batched decode, and its selections equal to the reference's; the whole model's logits at every position at tp 1, 2 and 4; FP8 block-scaled checkpoints at 1e-4 (32 x 32 blocks at tp 1, 2 and 4, kept FP8 at tp 1 and 2; 128 x 128 blocks at tp 1, dequantized at load); greedy through the engine equal to transformers; a prefix hit equal to cold |
| Cache | per layer one latent "head": K the 512-wide latent; V the 64-wide rotated key, plus the 128-wide indexer key on the 21 layers that run their own indexer (the 57 IndexShare layers store none) |
| Chat | GLM's `glm45` reasoning and `glm47` tool calls, as GLM-5.3-Flash |
| Not yet | the MTP layer, YaRN RoPE scaling, a MoE route run at tp 64 on a device (the default expert path is a CPU path) |
| Device path, opt-in | `TRNRT_GLM_MOE_EP=1` holds whole FP8 experts per rank and runs the routed experts through the expert-parallel kernel (`trnrt/kernels/moe_ep.py`), its emulation on the CPU: on a reduced model (6 layers, hidden 512, 8 experts, FP8 128 x 128 blocks) and one pinned 18-token test sequence, at tp 2 and 4 it gives the tensor-parallel layout's greedy tokens and logits within 0.05 absolute of it (the emulation rounds to bf16 as the kernel would; on other sequences a near-tie between two experts' scores can flip a route under that rounding). The kernel bodies are traced on a bounds-checking stub, never compiled; `tools/check_moe_ep.py` checks them on a NeuronCore |
| Licence | the GLM-5.3 License: an MIT-style grant, plus a condition: a licensee that (with its affiliates) operates a model-as-a-service business and whose group revenue passes US$10 billion over any 12 consecutive months must pass Z.AI's security review before commercial use (`tests/fixtures/LICENSE-GLM-5.3`) |

## DeepSeek-V4.1-Flash (`deepseek_v41`)

40 layers whose residual stream is 4 parallel copies (manifold-constrained hyper-connections). Attention reads a
128-token window of raw keys plus compressed keys (2:1 and 1:1 key sources) chosen by an indexer; a MoE of 384 routed
experts (top 6, sqrt-softplus routing) and one shared expert; n-gram embedding tables (Engram) at a few layers. FP8
weights with 32 x 32 block scales, routed experts in MXFP4.

| | |
|---|---|
| Code | `trnrt/models/deepseek_v41.py` (config, mHC, router), `dsv41_attn.py` (compression, indexer, sparse attention), `dsv41_model.py` (layers, decoder), `dsv41_engram.py` (n-gram tables), `dsv41_engine.py` (the engine adapter and loader), `dsv41_ckpt.py` (the released checkpoint, rank by rank), `dsv41_mxfp4.py` (MXFP4 decode and its exact FP8 refit) |
| Reference | DeepSeek's released inference code at revision `2cba9e42aa026125f3ed06c6d98c1db82f7ca027` (MIT), vendored byte for byte in `tests/reference/deepseek_v41/` and run on the CPU in fp32 through torch stand-ins for its six GPU kernels (`kernel_cpu.py`). The decoder follows the released numerics by default: the FP8 activation roundings before its quantized linears and on the window keys and values, and the FP4 roundings of the compressed latents and the indexer (`TRNRT_DSV41_QUANTIZE=0` turns them off). The harness corrects the reference's stale index-key read in decode (see "Found on the way"). transformers has no implementation |
| Checked on CPU, fp32 | a small configuration covering every layer kind (window-only, both compression ratios, the indexer with candidate blocks). With the released roundings, against the reference with its own: one-chunk prefill and decode bit-equal, the chunk splits (15, 17) and (13, 9, 10) within 2.2e-7 of the largest logit, greedy equal (a value on a rounding boundary can still move one activation by a quantum: it did once with the engine's padded 8-row chunks, so the engine's behaviour tests run with `TRNRT_DSV41_QUANTIZE=0`, and those named `released` run with the roundings on shapes that agree bit for bit). The small configuration is `SMALL` in `tests/dsv41_synth.py`. Without them (and the reference's off): logits within 1e-4 of the reference's largest value through prefill and decode across window and compression boundaries at odd lengths, chunk splits with a compression group open across a chunk boundary, Engram, and the decoder at tp 2 and 4; through the engine, greedy generation equal to the reference's (also at tp 2), a prefix hit and a resume from an in-chunk checkpoint equal to cold, two requests together equal to each alone; through the test harness (the runner's call forms without the scheduler), checkpoints after odd row counts (3, 11, 19) resuming exactly |
| Checkpoint | the reader equals DeepSeek's own `convert.py` bit for bit on FP8 dequantization, MXFP4 experts and the model-parallel cut, classifies all 96,085 released tensors, and refits MXFP4 experts to FP8 exactly for rows spanning up to 13 binades with scales in the released range (a row that does not fit is refused, not rounded) |
| Engine state | the window ring and open compressor groups ride the state pool's rows, so prefix checkpoints and seat moves copy them; the compressed keys are paged per key source; Engram's n-gram ids are hashed on the host (exact 64-bit arithmetic) and passed with every call, so the engine steps this model without overlap |
| Chat | `deepseek_v41` reasoning and DSML tool calls; the released chat template reproduces every golden of DeepSeek's `encoding.py` |
| Not yet | the DSpark draft head, MXFP4 experts kept packed on the device, FP8 KV caches, speculative decoding |
| Found on the way | DeepSeek's released reference reads a stale index key in a decode step that leaves a compression group open; the test harness corrects it at run time and a test pins both behaviours |

## On Trainium2

On one `trn2.48xlarge` (Neuron SDK 2.32, neuronx-cc 2.27), on the code of pull request
[#63](https://github.com/RunanywhereAI/trnrt/pull/63) before its review fixes
([KNOWN_ISSUES.md](KNOWN_ISSUES.md#verification-status)), real weights, each family's own build. The correctness checks
compare the device (bf16) with the same engine on the CPU in fp32: token agreement over greedy free runs, and the mean
|difference| of the logprobs of the reference's tokens (teacher-forced), with the bars fixed before each run (agreement
>= 0.95, mean <= 0.05). The full runs and their context are in [RESULTS.md](RESULTS.md).

| Model | What ran | Correctness | Speed | Open |
|---|---|---|---|---|
| Qwen3.8-27B | `--preset qwen38`: 8 engines of 8 ranks; its Gated DeltaNet decode, head_dim-256 attention, fp32 head and vocabulary-parallel sampler | All 64 layers, 8 in flight, 16 prompts: agreement 0.979, mean 0.0045 decode / 0.0034 prefill; recurrent state as close to fp32 as the torch forms'; decode against prefill on the 32K, 128K and 256K page rungs (prompts up to 200,000 tokens): mean 0.0048, no divergence. GSM8K and the needle: [RESULTS.md](RESULTS.md) | served: AgentX in [RESULTS.md](RESULTS.md). The kernels halved the 8-row decode step at a 4,096-token rung (52.95 to 25.45 ms, device time), a bucket not yet served ([KNOWN_ISSUES.md](KNOWN_ISSUES.md)) | the 4- and 8-row decode buckets; the MTP head, FP8 checkpoints, the vision tower |
| GLM-5.3 | `--preset glm53`: one engine of 64 ranks, expert-parallel experts, FP8 KV, 4,096 tokens, every graph at `-O1` | First 4 layers: mean 0.026 decode / 0.029 prefill (passes), agreement 0.758 (below the bar; the CPU alone, FP8 against fp32 KV, agrees 0.594, so at 4 layers agreement does not separate the device from rounding). The whole model runs, 16 requests at once, coherent | decode step 84.8 ms at 1 row, 366 ms at 16 rows (device time) | contexts past 4,096 tokens: a two-stage index selection for long rows, the indexer's scores fused with the selection for prefill, a context-parallel latent cache; GSM8K |
| DeepSeek-V4.1-Flash | `--preset dsv41`: one engine of 64 ranks, 4,096 tokens, the experts on the XLA path, without the released activation roundings | First 4 layers: mean 0.031 decode / 0.004 prefill (passes), agreement 0.766 (below the bar; the same 4 layers on the CPU in bf16 agree 0.594 with fp32, with larger outliers, which points to bf16 arithmetic rather than the device; the two were not compared position by position) | not measured | the whole model: the FP8 expert layout (the bf16 expert slots do not fit a rank), prefill and decode cut into layer runs, an fp32 head; GSM8K |
