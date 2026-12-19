# MiaAI TensorFold single-DGX-Spark methods and an Inkling-Small streaming design

Status: research complete; implementation not yet complete.

Scope: identify how MiaAI-Lab fits large models on one DGX Spark, distinguish demonstrated mechanisms from proposed ones, map those mechanisms to published systems, inspect this suite's current streaming addon, and derive a reproducible single-Spark candidate for Inkling-Small-NVFP4.

No DGX Spark was accessed during this investigation. All throughput figures quoted from upstream are its reports, not measurements reproduced here. The Inkling-Small byte analysis was performed locally from its pinned public configuration, index, and all ten safetensors headers; no weight payload was downloaded.

## 1. Executive conclusion

MiaAI-Lab's single-Spark recipes are not one universal compression trick. They are model-specific serving contracts that combine:

1. Carefully placed quantization, usually preserving sensitive/non-expert paths at higher precision.
2. Whole-process memory admission based on live `MemAvailable`, explicit emergency reserves, and separate weight/state/scratch/prompt-cache budgets.
3. Shared paged KV, bounded recurrent state, and architecture-specific cache arithmetic.
4. Native fused kernels and target-verified speculative decoding for speed.
5. Explicit separation of mathematically equivalent modes from lossy FP8 attention, KV, or prefill modes.
6. Pinned engine/model/drafter revisions plus exact-token, retrieval, context, concurrency, and memory tests.

That general method is reproducible. It is already demonstrated across Qwen Flash-Next and GLM Flash.[1][3]

Ornith, Nemotron Bolt, and Inkling-2-Mini provide further single-Spark implementations.[4][5][16]

SSD streaming is a separate extension, not something every DGX recipe demonstrates. Qwen Flash-Next has a CUDA path for reading selected n-gram/PLE rows from disk. Fluid Subgraph Residency (FSR) defines exact routed-expert streaming, but the current documented native phase-one path is Flash-Next on Metal, not CUDA on GB10. [6] [28]

Inkling-Small is a credible one-Spark streaming candidate because 131.625 GiB of its 159.008 GiB checkpoint consists of uniform NVFP4 routed-expert layers. However, there is currently no verified single-Spark Inkling-Small recipe in our TensorFold suite. Official Inkling-Small NVFP4 guidance targets at least 180 GB, and MiaAI-Lab's current Inkling-Small recipe uses two Sparks with SGLang TP=2. [8] [10]

A later GGUF comparison materially changes the implementation order: resident GGUF alternatives should be qualified before building the higher-fidelity NVFP4 streaming lane. See the addendum below.[40][42]

The recommended path is therefore:

- repair and qualify the existing Qwen/CUDA streaming addon first;
- replace its one-layer cache with an exact, route-driven expert-slot cache;
- add Inkling-Small as a new native family/layout;
- initially keep BF16 layer 2, shared experts, attention, embeddings, and non-expert tensors resident;
- stream only NVFP4 routed experts in layers 3–41;
- launch at 65,536 context, one stream, MTP off, BF16 KV for the correctness baseline;
- tune the expert-pool and hot-set against real route traces before enabling FP8 KV, multimodal inputs, concurrency, or drafts.

## 2. Source and repository coverage

The live MiaAI-Lab account exposed 154 public repositories through GitHub's API; 58 names matched DGX, Spark, or TensorFold. The deep code audit covered six representative single-Spark TensorFold recipes, the upstream FSR design and recipe, Inkling-Small's dual-Spark SGLang recipe, official SGLang/vLLM deployment guidance, and primary expert-offloading papers. Other repositories were inventoried but not individually qualified.

The following local source checkouts exactly matched upstream `main` when checked:

| Repository | Commit |
| --- | --- |
| Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold | `4238157bcddc62d38cdab876be2eea94c8cca8aa` |
| GLM-5.3-Flash-1210-DGX-Spark | `ccfc2be6681f76d3dcd9bc1e83865cccc8ec5a00` |
| Inkling-2-Mini-DGX-Spark-TensorFold | `fa47a7e065de169688586a31c24e97284dd3bedd` |
| Nemotron-3.5-Bolt-TensorFold-DGX-Spark | `6b064a31dd47e4f959e9041d6129eb2bad830481` |
| Ornith-1.5-122B-TensorFold | `0c8fd6a0d1e2ece7557978a7d8c3d96d137eb075` |
| Qwen4-35B-FP8-DGX-Spark | `9d5ad0d9143afea23876a37e557eddc2b4670fc4` |

The hardware target is NVIDIA's coherent unified-memory DGX Spark, not a conventional discrete GPU with independent host and device memory budgets. [12]

## 3. What MiaAI-Lab actually reuses

### 3.1 Quantize by tensor role, not by a blanket bit width

Qwen Flash-Next uses QAD NVFP4 routed experts, MXFP8 for other decoder weights, FP8 n-gram tables, and a four-bit draft head. Its measured live weights are about 81 GiB despite a roughly 96 GiB on-disk checkpoint; its memory configuration explicitly budgets the full state path. [1] [32]

GLM-5.3-Flash uses EXL3/EAQ routed experts, higher-precision attention/dense/router/output tensors, optional FP8 KV, and a DFlash2 draft engine. It uses a separate EXL3/quantizer base image and measured export/loading behavior rather than generic GGUF conversion. [3] [33]

Nemotron Bolt deliberately combines IQ2, NVFP4, and Q8. Its recipe supports lazy recurrent-state allocation and eight or sixteen streams under different KV policies, showing that the right export is inseparable from the cache and runtime. [5] [35]

Replication rule: select precision per routed expert, shared expert, attention, embedding, output head, router, recurrent state, KV, and draft component. Benchmark quality for every lossy choice. Do not infer that a quantization format is implemented merely because a checkpoint contains that dtype.

### 3.2 Budget the whole live process

MiaAI-Lab's recipes derive admission from current available memory, not from `N parameters × bit width / 8`. They add architecture state, execution scratch, draft state, prompt caches, runtime reserve, and concurrency before starting. [32] [33]

The Qwen configuration describes approximately 9 GiB of post-load headroom plus 26.8 GiB of disk-backed n-gram tables. GLM uses a 4.5 GiB default memory reserve with FP8 KV and graph-retained state. Ornith reserves 10 GiB and warns that exhausting unified memory can freeze the host. [32] [33] [36]

Replication rule: refuse startup if the measured plan does not fit. Never silently reduce top-k, substitute experts, truncate a requested context, disable a requested feature, or change arithmetic to make admission pass.

### 3.3 Use architecture-specific state formulas

Full attention, sliding-window attention, and recurrent layers have different costs:

- GLM distinguishes 14 full-attention layers from 39 local layers and uses paged FP8 KV. [33]
- Inkling-2-Mini distinguishes 13 full-attention layers, fixed local rings, and fixed recurrent state. Its eight streams share one KV pool rather than receiving eight static context-sized allocations. [34]
- Nemotron Bolt charges only three full-attention layers per token and allocates the large recurrent state on demand. [35]
- Ornith charges only 12 full-attention layers per token while retaining fixed GatedDeltaNet state and convolution tails. [36]

Replication rule: obtain layer types and state shapes from the model config and native runtime. A generic `2 × layers × KV heads × head dim × context` formula can over- or under-estimate badly.

### 3.4 Treat prefill and decode as different workloads

FSR and MoE-CORE both distinguish the wide expert union of prefill from sparse serial decode. Prompt chunks should reuse one loaded expert across all rows routed to it; decode should retain a persistent expert-to-slot map across tokens. [27] [28]

Speculative decoding is another consistent speed layer. Qwen uses four-token MTP, GLM uses DFlash2, Ornith uses DFlash2, and Inkling-2-Mini uses four-token MTP. The target remains authoritative; draft quantization primarily changes acceptance and speed rather than licensing approximate target tokens. [1] [3]

### 3.5 Separate exact and lossy switches

Inkling-2-Mini explicitly separates its native-FP decode controls from lossy FP8 attention/prefill and KV choices. Ornith likewise warns that FP8 KV can change a free-running reply from BF16 KV. [34] [36]

Replication rule: maintain two reports:

- exact-path equality: same checkpoint values, routes, top-k, target arithmetic, and complete token arrays;
- quality/performance trade-offs: FP8 KV, FP8 prefill, reduced draft precision, or any other explicitly lossy option.

### 3.6 Treat throughput as a receipt, not a promise

The recipes ship exact-token tools, needle/context tests, concurrency benchmarks, and model/engine pins. That is the correct pattern. Their published tokens/s numbers still depend on workload, thermal state, context, cache warmth, and host memory pressure and are not reproduced here. [1] [3]

## 4. The two SSD paths must not be conflated

### 4.1 Flash-Next PLE/n-gram rows on CUDA

The Qwen single-Spark recipe retains the lookup-table portion of Parametric Lookup Embedding on disk. It preserves the same learned IDs and gather formula while reading requested rows into bounded staging; n-gram generation and target verification are unchanged. [6] [32]

This is useful prior art for extent validation, bounded I/O, cancellation, and host/GPU ownership. It is not a CUDA implementation of general routed-expert streaming. An older similarly named Qwen single-Spark recipe uses vLLM rather than TensorFold, so a matching model name is not evidence of the same runtime.[2]

### 4.2 Fluid Subgraph Residency for routed experts

FSR's exact design keeps non-routed tensors resident and stores routed experts as addressable cold extents. The native engine resolves the real router, acquires leases for hits, reserves safe slots for misses, reads with cache bypass, and runs a layer only when its full required expert union is available.[11][28]

Important design properties:

- A slot owns every component of an expert: gate/up/down payloads and associated scales/biases.
- The expert-to-slot map persists across tokens.
- CLOCK eviction gives useful entries a second chance.
- Current demand and in-flight GPU consumers cannot be evicted.
- A slot becomes visible only after every component read succeeds.
- A next-layer forecast is only a prefetch hint; the actual router remains authoritative.
- Admission includes construction peaks, metadata, staging, execution scratch, streams, prompt state, and reserve.
- The documented phase-one native path is Metal/Flash-Next; CUDA/GB10 requires a separate implementation and qualification.[7][17][28]

Upstream explicitly grounds FSR in published EdgeMoE, MoE-Infinity, Fiddler, and Fate techniques rather than claiming a new algorithm. [18]

## 5. Published systems worth reusing

| System | Useful mechanism | Cost or limitation | Recommendation for this suite |
| --- | --- | --- | --- |
| EdgeMoE | Hot non-experts resident; cold experts in external storage; expert-wise precision and predictive preloading. | Edge-device results and optional lossy expert-wise quantization do not transfer directly. | Use its storage-hierarchy split and route-locality motivation, not its performance claims. [29] |
| MoE-Infinity | Activation-aware expert cache and workload-specific sparsity analysis. | Results depend on model/runtime and routing locality. | Reuse trace-driven hot-set selection and report traces by domain and phase. [21] |
| Fiddler | Popularity-based placement and dynamic CPU/GPU execution based on expert batch size. | Published thresholds are for discrete PCIe systems and a limited Mixtral prototype. | Reuse the placement idea; re-measure every CPU/GPU threshold on Grace/GB10 unified memory. [30] |
| Fate | Cross-layer gate prediction, layer-aware prefetch, and overlap. | Predictions can be wrong or late and add memory/I/O pressure. | Make forecasts advisory, bounded, cancellable, and exact-fallback only. [22] |
| SSD-LLaMA | Expert-contiguous packing, concurrent direct reads, pinned staging, SSD/RAM/VRAM retention, and prefill row grouping. | Its hardware, software, and optional compression are not qualified on Spark. | Adopt direct-read/pinned-slot instrumentation and per-expert delivery; benchmark before adding compression. [26] |
| MoE-CORE | Separate prefill/decode paths, nonuniform per-layer caches, domain-informed hot sets, routing-history replacement, cross-layer prefetch. | Main comparisons use a different NPU/software stack; an optional substitution path is not exact. | Use dual-phase budgets and per-layer allocation. Do not enable expert substitution. [27] |
| FlexGen / ZeRO-Inference | General tensor placement and disk offload when capacity is the primary constraint. | Generic offload can expose large latency and does not optimize MoE routing locality. | Keep as fallback prior art, not the preferred decode path. [23] [24] |
| Direct-I/O file-study evidence | Large aligned reads, concurrency, cache bypass, and actual device measurement. | `O_DIRECT` alignment and error behavior are filesystem/OS-specific. | Measure uncached sustained reads; do not mistake page-cache hits for SSD bandwidth. [25] |

Secondary reporting was used only to discover leads and cross-check headline checkpoint size. The byte tables below come from the official checkpoint metadata instead. [15]

## 6. Assessment of this suite's current streaming addon

### 6.1 What is good

The untracked `tfstream` control plane has the right high-level boundaries:

- explicit source-pin checks;
- default-off behavior;
- host tests with addon off and on;
- build preflight restricted to DGX OS 7;
- tests before compilation;
- no second serving engine on the critical path;
- reuse of the existing native Flash-Next checkpoint and NVFP4 loader.

The local command `PYTHONPATH=src python -m unittest tests.test_streaming -v` ran 11 tests successfully.

The patch's memory planner also correctly counts native dense allocations, the largest streamed layer, pool metadata, I/O staging, and execution scratch rather than charging only disk-file size.

### 6.2 Current blockers

These are verified blockers, not documentation gaps:

1. `source-lock.json` and `streaming.json` pin `ashhart/TensorFold` commit `1c2250d2294d6b341de24bd86687a4b1485e83a3`. GitHub returned HTTP 422, “No commit found,” and the upstream fetch rejected that object.
2. The public annotated `v1.4.2` tag resolved to commit `4781e2836f6fe6b01ac423480585fc4cad151317` in the research clone.
3. `git apply --check` failed against that tag for five CUDA files: `cuda_prompt_load.zig`, `cuda_prompt.zig`, `cuda_batch.zig`, `cuda_batch_state.zig`, and `cuda_rank_memory.zig`.
4. Zig is not installed on this Mac, and no GB10/CUDA execution was possible here.

Therefore the mocked manager tests pass, but the native addon is not currently deployable as checked. Repair the source provenance and rebase the patch before using it on a Spark.

### 6.3 Performance limitation after the pin is repaired

The current patch retains a `layer_experts` cache and exposes `loadLayer`, `releaseLayer`, and `loadExpert` operations. Its natural layer-major use can load/release an entire expert layer for each layer visit.

That is a conservative correctness scaffold, but it is not the desired high-performance design:

- a layer release forces whole-layer rereads;
- there is no persistent expert-to-slot map across layers/tokens;
- there is no CLOCK/hot-set policy;
- there is no route-trace profiler;
- there is no next-layer prefetch;
- whole-layer reads ignore the fact that only top-k experts are selected during serial decode.

For Flash-Next, a 70.3 GiB routed pool read once per full pass would be fundamentally slower than necessary even if it fits. The next implementation should move directly to per-expert slots after the serial layer loader establishes correctness.

## 7. Inkling-Small facts and measured storage split

Inkling-Small is a multimodal 42-layer sparse MoE with 256 routed experts, top-6 routing, two shared experts, and 512-token local attention on 35 layers; the remaining seven layers are global. Its configured maximum context is 1,048,576 tokens.[8][13][14]

Official guidance positions NVFP4 Inkling-Small at approximately 180 GB minimum and offers SGLang/vLLM paths for larger GPUs. MiaAI-Lab's published Inkling-Small deployment uses two Sparks and is not evidence of a one-Spark fit. [10] [19] [20]

### 7.1 Exact checkpoint metadata analysis

Analyzed revision:

`thinkingmachines/Inkling-Small-NVFP4@b6a99534467840620d411e4cd4ad5819b2610d9c`

The index contains 1,360 tensors and reports 170,733,074,592 bytes, or 159.0076 GiB. Nine model shards and one MTP shard were inspected using HTTP range requests for their safetensors headers. [9] [31]

| Component | Bytes | GiB | Proposed initial placement |
| --- | ---: | ---: | --- |
| Other always-resident tensors | 8,026,466,468 | 7.4752 | Resident |
| Shared experts | 4,026,531,840 | 3.7500 | Resident |
| BF16 routed experts, layer 2 | 12,884,901,888 | 12.0000 | Resident initially |
| NVFP4 routed experts, layers 3–41 | 141,331,349,484 | 131.6251 | Disk-backed stream/cache |
| MTP shard | 4,463,824,912 | 4.1573 | Off initially; resident when drafts are enabled |
| Total | 170,733,074,592 | 159.0076 | Mixed |

The fixed payload before CUDA/runtime/KV/scratch is therefore:

- 23.2252 GiB without MTP;
- 27.3825 GiB with MTP.

These are checkpoint payload bytes, not a promised runtime high-water mark. Native packing, CUDA context, workspaces, graph allocations, allocator fragmentation, prompt state, and multimodal state must be measured separately.

### 7.2 Uniform streamable layout

All 39 layers from 3 through 41 have the same expert schema. Each expert averages 13.500008 MiB:

| Component | Per-expert payload |
| --- | ---: |
| `w13_weight` packed U8 | 8 MiB |
| `w13_weight.scale` FP8 | 1 MiB |
| `w2_weight` packed U8 | 4 MiB |
| `w2_weight.scale` FP8 | 0.5 MiB |
| Two FP32 `scale2` entries | 8 bytes total |

The expert dimension is the leading dimension of each large tensor. Thus an expert's components are addressable as base offset + `expert_id × stride` inside the original shards. A persistent manifest can describe the original checkpoint without creating a second 131.625 GiB packed copy. [31]

Implementation requirements:

- validate revision, tensor shape, dtype, shard, data-section offset, and stride before serving;
- read all six expert-indexed components, including the small scale entries;
- use aligned range reads and trim exact bytes when direct I/O requires alignment;
- optionally generate a packed layout only if measured read amplification or request fragmentation justifies the extra disk capacity;
- verify each loaded component against the original safetensors byte ranges.

### 7.3 KV ranges

From the pinned configuration, global KV is approximately:

`2 × 7 global layers × 8 KV heads × 128 head dim × bytes_per_element × context`

The 35 local layers add a fixed 512-token ring. The following analytical values include global KV plus that local ring, but exclude scale metadata, convolution/recurrent state, allocator padding, and other runtime state:

| Context per sequence | BF16 KV | FP8 codes, excluding scales |
| ---: | ---: | ---: |
| 65,536 | 1.8184 GiB | 0.9092 GiB |
| 131,072 | 3.5684 GiB | 1.7842 GiB |
| 262,144 | 7.0684 GiB | 3.5342 GiB |
| 1,048,576 | 28.0684 GiB | 14.0342 GiB |

This is why 65,536 context and one stream are the recommended launch point. The model's one-million-context capability remains available as a later, explicitly budgeted qualification target, not a silent startup assumption.

## 8. What “best of both worlds” can realistically mean

Disk streaming can provide the full model's capacity with a smaller resident footprint and near-resident behavior when the active expert working set has strong reuse. It cannot guarantee datacenter-class speed on novel or diffuse routes.

For layers 3–41, zero-reuse serial decode has the following approximate compulsory payload:

`39 layers × 6 experts/token × 13.5 MiB = 3.08496 GiB/token`

With hit rate `h` and measured uncached SSD throughput `S` in GiB/s, the storage-only upper bound is:

`tokens/s <= S / (3.08496 × (1 - h))`

At an illustrative 4 GiB/s:

| Expert hit rate | I/O-only ceiling |
| ---: | ---: |
| 0% | 1.30 tok/s |
| 50% | 2.59 tok/s |
| 80% | 6.48 tok/s |
| 90% | 12.97 tok/s |
| 95% | 25.93 tok/s |
| 99% | 129.66 tok/s |

These are sensitivity calculations, not expected Inkling-Small results. Read latency, synchronization, compute, thermal throttling, other tenants, and imperfect batching lower the real rate. Prefetch overlaps latency but cannot remove mandatory cold bytes. [26] [28]

A 90% hit target is therefore materially different from 95% or 99%. Route profiling must report per-layer hits and cold bytes, not just aggregate cache size.

## 9. Proposed single-Spark memory contract

This is a candidate configuration schema, not a claim that these flags already exist.

| Field | Initial value | Purpose |
| --- | ---: | --- |
| Model revision | `b6a9953…` | Immutable source of tensor extents |
| World size | 1 | No TP=2 fallback |
| Process budget | 96 GiB | Conservative initial whole-engine allowance |
| Emergency free-memory floor | 12 GiB | Host protection; fail/admission pause rather than freeze |
| Expert pool | 48 GiB | Starting cache, not a tuned optimum |
| Context | 65,536 tokens | Explicit initial deployment limit |
| Parallel sequences | 1 | Decode qualification first |
| KV | BF16 initially | Exact baseline; evaluate FP8 separately |
| MTP | Off | Reduce resident payload and variables |
| Resident experts | Layer 2 + shared | Avoid BF16 layer-2 and every-token shared-expert reads |
| Streamed experts | Layers 3–41 only | Uniform NVFP4 extent layout |
| Prefill/decode pools | Shared budget, phase-aware leases | No duplicate full-model allocations |

A planning-only host allowance using 12 GiB runtime headroom, 4 GiB I/O/scratch, 2 GiB state allowance, and a 12 GiB emergency reserve is:

| Expert pool | Illustrative total host allowance |
| ---: | ---: |
| 16 GiB | 69.23 GiB |
| 32 GiB | 85.23 GiB |
| 48 GiB | 101.23 GiB |
| 64 GiB | 117.23 GiB |

The 64 GiB row is too close to a roughly 121 GiB live system envelope for an untested runtime. Start at 48 GiB, measure the real high-water mark, and return only verified headroom to the pool. The runtime allowance in this table is not a measurement.

The production admission formula should be:

`pool = min(user_pool_cap, available_budget - fixed_resident - runtime_peak - state - staging - prompt_cache)`

The process must refuse admission if the required active-window union cannot fit or if the emergency floor cannot be preserved. A user-facing budget knob alone is not a memory guard; monitor `MemAvailable`, native allocations, RSS/cgroups, and actual high-water state throughout prefill and decode.

## 10. Implementation architecture for tensorfold-spark-suite

### 10.1 Control plane: suite responsibilities

Keep these outside token-critical loops:

- source/model/container provenance;
- immutable recipe manifest;
- checkpoint index/header inspection;
- memory-plan calculation and admission;
- route-trace collection coordination;
- offline hot-set and per-layer allocation search;
- benchmark orchestration and report generation;
- health checks, memory watchdog, cancellation, and rollback;
- default-off feature gating.

### 10.2 Native engine: token-critical responsibilities

Implement these inside TensorFold, not in the Python manager:

1. `ExpertExtentManifest`: immutable per-layer/per-expert component descriptors.
2. `ExpertSlotPool`: persistent slots sized to native packed expert layouts.
3. `ExpertLease`: demand, forecast, read, and GPU-consumer ownership.
4. `ExactRouteExecutor`: actual top-k route, complete union admission, native arithmetic.
5. `DirectReader`: aligned `pread`/direct-I/O reads, short-read detection, cancellation, and byte counters.
6. `CLOCKResidency`: second-chance hits, safe eviction, and per-layer accounting.
7. `BoundedPrefetch`: next-layer forecast or route-history hints with exact fallback.
8. `PhasePlanner`: prefill expert-union grouping and serial-decode persistence.
9. `NativeTelemetry`: hits/misses by layer, cold bytes, I/O latency, prefetch usefulness, evictions, stalls, and memory high-water.

No read failure may expose partial bytes or publish a token. No predicted route may replace the actual route. No cache policy may change top-k or select a resident substitute.

### 10.3 Inkling-Small-specific admission

Do not rename the Flash-Next recipe and assume it works. Inkling-Small needs native support for:

- its multimodal/config architecture and exact tensor mapping;
- hybrid local/global attention and short-conv state;
- its `w13`/`w2` NVFP4 packed layout, scale tensors, accumulation order, and output rounding;
- shared-expert and router semantics;
- embeddings/output scaling and all vision/audio boundaries selected by the deployment;
- optional MTP semantics and target verification.

Inkling-2-Mini support in MiaAI-Lab's recipe is based on an upstream pull-request head, not proof of mainline support for Inkling-Small. Treat Inkling-Small as a new qualification target. [34]

## 11. Delivery phases

### Phase 0 — restore a trustworthy source and baseline

- Identify the intended source revision for the existing addon or rebase it to a real upstream release.
- Make `tfstream sync`, patch apply, reverse, and host tests pass against the real clone rather than mocks alone.
- Re-run an existing resident Qwen Flash-Next recipe on one Spark and record baseline memory, quality, TTFT, TPOT, and throughput.

Exit gate: a clean pinned tree builds and the unchanged resident baseline passes its existing tests.

### Phase 1 — serial full-layer CUDA correctness

- Repair the current layer-major NVFP4 loader.
- Compare every selected expert's loaded bytes and native outputs against the resident loader.
- Test prefill, decode, cancellation, short reads, malformed descriptors, and memory-pressure refusal.

Exit gate: exact complete token arrays against the resident baseline at fixed settings, with no memory-floor breach. Do not use this mode as the final performance design.

### Phase 2 — per-expert slot cache

- Replace layer residency with persistent expert slots.
- Add CLOCK, leases, direct-read instrumentation, and prefill union grouping.
- Collect complete route traces including cache hits; separate prefill, decode, drafts, and concurrency.
- Replay traces to choose initial hot sets and nonuniform per-layer capacities.

Exit gate: exactness across hits, misses, eviction, repeated experts, prompt cuts, fresh/resumed processes, and concurrent/solo runs. Report cold/warm results separately.

### Phase 3 — bounded prefetch and tuning

- Add next-layer forecasts or history-based prefetch.
- Compare enabled/disabled under the same pool and workload.
- Sweep pool budgets in measured increments and optimize p50/p95/p99 TPOT subject to exactness and the emergency memory floor.
- Stop increasing the pool when memory headroom or p95 stalls cross the declared guardrail.

Exit gate: measured improvement over exact demand loading without increased memory violations or route changes.

### Phase 4 — Inkling-Small bring-up

- Generate and validate the extent manifest from revision `b6a9953…`.
- Launch text-only, 65,536 context, one stream, BF16 KV, MTP off, 48 GiB initial pool.
- Establish a layer-serial native reference and, where practical, compare against the official SGLang TP=2 deployment.
- Add FP8 KV, multimodal inputs, longer contexts, concurrency, and MTP one variable at a time.

Exit gate: complete greedy token arrays match the trusted reference; declared task suites pass; memory and cold/warm I/O reports are complete.

### Phase 5 — optional optimizations

Only after the exact path is stable:

- optional packed expert layout if original-extent reads are inefficient;
- lossless compression if it reduces measured end-to-end latency;
- quantized layer-2/shared/MTP tensors after calibration and task evaluation;
- CPU execution for selected experts after Grace/GB10-specific measurements;
- additional domain-specific hot-set profiles.

## 12. Verification and benchmark contract

Every candidate recipe must record:

- model, engine, drafter, patch, and manifest hashes;
- host OS, driver/CUDA, storage device, filesystem, free disk, and thermal/power conditions;
- exact resident/streamed tensor classes and precision;
- configured and measured memory for every component;
- context, prompt lengths, output lengths, batch/concurrency, sampler, seed, and draft settings;
- cold and warm TTFT, prefill tokens/s, TPOT, decode tokens/s, and p50/p95/p99 stalls;
- expert hit/miss rates per layer, cold bytes/token, actual uncached read bandwidth, and prefetch accuracy/usefulness;
- maximum RSS/native allocation, minimum `MemAvailable`, and memory-floor violations;
- complete output hashes or token-array comparisons, not a nonempty common prefix.

Required correctness cases include cache hits, misses, eviction under pressure, full-layer prefill unions, duplicate experts, wrong forecasts, short/corrupt reads, cancellation, restart, prompt-cache hits, draft/plain, and multimodal boundaries where enabled.

A tiny smoke test or successful server response is not evidence of model quality. Run the model's relevant language, reasoning, long-context, and multimodal suites for each lossy option. FP8 KV and attention results belong in a separate quality/performance comparison.

## 13. Decision and remaining gaps

Recommended decision: proceed, but as a staged native-engine project rather than an immediate Inkling-Small production recipe.

The strongest near-term testbed is the existing Qwen Flash-Next CUDA recipe because it already has a resident one-Spark reference and native NVFP4 support. Inkling-Small should follow after per-expert caching is proven there.

Open gaps:

- No actual Spark memory, SSD, quality, or throughput measurement has been performed.
- The current addon's pin and patch are not deployable as checked.
- Native Inkling-Small TensorFold support has not been implemented or verified.
- Actual runtime high-water memory can exceed checkpoint-derived allowances.
- Route locality is workload-dependent and cannot be inferred from model architecture alone.
- A one-million-token context may require trading substantial pool capacity for KV/state.
- Recipe repository licenses do not replace model or drafter licenses. For example, the pinned GLM config identifies its default DFlash2 draft as CC BY-NC-ND-4.0; commercial use needs a different draft or explicit rights review. [33]

The engineering target is achievable in principle because the streamable set is large, uniform, and directly addressable. The performance target remains empirical: high reuse can approach resident behavior; poor reuse will be SSD-bound.

## Addendum: JRB's GGUF post and the revised route

JRB's post reports DeepSeek-V4.1-Flash-1214, a roughly 750B model, generating on one 128 GB DGX Spark with Unsloth's UD-Q2_K_XL GGUF. The author explicitly says “not fast” and does not publish a reproducible command or throughput result in that post. It is evidence of a working generation, not a performance or quality receipt.[37]

The publisher's current guide explains the supported mechanism behind this class of deployment:

- UD-Q2_K_XL is 334.8 GB in total and includes a 135.2 GB Q5_K Engram table in its final shard.[38][45]
- Engram rows are read on demand with `mmap` and lazy tensor loading rather than keeping the whole table resident.
- The MoE weights use an LRU cache so only part of the expert set must be resident.
- Unsloth recommends approximately 86 GB of combined RAM + VRAM for this quant, leaving room for runtime/context on a 128 GB unified-memory machine.[38]
- Current llama.cpp also exposes explicit `--cpu-moe`, `--moe-cache-mib`, `--load-mode`, and `--lazy-mode` controls; these must be pinned and measured rather than assumed to be free performance.[39]

This is close to our original objective: a fixed unified-memory envelope, cold data on SSD, hot experts cached, and full model arithmetic retained. An independent earlier llama.cpp recipe also documents why forcing mmap matters on GB10 and records only 2.8 tok/s on a different Q2_K build, reinforcing that “it runs” and “it is fast” are separate claims.[44]

### Direct comparison

| Route | Model/format | Resident strategy | Evidence and fidelity | Engineering implication |
| --- | --- | --- | --- | --- |
| JRB-style GGUF offload | DeepSeek-V4.1-Flash-1214 UD-Q2_K_XL | Engram on SSD + MoE LRU + bounded resident memory | Working post; Unsloth reports 91.5% Wiki and 93.3% long-context top-1 agreement for the quant, not JRB's task results.[37][38] | Best evidence that an oversized GGUF can be served below file size with existing llama.cpp mechanisms. |
| Original Inkling-Small NVFP4 plan | 159.008 GiB official NVFP4 checkpoint | 23.225 GiB fixed payload without MTP + 131.625 GiB routed experts streamed | Higher-precision official NVFP4 path; no one-Spark TensorFold implementation yet | Highest engineering cost; keep as the higher-fidelity research lane. |
| Unsloth Inkling-Small GGUF | UD-Q2_K_XL, 87.9 GB | Potentially fully resident on one Spark; no expert streaming required for capacity | Existing GGUF artifact and llama.cpp guide; Unsloth reports about 81% top-1 retention for its dynamic 2-bit family, so quality evaluation is essential.[40][41] | Fastest route to a working Inkling-Small baseline with substantial KV/runtime headroom. |
| Baekpica Inkling-Small mixed quant | MQ85GB, 79.844694 GiB | Fully supported by the specific `ds4-dfm-rs` native path | Reported 452.58 tok/s prefill and 13.07 tok/s decode at 8K + 64, MTP off; extended diagnostic top-1 agreement 0.920 and KL 0.146076. No 64K throughput claim.[42][43] | Strong explicit-backend baseline with published one-GB10 evidence; it is not compatible with stock llama.cpp's layout contract. |

### Revised implementation order

1. Qualify an explicit resident GGUF backend for Inkling-Small before continuing the native NVFP4 streaming implementation. Start with UD-Q2_K_XL or MQ85GB, 32K context, one stream, MTP off, and a conservative process budget. Measure the real high-water mark before increasing context to 64K or enabling drafts/multimodal inputs.
2. Keep backend identity explicit in the suite: `llama.cpp`, `ds4-dfm-rs`, and TensorFold are separate recipes and must not be presented as interchangeable engines.
3. Benchmark resident GGUF quality and speed against the same prompts and acceptance gates. Compare Q2_K_XL, MQ85GB, and a higher-quality GGUF rung only after memory admission is measured.
4. Retain the official NVFP4 expert-streaming design as the higher-fidelity lane. Its value is preserving the official NVFP4 tensor allocation rather than accepting the larger quality loss of a 2-bit resident build.
5. Reuse JRB-style GGUF offloading for models whose selected quant still exceeds the unified-memory envelope. Use the same suite-level memory guard, route/cache telemetry, cold/warm benchmark split, and exactness checks designed for the native lane.

The practical “best of both worlds” is therefore two explicit recipes: a fast-to-deploy resident GGUF recipe for ordinary use, and an optional higher-fidelity streaming recipe for workloads where its measured quality advantage justifies the SSD traffic and engineering cost.

## Second addendum: MiaAI's direct DeepSeek TensorFold recipe

MiaAI-Lab now publishes the exact native route for DeepSeek-V4.1-Flash-1214 on one Spark at revision `b08c3201e943558f85cfce5b90d933b53051b542`. For this model, this recipe—not GGUF—is the appropriate starting point for our TensorFold suite.[46]

### What it contains

- Upstream `ashhart/TensorFold` `dsv41-serve` at `83b5b7f186570f74066f31454b43f499d54a8628`, Zig 0.17.0, `sm_121`, plus 102 upstream patches.[48]
- A prequantized EXL3 `mul1` 1.55 bpw safetensors checkpoint totaling 108.475 GiB: 104.715 GiB text backbone, 2.856 GiB adaptive DSpark, and 0.904 GiB BF16 vision/image-routing tensors.[47]
- Approximately 107.6 GiB loaded resident weights, with external FP8 Engram tables retained separately and packed for NVMe O_DIRECT streaming.[46][49]
- Full 1M context, a shared 1M-position 5-bit MLA KV pool with four slots, DSpark, and embedded native streaming BF16 CUDA Vision.
- Aggressive memory work: bounded program caches, temporary planning arenas, reduced expert-row scratch, lazy DSpark host mirrors, aliased scratch, CUDA-VMM-paged RoPE, and `spark-attic` display-carveout allocations.

The current recipe README reports 34.0 tok/s single-stream decode and 59.8 aggregate tok/s at four streams, with 2,058.2 tok/s prefill at 4K. These are upstream measurements under its stated sampling and host conditions, not independently reproduced results.[46]

The published quality evidence is much stronger than the GGUF post: 93.43% top-1 agreement and 0.05035-nat KL on its held-out assistant panel, plus 76.28% versus 77.20% macro accuracy against the 2.9 bpw two-Spark recipe on 619 standardized problems.[46][47]

### Conversion implication

This recipe does not use NVIDIA Model Optimizer. It downloads MiaAI's already quantized EXL3 safetensors checkpoint and uses `tf-dsv41-engram-pack` to prepare the original external Engram shards. `prepare-tp1.sh` validates EXL3/mul1 metadata but does not quantize the base model.[49]

Therefore:

- For DeepSeek-1214 deployment, pin and import this complete recipe rather than converting the Unsloth GGUF or invoking `tfconvert`.
- For producing our own equivalent checkpoint from source weights, add a separate EXL3/ExLlamaV3 conversion lane. Our current ModelOpt NVFP4 addon does not generate this EXL3 package.
- For Inkling-Small, this is evidence of a reusable memory/serving pattern, not evidence of native Inkling or EXL3 support. The official Inkling NVFP4 checkpoint and its missing TensorFold family support remain a separate problem.

### Host and reproducibility caveats

The full 1M + DSpark + Vision profile is exceptionally tight: upstream reports only 3.82 GiB global-minimum free memory on a dedicated headless host with `spark-attic`, `kho=off`, kernel compaction, no desktop, and no other workloads. Its own fallback knobs are `VISION=0`, `DRAFTS=0`, or a 512K context/pool. We should qualify a reduced profile first rather than beginning with this zero-margin configuration.[46]

The default also sets `EXPERT_TOPP=0.85`; treat the resulting deployment as a measured quality/performance configuration, not assumed bit-exact source-model execution.[48]

Our import should strengthen provenance beyond the current preparation script:

- Pin the Hugging Face EXL3 model revision explicitly; `prepare-tp1.sh` currently downloads `MODEL_REPO` without a model-revision argument.
- Verify the published `SHA256SUMS` and external Engram checksums automatically, not only shard presence/size and quantization metadata.
- Pin the base container by digest and retain all 102 patch hashes.
- Review `spark-attic` and host kernel changes separately; never apply them silently to a shared workstation.
- Keep the recipe experimental until its engine build and reduced-profile qualification pass on our Spark.

One host-side test in the cloned `b08c3201` revision, `test_eaq_v1_is_the_default`, currently fails because it expects an `EAQ_V1_1` default absent from `config.sh`; another test was skipped because it requires Hugging Face access. This does not disprove the published hardware results, but it is another reason to qualify the import rather than promoting it directly to the preferred router profile.

## Third addendum: budgeted EXL3 expert streaming for DeepSeek

MiaAI's resident EXL3 recipe is the correct baseline, but its Engram streaming alone does not solve our allocated-budget objective. The backbone's routed experts remain fully resident, which is why the complete recipe still depends on aggressive host reclamation and a small free-memory margin. The improvement is a second, independent stream for the routed EXL3 experts.

### Measured EXL3 storage split

All 88 safetensors headers were inspected at immutable model revision `79cfc0c795b7a4035e0ea4f74bc79d8fd47cb7a0`. The configuration and index contain 40 MoE layers, 384 routed experts per layer, top-6 routing, and one shared expert.[50][51]

| Tensor class | GiB | Budget-mode placement |
| --- | ---: | --- |
| Routed backbone experts | 98.7178 | Disk-backed extent pool; retain only the budgeted resident subset |
| Non-routed backbone + shared experts | 6.1335 | Always resident |
| DSpark, including its routed experts | 2.8564 | Resident initially to avoid a second latency-sensitive stream |
| Vision/image routing | 0.7671 | Resident when enabled |
| Fixed checkpoint payload before routed-expert pool | 9.7571 | Resident |

Each MoE layer occupies 2.46795 GiB. Individual experts are variable-sized, averaging 6.581 MiB and ranging from approximately 4.261 to 10.589 MiB across the mixed-width allocation. Each expert has 12 separately indexed components: `mul1`, `suh`, `svh`, and `trellis` for each of `w1`, `w2`, and `w3`.

This means no requantization and no ModelOpt conversion are needed. The streamer must load the original EXL3 component bytes into the native layout expected by the existing `mul1` CUDA kernels. The current Flash-Next/NVFP4 addon cannot be reused as an EXL3 loader; only its control-plane and cache concepts transfer.

### Allocation contract

Define `B` as the complete native engine high-water budget, not just a weight limit. Then:

`expert_pool = align_down(B - 9.7571 GiB - measured_KV/runtime - stream_staging)`

The allocator must include the 1M KV mode, selected stream count, DSpark/vision state, native workspaces, prompt/program caches, Engram staging, expert descriptors, and emergency headroom. It must refuse admission if the complete active-window union cannot fit; it must never silently reduce top-k or select a different resident expert.

Illustrative budgets below reserve 14 GiB for KV/runtime/stream staging and round the pool down to 8 GiB. This 14 GiB allowance is a planning assumption to replace with native measurements, not a guaranteed runtime footprint.

| Engine budget `B` | Routed-expert pool | Illustrative total |
| ---: | ---: | ---: |
| 64 GiB | 40 GiB | 63.76 GiB |
| 72 GiB | 48 GiB | 71.76 GiB |
| 80 GiB | 56 GiB | 79.76 GiB |
| 88 GiB | 64 GiB | 87.76 GiB |
| 96 GiB | 72 GiB | 95.76 GiB |

A full single-layer prefill union requires 2.46795 GiB before staging; two layers for alternating prefill I/O require 4.93589 GiB. That is an absolute mechanism floor, not a recommended decode cache. Production admission should require a larger workload-specific minimum and should reserve enough slots/bytes for every in-flight expert lease.

Under this design, `spark-attic`, desktop removal, `kho=off`, and `compact_memory` are optional capacity tools rather than correctness requirements. A desktop or another workload simply reduces the budget admitted by the planner. Startup must fail cleanly when the selected context/concurrency/features cannot fit the user budget.

### Native implementation required

1. Generate an immutable EXL3 extent manifest from the pinned index and shard headers. Record all 12 component extents, shapes, widths, checksums, and native layout requirements for each `(layer, expert)`.
2. Add a byte-budgeted VMM arena with variable-size/size-class allocations. A fixed 10.589 MiB slot for every expert would waste substantial pool capacity because the mixed-width experts are not uniform.
3. Keep a persistent `(layer, expert) -> allocation` map across tokens, CLOCK eviction, and demand/read/GPU-consumer leases. Never evict bytes still in flight.
4. Load all 12 components before publishing an expert. Use aligned direct reads or `preadv`; benchmark whether 12-component gather overhead justifies an optional packed-expert cache.
5. Unify Engram and expert I/O scheduling. Mia's patch 0046 already implements demand-first scheduling, stale-warm supersession, coalesced async warm-up, and bounded bulk admission; extend those priorities across both disk streams so prefetch cannot starve current tokens.[52]
6. Preserve DSpark and Engram behavior. Keep the 2.856 GiB DSpark payload resident initially, then evaluate a separate draft-expert tier only if the budget requires it.
7. Add allocation-level budget reservations. Mia's configurable server pressure thresholds and external memguard remain the last line of defense, but they do not replace a hard high-water allocator.[53][54]
8. On memory pressure, stop prefetch and new admissions first; at token boundaries evict unpinned experts and unmap VMM chunks; pause low-priority streams before approaching the external kill floor.

### Performance implication

The measured zero-reuse routed-expert traffic is 1.54247 GiB per generated token: 40 layers × top-6 × the actual per-layer mixed-width expert payloads.

At an illustrative 4 GiB/s of real uncached storage bandwidth:

- 90% expert hits give a 25.93 tok/s I/O-only ceiling.
- Approximately 92.37% hits are needed for a 34 tok/s I/O-only ceiling.
- 95% hits give a 51.87 tok/s I/O-only ceiling, above the resident recipe's reported 34 tok/s compute result.

These figures exclude Engram I/O and all compute, so the unified scheduler and real route locality determine whether resident-class performance is approachable. Cold or diffuse prompts will be slower. The original fully resident recipe remains the performance baseline, not a result the streamer automatically improves.

### Qualification sequence

- Import and run Mia's resident reduced profile first on the Spark.
- Add an opt-in serial full-layer EXL3 loader and compare its outputs and memory against the resident path.
- Replace layer residency with the persistent expert arena and exact per-expert loader.
- Test hits, misses, eviction, prefill unions, DSpark on/off, Engram concurrency, cancellation, fresh/resumed processes, and four-stream/solo behavior.
- Require complete token-array equality against the same resident EXL3 configuration before tuning performance.
- Measure high-water memory, minimum `MemAvailable`, cold/warm TTFT and decode, per-layer hits, expert and Engram bytes/token, and p50/p95/p99 stalls at each budget.
- Only after the 1.55 bpw path is correct, evaluate 2.5/2.9 bpw checkpoints under the same memory budget. Higher-bit experts trade more cold-read traffic for potentially better model fidelity.

This is how Mia's recipe helps without accepting its strict host envelope as the final design: it supplies the optimized resident EXL3 kernels, Engram I/O scheduler, VMM techniques, and memory guards; our new work adds the missing budgeted routed-expert residency layer.

## Sources

[1] https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold
[2] https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark
[3] https://github.com/MiaAI-Lab/GLM-5.3-Flash-1210-DGX-Spark
[4] https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold
[5] https://github.com/MiaAI-Lab/Nemotron-3.5-Bolt-TensorFold-DGX-Spark
[6] https://github.com/MiaAI-Lab/TensorFold/blob/main/docs/recipes/qwen3.8-flash-next.md
[7] https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark/blob/main/TensorFold/docs/recipes/fluid-subgraph-residency.md
[8] https://thinkingmachines.ai/model-card/inkling-small
[9] https://huggingface.co/thinkingmachines/Inkling-Small-NVFP4
[10] https://github.com/MiaAI-Lab/Inkling-Small-NVFP4-Dual-DGX-Sparks
[11] https://github.com/ashhart/TensorFold
[12] https://docs.nvidia.com/dgx/dgx-spark/hardware.html
[13] https://huggingface.co/thinkingmachines/Inkling-Small-NVFP4/blob/b6a99534467840620d411e4cd4ad5819b2610d9c/config.json
[14] https://huggingface.co/blog/thinkingmachines-inkling
[15] https://openmetal.io/resources/blog/fp4-checkpoints-tensor-cores-not-vram
[16] https://github.com/MiaAI-Lab/Ornith-1.5-122B-TensorFold
[17] https://github.com/ashhart/TensorFold/blob/main/docs/recipes/fluid-subgraph-residency.md
[18] https://github.com/ashhart/TensorFold/blob/main/docs/credits.md
[19] https://docs.sglang.ai/cookbook/autoregressive/ThinkingMachines/Inkling-Small
[20] https://recipes.vllm.ai/thinkingmachines/Inkling-Small
[21] https://arxiv.org/abs/2401.14361
[22] https://arxiv.org/pdf/2502.12224
[23] https://arxiv.org/abs/2207.00032
[24] https://arxiv.org/abs/2303.06865
[25] https://dl.acm.org/doi/10.1145/3719330.3721230
[26] https://arxiv.org/html/2609.18110v1
[27] https://arxiv.org/html/2610.01950
[28] https://github.com/ashhart/TensorFold/blob/main/docs/design/fluid-subgraph-residency.md
[29] https://arxiv.org/abs/2308.14352
[30] https://arxiv.org/abs/2402.07033
[31] https://huggingface.co/thinkingmachines/Inkling-Small-NVFP4/blob/b6a99534467840620d411e4cd4ad5819b2610d9c/model.safetensors.index.json
[32] https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/blob/4238157bcddc62d38cdab876be2eea94c8cca8aa/scripts/config.sh
[33] https://github.com/MiaAI-Lab/GLM-5.3-Flash-1210-DGX-Spark/blob/ccfc2be6681f76d3dcd9bc1e83865cccc8ec5a00/scripts/config.sh
[34] https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold/blob/fa47a7e065de169688586a31c24e97284dd3bedd/scripts/config.sh
[35] https://github.com/MiaAI-Lab/Nemotron-3.5-Bolt-TensorFold-DGX-Spark/blob/6b064a31dd47e4f959e9041d6129eb2bad830481/scripts/config.sh
[36] https://github.com/MiaAI-Lab/Ornith-1.5-122B-TensorFold/blob/0c8fd6a0d1e2ece7557978a7d8c3d96d137eb075/scripts/config.sh
[37] https://x.com/JRB_AI/status/2133284723485257852
[38] https://unsloth.ai/docs/models/deepseek-v4.1-flash
[39] https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
[40] https://huggingface.co/unsloth/Inkling-Small-GGUF
[41] https://unsloth.ai/docs/models/inkling
[42] https://huggingface.co/Baekpica/Inkling-Small-Mixed-Quant-GGUF
[43] https://github.com/Baekpica/ds4-dfm-rs
[44] https://github.com/vcruz305/DeepSeek-V4.1-Flash-GGUF-DGX-Spark-recipe
[45] https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-Q2_K_XL
[46] https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark
[47] https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark
[48] https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/b08c3201e943558f85cfce5b90d933b53051b542/scripts/config.sh
[49] https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/b08c3201e943558f85cfce5b90d933b53051b542/scripts/prepare-tp1.sh
[50] https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/79cfc0c795b7a4035e0ea4f74bc79d8fd47cb7a0/config.json
[51] https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/79cfc0c795b7a4035e0ea4f74bc79d8fd47cb7a0/model.safetensors.index.json
[52] https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/b08c3201e943558f85cfce5b90d933b53051b542/zig/patches-upstream/0046-dsv41-Engram-bounded-bulk-admission-demand-first-que.patch
[53] https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/b08c3201e943558f85cfce5b90d933b53051b542/zig/patches-upstream/0102-server-0091-configurable-memory-guard-thresholds-and.patch
[54] https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/b08c3201e943558f85cfce5b90d933b53051b542/scripts/memguard.sh
