# Expert Streaming Lane (`tfstream`) — Status and Audit

## Status: QUARANTINED (2026-12-15)

Every profile in `streaming.json` ships `enabled: false`. The control plane
(CLI, manager, receipts, lifecycle tests) is sound and tested, but the Zig
addon payload is not buildable against the pinned engine and must not be
presented as a feature until the rewrite below lands and `tfstream
verify-patch` reports `applies: true`.

This is a fail-closed decision made from evidence, not caution: the payload
was authored against an engine API that has never existed.

## What the lane is

An opt-in alternative to resident-MoE loading: keep decoder-layer expert
weights in the safetensors checkpoint, map them in on demand per layer, and
drop staging between layers, trading device memory for storage bandwidth on
186 GiB-class DGX Spark nodes. `bin/tfstream` owns the lifecycle
(`list`, `sync`, `verify-patch`, `apply [--reverse]`, `plan`, `preflight`,
`test`, `build`, `start`, `stop`, `status`) and never touches existing
recipes or engines; the engine change is gated at runtime by
`TF_FLASHNEXT_STREAM_EXPERTS=1` plus `TF_LOAD_DIRECT=1`.

## Forensics: why the payload is quarantined

The addon patch (`addons/tensorfold-expert-stream/tensorfold-expert-stream.patch`,
399 lines) touches five existing files plus one new file. Two independent
checks were run against a clean `tfstream sync` checkout of
`ashhart/TensorFold` at `4781e2836f6fe6b01ac423480585fc4cad151317`:

1. **Applicability.** `git apply --check --whitespace=error` fails every one
   of the five modified-file hunks (`cuda_prompt_load.zig:432`,
   `cuda_prompt.zig:109`, `cuda_batch.zig:960`, `cuda_batch_state.zig:627`,
   `cuda_rank_memory.zig:8`).
2. **Provenance.** `git log --all -S` over every ref for the patch's context
   lines finds **zero commits that ever contained them**:
   `world != 1 and world != 2 and world != 4`,
   `e.ngram = try ple.Ngram.init(alloc, io, cfg, store);`,
   `self.defer_moe_ipc = false;`, `loop: ?*const loop.Adapter,`.
   Only the 7-argument `mixed.load` call string exists anywhere (commits
   `68b047448`, `cf63ff641`, long superseded).

The new file `cuda_expert_stream.zig` (identical to the patch body, 245
lines) also calls APIs the pinned tree does not have: a 7-argument
`mixed.load` (real signature at `cuda_prompt_load.zig:450-451` is
9-argument, `stream.*` and `fused_bf16` included), a flat `wt.Store`
(reality: `NS(comptime S)` struct pattern), `store.dropStaging()` as a
method (reality: `dropStaging` lives inside the `wt` NS), and
`@import("sys")` for env reads (family idiom:
`platform.environment.read(bool, "TF_...", false)` — see `engine_load.zig:184`).

The original session recorded "patch applies cleanly"; that claim could not
have survived these two commands. It is exactly the failure
`StreamingManager.verify_patch()` now prevents: `make verify` runs
`tfstream verify-patch` on every check, and the test suite asserts the patch
is never reported usable while it does not apply.

## Rebase anchor map (real API at 4781e28)

For the rewrite — every anchor below was read from the pinned checkout:

| Concern | Reality at 4781e28 |
|---|---|
| expert load call | `cuda_prompt_load.zig:450-451`: `native_experts = try mixed.load(gpa, driver, stream.*, store, mlp_root, world, rank, cut != null, fused_bf16);` — 9 args; `:449` is the exl3 branch (`loadMixedRank`) |
| mixed experts module | `cuda_mixed_experts.zig` (74 ln): `pub fn NS` L3, `Owned` L22, `shared_width` L35/71, `pub fn load` L49 |
| weight store | `cuda_prompt_wt.zig` (587 ln): `NS` L10, `has` L330, `loaded` L122/194, staging drop lives at L120-196 |
| engine/prompt fields | `cuda_prompt.zig` (568 ln): `ngram: ple.Ngram` L88, `if (learned > 0)` L212, `e.store.loaded()` L213, `batch_k.deinit` L217/239, `pub fn model(e: *Engine)` L276 |
| batch hooks | `cuda_batch.zig` (572 ln): `try self.moeBlockKeep(lw, keep)` L543; `cuda_batch_state.zig` (599 ln): `pocket: ?MoeAdd` L558 |
| memory model | `cuda_rank_memory.zig` (166 ln): `pub fn NS(comptime S: flashnext_geom.Shape) type` L3, `estimate` L13-36 (`world != 1 and world != 2` L14, `wt.Store.open` L15, `dense_split.applies` L17), `tensorBytes` L38, `wt.hostOnly` L40; staging constant `cuda_modelopt_threads.zig:18` `staging_bytes = 192 << 20` |
| env reads | `platform.environment.read(bool, "TF_...", false)` (`engine_load.zig:184/251/537`) |

Rewrite acceptance, in order: patch passes `tfstream verify-patch`;
`zig build test-cuda-host` passes with the env off and on (`tfstream test`);
full `zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc` on a Spark;
then a GB10 qualification run before any `enabled: true`.

## Verified checkpoint pins

HF checkpoints referenced by profiles were verified via
`/api/models/<repo>/tree/<sha>` HTTP 200 (note: `/commit/<sha>` returns 404
for every repo, known-good included — do not trust that endpoint):

- `nvidia/Qwen3.8-Flash-Next-FP4-Local` @ `b9ce18a6887e18c089fdea8509a33e63429a3300` (stream profile)
- `LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4` @ `cfb4d6faf18e4cd5738649c5b4e941d691ef8f79` (HEAD drifted to `9f00b9b9…`; pin lags deliberately)
- `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `8108c1f477ea07125394e8be834696f6f9b13cfe` (HEAD `1589ebaa…`)

GLM-5.3-Flash candidates for a future `glm5_next` profile (verified 2026-12-15,
deliberately **not** added to `streaming.json` yet — see gate note):

- `nvidia/GLM-5.3-Flash-FP4-Local` @ `76348ddb2be2e35e39ecfc00e75dc07703f4f3d5` — QAD NVFP4, ~166 GiB, dual-Spark validated; uses lossless-compressed NVFP4 scale factors that current upstream vLLM cannot serve ⇒ blocked on engine support, not on us.
- `junmo-k/GLM-5.3-Flash-FP4-Local-MLX` @ `aea70cdb653b925a3fb4a0a6b0da7e96f91ed718` — 174.33 GiB; byte-preserving NVFP4 routed experts, mxfp8 (E4M3/E8M0/32) elsewhere.
- `EigenLabs/GLM-5.3-Flash-MLX-NVFP4-mtp` @ `8f740a1a5c24fcaa6b48fd93a62f40861ef272c7` — 169.23 GiB / 35 shards; `glm5_next` / `Glm5NextForConditionalGeneration`, 45 layers, 288 experts top-8, MTP layer 45.
- `LibertAIDAI/GLM-5.3-Flash-NVFP4` @ `03441d8b…` (175 GB, experts-only g16, BF16 activations) — **partial SHA on record; re-resolve the full revision before pinning anything to it.**

## Why GLM has no profile row yet

`_validate()` admits exactly one engine family today: `qwen4_exp` + `nvfp4`
(the only path the Zig payload attempted). Adding `glm5_next` rows would
either crash validation or require weakening that gate before any GLM
streaming code exists — both are over-claims. The family whitelist is
extended together with a real `glm5_next` loader, not before it. MLX-channel
GLM models belong to `modelctl`/`recipes.json`, not to `tfstream`.

## DeepSeek profiles

Both DeepSeek-V4.1-Flash-1214 rows stay `enabled: false` with
`adapter-required` statuses. The layouts they record (NVFP4 E2M1 codes with
E4M3 scales per 16 and FP32 `weight_scale_2`; the W4A16 1.0-sentinel
`input_scales` rule; marlin-only MoE backend; forbidden flashinfer
cutlass/trtllm backends; Engram MXFP4 E2M1/E8M0 per 32 on layers 1 and 14)
are the acceptance spec an adapter must satisfy; they are deliberately not
called support.

## Operator notes

- `tfstream` never auto-applies: `sync` → `verify-patch` → `apply` are three
  separate, auditable steps; `apply` refuses on any revision drift and
  writes `state/tfstream/addon-receipt.json`.
- `verify-patch` is read-only and reports `checked: false` (with
  "run tfstream sync first") until `sources/` exists, so CI without a synced
  engine never hides a broken patch nor requires network.
- `start` refuses disabled profiles; env is hard-limited to the two
  documented variables; at most one profile may be enabled.
- This box has no `zig` and no CUDA device; `test`/`build`/`start` are
  Spark-host operations. On this machine, only `list`, `sync`,
  `verify-patch`, `plan`, and `preflight` are meaningful.
