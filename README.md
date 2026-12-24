# TensorFold Spark Suite

A unified control plane for TensorFold-native DGX Spark recipes. It pins each
recipe to a known commit, runs the recipe's own audited `start`/`stop` flow, and
records which profile is active without hiding the recipe-specific behavior.

## Why the engine lines are not merged into one

The selected MiaAI-Lab recipes do not all target the same TensorFold lineage.
Some are on Ash Hart's upstream, while others use family-specific branches and
patch stacks for DeepSeek, Inkling, GLM, Flash Next, and Qwen4. Forcing all of
them onto one engine would be an untested port. This suite therefore preserves
the exact recipe pin and patch stack for each model, while making source pins,
updates, and operations auditable. It does not silently rewrite any recipe.

The pinned upstream channel is TensorFold `v1.4.2`, commit
`4781e2836f6fe6b01ac423480585fc4cad151317`.

## Hermes logical-model router

`router.json` adds a deterministic CPU control plane above the existing recipe
and direct-model managers. Hermes needs one OpenAI-compatible provider at
`http://127.0.0.1:9000/v1`; it selects logical model IDs rather than engine
locations. The shipped configuration exposes exactly four:

| Logical model | Initial backend |
|---|---|
| `local-fast` | Qwen3.5-2B MLX 4-bit through pinned TensorFold on port 8081 |
| `local-model` | Qwen3.8-27B NVFP4 through pinned TensorFold on port 8888 |
| `glm-5.3-flash` | GLM-5.3-Flash 1210 single-Spark EXL3 2.5bpw with DFlash2 4-bit through the pinned MiaAI-Lab recipe on port 8888 |
| `billion-context` | The existing, unmanaged TensorFold route on port 8787 |

Run the router in the foreground:

```bash
./bin/tfspark router list
./bin/tfspark router plan local-model
./bin/tfspark router activate local-fast
./bin/tfspark router status
./bin/tfspark router serve
```

Point Hermes's custom OpenAI-compatible provider at
`http://127.0.0.1:9000/v1` with `api_mode: chat_completions`, then select
`local-fast`, `local-model`, or `billion-context`. `GET /v1/models` returns every
logical model ID defined in `router.json`, four in the shipped configuration.
The router rewrites each logical ID to the backend's actual
served model name and proxies other JSON `/v1/*` request paths. Streaming
responses are forwarded without buffering the whole reply.

The deployment policy is:

- One large model is admitted initially, within the configured 128 GiB total
  and 16 GiB reserve. `memory_gib` values are admission budgets, not benchmark
  claims; replace them with measured resident footprints where available.
- Activation is serialized through `state/router.lock`. `router plan` shows the
  exact target, memory result, and proposed stops without executing them.
- An `accepted: false` replacement cannot displace a working deployment without
  an explicit `--force`. Acceptance is an operator gate after external
  benchmarking; this increment does not fabricate or run benchmark evidence.
- Failed starts restore the previously stopped deployments where possible and
  report rollback failures explicitly.
- `external` deployments are never started or stopped by the router. A healthy
  unmanaged backend that blocks admission must be stopped explicitly by its
  owner. The shipped port-8787 reservation is deliberately conservative.
- Backend order in each logical model's `backends` list is the deterministic
  priority order. A healthy external peer can therefore precede a local
  deployment for opportunistic reuse.
- Existing `tfspark start`, `tfspark stop`, and `tfspark model ...` behavior is
  unchanged. Router state is separate and stored in `state/router.json`.

Each deployment has its own `engine.name`, `engine.revision`, and optional
absolute `engine.binary`. Different models can therefore use different
TensorFold revisions or other engines. `command` deployments accept explicit
argv-based start/stop commands for Docker, llama.cpp, vLLM, SGLang, or another
OpenAI-compatible server; any declared Docker image must be pinned by SHA-256
digest. No shell interpolation is used.

The canonical model library is `router.node.library_root`, initially
`/opt/tfspark/model-library`. You can keep that root, move it below the suite
root, or point it anywhere else with an absolute path. At runtime, override it
with `--library-root` or the `TFSPARK_LIBRARY_ROOT` environment variable; the
environment variable must be absolute, while the CLI override may be relative to
the suite root. Direct launches receive `HF_HOME` and `HF_HUB_CACHE` below the
active library root. Install the configured engine binary and pull models into
that library before activation. `command` deployments can use `{library_root}`,
`{model_path}`, `{HOST}`, `{PORT}`, `{deployment_id}`, and `{served_name}`
placeholders in argv, cwd, and environment values.

The listener is loopback-only by default. Binding a non-loopback address is
refused unless `router.node.allow_remote_access` is explicitly enabled after
network access controls are in place. The current HTTP proxy handles JSON
OpenAI-compatible requests; multipart audio/image endpoints are future
extensions, not claimed support in this increment.

## Versioned deployment recipes

`modelctl` preserves the full tested deployment recipe—not just an engine
version. A recipe records the engine commit, container image/digest, recipe
source commit, checkpoint revision, quantization, kernel/runtime settings,
startup parameters, and qualification evidence. See `MODELCTL.md` for the
workflow.

The router can consume modelctl's decision without owning it:

```json
{
  "backends": ["current-deployment", "candidate-deployment"],
  "channel": "qwen38-flash-next"
}
```

Each backend may declare a `recipe_id`. If `deployment-channels.json` marks a
qualified candidate preferred, the router targets it on the next activation. It
refuses an unqualified preferred recipe rather than silently falling back. This
keeps model installation, build, benchmarking, and version preference in
modelctl while the deterministic orchestrator keeps memory admission, routing,
and lifecycle.

## Included profiles

| Profile | Sparks | Source recipe |
|---|---:|---|
| `deepseek-v4.1-flash-1017-tp2` | 2 | DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks |
| `glm-5.3-flash-1210-single` | 1 | GLM-5.3-Flash-1210-DGX-Spark |
| `glm-5.3-flash-1210-tp2` | 2 | GLM-5.3-Flash-1210-DGX-Spark |
| `glm-5.3-flash-1104-tp2` | 2 | GLM-5.3-Flash-DGX-Sparks-1104 |
| `inkling-2-mini-single` | 1 | Inkling-2-Mini-DGX-Spark-TensorFold |
| `inkling-2-small-tp2` | 2 | Inkling-2-Small-DGX-Sparks |
| `nemotron-3.5-bolt-single` | 1 | Nemotron-3.5-Bolt-TensorFold-DGX-Spark |
| `ornith-1.5-122b-single` | 1 | Ornith-1.5-122B-TensorFold |
| `qwen3.8-flash-next-single` | 1 | Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold |
| `qwen3.8-flash-next-tp2` | 2 | Qwen3.8-Flash-Dual-DGX-Sparks-TensorFold |
| `qwen3.8-flash-next-nvfp4-tp2` | 2 | Qwen3.8-Flash-Dual-DGX-Sparks-TensorFold |
| `qwen4-35b-fp8-single` | 1 | Qwen4-35B-FP8-DGX-Spark |

Related TensorFold-native recipes that are intentionally excluded here:
`Qwen3.8-27B-DGX-Spark-TensorFold` uses Python TensorFold 0.6.0 rather than the
native engine. Superseded, non-TensorFold, and TP>2 recipes are outside this
suite. See `ENGINE_MATRIX.md` for exact engine pins and exclusions.

### Research status and non-included candidates

Research-only candidates are not launch profiles, router backends, or qualified
deployments. They are not present in `recipes.json`, `source-lock.json`, or
`router.json`. The current research report covers DeepSeek V4.1 Flash 1214 on
one Spark, Inkling-Small alternatives, and a budgeted EXL3 routed-expert
streaming design:

`docs/research/miaai-tensorfold-single-spark.md`

In particular, the MiaAI-Lab `DeepSeek-V4.1-Flash-1214-One-DGX-Spark` recipe is
a research candidate. It uses a prequantized EXL3 safetensors checkpoint and a
family-specific TensorFold patch stack; it does not use GGUF or the `tfconvert`
ModelOpt/MLX path. GGUF alternatives discussed in that report belong to separate
llama.cpp or other non-TensorFold runtimes. This suite does not include or
launch them. See `CONVERSION.md` and `ENGINE_MATRIX.md` for the exact support
boundaries.

`glm-5.3-flash-1210-single` and `glm-5.3-flash-1210-tp2` use the 1210
checkpoint's DFlash2 drafter, pinned to
`incoai/GLM-5.3-Flash-DFlash2@bf582e4eacc1810f76656d1811693ff6c6737d2a`. That
drafter is CC BY-NC-ND 4.0, which is accepted for this deployment; if the use
changes to commercial, switch `DRAFTER=mtp` or `DRAFTER=none` in the recipe.

## Direct TensorFold models

The suite can also launch checkpoints directly with the installed TensorFold
binary, without a recipe-specific source checkout. This is useful for models that
are supported by TensorFold but do not yet have a full MiaAI-Lab recipe in this
suite, including smaller Qwen3.5 checkpoints. Model compatibility still depends
on the TensorFold build you point the suite at.

Run:

```bash
./bin/tfspark model list
./bin/tfspark model show qwen3.5-0.8b-mlx4
./bin/tfspark model prepare qwen3.5-0.8b-mlx4
./bin/tfspark model prepare qwen3.5-0.8b-mlx4 --print-command
./bin/tfspark model start qwen3.5-0.8b-mlx4
./bin/tfspark model status
./bin/tfspark model stop qwen3.5-0.8b-mlx4
```

The included direct models are:

| Model | Qualification | Notes |
|---|---|---|
| `qwen3.5-0.8b-mlx4` | experimental | Same qwen3_5 family as the qualified 2B checkpoint, but not yet listed in upstream's GB10 supported-models table. Treat as experimental until locally validated; text-only here, with no vision qualification claimed. |
| `qwen3.5-2b-mlx4` | GB10 | Upstream documents this MLX-only checkpoint on one GB10; its geometry admits no NVFP4 path and this checkpoint has no MTP weights. |
| `qwen3.8-27b-mlx4` | GB10 | Upstream documents this checkpoint and its DFlash2 drafter on one GB10. |
| `qwen3.8-27b-nvfp4` | GB10 | Upstream's ModelOpt NVFP4 checkpoint with its built-in MTP head on one GB10. |
| `nemotron-3.5-lightning-30b-a3b-mlx4` | GB10 | Upstream documents this checkpoint and its bundled MTP head on one GB10. |
| `nemotron-3.5-lightning-30b-a3b-nvfp4` | GB10 | Upstream's NVFP4 checkpoint with the MTP head on one GB10. |
| `qwen3.8-flash-next-mlx4-mtp` | GB10 | Upstream's MLX 4-bit checkpoint with the MTP head on one GB10. |
| `qwen3.6-35b-a3b-mlx4-mtp` | GB10 | Upstream documents this checkpoint and its MTP layer on one GB10. |
| `qwen3.6-35b-a3b-nvfp4-mtp` | GB10 | Upstream's NVFP4 checkpoint with its MTP layer on one GB10. |
| `gemma-4-31b-it-mlx4` | GB10 | Upstream documents this checkpoint and DFlash drafter on one GB10 on CUDA; no TensorFold-qualified NVFP4 variant is documented. |
| `lfm2.5-24b-a2b-mlx4` | GB10 | Upstream documents the 4-bit export on one GB10; no TensorFold-qualified NVFP4/drafter variant is documented. |

Both-format coverage is included only where TensorFold documents or admits it on
one or two GB10s. Qwen3.8 Flash Next uses the direct MLX/MTP entry on one Spark
and `qwen3.8-flash-next-nvfp4-tp2` on two. The suite does not invent NVFP4,
MTP, or DFlash2 variants for checkpoints whose geometry or published weights do
not support them. Gemma's published drafter is DFlash, not DFlash2.

Direct models run `tensorfold serve` in the background and write logs under
`state/model-logs`. They default to `127.0.0.1:8888`. If the TensorFold binary is
not on `PATH`, point the suite at it with `TENSORFOLD=/path/to/tensorfold`. You
can inspect the exact command first with `--print-command`, or run it in the
foreground with `--foreground`. To override a serve flag, use `--set`; the
supported keys are `PORT`, `HOST`, `NAME`, `CONTEXT`, `PARALLEL`, and
`MAX_TOKENS`, for example:

```bash
./bin/tfspark model start qwen3.5-0.8b-mlx4 --set PORT=9000
```

Direct-model state is separate from recipe-profile state, so the suite does not
automatically stop a recipe before starting a direct model. If both would use
port `8888`, stop the other one first or give the direct model a different port.

To add another model, add an entry to `models.json` with a pinned `pull`
command and the exact `tensorfold serve` arguments you want. The suite does not
infer model types or silently download anything at start time. Gated or private
Hugging Face repositories still need your Hugging Face token in the environment;
the suite does not read, print, or store that token.

## Checkpoint conversion

`tfconvert` wraps NVIDIA Model Optimizer and `mlx-lm` for safetensors-to-NVFP4
and safetensors-to-MLX-affine conversion. It also inspects GGUF metadata, but it
refuses to pretend that arbitrary GGUF files can be losslessly converted back to
the original HF weights.

```bash
./bin/tfconvert inspect /data/ai/models/source
./bin/tfconvert support
./bin/tfconvert plan /data/ai/models/source --target mlx --output /data/ai/models/source-mlx4
./bin/tfconvert verify /data/ai/models/source-mlx4 --target mlx \
  --tensorfold /opt/tfspark/engines/tensorfold-v1.4.2/bin/tensorfold
```

Conversion does not prove that TensorFold has the model-specific kernels. Use
the `tensorfold info` admission check and then `modelctl` qualification before
calling a converted model GB10-ready. See `CONVERSION.md` for NVFP4 calibration,
MLX family group sizes, local model registration, and the exact support limits.

## Requirements

- One or two NVIDIA DGX Spark nodes (GB10, `sm_121`), depending on profile.
- Linux with Docker, Git, Bash, Python 3.9 or later, and the recipe's model
  cache/preparation requirements.
- `shellcheck` for the `make lint` step of `make check`.
- SSH key access from the API head to each worker for TP=2 profiles.
- The model and drafter checkpoints expected by the selected recipe.
- For `qwen4-35b-fp8-single`, TensorFold source image `tensorfold:source`, as
  built by that recipe's `scripts/rebuild.sh`.

This suite was validated statically on the development host. It has **not**
been run against actual DGX Spark GPUs here. Treat first model startup as a
supervised hardware validation.

## Quick start

```bash
git clone <this-suite-url>
cd tensorfold-spark-suite

# List profiles and inspect one:
./bin/tfspark list
./bin/tfspark show glm-5.3-flash-1210-single --json

# Fetch the exact pinned recipe source:
./bin/tfspark sync --recipe glm-5.3-flash-1210-single

# Use the recipe's own preparation flow when one is defined:
./bin/tfspark prepare glm-5.3-flash-1210-single

# Inspect without executing:
./bin/tfspark start glm-5.3-flash-1210-single --print-command

# Start and stop through the stable CLI:
./bin/tfspark start glm-5.3-flash-1210-single
./bin/tfspark status
./bin/tfspark stop glm-5.3-flash-1210-single
```

Equivalent direct wrappers are generated for every profile:

```bash
./bin/start-glm-5.3-flash-1210-single.sh
./bin/stop-glm-5.3-flash-1210-single.sh
```

## Configuration

The suite defaults every API listener to `127.0.0.1:8888`. Override values as
environment variables or with repeated `--set` flags:

```bash
./bin/tfspark start qwen4-35b-fp8-single \
  --set HOST=0.0.0.0 \
  --set PORT=9000 \
  --set SERVED_NAME=local-model
```

For two-Spark profiles, provide the worker target for both start and stop:

```bash
WORKER=user@spark2 ./bin/start-glm-5.3-flash-1210-tp2.sh
WORKER=user@spark2 ./bin/stop-glm-5.3-flash-1210-tp2.sh

# Or:
./bin/tfspark start qwen3.8-flash-next-tp2 --set WORKER=user@spark2
./bin/tfspark stop qwen3.8-flash-next-tp2 --set WORKER=user@spark2

# For Inkling Small, the recipe uses WORKER1:
./bin/tfspark start inkling-2-small-tp2 --set WORKER1=user@spark2
./bin/tfspark stop inkling-2-small-tp2 --set WORKER1=user@spark2
```

The suite refuses to start another profile while it has recorded a different
active profile. Stop the old profile first, or pass `--force` only after you
have confirmed that both GPUs and model caches are ready for the swap.

The recipes may require `MODEL_DIR`, `HF_CACHE`, drafter paths, NFS settings,
or engine environment values. The suite passes your environment through and
uses the recipe's own defaults; it does not invent model paths or secret values.
Use `--print-command` first if you want to inspect the launch plan. Secret-like
variables are never included in that plan.

## Updating

Recipe sources are locked in `source-lock.json`. Updates are explicit:

```bash
# Compare pinned recipe sources and the upstream pin with their remote main branches:
./bin/tfspark check-updates --all-sources --json

# Write a candidate for the recipe sources only; do not apply it automatically:
./bin/tfspark update --recipe all --output state/source-lock.candidate.json

# Include the unreferenced upstream pin too:
./bin/tfspark update --recipe all --all-sources --output state/source-lock.candidate.json

# Review the candidate, then apply it deliberately:
diff -u source-lock.json state/source-lock.candidate.json
./bin/tfspark apply-candidate state/source-lock.candidate.json
./bin/tfspark sync --refresh
./bin/tfspark verify
```

For an upstream TensorFold release pin:

```bash
./bin/tfspark pin-upstream \
  --repo https://github.com/ashhart/TensorFold.git \
  --ref 4781e2836f6fe6b01ac423480585fc4cad151317 \
  --tag v1.4.2 \
  --output state/upstream-lock.candidate.json
```

A candidate changes source references only. It does not rebase family-specific
engine forks or claim that every patch stack applies to upstream. Run the target
recipe's prepare/build and hardware validation after any update.

## Verification

```bash
# A fresh clone must materialize the pinned recipe sources first:
./bin/tfspark sync

make check
```

This runs Python unit tests, compiles the sources, checks shell syntax for all
wrappers, and runs `tfspark verify` for the current checkout. When sources are
synced, `verify` also compares each checkout's HEAD with `source-lock.json`.
Tests that inspect recipe launch scripts verify them strictly once the sources
are materialized; until then they run without script checks, and the tests that
compare synced checkouts against their pins are skipped.

## Safety notes

- The suite records only non-secret launch facts in `state/active.json`.
- Secret-like variables are filtered from command plans.
- Source checkouts are replaced only with `--refresh` after an explicit pin
  update.
- The unified lock prevents concurrent start/stop operations in one checkout.
- Do not reuse a model cache directory across checkpoint revisions unless the
  recipe explicitly supports it.
- For remote access, use a firewall, SSH tunnel, or the recipe's API-key mode.

## Expert streaming lane (`tfstream`)

`bin/tfstream` manages the opt-in TensorFold-native layer-major expert
streaming addon for GB10 (`streaming.json`, `addons/tensorfold-expert-stream/`).
It is a separate engine build behind `TF_FLASHNEXT_STREAM_EXPERTS`; existing
recipes are untouched. As of 2026-12-15 every profile is quarantined
(`enabled: false`) because the authored Zig patch does not apply to the
pinned engine revision; see `STREAMING.md` for the forensics, the rebase
anchor map, and the gates (`tfstream verify-patch`, enforced by `make
verify`) that must pass before any profile is enabled.
