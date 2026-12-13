# modelctl: versioned deployment recipes and qualification

## Responsibility boundaries

| Component | Responsibility |
|---|---|
| `modelctl` | Install/build through a recipe, verify frozen deployment recipes, create candidates, benchmark, compare, accept, and roll back versions |
| GB10 Model Manager / deterministic orchestrator | Select the preferred deployment, coordinate nodes, admit memory, and start/stop backends |
| Hermes | Request logical model IDs and execute agent workflows |
| Billion Context | Keep its existing context/history behavior; it is not duplicated inside modelctl or the router |

`modelctl` never silently upgrades a working deployment. A candidate becomes
preferred only through an explicit `accept` after qualification.

## Recipe layout

```text
deployments/
  qwen38-flash-next/
    tensorfold-current/recipe.json
    tensorfold-candidate/recipe.json
deployment-channels.json
benchmarks/qualification-v1.json
```

A recipe freezes:

- deployment: engine, engine repository/revision, container image/digest, recipe repository/revision
- checkpoint: repository, exact revision, quantization
- runtime: kernel configuration, KV cache type, CUDA version, base image, startup parameters
- qualification: hardware, individual test status, measured evidence
- provenance: where the values were extracted from and why pending fields remain pending

`baseline` means "this is the preserved current deployment"; it is not a claim
that local hardware qualification has completed. `passed` means complete
qualification evidence exists.

## Model library root

The default library root stays in `router.node.library_root`. You can override it
for a single run with:

```bash
./bin/tfspark router --library-root /data/ai/models plan glm-5.3-flash
TFSPARK_LIBRARY_ROOT=/data/ai/models ./bin/tfspark router plan glm-5.3-flash
```

The CLI override may be relative to the suite root; the environment override must
be absolute. Existing model files are never moved by the suite.

## Workflow

```bash
# Inspect and verify the frozen recipe:
./bin/modelctl list
./bin/modelctl show qwen38-flash-next/tensorfold-current
./bin/modelctl verify qwen38-flash-next/tensorfold-current

# Install/build through the existing recipe's prepare flow:
./bin/modelctl prepare qwen38-flash-next/tensorfold-current --print-command
./bin/modelctl prepare qwen38-flash-next/tensorfold-current

# Create an alternative deployment without changing the preferred one:
./bin/modelctl candidate qwen38-flash-next/tensorfold-current tensorfold-candidate \
  --engine-revision <new-40-hex-commit> \
  --container-digest sha256:<64-hex-digest>

# Benchmark a running backend and save the report:
./bin/modelctl benchmark qwen38-flash-next/tensorfold-current \
  --url http://127.0.0.1:8888/v1 \
  --served-name Qwen3.8-Flash-Next \
  --repeat 3 \
  --stability-seconds 3600 \
  --memory-gib <operator-measured> \
  --cold-start-s <operator-measured> \
  --switch-time-s <operator-measured> \
  --output state/benchmarks/current.json

# Compare and only then accept:
./bin/modelctl compare \
  --baseline-report state/benchmarks/current.json \
  --candidate-report state/benchmarks/candidate.json \
  --output state/benchmarks/comparison.json

./bin/modelctl accept qwen38-flash-next/tensorfold-candidate \
  --comparison state/benchmarks/comparison.json

# Revert if behavior regresses later:
./bin/modelctl rollback qwen38-flash-next
```

`accept` performs a compare-and-swap against the preferred baseline. If the
preferred deployment changed after the comparison, acceptance is refused.

## Qualification gates

A candidate is qualified only when all of the following are true:

- the same checkpoint is used, so this is an engine/deployment comparison;
- the report passes load, stability, benchmark, end-to-end, tool-calling,
  output-quality, and long-context tests;
- stability ran for at least 3600 seconds;
- memory, cold-start, and switch-time evidence are present;
- TTFT, end-to-end time, prompt/decode throughput, memory, cold start, and
  switch time do not regress beyond the configured thresholds;
- there is at least one measured improvement;
- the candidate has a digest-pinned container and a measured CUDA version.

Speed alone is not acceptance. A faster engine that reduces tool-calling
reliability, output quality, long-context stability, or end-to-end task
completion is rejected.

## Router integration

The router does not benchmark or upgrade anything. A logical model may declare a
`channel`; each backend may declare a `recipe_id`. On the next activation, the
router targets the deployment that modelctl marked preferred, but only if that
recipe's qualification is `baseline` or `passed`. An unqualified preferred
recipe is refused instead of silently ignored.
