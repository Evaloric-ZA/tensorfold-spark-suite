# Security model

## Network exposure

The unified launcher defaults `HOST=127.0.0.1` and `PORT=8888`. This is more
restrictive than some recipes, which default to `0.0.0.0`. To expose an API to
another machine, set `HOST` deliberately and use a firewall, SSH tunnel, or the
recipe's API-key mode.

Two-Spark profiles still need a private fabric/SSH path to the worker. Keep
`MASTER_ADDR`, `FABRIC_PEER`, NCCL, NFS, and SSH traffic on the direct Spark
link or another trusted network.

The logical-model router defaults to `127.0.0.1:9000`. A non-loopback bind is
refused unless `router.node.allow_remote_access` is explicitly enabled. Prefer
an SSH tunnel. If remote access is enabled, model-selection requests can also
trigger configured lifecycle changes, so restrict the router to trusted clients
and do not expose it directly to the Internet.

## Secrets

- The suite never writes secret environment values to `state/active.json`.
- Secret-like keys are excluded from `--print-command` plans.
- The suite does not create, read, display, or rotate credentials itself.
- Use recipe-provided API-key files, Docker secrets, or your shell environment.
- Do not place tokens in `recipes.json`, `source-lock.json`, `models.json`, or `router.json`.
- Router deployment environment blocks reject secret-like keys; use the parent
  process environment or a secret manager instead.
- Router state stores only PIDs, timestamps, log paths, deployment IDs, and
  backend URLs, never request bodies or credentials.
- Benchmark reports store timing, token counts, task status, and response
  hashes; they do not store prompt or completion text.
- Model deployment recipes pin engine, recipe, checkpoint, container, runtime,
  and qualification values; `modelctl accept` is explicit and reversible.
- Checkpoint conversion never enables Hugging Face `trust_remote_code` by
  default, never downloads a calibration dataset implicitly, and never
  overwrites a nonempty output directory. Conversion receipts contain paths,
  settings, and tool versions, not calibration text or credentials.

## SSH workers

TP=2 profiles execute recipe scripts that may SSH to `WORKER`/`WORKER1`. Use a
dedicated key with restricted scope, `BatchMode=yes`, and only the commands the
recipe requires. Do not use password authentication or an all-powerful key.

## Source integrity

`source-lock.json` pins every recipe source to a 40-character commit. `sync`
verifies the checkout HEAD before use and refuses to replace a changed checkout
unless `--refresh` is passed after an explicit update. Updates are written to a
candidate file and applied only with `apply-candidate`.

The suite does not verify upstream model weights itself; use the recipe's
prepare flow and Hugging Face integrity checks.

## Process safety

- Start/stop operations use a file lock inside one checkout.
- The launcher avoids shell interpolation and passes argv directly.
- Another active profile blocks a new start unless `--force` is explicit.
- Router activation uses its own lock, admits only configured memory/large-model
  budgets, and never stops an `external` deployment.
- Generated wrappers contain no secrets and only call `bin/tfspark`.

## Incident handling

If a recipe update breaks a profile:

```bash
git checkout source-lock.json
./bin/tfspark sync --refresh --recipe <profile>
./bin/tfspark stop <profile>
./bin/tfspark start <profile>
```

If the old model cache was changed rather than only the source pin, restore the
checkpoint from its original Hugging Face revision or local backup before
retrying.


## Expert streaming addon quarantine

The `tfstream` addon payload is quarantined fail-closed: its patch context
exists in no upstream TensorFold revision, so `streaming.json` ships every
profile `enabled: false`, `_validate` admits at most one enabled profile,
`start` refuses disabled ones, and `make verify` runs
`tfstream verify-patch`, which must never report a non-applying patch as
usable. Treat any future `enabled: true` as invalid unless the same commit
updates `STREAMING.md` with a `verify-patch` pass, passing CUDA host tests
off/on, a Spark build, and a qualification run.
