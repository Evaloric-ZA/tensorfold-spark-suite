# Upstream TensorFold channel

The suite records TensorFold release `v1.4.2`, commit
`4781e2836f6fe6b01ac423480585fc4cad151317`, as the tested upstream baseline.
This is the author's release channel, not an automatic replacement for the
family-specific engine pins used by every recipe.

`tfspark check-updates --all-sources` compares recipe pins with their remote
`main` branches. It also reports the upstream pin. At the time this suite was
built, all selected MiaAI-Lab recipe pins matched their remote `main`; upstream
had later `main` commits after the `v1.4.2` release. Those later commits are not
promoted automatically.

## Release references

- Release: <https://github.com/ashhart/TensorFold/releases/tag/v1.4.2>
- Commit: `4781e2836f6fe6b01ac423480585fc4cad151317`
- Supported model table: `docs/supported-models.md` in the upstream checkout

## Why not all profiles use upstream v1.4.2

Several recipes rely on family-specific branches or patch stacks:

- DeepSeek uses a TensorFold fork with TP=2 and DeepSeek-specific changes.
- Inkling Mini and Small use separate TensorFold fork lines.
- GLM, Flash Next, and Qwen4 recipes carry model/family patch stacks.
- Some model families or formats are not yet qualified by an upstream release.

Replacing a known-good fork with upstream can change token output, tensor
parallelism, vision handling, or fail to load a checkpoint. Therefore updates
are explicit and hardware-validated.

The research report at `docs/research/miaai-tensorfold-single-spark.md` also
documents the DeepSeek V4.1 Flash 1214 one-Spark EXL3 candidate and its
`ashhart/TensorFold` engine pin. That pin is part of a research-only patch
stack, not a replacement for or endorsement of the `v1.4.2` baseline. It must
not be added to router or deployment profiles until it is imported, reviewed,
and qualified on the target Spark.

## Update procedure

1. Check remote changes:

   ```bash
   ./bin/tfspark check-updates --all-sources --json
   ```

2. Write a candidate:

   ```bash
   ./bin/tfspark update --recipe all --output state/source-lock.candidate.json
   ```

3. Review the candidate. It updates recipe source commits, not engine forks.

4. Apply only after review:

   ```bash
   ./bin/tfspark apply-candidate state/source-lock.candidate.json
   ./bin/tfspark sync --refresh
   ./bin/tfspark verify
   ```

5. On target hardware, run the recipe's prepare/build and exactness checks
   before using the updated profile for real work.

For upstream-native models not covered by a MiaAI-Lab recipe, use the upstream
release's own commands and record the validated model revision in your local,
non-committed configuration.
