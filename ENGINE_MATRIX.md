# Engine and recipe compatibility matrix

This suite intentionally keeps family-specific engine lines separate. The
`upstream` entry records the TensorFold release pinned for upstream-native use;
it is not a claim that every recipe below has been rebased onto that release.

| Profile | Recipe source pin | Engine line used by the recipe |
|---|---|---|
| `deepseek-v4.1-flash-1017-tp2` | `MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks @ c7f2b85100f0a7b099c92a4e21825e30d93c9c51` | `bertholomus/TensorFold @ fbbc97132cd004237d9887b8d3185896efaedc5c` with the recipe's patch stack |
| `glm-5.3-flash-1210-single` | `MiaAI-Lab/GLM-5.3-Flash-1210-DGX-Spark @ ccfc2be6681f76d3dcd9bc1e83865cccc8ec5a00` | `ashhart/TensorFold @ 81de26f649677aa72ae0034d4af6e010cd947038` with the recipe's GLM patch stack |
| `glm-5.3-flash-1210-tp2` | same 1210 recipe pin | same GLM patch stack, TP=2 entry point |
| `glm-5.3-flash-1104-tp2` | `MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104 @ 6c55c20da31a02d6d381a268fa42f8a9ebe0c5d2` | `ashhart/TensorFold @ 81de26f649677aa72ae0034d4af6e010cd947038` with the 1104 patch stack |
| `inkling-2-mini-single` | `MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold @ fa47a7e065de169688586a31c24e97284dd3bedd` | `jschmied/TensorFold @ dc2ca8a1785df6ee5c8489ee7cd18e29cf7b4568` with the recipe's C4/native-FP patch stack |
| `inkling-2-small-tp2` | `MiaAI-Lab/Inkling-2-Small-DGX-Sparks @ bea5f8f8e059728ca937b5befffe07a1f3678d47` | `ajensenwaud/TensorFold @ 29b5f9385c290b21da5721c8f6c5a63cea4085b6` with the recipe's TP=2/NVFP4 patch stack |
| `nemotron-3.5-bolt-single` | `MiaAI-Lab/Nemotron-3.5-Bolt-TensorFold-DGX-Spark @ 6b064a31dd47e4f959e9041d6129eb2bad830481` | `ashhart/TensorFold @ eea9dc9c9c8b459c0a03de7f6fe0c6f4835d69ab` with the recipe's patch stack |
| `ornith-1.5-122b-single` | `MiaAI-Lab/Ornith-1.5-122B-TensorFold @ 0c8fd6a0d1e2ece7557978a7d8c3d96d137eb075` | `ashhart/TensorFold @ d1018b318fb51981c4a18f12e40269a4d3ee9713` with the recipe's patch stack |
| `qwen3.8-flash-next-single` | `MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold @ 4238157bcddc62d38cdab876be2eea94c8cca8aa` | `ashhart/TensorFold @ 93a2e93ecebff8aa52b88e58c5dd222516e69c5f` (`v1.2.7`) with Flash Next patches |
| `qwen3.8-flash-next-tp2` | `MiaAI-Lab/Qwen3.8-Flash-Dual-DGX-Sparks-TensorFold @ dc05c912342ec19467b3b7b686888de763f2ada1` | `ashhart/TensorFold @ db281878ddb836fd0df510d8771ecb7e0fe47d26` (`zig-flashnext`) with Flash Next patches |
| `qwen4-35b-fp8-single` | `MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark @ 9d5ad0d9143afea23876a37e557eddc2b4670fc4` | TensorFold 1.3.8 source snapshot embedded in that recipe, built by its Docker flow |
| upstream channel | not a launch profile | `ashhart/TensorFold v1.4.2 @ 4781e2836f6fe6b01ac423480585fc4cad151317` |

## Research-only candidates

The following repository is documented in `docs/research/miaai-tensorfold-single-spark.md` but is not a launch profile and must not be selected or deployed through the suite until it is imported, verified, and explicitly added to `recipes.json`, `source-lock.json`, and `router.json`:

| Candidate | Candidate pin | Engine requirement | Status |
|---|---|---|---|
| `DeepSeek-V4.1-Flash-1214-One-DGX-Spark` | [`b08c3201e943558f85cfce5b90d933b53051b542`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) | `ashhart/TensorFold @ 83b5b7f186570f74066f31454b43f499d54a8628` plus the recipe's 102-patch stack | Research-only; not hardware-qualified here; not in source-lock, launch profiles, or router backends |

This candidate uses a prequantized EXL3 safetensors checkpoint with TensorFold's native DeepSeek support. It does not use GGUF, and it is not converted by `tfconvert`. The GGUF routes discussed in the research report use separate llama.cpp-family backends and remain outside this suite.

## Exclusions

| Repository | Reason |
|---|---|
| `Qwen3.8-27B-DGX-Spark-TensorFold` | Python TensorFold 0.6.0 recipe, not native TensorFold. |
| `DeepSeek-v4-Flash-One-DGX-Spark` | ExLlamaV3 recipe, not TensorFold. |
| `GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold` | Superseded by the 1104/1210 recipes. |
| `GLM-5.3-DERISKED-Cyber-DGX-Sparks-TensorFold` | Targets four or six Sparks in its selected paths, not the requested one/two. |
| `MiMo-V2.6-Flash-2x-DGX-Sparks` | SGLang stack. |
| `Inkling-Small-NVFP4-Dual-DGX-Sparks` | SGLang stack. |
| `Qwen3.8-Flash-Next-Single-DGX-Spark` | vLLM stack; the TensorFold single-Spark recipe is included instead. |
| `Qwen3.8-Flash-Next-Dual-DGX-Sparks` | vLLM stack; the TensorFold dual-Spark recipe is included instead. |
| Other vLLM, llama.cpp, and EXL3-only repos | Outside the selected TensorFold-native scope. |
| TP=3/4/6 variants | Outside the requested one/two-Spark scope. |

## Update policy

A recipe source update can be proposed with `tfspark update`, inspected, and
applied with `tfspark apply-candidate`. This does not automatically rebase its
engine branch or patch stack. Before accepting a recipe update:

1. Diff the candidate recipe.
2. Run its prepare/build flow.
3. Run its own exactness/tool tests where available.
4. Start one profile at a time on the target Spark hardware.
5. Record a successful exact-token or documented validation before promoting
   the pin for regular use.

Do not assume a newer upstream release can replace a family-specific fork.
DeepSeek, Inkling, GLM, Flash Next, and Qwen4 have family-specific paths that
may not yet be present or qualified in upstream.
