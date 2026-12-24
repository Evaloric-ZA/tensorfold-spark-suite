# Third-party notices

This repository is an orchestration layer. It does not copy model weights or
claim ownership of upstream recipes. It references the following public
repositories at the commits in `source-lock.json`. Each fetched checkout retains
its own license, README, and notices.

| Source | License | Use in this suite |
|---|---|---|
| [ashhart/TensorFold](https://github.com/ashhart/TensorFold) | Apache-2.0 (see upstream license and notices) | Upstream release channel and compatibility baseline. |
| [MiaAI-Lab/TensorFold](https://github.com/MiaAI-Lab/TensorFold) | Apache-2.0 | Documentation context; not a runtime pin. |
| [MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks) | Apache-2.0 | Two-Spark DeepSeek profile. |
| [MiaAI-Lab/GLM-5.3-Flash-1210-DGX-Spark](https://github.com/MiaAI-Lab/GLM-5.3-Flash-1210-DGX-Spark) | Apache-2.0 | One- and two-Spark GLM profiles. |
| [MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104](https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104) | Apache-2.0 | Audited GLM fallback profile. |
| [MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold) | Apache-2.0 | Single-Spark Inkling Mini profile. |
| [MiaAI-Lab/Inkling-2-Small-DGX-Sparks](https://github.com/MiaAI-Lab/Inkling-2-Small-DGX-Sparks) | Apache-2.0 | Two-Spark Inkling Small profile. |
| [MiaAI-Lab/Nemotron-3.5-Bolt-TensorFold-DGX-Spark](https://github.com/MiaAI-Lab/Nemotron-3.5-Bolt-TensorFold-DGX-Spark) | MIT | Single-Spark Nemotron Bolt profile. |
| [MiaAI-Lab/Ornith-1.5-122B-TensorFold](https://github.com/MiaAI-Lab/Ornith-1.5-122B-TensorFold) | MIT | Single-Spark Ornith profile. |
| [MiaAI-Lab/Qwen3.8-Flash-Dual-DGX-Sparks-TensorFold](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Dual-DGX-Sparks-TensorFold) | Apache-2.0 | Two-Spark Flash Next profile. |
| [MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold) | MIT | Single-Spark Flash Next profile. |
| [MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark](https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark) | Apache-2.0 | Single-Spark Qwen4 profile and embedded TensorFold source snapshot. |

Other engines referenced by recipe configuration, including family-specific
TensorFold forks, retain their own license and notices in their upstream
repositories. The suite does not modify those repositories.

## Research-only references

The following repositories and checkpoints are cited by `docs/research/miaai-tensorfold-single-spark.md`; they are research references, not runtime pins in `source-lock.json`:

| Source | License | Use in this suite |
|---|---|---|
| [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) | Apache-2.0 | Research candidate for one-Spark DeepSeek deployment; not an included or qualified profile. |
| [Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) | Mia-AiLab model-card terms and checkpoint notices apply | Research reference for the prequantized EXL3 checkpoint; the suite does not redistribute it. |

Direct-model entries in `models.json` reference public Hugging Face checkpoints.
Those checkpoints keep their own model cards, licenses, and notices. The suite
does not redistribute weights and does not claim qualification for any model
marked experimental.
