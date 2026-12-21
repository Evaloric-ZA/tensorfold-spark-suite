# tfconvert: safetensors -> MLX or NVFP4

`tfconvert` wraps the actual NVIDIA Model Optimizer and `mlx-lm` converters. It
adds checkpoint inspection, family-specific conversion settings, non-destructive
output handling, metadata verification, and an optional `tensorfold info`
admission check.

It does **not** promise that every model can run on a GB10. Weight conversion and
model-specific inference kernels are separate requirements.

## Input and output support

| Input | Target | Status |
|---|---|---|
| Complete Hugging Face safetensors directory | NVFP4 | Calibrated ModelOpt conversion on a CUDA host |
| Complete Hugging Face safetensors directory | MLX affine | Real `mlx-lm` conversion, normally run on a Mac |
| Complete Hugging Face safetensors directory | EXL3 `mul1`/EAQ | Not supported by `tfconvert`; use the checkpoint shipped by the applicable recipe, such as the DeepSeek V4.1 Flash 1214 one-Spark research recipe |
| GGUF | Inspection | Supported, including architecture and tensor count |
| GGUF | NVFP4 or MLX | Refused: use the original HF checkpoint; generic lossless GGUF dequantization is not available |

The input directory must contain `config.json` and at least one `.safetensors`
file. A single safetensors file without the model configuration is not enough to
select kernels safely.

MLX here means the **MLX-affine checkpoint format** consumed by supported
TensorFold families. It does not mean that Apple's MLX runtime runs on a GB10.
Run `mlx-lm` conversion on a Mac, then copy the output checkpoint to the GB10.

## Inspect and plan

```bash
./bin/tfconvert inspect /data/ai/models/source-model
./bin/tfconvert inspect /data/ai/models/source-model.gguf
./bin/tfconvert support

./bin/tfconvert plan /data/ai/models/source-model \
  --target mlx \
  --output /data/ai/models/source-model-mlx4 \
  --python /path/to/mlx-python

./bin/tfconvert plan /data/ai/models/source-model \
  --target nvfp4 \
  --output /data/ai/models/source-model-nvfp4 \
  --calibration-text /data/ai/calibration.txt \
  --python /path/to/cuda-python
```

Unknown model types require `--allow-unqualified`. This permits conversion
experimentation; it does not convert the support status into a serving claim.
Already-quantized inputs require `--allow-requantize`, although the original
BF16/FP16 checkpoint is preferred.

Output directories must be new or empty. The suite never overwrites a previous
converted checkpoint.

## MLX conversion

Install `mlx-lm` in a separate Python environment on the Mac, then run:

```bash
./bin/tfconvert convert /data/ai/models/source-model \
  --target mlx \
  --output /data/ai/models/source-model-mlx4 \
  --python /path/to/mlx-python
```

Defaults are 4-bit affine quantization. Family-specific group sizes come from
`conversion-profiles.json`:

- Qwen dense: 64 (aligned with current upstream TensorFold; older pinned engines may accept more)
- Qwen MoE and Flash Next: 32
- Nemotron, Gemma 4 and LFM2: 64
- Unknown families: 64, subject to `--allow-unqualified`

Override with `--bits` and `--group-size` only when the selected family admits
that combination.

## NVFP4 conversion

Use a CUDA Python environment with `torch`, `transformers`, `accelerate`, and
`nvidia-modelopt[hf]`. Run on the GB10 or another supported NVIDIA host:

```bash
./bin/tfconvert convert /data/ai/models/source-model \
  --target nvfp4 \
  --output /data/ai/models/source-model-nvfp4 \
  --recipe nvfp4_mlp_only \
  --calibration-text /data/ai/calibration.txt \
  --calib-size 128 \
  --calib-seq 512 \
  --python /path/to/cuda-python
```

Available ModelOpt recipes are `nvfp4`, `nvfp4_mlp_only`,
`nvfp4_experts_only`, and `nvfp4_omlp_only`. The default MLP-only recipe leaves
sensitive attention projections at higher precision. Calibration uses one
nonempty line per sample from the supplied UTF-8 file and repeats lines only if
`--calib-size` exceeds the number of lines. No calibration dataset is downloaded
silently. Use representative, permitted text for production conversions.

Conversion can require substantially more memory than inference. A model that
fits for serving does not necessarily fit for PTQ calibration on the same host.

`--trust-remote-code` is off by default. Enable it only for a Hugging Face
repository whose custom Python code has been reviewed.

## Verify the result

Metadata validation is always run after a successful converter process:

```bash
./bin/tfconvert verify /data/ai/models/source-model-mlx4 --target mlx
./bin/tfconvert verify /data/ai/models/source-model-nvfp4 --target nvfp4
```

To verify actual TensorFold admission, supply the GB10 binary:

```bash
./bin/tfconvert verify /data/ai/models/source-model-mlx4 \
  --target mlx \
  --tensorfold /opt/tfspark/engines/tensorfold-v1.4.2/bin/tensorfold
```

This runs `tensorfold info <checkpoint>`. A nonzero exit is reported as a kernel
admission failure even when the output metadata is valid. Without this step the
receipt says `kernel_validation: not-run`; it never says the model is GB10-ready.

For a fully qualified deployment, also compare output quality, tool calling,
long-context behavior, memory, TTFT, end-to-end task time, and stability against
the baseline through `modelctl`.

## Serve a converted local checkpoint

After TensorFold admits the checkpoint, add an experimental direct-model entry
to `models.json`. Local paths need no `pull` commands:

```json
{
  "title": "Locally converted model, MLX 4-bit",
  "kind": "direct",
  "qualification": "experimental",
  "command": [
    "serve", "/data/ai/models/source-model-mlx4",
    "--host", "127.0.0.1",
    "--port", "8890",
    "--parallel", "1"
  ],
  "pull": [],
  "notes": [
    "Converted locally; TensorFold info admission checked separately.",
    "No MTP or DFlash2 drafter is inferred."
  ]
}
```

Then inspect and start it through the existing manager:

```bash
./bin/tfspark model show my-converted-model
./bin/tfspark model start my-converted-model --print-command
./bin/tfspark model start my-converted-model
```

## Upstream review

Before publication, the conversion API and support matrix were checked against
TensorFold `1ce28b9630b8a76c5a218bcc0b10d3fe15d7537e`, Model Optimizer
`4c130937b32259cc3c9b5442a47506d1956d0d6c`, and mlx-lm
`ba37bdb78c9990b248a22a3b9994eb30722ace08`. The ModelOpt NVFP4 recipe constants,
unified HF export, and MLX CLI arguments were still present. These reviewed
references are recorded in `conversion-profiles.json`; the runtime engine pins
remain unchanged.

## Verification status

The control-plane unit tests exercise GGUF parsing, checkpoint inspection,
support gates, exact converter commands, failure handling, receipts, and the
TensorFold admission gate. A real tiny Llama safetensors checkpoint was also
converted with `mlx-lm` 0.30.7 on macOS and passed output metadata verification.
NVFP4 execution requires ModelOpt and CUDA and has not been run in this macOS
control-plane environment. No GB10 hardware qualification is claimed.
