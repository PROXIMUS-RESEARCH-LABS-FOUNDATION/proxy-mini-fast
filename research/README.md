# Research

[Build guide](../how-to.md) - [SSD offloading](../docs/offloading.md) - [Coding scores](coding/README.md) - [Plan](../PLAN.md)

## First runs

Our first runs show that one IQ1_S block stores **256 values in 50 bytes**. We also verified the 48 source shards for revision 1214. Those measurements cover different stages of the project.

| Date | Work | Result |
| --- | --- | --- |
| 18 December 2026 | Source verification on an eight-GPU B300 host | 48 shards verified, 510,296,712,944 bytes |
| 18 December 2026 | Eight-way tensor-parallel conversion | Interrupted before completion. No adapter or final weights were produced |
| 19 December 2026 | Native CPU build | Compiled `llama-quantize`, `llama-imatrix`, `llama-server`, `pmf-block` and `pmf-inspect` at the [pinned revision](../tools/llama.cpp.rev) |
| 19 December 2026 | IQ1_S encode and decode | 1.5625 bits per value, RMSE 0.251007 on the fixed signal below |
| 19 December 2026 | Public calibration input | 355,221 bytes from eight pinned source files, [SHA-256](../tools/calibration.sha256) |

The full-model run still needs to establish the coding score, disk footprint, peak memory and token rate. The 92% figure is our release target.

## Why the first conversion stopped short

The first build followed the [publisher's eight-way inference path](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/inference/README.md). It redistributes the tensors into one set of files per GPU rank for the reference implementation. The machine stopped during that step. We cannot use incomplete rank files to establish the original coding score.

The [public GGUF path](../how-to.md#4-create-the-reference-gguf) reads the verified source shards directly. It can proceed independently of the rank conversion and avoids keeping another complete copy of the checkpoint for that step. We still need a run on the original checkpoint to measure score retention. The original's published benchmark percentages come from other tasks and cannot serve as the denominator here.

## Reproducing the block measurement

After the [native build](../README.md#run-the-native-tools), run `./build/pmf-block`. The [C++ program](../tools/block.cpp) generates a fixed sequence with uniform importance, calls the runtime's quantization kernel and decodes the block back to 32-bit floats. For indices from 0 to 255, the input is

```text
x[i] = ((37 * i) mod 257 - 128) / 128
RMSE = sqrt(sum((x[i] - decoded[i])^2) / 256)
```

This measures reconstruction error on one known signal. Model activations and task accuracy require independent measurements. The block layout explains why an exact one-bit disk budget would fail.

## How we separate the effects

| Comparison | What changes | What we learn |
| --- | --- | --- |
| Original 1214 to reference GGUF | Converter and runtime | Whether the original behavior survives the format change |
| Reference to IQ1_S with Engram held fixed | Backbone precision | Cost of low-bit weights |
| Same backbone with Engram at IQ4_NL | Lookup precision | Effect of compressing the lookup table |
| Same final file with lazy reads off and on | Residency | Effect of storage on latency and memory, with identical weights |
| Original 1214 to final GGUF | Entire pipeline | Whether we meet the 92% target |

For the backbone-only comparison, replace the Engram type override with `--tensor-type '^per_layer_token_embd[.]weight$=bf16'` and use a separate output path. Check the table type in the histogram. This run needs room for the larger table.

## Why use C++ here

The quantizer and server already implement the kernels and GGUF layout. The inspector links their `ggml-base` library so the file sizes come from the same type definitions. The CPU block program exercises that exact codec. CUDA handles accelerated inference on NVIDIA hardware.

The Python runner submits requests to a local server and compares returned answers. It has no role in the inference loop. Rust would make sense for a standalone distribution client. Lean would be useful for proving a specific invariant of an encoder. Neither would replace the optimized GPU kernels or establish model quality.
