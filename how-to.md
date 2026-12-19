# Building Proxy Mini Fast at 1-bit precision

[Project](README.md) - [First runs](research/README.md) - [Offloading](docs/offloading.md) - [Release goals](PLAN.md)

We're targeting **92% of the original 1214 coding score** on a smaller local installation. This guide builds a text-only candidate from the published source. It covers the conversion, calibration and measurements needed to decide whether to ship it. [Our run log](research/README.md) separates completed work from the remaining stages.

## Build decisions

| Stage | Input | Output |
| --- | --- | --- |
| Source | 48 pinned safetensors shards | Original answers and verified source |
| Conversion | Original mixed-precision tensors | `reference.gguf`, with BF16 lookups and MXFP4 routed experts |
| Calibration | Reference and a separate coding corpus | `importance.gguf`, activation statistics used by the quantizer |
| Compression | Reference plus importance matrix | `proxy-mini-fast.gguf` with an IQ1_S profile, IQ4_NL Engram and the original output projection |
| Evaluation | Original, reference and final model | Paired scores, regressions, latency and memory measurements |

This path reads the 48 source shards directly. The [eight-way rank conversion](research/README.md#why-the-first-conversion-stopped-short) belongs to the original inference runtime. Skip that step when building the GGUF.

We start from the original every time. Repeatedly converting a 4-bit export to 2 bits and then 1 bit compounds the rounding error. A future trained adapter would need its own digest, full-precision merge where supported, fresh calibration and a separate baseline.

## 1. Prepare the build machine

For the local C++ measurement alone, use the [native build](README.md#run-the-native-tools). The rest of this page assumes a dedicated Linux machine, Bash, GNU coreutils, Git, CMake, a C++17 toolchain, Python 3.12 with venv, NVIDIA drivers and a compatible CUDA toolkit. Install `hf` on the build host if you need to retrieve the pinned source.

The build machine and the intended single-GPU inference machine have different requirements. The source alone occupies 510.30 GB. The BF16 lookup table in the intermediate file takes another 393.23 GB before the rest of the model. Plan for roughly 2 TB of free scratch space for one conversion, then check actual free bytes before each stage. More space is needed for backups, parallel rank copies or multiple candidates. Calibration needs a machine that can serve the large reference.

Start at the root of a fresh clone. Choose an empty run directory on a local volume. Keep these variables in the same Bash shell.

```bash
set -euo pipefail
export ROOT="$PWD"
export LAB=/mnt/nvme/pmf-1214
export SRC="$LAB/source"
export RUN="$LAB/run-01"
export LLAMA="$ROOT/llama.cpp"
export BIN="$LLAMA/build/bin"
export BASE=deepseek-ai/DeepSeek-V4.1-Flash-1214
export REV=8108c1f477ea07125394e8be834696f6f9b13cfe
mkdir -p "$SRC"
mkdir "$RUN"
df -B1 "$LAB"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
git rev-parse HEAD > "$RUN/project.rev"
```

The new directory prevents a second run from silently overwriting an older artifact. To resume, re-export the paths, check the existing digests and continue at the first unfinished stage.

## 2. Verify the model source

Skip the download if you have the exact revision. The following retrieval is the only step that fetches model weights. Execute it on the build machine only.

```bash
hf download "$BASE" --revision "$REV" --local-dir "$SRC" \
  --include 'model-*.safetensors' 'model.safetensors.index.json' \
            'config.json' 'tokenizer.json' 'tokenizer_config.json' \
            'chat_template.jinja' 'LICENSE'
```

The [manifest](tools/source.sha256) holds the publisher's SHA-256 hashes for every shard. Stop if a file is missing, changed or belongs to another revision.

```bash
(cd "$SRC" && sha256sum -c "$ROOT/tools/source.sha256") | tee "$RUN/source.log"
(cd "$SRC" && sha256sum config.json model.safetensors.index.json \
  tokenizer.json tokenizer_config.json chat_template.jinja LICENSE) > "$RUN/text-source.sha256"
python3.12 - <<'PY'
import json, os
from pathlib import Path
src = Path(os.environ["SRC"])
expected = {line.split()[1] for line in Path("tools/source.sha256").read_text().splitlines()}
index = json.loads((src / "model.safetensors.index.json").read_text())
actual = {p.name for p in src.glob("*.safetensors")}
if len(expected) != 48 or expected != set(index["weight_map"].values()) or actual != expected:
    raise SystemExit("source inventory mismatch")
if sum((src / name).stat().st_size for name in actual) != 510296712944:
    raise SystemExit("source byte count mismatch")
cfg = json.loads((src / "config.json").read_text())
print(cfg["architectures"], cfg["text_config"]["engram_num_embeddings"])
PY
```

Before changing precision, collect original answers using the [coding protocol](research/coding/README.md) on a server running the exact source revision. Keep the tokenizer, special tokens, reasoning settings and chat template fixed. If the original is unavailable, continue the build and leave the retention field empty.

## 3. Build the pinned runtime

Use the same commit for conversion, calibration, quantization and inference. If the native quick start already created `llama.cpp`, the revision check below reuses it.

```bash
pin=$(cat tools/llama.cpp.rev)
if [[ ! -d "$LLAMA/.git" ]]; then
  git init -q "$LLAMA"
  git -C "$LLAMA" fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$pin"
  git -C "$LLAMA" checkout --detach FETCH_HEAD
fi
[[ "$(git -C "$LLAMA" rev-parse HEAD)" == "$pin" ]]
git -C "$LLAMA" diff --exit-code HEAD --
cmake -S . -B build -DLLAMA_CPP_DIR="$LLAMA" -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
./build/pmf-block | tee "$RUN/block.txt"
cmake -S "$LLAMA" -B "$LLAMA/build" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build "$LLAMA/build" --parallel 8 --target llama-imatrix llama-quantize llama-server
"$BIN/llama-server" --version > "$RUN/runtime.txt" 2>&1
python3.12 -m venv "$LAB/convert"
export PY="$LAB/convert/bin/python"
"$PY" -m pip install -r "$LLAMA/requirements/requirements-convert_hf_to_gguf.txt"
"$PY" -m pip freeze > "$RUN/converter.lock"
```

A B300 build can specify `-DCMAKE_CUDA_ARCHITECTURES=100` with a supporting toolkit. Build for the serving GPU on the destination machine. Keep the revision fixed even when the CUDA architecture changes.

## 4. Create the reference GGUF

The [1214 converter](https://github.com/ggml-org/llama.cpp/blob/77ea610b2b9e84cc5b97ba6196b7066d0861f192/conversion/deepseek41.py) expands FP8 linear weights and Engram rows to BF16. It preserves the packed routed experts as MXFP4 and keeps selected tensors in F32. `--outtype bf16` therefore produces a mixed reference. The vision tower and speculative head are separate projects.

```bash
(cd "$SRC" && sha256sum -c "$RUN/text-source.sha256")
"$PY" "$LLAMA/convert_hf_to_gguf.py" "$SRC" --outtype bf16 \
  --outfile "$RUN/reference.partial.gguf" 2>&1 | tee "$RUN/conversion.log"
./build/pmf-inspect "$RUN/reference.partial.gguf" | tee "$RUN/reference.txt"
grep -qx 'engram_bytes=393227699200' "$RUN/reference.txt"
mv "$RUN/reference.partial.gguf" "$RUN/reference.gguf"
(cd "$RUN" && sha256sum reference.gguf > reference.sha256)
```

Reopen the reference using `llama-server`. Use the [launch instructions](docs/offloading.md#start-the-server) on the build host with the reference file, a unique alias and placement that fits that host. Compare its answers with the original first. A changed template or lost end-of-turn token can look like a quantization regression.

## 5. Calibrate on code

An importance matrix records which input channels carry substantial activation energy. A large weight error on a channel that rarely contributes can matter less than a small error on a frequently active channel. For a linear layer, the output error for input `x` is `(W - Q(W))x`. Calibration lets the quantizer estimate the relative cost of that error.

The public recipe reads eight source files from the pinned runtime, including a parser, an allocator and batch handling code. [The script](tools/calibration.sh) uses Git blobs in a fixed order, separate from the coding prompts. This is a reproducible starting point. Expert coverage determines whether we need more material.

```bash
tools/calibration.sh "$LLAMA" > "$RUN/calibration.txt"
(cd "$RUN" && sha256sum -c "$ROOT/tools/calibration.sha256")
"$BIN/llama-imatrix" -m "$RUN/reference.gguf" -f "$RUN/calibration.txt" \
  --ctx-size 512 --load-mode mmap --lazy-mode on --fit on --no-ppl \
  -o "$RUN/importance.partial.gguf" --output-format gguf 2>&1 | tee "$RUN/imatrix.log"
"$BIN/llama-imatrix" --in-file "$RUN/importance.partial.gguf" \
  --show-statistics 2>&1 | tee "$RUN/coverage.txt"
mv "$RUN/importance.partial.gguf" "$RUN/importance.gguf"
(cd "$RUN" && sha256sum importance.gguf calibration.txt > calibration-run.sha256)
```

Read the coverage report and quantizer log. For missing or poorly covered experts, add independent code, tracebacks, diffs and longer multi-file contexts to a new corpus. Store its hash and regenerate the matrix. Preserve the original corpus for comparisons. Keep scored answers and private customer code out of calibration.

## 6. Quantize the eligible tensors

IQ1_S packs 256 values into 50 bytes. The block includes 32 bytes of codes, 16 bytes of extra index and scale information and a 2-byte global scale. The [block implementation](https://github.com/ggml-org/llama.cpp/blob/77ea610b2b9e84cc5b97ba6196b7066d0861f192/ggml/src/ggml-common.h) explains the 1.5625 bits per value measured by [pmf-block](tools/block.cpp).

The IQ1_S profile in the [quantizer](https://github.com/ggml-org/llama.cpp/blob/77ea610b2b9e84cc5b97ba6196b7066d0861f192/src/llama-quant.cpp) can select higher precision based on tensor role, shape and expert count. Attention values, attention output and early feed-forward down projections can take different formats. Forcing one type across everything would remove these choices. Compare the actual tensor histograms after every change.

| Flag | Reason |
| --- | --- |
| `--allow-requantize` | The published reference already contains packed MXFP4 experts. Converting those introduces additional rounding |
| `--leave-output-tensor` | Preserve the final vocabulary projection |
| `--imatrix` | Supply activation statistics for low-bit tensors |
| `--tensor-type` | Select IQ4_NL specifically for the combined Engram lookup |
| `--max-buffer-size` | Limit the quantizer's tensor-row buffer in MiB. Total RAM use can exceed this value |

Start with the size estimate. Compare it with the available bytes on the destination volume. Check the log for unsupported tensor types and missing importance data.

```bash
(cd "$RUN" && sha256sum -c reference.sha256 && sha256sum -c calibration-run.sha256)
profile=(--allow-requantize --leave-output-tensor --max-buffer-size 4096
         --imatrix "$RUN/importance.gguf"
         --tensor-type '^per_layer_token_embd[.]weight$=iq4_nl')
"$BIN/llama-quantize" --dry-run "${profile[@]}" \
  "$RUN/reference.gguf" "$RUN/proxy-mini-fast.partial.gguf" IQ1_S \
  2>&1 | tee "$RUN/size.log"
df -B1 "$RUN"
```

Keep the same shell and profile for the actual export. A single output file lets the inspector account for the entire model.

```bash
"$BIN/llama-quantize" "${profile[@]}" \
  "$RUN/reference.gguf" "$RUN/proxy-mini-fast.partial.gguf" IQ1_S \
  2>&1 | tee "$RUN/quantize.log"
./build/pmf-inspect --candidate "$RUN/proxy-mini-fast.partial.gguf" \
  | tee "$RUN/tensors.txt"
mv "$RUN/proxy-mini-fast.partial.gguf" "$RUN/proxy-mini-fast.gguf"
(cd "$RUN" && sha256sum proxy-mini-fast.gguf > proxy-mini-fast.sha256)
```

The inspector checks the architecture, at least one IQ1_S tensor, the exact IQ4_NL lookup dimensions, a BF16 or F32 output projection and the declared payload bounds. It does not read every weight. Recheck the SHA-256 after transfer and load the file in a fresh process.

## 7. Understand the resulting file

- `file_bits_per_value` equals eight times the whole GGUF byte length divided by the number of stored tensor elements. This includes headers, metadata and padding.
- `iq1_s_value_percent` is the fraction of tensor elements stored as IQ1_S. It is independent of coding accuracy.
- `engram_bytes` covers the lookup tensor alone. `other_tensor_bytes` includes the remaining tensor payload. Neither figure predicts peak VRAM.
- Keep the histogram. Check how much of the expert stack actually changed precision before reporting a compression ratio.

## 8. Measure retention on the target machine

Follow the [NVMe and GPU guide](docs/offloading.md) and collect the [three coding runs](research/coding/README.md). For the 92% target, divide the final model's correct answers by the original model's correct answers on the same prompts. Retain the raw counts, lost task IDs and improved task IDs. If the score drops, follow the [comparison sequence](research/README.md#how-we-separate-the-effects) and change one variable per run.

The [release plan](PLAN.md) lists what to publish with the model. An interrupted run keeps its partial filenames and logs. Resume from the last verified artifact.
