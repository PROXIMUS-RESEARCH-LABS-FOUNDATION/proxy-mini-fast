# Proxy Mini Fast

Proxy Mini Fast is our local coding and security research model based on DeepSeek V4.1 Flash 1214. We're building a mixed-precision GGUF that can run on a single 64 GB GPU with host RAM and a local NVMe drive.

**[Build the 1-bit model](how-to.md)** - **[Run with SSD offload](docs/offloading.md)** - **[Research](research/README.md)** - **[Plan and goals](PLAN.md)**

## Release status

The source and build tools are public. Our first run verified all 48 source shards and stopped during conversion. We have no finished GGUF or full-model score to publish yet. [Build record](experiment.json)

| Goal | How we measure it |
| --- | --- |
| Retain at least 92% of the original coding score | Compare correct answers on the same tasks, then review every regression |
| Run on one 64 GB GPU | Record peak VRAM at 4,096 context tokens with one active request, plus host memory and SSD reads |
| Make the build reproducible | Pin the source, converter, calibration inputs and runtime. Publish hashes with each release |

## What fits where

The 1214 checkpoint contains a large lookup table called Engram. A single token needs a small set of rows. We can keep the file on NVMe and ask the runtime to read those rows as it needs them.

| Part | Build choice | Placement |
| --- | --- | --- |
| Eligible weight blocks | IQ1_S, 50 bytes per 256 values | GPU and CPU |
| Engram | IQ4_NL, about 103 GiB for the table | Memory-mapped NVMe with the OS page cache |
| Output projection | Keep the reference precision | Runtime placement |
| Attention cache and work buffers | Budget separately from weights | Leave device headroom |

The 1-bit name refers to the IQ1_S family. Scales and indexing bring those blocks to 1.5625 bits per value. The whole file includes several other formats. [See the byte calculations](docs/offloading.md#engram-storage).

## Run the native tools

Use a C++17 compiler, Git and CMake 3.20 or newer. This builds the inspector and runs one IQ1_S block through the same library used by the quantizer. It downloads only runtime source.

```sh
git clone https://github.com/PROXIMUS-RESEARCH-LABS-FOUNDATION/proxy-mini-fast.git
cd proxy-mini-fast
git init -q llama.cpp
git -C llama.cpp fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$(cat tools/llama.cpp.rev)"
git -C llama.cpp checkout --detach FETCH_HEAD
cmake -S . -B build -DLLAMA_CPP_DIR="$PWD/llama.cpp" -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
./build/pmf-block
```

If you already have a single GGUF, run `./build/pmf-inspect /path/to/model.gguf`. It reads the tensor directory and reports storage by format without loading the weights.

## Code and research

| Path | Purpose |
| --- | --- |
| [tools/](tools/) | C++ inspector, block measurement, source hashes and calibration input builder |
| [how-to.md](how-to.md) | Source verification, conversion, calibration and IQ1_S export |
| [docs/offloading.md](docs/offloading.md) | GPU placement, SSD reads, timing and memory measurements |
| [research/](research/README.md) | First runs, methodology and remaining work |
| [research/coding/](research/coding/README.md) | Local scoring and the 92% comparison |
| [PLAN.md](PLAN.md) | Release criteria and next steps |

The inference engine is [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/77ea610b2b9e84cc5b97ba6196b7066d0861f192). C++ and CUDA handle inference. We use Python for the upstream checkpoint converter and the coding evaluator. [Code license](LICENSE) - [Base checkpoint and license](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe)
