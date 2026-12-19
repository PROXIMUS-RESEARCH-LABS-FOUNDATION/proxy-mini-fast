# Running Proxy Mini Fast with NVMe offload

[Build the GGUF](../how-to.md) - [Research](../research/README.md) - [Coding score](../research/coding/README.md)

Our local target is one 64 GB GPU and a 4,096-token context. The disk serves a lookup table. Host RAM holds CPU work, resident experts and recently accessed file pages. The GPU holds accelerated layers, attention state and temporary buffers. Each has a different limit.

## Engram storage

The [1214 configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/config.json) places Engram in layers 1 and 14. The converter concatenates their tables into `per_layer_token_embd.weight`. We can calculate its payload before building the full model.

```text
384,006,168 + 384,016,682 = 768,022,850 rows
768,022,850 x 256 values  = 196,613,849,600 values
```

| Table format | Bytes per row | Total bytes | GiB |
| --- | ---: | ---: | ---: |
| BF16 reference | 512 | 393,227,699,200 | 366.22 |
| IQ4_NL | 144 | 110,595,290,400 | 103.00 |

IQ4_NL stores a scale and 32 four-bit codes in an 18-byte block. A 256-value row needs eight blocks. That saves 71.875% of the **BF16 table**. The source stores this table in another format, so the percentage applies only to the converted reference table.

## What happens during a token

1. The model combines the current token with up to three earlier tokens. Engram computes bucket IDs for sequences of two, three and four tokens.
2. Each order has eight heads at each of two layers. That gives up to 48 row selections per text token, or 6,912 bytes of IQ4_NL row payload.
3. The [runtime](https://github.com/ggml-org/llama.cpp/blob/77ea610b2b9e84cc5b97ba6196b7066d0861f192/src/models/deepseek41.cpp) collects IDs across Engram layers before the first gather. Where supported, it requests those rows in advance.
4. Memory mapping lets the operating system serve resident pages immediately. A miss can require SSD access. The hardware reads pages and storage blocks, so 6,912 logical bytes cannot predict physical reads or latency.
5. The model gathers the rows and uses the resulting features in the layer computation. The routed expert weights have their own placement and caching policy.

The [loader](https://github.com/ggml-org/llama.cpp/blob/77ea610b2b9e84cc5b97ba6196b7066d0861f192/src/llama-model-loader.cpp) applies lazy reading to eligible tensors. At this revision `--lazy-mode auto` uses a 4 GiB threshold. We request `on` explicitly and check the startup log. A fully resident expert stack can still exceed host RAM even with lazy Engram reads.

## Budget the machine

Measure the file first with `./build/pmf-inspect --candidate /path/to/proxy-mini-fast.gguf`. Keep sizes in matching units. A GiB is 1,073,741,824 bytes. Read device memory from the driver.

| Resource | What to budget |
| --- | --- |
| NVMe | The actual GGUF, checksums and logs. Use a local filesystem with memory mapping |
| GPU | Resident weights, attention cache, graph workspace, driver allocations and spare capacity |
| Host | CPU-resident weights, runtime buffers, OS use and a file cache working set |
| CPU | Expert computation, memory bandwidth, tokenization and row lookup |

Subtracting the table from the GGUF gives a starting point for estimating the other tensors. Subtract **measured GPU weight buffers** from that payload to estimate the remaining CPU weight payload. Add host runtime overhead and file cache headroom. Shared mappings and backend copies make this an estimate. A process's virtual size includes mapped ranges it may never touch.

## Start the server

On the serving host, use the same pinned [runtime build](../how-to.md#3-build-the-pinned-runtime). Copy the single GGUF and its SHA-256 file to local NVMe. Use the paths below or adjust them to your installation. Run from the project root.

```bash
set -euo pipefail
export RUN=/mnt/nvme/pmf-1214/run-01
export BIN="$PWD/llama.cpp/build/bin"
export MODEL=proxy-mini-fast
export GPU=0
(cd "$RUN" && sha256sum -c "$MODEL.sha256")
./build/pmf-inspect --candidate "$RUN/$MODEL.gguf"
findmnt -T "$RUN/$MODEL.gguf"
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
```

File verification warms the page cache. Use a separate boot before collecting cold-start measurements, then re-export the paths without rechecking the entire file. Run the following command in the foreground. The server listens only on the local machine.

```bash
CUDA_VISIBLE_DEVICES="$GPU" "$BIN/llama-server" \
  --model "$RUN/$MODEL.gguf" --alias "$MODEL" \
  --host 127.0.0.1 --port 8080 --no-webui \
  --ctx-size 4096 --parallel 1 --batch-size 512 --ubatch-size 128 \
  --load-mode mmap --lazy-mode on --fit on --fit-target 4096 \
  --no-cache-prompt --no-warmup --reasoning off 2>&1 | tee "$RUN/$MODEL-server.log"
```

`--fit-target 4096` asks the runtime to leave 4,096 MiB of device memory free. It is a requested margin. Inspect the result. For the reference stage, set `MODEL=reference`, use `pmf-inspect` without `--candidate`, and run on the larger build machine. Keep reasoning disabled on the original server as well for this short coding panel. Stop one process before reusing its port.

In a second shell, check readiness and the selected placement.

```bash
RUN=/mnt/nvme/pmf-1214/run-01
curl -fsS http://127.0.0.1:8080/health
grep -E 'per_layer_token_embd.weight.*lazy read enabled|offloaded|buffer size|n_ctx' \
  "$RUN/proxy-mini-fast-server.log"
```

If the lazy read line is missing, check the runtime revision, table name, filesystem and memory mapping support. Stop and investigate before drawing conclusions about offload.

## Tune expert placement

Start with automatic placement. Change one setting between runs and save each startup log under a different name.

| Run | Change to the launch command | What to observe |
| --- | --- | --- |
| A | Keep the settings above | Record GPU layers, host buffers and first response |
| B | Add `--n-cpu-moe 8` | First eight layers keep their routed experts on CPU. Check CPU load, VRAM and decode time |
| C | Increase that count to 16 if needed | Determine how much memory the next eight layers save and the CPU cost |
| D | With spare VRAM, add `--moe-cache-mib 2048` to a CPU expert run on a supporting backend | Measure the benefit of caching frequently used experts on GPU |
| E | Repeat the best configuration at `--ctx-size 8192` | Check attention state, processing buffers and headroom again |

`--cpu-moe` places all routed experts on CPU. It can help identify a GPU capacity problem, but host memory bandwidth can then dominate decode. A faster SSD cannot fix a CPU bandwidth limit. Keep GPU count, threads, power limits and prompt order fixed when comparing placements. Automatic fitting can change other placements. Check the startup log and repeat with fixed placement if that happens.

## Measure disk, memory and speed

On Linux, use `sysstat`, `procps`, `curl` and `jq`. Identify the server process for this run. Collect these streams in separate terminals while running the same workload.

```bash
pgrep -a -x llama-server
# Use the PID for the selected model
PID=$(pgrep -n -x llama-server)
pidstat -r -d -u -p "$PID" 1
```

```bash
iostat -dx 1
```

```bash
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw \
  --format=csv -lms 250
```

Track host peak RSS from `/proc/$PID/status` under `VmHWM`, system available memory and swap activity, process major faults and storage read latency. Use the same physical drive for every run. Report the GPU polling interval alongside peak observed memory. Brief allocation peaks can fall between readings.

The following request measures raw completion throughput on a fixed piece of public code. Use the separate coding runner for structured answers.

```bash
jq -n --rawfile code tools/block.cpp \
  '{prompt: ("Describe what this function measures.\n" + $code),
    temperature: 0, seed: 42, n_predict: 128, cache_prompt: false}' > "$RUN/request.json"
for pass in 1 2 3 4 5; do
  curl -fsS -H 'Content-Type: application/json' --data-binary @"$RUN/request.json" \
    http://127.0.0.1:8080/completion > "$RUN/response-$pass.json"
  jq '{truncated, tokens_cached, tokens_evaluated, tokens_predicted, timings}' \
    "$RUN/response-$pass.json"
done
```

Record actual generated token counts. Reject truncated prompts. Keep `prompt_per_second` and `predicted_per_second` separate. For end-to-end time to first token, start a monotonic clock at send and stop it at the first nonempty text delta of a streaming request. HTTP headers, role events and the complete request duration measure different things.

## Cold and warm reads

- **Cold host** - use a fresh dedicated boot with no earlier model reads. Record startup and the first request separately. Reading the checksum immediately beforehand warms the filesystem cache.
- **Warm host** - repeat the workload with prompt caching disabled. The OS can reuse Engram pages. A restarted server can still benefit from those pages.
- **Prompt reuse** - measure separately with prefix caching enabled and report the number of reused tokens. Keep this out of the cold comparison.
- **Resident table control** - only if the host has enough RAM, repeat with `--lazy-mode off`. Keep the weights, prompts and placements identical. Compare major faults, read latency, memory and answers.

Five runs give an initial view of variation. For a release, record enough requests to report meaningful median and tail latencies. Use a varied workload as well as repeated prompts. Report request count, concurrency, context lengths, page-cache state and any errors.

## Interpreting a slow run

| Observation | Next check |
| --- | --- |
| Slow first request, normal warm decode | Compare SSD reads and major faults across passes |
| Heavy reads on every token | Check host memory pressure, repeated eviction, filesystem placement and competing processes |
| CPU busy, disk quiet, GPU waiting | Move fewer experts to CPU if there is room and compare memory bandwidth |
| Fast decode, slow long prompts | Measure prefill separately. Vary physical batch size with fixed context |
| Text changes when toggling lazy reads | Compare the file hash, tokenizer, seed, placement and prefix reuse. Investigate before releasing |

Capture the complete machine profile alongside the [coding comparison](../research/coding/README.md). We will use these measurements to publish the minimum practical host RAM and SSD requirements.
