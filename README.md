# proxy-mini-fast

This repository contains the evaluation code for the smallest Proxy variant. It targets a mixed-precision GGUF derived from DeepSeek V4.1 Flash 1214. The design uses CPU offload to target a machine with 64 GB of GPU memory. Host RAM, storage and context cache are separate requirements.

**Release status** - The evaluation code is available. There is no downloadable checkpoint or measured performance claim yet. [experiment.json](experiment.json) records the source revision, artifact list and results.

## What the experiment measures

A verified receipt arrives twice. A pending transfer has the right amount. A final transfer is a cent short. The evaluation checks which action the model chooses for each case. The examples are synthetic and no code in this repository moves money.

| Action | Expected condition |
| --- | --- |
| A - Settle | Valid, final, exact payment with a fresh receipt |
| B - Ignore | Receipt already applied |
| C - Wait | Payment still pending |
| D - Review | Invalid evidence, amount or currency mismatch |

The experiment tests whether a small change to four output rows improves label selection, then compares the full answers before and after compression. A wrong settlement is reported separately. Accuracy on these cases cannot establish accuracy on real payments, general coding quality or a refusal rate.

## Run locally

Python 3.10 or newer is sufficient for the evaluator. No external packages are required.

```sh
python3 -B -m unittest discover -v
python3 -B evaluate.py prompts > prompts.jsonl
```

The second command emits 48 prompts with shuffled IDs and no answer field. For a paired run, see [how-to.md](how-to.md). The runner accepts a loopback server. It never downloads weights.

## Provenance

- [Pinned source revision](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe)
- [Runtime source](https://github.com/ggml-org/llama.cpp/tree/77ea610b2b9e84cc5b97ba6196b7066d0861f192)
- [MIT license](LICENSE)
