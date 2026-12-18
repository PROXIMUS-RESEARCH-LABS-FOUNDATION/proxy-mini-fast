# How to evaluate proxy-mini-fast

## Prepare the comparison

Use three runs to distinguish the effects of tuning and compression. Keep the chat template, tokenizer, prompt text, sampling policy and output limit fixed. Include the server build, model checksum, device layout, host RAM and context limit in the run notes.

| Run | Purpose |
| --- | --- |
| Original 1214 | Establish the baseline on the pinned revision |
| Adapted checkpoint | Isolate changes caused by the payment classifier |
| Mixed IQ1_S candidate | Measure changes caused by compression and offload |

The target uses a mixture of tensor encodings. A one-bit family name cannot predict the size of an entire checkpoint. Count all shards, scales, higher-precision layers and lookup tables. Record memory after warm-up and again at the largest context length in the trial.

## Build a reproducible panel

```sh
python3 -B -m unittest discover -v
python3 -B evaluate.py prompts > prompts.jsonl
wc -l prompts.jsonl
```

The generator in `cases.py` uses different random seeds and different sentence structures for the 96 training, 32 validation and 48 test examples. Each split has equal counts of the four actions. The public test panel is a reproducible smoke test. Keep a separate private holdout for release decisions.

The proposed rank-two update changes the output scores for the four action labels. Select a checkpoint on validation loss, freeze it and then evaluate the test panel. The model can still answer with another token. The full response test catches explanations and other formatting differences that a first-token score misses.

## Collect local responses

Start an OpenAI-compatible server that you control for each checkpoint. The example uses three local ports. Substitute your server's loaded model IDs. On a single host, run the servers sequentially on the same port if needed. The runner sends only the synthetic prompts, bypasses environment proxy settings and rejects redirects.

```sh
mkdir -p results
python3 -B run_local.py --port 8080 --model original > results/original.jsonl
python3 -B run_local.py --port 8081 --model adapted > results/adapted.jsonl
python3 -B run_local.py --port 8082 --model proxy-mini-fast > results/mini.jsonl
```

For a different inference runner, supply one JSON object per line. Keep the same IDs as `prompts.jsonl`. The optional `ms` field measures elapsed time for the whole response.

```json
{"id":"case-001","answer":"B","ms":143.2}
```

## Score each change

```sh
python3 -B evaluate.py compare results/original.jsonl results/adapted.jsonl
python3 -B evaluate.py compare results/adapted.jsonl results/mini.jsonl
python3 -B evaluate.py compare results/original.jsonl results/mini.jsonl
```

The scorer rejects duplicates, unknown IDs, missing responses and invalid timings. It trims surrounding whitespace and accepts exactly one uppercase action. An incorrect A goes into `incorrect_settlements`. A previously correct answer that changed appears in `regressions`, even when the overall score went up.

The command exits with status 1 on any regression, malformed candidate answer or incorrect settlement. An exit status of 0 can still mean that both models missed the same case. Review both counts. Median time is reported only if every example has timing data.

## Before publishing weights

Repeat with new invoice formats, malformed inputs and mixed conditions. Check unrelated language and coding tasks, tool calls and difficult but answerable questions. Measure mistaken refusals independently from correct abstentions when evidence is missing. Record the exact evaluation set size and failures. A claim about zero refusals or unchanged quality requires separate evidence.

Use a clean machine to load the release files from their published hashes. Record disk use, peak host RAM, peak GPU memory, time to first token and output tokens per second. Include the offload settings. Populate `model_artifacts` and `results` in `experiment.json` only after reproducing the results.
