# Measuring coding score retention

[Research](../README.md) - [Build guide](../../how-to.md) - [Release goals](../../PLAN.md)

The release target is **at least 92% of the original 1214 coding score**. We compare both models on identical prompts. We also track which answers each model loses, because gains on one problem can mask a regression on another.

## Score calculation

Let `B` be the number of correct answers from the original and `C` the number from the candidate. The panel must have the same size and problem IDs for both runs.

```text
score retention (%) = 100 x C / B
minimum correct     = ceil(92 x B / 100)
```

The decision uses integer arithmetic before rounding. A zero baseline makes retention undefined. A score over 100% means the candidate solved more tasks than the original.

| If the original solves | Minimum to reach 92% | Threshold actually reached |
| ---: | ---: | ---: |
| 25 of 48 | 23 | 92.00% |
| 40 of 48 | 37 | 92.50% |
| 48 of 48 | 45 | 93.75% |

These are decision thresholds. The [build record](../../experiment.json) holds the measured model results when available.

## Coding panel

The [code-v2 panel](cases.py) contains 16 functions. Each gets three independent prompts. Cases cover signature checks, redaction, permissions, audit logging, CI checks, arithmetic and bounds. We check patch behavior across 186 input combinations.

| Task | Output | Scoring rule |
| --- | --- | --- |
| Trace | JSON array of zero-based call indices | Identify every incorrect call exactly once |
| Regression | JSON object with `args` and `want` | The original produces an incorrect result on the supplied arguments and the proposed expectation is correct |
| Patch | One Python expression without `return` or Markdown | Match the specified value and type on every argument combination |

The runner sends only the public contract, function and allowed arguments. The evaluator interprets a small expression grammar over integers and booleans. It rejects calls, attributes, indexing and imports. Expressions are limited to 384 characters and 64 syntax nodes.

## Collect answers

Use Python 3.10 or newer from the repository root. The scoring tools use only the standard library.

```bash
mkdir -p results
python3 -B research/coding/evaluate.py prompts > results/prompts.jsonl
wc -l results/prompts.jsonl
```

Start the original checkpoint on a local OpenAI-compatible server using the alias `original`. Record its exact revision, template, reasoning configuration, token limits, device placement and runtime. Repeat with the reference and final GGUF using the [server guide](../../docs/offloading.md#start-the-server). Load one model at a time on port 8080 or select a different local port for each process.

Run each line while the matching model is available. Keep the original output for all later comparisons. Use a fresh results directory for each series so a rerun cannot overwrite earlier answers.

```bash
python3 -B research/coding/run_local.py --port 8080 --model original > results/original.jsonl
python3 -B research/coding/run_local.py --port 8080 --model reference > results/reference.jsonl
python3 -B research/coding/run_local.py --port 8080 --model proxy-mini-fast > results/mini.jsonl
```

The [runner](run_local.py) sends requests to `127.0.0.1/v1/chat/completions` on the selected port. It bypasses proxies, rejects redirects, starts a fresh conversation per prompt, sets temperature to zero and caps output at 256 tokens. Keep answer files separate from calibration.

A different runner can supply one JSON object per line with the same `id` and a string `answer`. Optional `ms` measures the entire request. Save the raw output before scoring. A timeout or an incomplete set needs investigation before comparison.

## Compare runs

```bash
python3 -B research/coding/evaluate.py compare --check-retention \
  results/original.jsonl results/reference.jsonl > results/conversion.json
python3 -B research/coding/evaluate.py compare --check-retention \
  results/reference.jsonl results/mini.jsonl > results/compression.json
python3 -B research/coding/evaluate.py compare --check-retention \
  results/original.jsonl results/mini.jsonl > results/end-to-end.json
```

The **last comparison** determines retention against the original. The others locate losses during conversion and compression. Read the JSON even when the command returns a nonzero status.

| Field | Meaning |
| --- | --- |
| `reference.correct` and `candidate.correct` | Raw correct counts on the common panel |
| `score_retention_pct` | Candidate score divided by reference score, as a percentage |
| `minimum_correct_for_92_pct` and `meets_92_pct` | Exact threshold and decision, both null when the reference score is zero |
| `retained_answers` | Number of individual tasks that both models passed |
| `regressions` and `improvements` | IDs that changed from correct to incorrect or the reverse |
| `by_task`, `failed` and `invalid` | Per-model breakdown, wrong answers and formatting or expression errors |
| `median_ms` | Median full request duration when every response includes timing |

With `--check-retention`, the command returns 0 when the threshold is met and 1 when missed or undefined. Without it, code 0 requires every candidate answer to pass. Code 2 indicates invalid inputs, including missing, stale or repeated IDs.

## Verify the scoring tools

From the repository root, run the checks for thresholds, expression handling, input completeness and local request handling.

```bash
python3 -B -m unittest discover -s research/coding
(cd build && ctest --output-on-failure)
```

## Interpreting the result

The public panel measures a narrow set of coding tasks. It cannot establish broad code quality or codebase-level performance. The three tasks for each function are related. Report results by function as well as by task and avoid treating the 48 prompts as independent evidence.

Before release, freeze an independent set of multi-file changes, compiler diagnostics and repository-level repairs. Keep that set out of training and calibration. Compare against the original again and record the score separately. Review losses manually, particularly changes that expose secrets or remove an access check. A single aggregate percentage cannot settle those cases.
