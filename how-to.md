# Compare local coding models

## Generate the test set

Run from the repository root with Python 3.10 or newer.

```sh
python3 -B -m unittest discover -v
python3 -B evaluate.py prompts > prompts.jsonl
wc -l prompts.jsonl
```

The `code-v2` set contains 48 prompts. Each includes a contract, a Python function and the possible argument values. The runner sends each prompt in a fresh conversation. Answer keys stay in the evaluator.

| Task | What to return | Pass condition |
| --- | --- | --- |
| `trace` | JSON array of zero-based call indices | Every incorrect call appears exactly once, in any order |
| `test` | JSON object with `args` and `want` | The input belongs to the domain and the original function returns the wrong value |
| `patch` | One Python expression without `return` or Markdown | The value and type match the contract on every input |

For the `accept_signature` example in the [README](README.md), a regression test can be as small as `{"args":[true,true,true],"want":false}`. A test that passes on the original code earns no credit. Integer `0` and boolean `false` are distinct.

## Collect answers

Start a local server with an OpenAI-compatible `/v1/chat/completions` endpoint. Substitute the model IDs served on your machine. You can reuse one port by loading the second checkpoint after the first run.

```sh
mkdir -p results
python3 -B run_local.py --port 8080 --model original > results/original.jsonl
python3 -B run_local.py --port 8081 --model candidate > results/candidate.jsonl
python3 -B evaluate.py compare results/original.jsonl results/candidate.jsonl
```

The runner connects to `127.0.0.1`, bypasses proxies and rejects redirects. It uses temperature 0 and a 256-token output limit. For a custom runner, save one row per prompt with the same ID. The `answer` field must be a string. Optional `ms` measures the full request.

```json
{"id":"code-v2-accept_signature-patch","answer":"not revoked and matches and trusted","ms":92.5}
```

## Read the report

- `by_task` groups correct answers by task. Each group has 16 prompts.
- `failed` includes every wrong or invalid answer. `invalid` lists format and expression errors.
- `regressions` lists IDs that only the reference passed. `improvements` lists IDs that only the candidate passed.
- `median_ms` is available when all answers have timings.

Exit code `0` means the candidate passed every check. Code `1` means at least one candidate answer failed. Code `2` means the input was invalid, including missing, repeated or stale IDs.

The evaluator interprets a small expression grammar over integers and booleans. It rejects calls, attributes, indexing and imports. Expressions are limited to 384 characters and 64 syntax nodes. The 16 patches cover 186 input combinations in total.

## Compare builds

Run the same set on the base checkpoint, the adapted checkpoint and the compressed build. Compare adjacent runs with the same tokenizer, chat template and output limit. Record model hashes, runtime build, context size, peak GPU memory and host RAM. Use a separate private test set to assess changes beyond these published examples.
