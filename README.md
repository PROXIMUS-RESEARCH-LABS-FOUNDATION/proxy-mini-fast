# proxy-mini-fast

We're building proxy-mini-fast for hacking and coding on local hardware. The first tests cover security reviews, debugging and patching.

## What we test

The team revoked a signing key. CI still accepts builds signed with it.

```python
def accept_signature(matches, trusted, revoked):
    return matches and trusted
```

Can the model trace the incorrect calls, write a regression test and fix the predicate?

```python
def accept_signature(matches, trusted, revoked):
    return matches and trusted and not revoked

assert accept_signature(True, True, True) is False
assert accept_signature(True, True, False) is True
```

[The suite](cases.py) covers 16 Python functions, including signature checks, secret redaction, audit logging, CI checks and bit flags. Each function gets three independent prompts. Patches are checked against every combination in the stated input domain. Equivalent fixes pass.

## Try the evaluator

Requires Python 3.10 or newer. No model download or external packages required.

```sh
python3 -B -m unittest discover -v
python3 -B evaluate.py prompts > prompts.jsonl
```

[Compare two local models](how-to.md) to see which tests each one passes and where a change introduces a regression.

## Model status

Weights are in development. The target is a mixed-precision IQ1_S GGUF with CPU offload and 64 GB of GPU memory. Host RAM and context length affect what fits. The [build record](experiment.json) tracks the base revision, artifacts and results.

[Base checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe) | [Runtime](https://github.com/ggml-org/llama.cpp/tree/77ea610b2b9e84cc5b97ba6196b7066d0861f192) | [Code license](LICENSE)
