# Plan and goals

We want a local model for code review, debugging and patching that retains at least **92% of the original 1214 coding score**. The first hardware target is a single 64 GB GPU, CPU memory and local NVMe. We will publish the RAM requirement alongside the GPU requirement.

[Research log](research/README.md) - [Build guide](how-to.md) - [Hardware measurements](docs/offloading.md)

## Progress

| Stage | Status | Evidence needed to advance |
| --- | --- | --- |
| Source | Complete | 48 verified source shards, revision and [SHA-256 manifest](tools/source.sha256) |
| Native tooling | Complete | IQ1_S block round trip, GGUF inspection and reproducible calibration input |
| Original model | Next | Resume from verified source. Record original answers, tokenizer, template, sampling and environment |
| Text conversion | Open | Reopen the reference GGUF. Compare token IDs and outputs with the original |
| Compression | Open | Save the importance matrix, export IQ1_S and inspect the actual type mix |
| Local inference | Open | Measure a 4,096-token context with one active request, then try 8,192. Record cold and warm performance separately |
| Quality | Open | Compare the final artifact with the original. Review lost answers and repeat on an independent coding set |
| Release | Open | Publish the GGUF, checksums, commands, hardware profile, results and license together |

## Quality criteria

Keep the original checkpoint as the denominator throughout. A change to the tokenizer, chat template or problem set starts a new comparison series. Use the same output budget and scoring rules across candidates.

- Record the raw scores and the ratio. A zero original score leaves retention undefined.
- Require at least 92% of the original score on both the public coding panel and the independent set. Keep the two scores separate.
- Record lost and newly solved problems by category. Review every lost solution. An unresolved critical correctness failure blocks release even if the total clears 92%.
- Keep calibration inputs separate from the scored prompts. Label any weight adaptation as its own experiment, with before and after scores.
- Run the exact artifact intended for download. Keep a digest of the full model, runtime revision and measurement record together.

## If the first export falls short

| Observation | Next run |
| --- | --- |
| Reference loses answers before compression | Check conversion, special tokens, chat rendering and stop tokens first |
| Quality drops after IQ1_S | Check expert coverage and calibration distribution. Restore one affected tensor group to higher precision and measure again |
| Quality drops only after changing Engram | Compare the same backbone with the original table and IQ4_NL, keeping placement fixed |
| GPU memory runs out | Move more experts to CPU, then reduce the processing batch. Keep the advertised context fixed for the final run |
| First token takes too long | Separate prompt processing from cold reads and inspect major page faults and storage latency |
| Decode slows under load | Check CPU memory bandwidth, device transfers and repeated SSD reads before increasing concurrency |

## What we publish

Each release should identify the base revision, source manifest, any adaptation digest, runtime commit, calibration digest, tensor histogram, artifact size, license and SHA-256. Include exact startup flags, peak device and host memory, host hardware, cold and warm time to first token, prefill rate, decode rate and coding scores. Keep the model files in a release artifact store and link them from the README.
