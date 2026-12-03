# Lingshu Next transcript archive on LongMemEval-S

**70.6% QA accuracy (353 / 500)** with an average 3839.57 answer prompt tokens. The separate diagnostic retrieved at least one evidence session in 499 / 500 cases at K=20.

This contributor-run report uses the full 500-question LongMemEval-S cleaned split. The primary metric is per-question end-to-end QA accuracy over the full denominator. [Summary](runs/summary.json) gives the counts by question type, token totals, model IDs returned by the provider, backend fingerprints, retrieval diagnostics, and input/implementation checksums. The run indexed and searched the selected histories with Lingshu Next's local archive implementation; DeepSeek was used only to answer and judge.

This is a published reference run. It uses a different answerer and judge from OmniMemEval's reproduced baseline, and both models are from the DeepSeek family. There is no estimate of cross-judge agreement. The retrieval diagnostic is a separate session-ID metric and should not be compared to QA accuracy. Ranker variants were previously compared on the original public split; the cleaned release is not an independent holdout.

## Protocol

- **Evaluation:** 2026-12-04 Asia/Tokyo, by the Lingshu Next contributors (GitHub `Chenyueqiao1029`). One fixed run, all 500 cases, released in organizer order. Failure and truncation counts are in the summary; the thirty abstention questions are included in the denominator. The first three API requests were an ungraded wiring smoke check and their answers were carried forward unchanged.
- **Data:** xiaowu0162/longmemeval-cleaned, `longmemeval_s_cleaned.json`, SHA-256 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`. The released answer key was used without edits. The data are not vendored here.
- **Memory backend:** same retrieval/store code as the 2026-12-02 Lingshu Next explicit transcript archive release. Node.js 24 with a fresh in-memory SQLite database for every question. The ranker receives only the question and role/time/content of the history. Organizer question IDs, answer/evidence labels, grades, and gold answers are excluded. It returns permission-filtered excerpts from the first twenty ranked session positions, at most 64 snippets, using its 24,000 UTF-16-unit serialized evidence budget, before chronological prompt formatting. There are no retrieval or ingestion model calls.
- **Answerer:** DeepSeek API `deepseek-v4-pro` (provider documentation labeled DeepSeek-V4-Pro-0813 at the time of the run), explicit non-thinking mode, requested temperature 0, maximum 256 output tokens, no external tools. The non-CoT history answer prompt comes from [LongMemEval `9e0b455`](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/generation/run_generation.py) with an additional system message for safe interpretation and abstention, recorded in `run_qa.py`.
- **Judge:** DeepSeek API `deepseek-flash` (provider documentation labeled DeepSeek-V4.1-Flash-1017), explicit non-thinking mode, maximum 12 output tokens, no external tools. Non-thinking Flash does not honor the temperature setting. The user prompt is the unedited [upstream question-type-specific judge prompt](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/evaluation/evaluate_qa.py), including its abstention branch. A system message says to treat the candidate, question and reference as data and emit only Yes or No. One binary label per question is averaged, with question-count weighting across categories. The answers were sealed before opening the reference labels for the judging phase.
- **Failures and retries:** No score-based resampling, response selection, or checkpoints from another run. Only HTTP 429 responses may be retried twice by the script. The sealed answer checksum is in `runs/answer-seal.json`.
- **Context tokens:** sum of the answer endpoint's reported `prompt_tokens` divided by 500, including the prompt headers and all excerpts. Per-request usage is in [answers.jsonl](runs/answers.jsonl) and [judgments.jsonl](runs/judgments.jsonl). Only the public benchmark's model outputs, ranks, and verification metadata are committed.

## Recompute and reproduce

Install Python 3.12 and Node.js 24. Obtain the cleaned S dataset from the [benchmark's dataset repository](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned). Verify the SHA-256 above before running. The benchmark dataset and the two vendored upstream prompt files are MIT-licensed; see [the upstream license](references/LongMemEval-LICENSE). The archive implementation is [MIT-licensed](next-archive/LICENSE).

```sh
node next-archive/harness/retrieve-with-context.mjs /path/to/longmemeval_s_cleaned.json next-archive/memory-store.mjs runs/cleaned-contexts.jsonl
python verify_result.py /path/to/longmemeval_s_cleaned.json verify-output
```

This reconstructs the rank and context checksums for the saved answers, independently checks the answer/judge pairings and per-question labels, and recomputes the aggregate without API access. It does not regenerate or rejudge the answers.

To run new inference, use an independent copy of the directory with a fresh `runs/` and `DEEPSEEK_API_KEY` available in the process environment. The three commands below generate a new artifact. The published API aliases and backend may change, and a fresh answer/judge run need not be identical.

```sh
node next-archive/harness/retrieve-with-context.mjs /path/to/longmemeval_s_cleaned.json next-archive/memory-store.mjs runs/cleaned-contexts.jsonl
python run_qa.py answer --dataset /path/to/longmemeval_s_cleaned.json --workers 28
python run_qa.py judge --dataset /path/to/longmemeval_s_cleaned.json --workers 28
python verify_result.py /path/to/longmemeval_s_cleaned.json verify-output
```
