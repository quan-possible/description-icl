# Is it reasoning or model strength? (2026-10-31)

The specificity control of the paper (Table "control") put to a strong model with its reasoning switched off and on:
GPT-6 Sol (`gpt-6-sol`) through the Codex CLI on a subscription, the harness of `../agent-check/`. Prompts are the
Haiku run's (`../haiku/prompts.json`, index = cell * 200 + task), the first 200 tasks at n = 1, 2, 4: cells 13-15
state the value drawn for sd 10 with sd 10, cells 25-27 the same value with sd 60.

Why GPT-6 Sol: it is the strongest model reachable with reasoning off. Claude Opus 5.5 cannot turn thinking off through
the Claude Code CLI (`MAX_THINKING_TOKENS=0` and `alwaysThinkingEnabled: false` leave 66-99 thinking tokens), and when it
skips thinking it writes its working into the answer. GPT-6.1 Sol does not accept effort `none`. On Artificial
Analysis (2026-10-31), GPT-6 Sol without reasoning scores AA-Briefcase 1105, AutomationBench-AA 34%, Terminal-Bench 4.0
13%, GDP.pdf 17%, against 707, 5%, 1%, 6% for GPT-5.6-Luna without reasoning; neither has an Intelligence Index score,
and gpt-oss-20b has no score on these tests.

- `ask.sh K` (env `MODEL`, `EFFORT`, default `gpt-6-sol`, `none`) sends prompt K; replies in `replies-MODEL-EFFORT/`.
- `run.sh [parallel]` sends all 1,200 prompts per effort (`none`, then `low`), 60 at a time; about 20 minutes each.
- `analyze.py [dir ...]` scores the control as `../control.py` does: the paired change in prediction from stated sd 60
  to 10, regressed with an intercept across tasks and n on the Bayes-optimal change, 95% bootstrap interval over tasks;
  and the weight on the stated value per stated sd and n.

| GPT-6 Sol, 200 tasks | response to stated sd | weight, stated sd 60, n = 1 / 2 / 4 | weight, stated sd 10, n = 1 / 2 / 4 |
| --- | --- | --- | --- |
| Bayes-optimal | 1 | 0.50 / 0.33 / 0.20 | 0.97 / 0.95 / 0.90 |
| reasoning `none` (0 reasoning tokens) | 0.08 [0.00, 0.16] | 0.51 / 0.36 / 0.19 | 0.65 / 0.30 / 0.12 |
| reasoning `low` (40 tokens on average) | 1.00 [1.00, 1.00] | 0.50 / 0.33 / 0.20 | 0.97 / 0.95 / 0.90 |

Without reasoning the model weighs the stated value about as if it were one more demonstration, whatever its stated
sd: right for sd 60, far too little for sd 10, and less with more demonstrations. Its response is partly there at
n = 1 alone (0.32 on 200 tasks; the 20-task pilot read 0.38) and goes the wrong way at n = 2 and 4, as Gemma 4 31B's
does. With 40 reasoning tokens every answer is within a point of the Bayes-optimal one (RMSE 0.0 to 0.9 per cell). For
comparison (paper Table "control"): gpt-oss-20b, the weakest model there, 0.02 without reasoning and 1.03 with it.

All 2,400 replies are numbers. Reasoning `none` ran a shell command in 2 of 1,200 prompts (5122, 5400), `low` in none.

## Is GPT-6 Sol without reasoning the stronger model? MMLU (2026-10-31)

No published test scores GPT-6 Sol with reasoning off and gpt-oss-20b on the same scale, so GPT-6 Sol with effort
`none` answered 1,000 MMLU test questions drawn at random (seed 0, all 57 subjects) from `cais/mmlu` all/test
(`mmlu-data/test.parquet`), each asking for the letter alone, so it cannot reason in its answer.

- `mmlu_prompts.py` writes `mmlu-prompts.json`; `PROMPTS=mmlu-prompts.json OUT=mmlu-gpt-6-sol-none ./ask.sh K` asks
  question K (1,000 at 40 in parallel took 7 minutes); `mmlu_score.py` scores the replies.

| Model | MMLU |
| --- | --- |
| GPT-6 Sol, reasoning `none` (0 reasoning tokens), this run | 92.8% [91.0, 94.2] (928 / 1,000) |
| gpt-oss-20b, reasoning low / medium / high (model card, arXiv:2508.10925, Table 3) | 80.4 / 84.0 / 85.3 |

GPT-6 Sol without reasoning beats gpt-oss-20b even at high effort. The setups differ: OpenAI's run lets gpt-oss reason
and uses its own prompt; ours forbids working in the answer, which can only lower GPT-6 Sol's score. Every reply is a
single letter. Two used a tool: 881 ran a short Python calculation and still answered wrong; 730 started a command that
never completed and answered right (92.7% if counted wrong). MMLU keys contain errors (question 0, virology, keys A for
the HPV vaccine; the right answer is C), which lower both scores alike.

## Olmo 3 7B Think: a weak model that reasons

A second weak reasoning model: Olmo 3 7B Think (Humanity's Last Exam 6.0, GPQA Diamond 51.6 on Artificial Analysis;
gpt-oss-20b low scores 5.3) on the same 1,200 control prompts (`control-prompts.json`), with vLLM, greedy decoding, and
up to 32,768 new tokens (the model card's setting), on a Colab A100 (8 h). `olmo_control.py` writes `olmo-full.json`;
`olmo_replies.py` takes the last `\boxed{}` number of each answer into `replies-olmo-3-7b-think/`; `analyze.py` scores
it. A 20-prompt pilot at 8,192 tokens finished only 12 replies, so the full run uses 32,768.

| Model | Response to the stated sd |
| --- | --- |
| Olmo 3 7B Think | 0.19 [0.05, 0.33] (196 tasks; 1,196 of 1,200 replies finish, mean 8,896 tokens) |
| gpt-oss-20b, reasoning low (paper) | 1.03 [0.93, 1.14] |

Olmo reasons and still does not follow the stated sd. Its weight on the shown numbers stays near 0.8 whatever the stated
sd (Bayes 0.20 to 0.97). The replies show why: from task to task it predicts the stated mean ("each draw is
independent"), the sample mean, or an invented pattern ("constant second differences"), and it makes arithmetic slips.
So reasoning is not sufficient, while no model answering without reasoning follows.

## Qwen3 4B Thinking: a second weak model that reasons

Qwen3 4B Thinking 2507 (Humanity's Last Exam 6.2, GPQA Diamond 66.7 on Artificial Analysis) scores below all three
strong models without reasoning (GPT-6 Sol 18.4; Gemma 4 31B 11.8 and 76.3; Qwen3.5 9B 9.4 and 78.6), and comes from a
second developer. Same 1,200 prompts and setup as Olmo (`python olmo_control.py Qwen/Qwen3-4B-Thinking-2507
qwen-control.json`, Colab A100, 2 h), saved as `qwen3-4b-think.json`; `olmo_replies.py qwen3-4b-think.json
replies-qwen3-4b-think` takes the last `\boxed{}` number, or the last number where an answer ends "**Answer:** 283"
(57 of the first 200), which leaves Olmo's replies unchanged.

| Model | Response to the stated sd |
| --- | --- |
| Qwen3 4B Thinking | 1.08 [0.90, 1.27] (200 tasks; all 1,200 replies finish, mean 6,383 tokens) |

At n = 1 its predictions are within a root-mean-square of 0.4 of the Bayes-optimal ones. At n = 2 and 4, 9.2% and 5.2%
are more than 40 away (Olmo: 6.6% overall), from arithmetic slips such as 756 where the Bayes-optimal prediction is 481.

## Qwen3.5 9B: the same model with and without reasoning, from a second developer

Qwen3.5 9B without reasoning moves by 0.12 (paper). With reasoning (Humanity's Last Exam 14.9, GPQA Diamond 80.6 on
Artificial Analysis), the same 1,200 prompts and setup (`python olmo_control.py Qwen/Qwen3.5-9B qwen35-control.json`,
Colab A100, 4 h), saved as `qwen3.5-9b-think.json`. Greedy decoding makes it loop: 306 replies ran to the 32,768-token
limit. `retry_unfinished.py Qwen/Qwen3.5-9B qwen3.5-9b-think.json qwen35-retried.json` reran those once each with the
model card's thinking-mode sampling (temperature 1.0, top_p 0.95, top_k 20, presence penalty 1.5; 30 min), and all
finished; `qwen3.5-9b-think-retried.json` holds the greedy answers with them filled in, `qwen35-retried-keys.json`
the rerun keys. Answers are the number alone.

| Model | Response to the stated sd |
| --- | --- |
| Qwen3.5 9B, greedy only | 1.00 [0.99, 1.00] (the 37 tasks where all six greedy replies finish) |
| Qwen3.5 9B, greedy, unfinished resampled | 0.99 [0.99, 1.00] (200 tasks; mean 6,236 tokens) |

Its weights match the Bayes-optimal ones to two decimals in every cell; no prediction is more than 40 from the
Bayes-optimal one (largest 32; 5 of 1,200 more than 10), and the root-mean-square difference is at most 2.7.

## Which rule each answer follows (2026-11-03)

`rules.py DIR ...` reads each control answer at n = 4 (cells 15, 27) as a weight on the stated value,
w = (answer - shown mean) / (stated value - shown mean), on tasks where the two differ by at least 30 (60 or 61 of
200 per cell), and labels it with the nearest rule within 0.05: Bayes-optimal (w = 0.90 at stated sd 10, 0.20 at sd
60), the two precisions swapped (0.10, 0.80), the stated value only (1), the shown mean only (0), or the value counted
as one more number (0.20; the same as Bayes-optimal at sd 60). Shares, stated sd 10 / 60:

| Model | Bayes-optimal | swapped | value only | mean only | none |
| --- | --- | --- | --- | --- | --- |
| Qwen3.5 9B, reasoning | 97% / 98% | 2% / 0% | 2% / 2% | 0 / 0 | 0 / 0 |
| GPT-6 Sol, reasoning low | 95% / 100% | 0 / 0 | 2% / 0 | 0 / 0 | 3% / 0 |
| Haiku 5.5, medium / low | 100% / 98%; 95% / 97% | 0 | 0 | 0 | 0-5% |
| Qwen3 4B Thinking | 75% / 85% | 5% / 3% | 2% / 0 | 5% / 0 | 13% / 11% |
| Olmo 3 7B Think | 18% / 20% | 3% / 0 | 67% / 70% | 8% / 8% | 2% / 2% |
| GPT-6 Sol, reasoning none | 2% / 26% | 13% / 0 | 0 / 0 | 16% / 15% | 52% / 59% |

(GPT-6 Sol none at sd 10 also: value as one more number 16%.) Swapped precisions are rare. Olmo's failure is mostly
answering with the stated value: of its 83 such traces, 1% mention a posterior or precision (it predicts "the
expected value of the overall distribution", e.g. prompt 3000: stated 333, sd 10, mean of four numbers 271; Bayes
326.8, Olmo 333). Of its 30 traces that do mention one, 22 reach the Bayes-optimal answer.

## Paraphrases with reasoning: Haiku 5.5 at medium effort (2026-11-04)

The 5,400 paraphrase prompts (`paraphrase-prompts.json`) through `../haiku/ask.sh` (Claude Code CLI, subscription,
8 at a time, about an hour), replies in `../haiku/replies-medium-paraphrase/`; all 5,400 give a number.
`python3 paraphrase_score.py ../haiku/replies-medium-paraphrase ../haiku/replies-medium paraphrase-scores-haiku.csv`
scores them as for GPT-6 Sol; `paraphrase_split_haiku.py` splits replies by whether Haiku thought first.

| Wording | no thinking, per cell | with thinking: = stated / within 1 of Bayes |
| --- | --- | --- |
| about m, give or take tau | 4-36% | 71% / 31% |
| Mean: m +- tau | 2-74% | 91% / 20% |
| earlier estimate m, s.e. tau | 0-28% | 8% / 99% |

Unlike GPT-6 Sol, whose informal-wording failures are mostly replies that skip reasoning, Haiku gives the stated value
even when it thinks first. Under the paper's wording it matches the Bayes-optimal weight from n = 2 on.
