# The cells the main experiment lacks (started 19 Nov 2026)

Started on the three models run through subscriptions, Claude Haiku 5.5, Claude Opus 4.6 and GPT-6 Sol, and later
extended to all eight models of the paper's Section 5.2. The paper reports these cells in Section 5.2 and Appendix C;
`extension.csv` holds every run's ESS.

## What is run

4,600 prompts per run (`make_prompts.py`, `prompts.json`), on the main experiment's first 200 tasks:

| Cells | Prompts | Why |
| --- | ---: | --- |
| Each reliable description (c = 1, 4, 36) with no demonstrations | 600 | The baseline: what the description alone is worth to a model, before it has to combine it with demonstrations |
| The unreliable description at c = 36 with 0, 8 and 16 demonstrations, relevant and irrelevant arm | 1,200 | The reference's ESS rises from 1.8 with none to about 20 with sixteen; the paper reports one number from the rise |
| The unreliable description at c = 4 with 0, 1, 2, 4, 8 and 16 demonstrations, both arms | 2,400 | A second precision, to show that specificity counts for little at first and for much later |
| No description with 24 and 56 demonstrations | 400 | Makes the baseline curve's counts 1, 2, 4, then every 8 to 64 |

- The unreliable description states a 10% chance of being wrong and the irrelevant case, in the sentence of
  `../stated-matched`; `make_prompts.py` asserts that its prompts equal that design's and the main experiment's
  where they overlap. Only 10% is run: the plan's choice (the 50% design stays at c = 36, n = 1, 2, 4).
- Five runs, with the main experiment's settings and harnesses (`../haiku/ask.sh`, `../sol-check/ask.sh`): GPT-6 Sol
  at low effort and with reasoning off; Opus 4.6 at high effort with reasoning on and off; Haiku 5.5 at high effort
  (see `../haiku/run-high.sh` for why high).
- `run.sh opus|sol|haiku`, each in its own tmux session (`llm-ext-opus`, `llm-ext-sol`, `llm-ext-haiku`), logs
  `run-*.log`. Each skips answered prompts and repeats until complete, so restarting is safe.

## Scoring

`python3 score.py` (add `--partial` while runs are going). It gathers each run's cells from this folder, the main
run and the two folders of the matched design, reads ESS at each count with `analyze.worth` on the run's own
baseline curve, and writes `extension.csv`. Checked against known values: for the reference it gives the paper's
medians (1.0, 3.5, 34.6 for the reliable descriptions; 5.0 for the unreliable one at c = 36) and the values of the
plan (unreliable c = 36: 1.8, 3.8, 5.0, 8.5, 19.7, 20.2 at n = 0, 1, 2, 4, 8, 16; c = 4: 1.4, 2.1, 1.9, 2.4, 5.0,
4.1). Adding 24 and 56 to the baseline curve can move an existing ESS slightly from the paper's value.

## Open-weight models (20 Nov 2026)

- `open_run.py`: answers any of the prompt sets with gpt-oss-20b, Qwen3.5 9B or Gemma 4 31B on a Colab GPU, without
  reasoning (the readout of each model's paper row) or with it (vLLM); saves the raw replies, reasoning included.
  `open_job.sh` runs it for several models on one VM.
- `open/MODEL-plain.jsonl`, `open/MODEL-reason.jsonl`: the replies (ids `main:K`, `ext:K`, `fallback:K`,
  `matched:K`, K the index in that set's `prompts.json`). Without reasoning every set was run, the main experiment
  included; with reasoning gpt-oss-20b reran everything, and Qwen only the new sets (its main experiment is
  `../openrouter/qwen35-think`), as did Gemma (`../openrouter/gemma31-think`; its new sets ran on the Gemini API
  through `api_run.py`). All three files are complete (23 Nov).
- `open/gemma-none-api.jsonl`: Gemma 4 31B without reasoning on the Gemini API, every set (30 Nov to 1 Dec):
  `python3 api_run.py gemini gemma-4-31b-it open/gemma-none-api.jsonl main=../haiku/prompts.json ext=prompts.json
  fallback=../stated-fallback/prompts.json matched=../stated-matched/prompts.json --think-level minimal`. The API
  allows 30 requests a minute, and a prompt refused seven times is dropped, so rerun the command until the file
  holds 14,800 replies. This is the run scored as "Gemma 4 31B, none"; `open/gemma-plain.jsonl`, its Colab run, is
  scored as "Gemma 4 31B, none (Colab)". Both rows are in `extension.csv` and `paired.txt`.
- `open/gptoss-reason-medium.jsonl`: gpt-oss-20b at medium effort, every set (`gmed_job.sh` on Colab;
  `open_run.py --effort medium --budget 32768`). `open/gptoss-reason.jsonl` is the paper's low effort.
  `open/gptoss-reason-medium-api.jsonl`: 1,814 replies to the same prompts from OpenRouter, a check that the two
  servers agree.
- Replies cut off at the token limit were rerun once with the sampling each model's authors recommend
  (`--sample`; lines marked `resampled`). One still cut off after that has no answer: Qwen 70, the others none.
- `open_check.py DIR`: reply form, reasoning on or off, and agreement with the paper's replies on shared prompts.
  Its `value` is the reader `score.py` uses: no number for a cut-off reply or an error line; an answer that is
  one bare number outside 100 to 999 is scored as given.
- `score.py` reads these files as the runs named "…, none", "…, reasoning" and "gpt-oss-20b, medium"; `--partial`
  scores a run with missing replies (Qwen with reasoning has 193 in its emptiest cell). `baseline_check.py` prints each
  run's error without a description against the reference's and its fitted weight on the prior mean, and writes
  the paper's `tables/llm_baseline_table.tex` and `tables/llm_weight_table.tex`, and `errors.csv`, every run's
  error at each count with bootstrap intervals, which the paper's Figure 4 draws. `table.py OUT.md` turns
  `extension.csv` into the tables.

## Reply-by-reply analyses of stated reliability, from the reported runs (30 Nov 2026)

`reply_level.py` reads every run of `score.py` at its reported setting and gives, for the c = 36 description at a
stated 50% and 10% chance of being wrong under both warnings (the alternative left open, and stated): the fitted
weight on the prior mean, the share of replies within 2 of the reference's and of fixed-weight averaging's
prediction, the share closer to the reference where the two differ by at least 5, and the slope of each reply's
normalized weight on the reference's posterior relevance probability. It also gives the mixed design's median ESS
at both reliabilities for every run, and the rule each reply to a reliable description follows at four
demonstrations. It scores the first runs too (GPT-6 Sol at low effort with a code tool offered, Haiku 5.5 at
medium), where it reproduces the numbers the paper had until 30 Nov. `reply_level_out.py` writes the paper's
tables `llm_hedge_table.tex`, `llm_fallback_table.tex`, `llm_replylevel_table.tex` and `llm_matched_table.tex`
and the thesis's scatterplot, `../stated-fallback/trust_scatter_reported.pdf`. These replace the analyses of
`../stated-fallback/compare.py`, `trust_slope.py`, `trust_scatter.py` and `../sol-check/rules.py` in the paper
and the thesis, which read the first runs.

    python3 reply_level.py > reply_level.txt && python3 reply_level_out.py > reply_level_out.txt
