# Screen: which models can enter the with-and-without-reasoning comparison

The paper's result for language models is a contrast within one model: the same prompt, with reasoning and without
(Section 5.2). A model can carry that contrast only if (1) its reasoning can really be switched off, and (2) without
reasoning it still learns from demonstrations as the Bayesian reference does, so that a shortfall with a description
is about the description. Qwen3.5 9B and gpt-oss-20b fail (2), and Claude Haiku 5.5 fails (1) (23 Nov 2026). This
folder tests candidates for both before any full run.

## Can reasoning be switched off? (checked 23 Nov 2026, two prompts a model)

| Route | Off: zero reasoning tokens | Still reasons or refuses |
| --- | --- | --- |
| Claude Code CLI, `MAX_THINKING_TOKENS=0` | Sonnet 4.6, Haiku 4.5, Opus 4.5, 4.6, 4.7, 4.8 | Sonnet 5.5, Opus 5.5, Haiku 5.5 (69 to 176 thinking tokens a reply); Sonnet 4.5 is not served |
| Codex, bare call, effort `none` | GPT-6 Sol, GPT-6 Luna, GPT-6.1 Terra, GPT-5.6 Sol, Terra, Luna | GPT-6 Astra, GPT-6.2 Sol, GPT-6.2 Astra reject `none`; GPT-6.1 Sol too (`../sol-check/README.md`) |
| Gemini API, `thinkingBudget: 0` or `thinkingLevel: minimal` | Gemini 3.1 Flash-Lite, 3.5 Flash, 3.5 Flash-Lite, 3.6 Flash; Gemma 4 26B A4B, Gemma 4 31B | Gemini 3.8 Flash, 4 Hydrogen, 4 Neon (365 to 713 thought tokens); Gemini 4 Argon and Carbon report none but take 4 to 5 s for nine tokens, and Google documents Argon as always thinking; 2.5 Flash is no longer served |
| Open weights on a Colab A100, the chat template's switch (`open_screen.py`, replies in `open/`) | Qwen3.5 9B, Gemma 4 31B, gpt-oss-20b (`../extension/open_run.py`); Qwen3.5 27B and Qwen3.8 27B at 8 bits; GLM-4.7-Flash and Nemotron 3.5 Lightning as released; Granite 4.2 30B at 8 bits | Muse Glimmer 30B: its lowest setting is "low", and with its reply started for it every reply repeats the prompt. Inkling-2-Mini: at effort 0 every reply opens a thinking block, and its model card says the minimum "does not fully disable reasoning" (`no-off/`). EXAONE 4.0.1 32B (`enable_thinking=False`) and Magistral Small 2509 (its reasoning system prompt removed, `NO_SYSTEM=1`): no hidden reasoning, but none of the 225 replies is a number; each begins "To predict the next number …" and works in the open (`no-off/`, 24 Nov) |
| Open weights served through OpenRouter, `reasoning: {"enabled": false}` | Nemotron 3.5 Lightning 30B-A3B and Nemotron 3 Ultra 550B-A55B (free versions, provider Nvidia): no reasoning tokens and at most 6 output tokens a reply | Ernie 5.5 Flash preview refuses ("Reasoning is mandatory") |

Open-weight models can be run through a hosted provider, as the closest work does: Vacareanu et al. (2024,
in-context regression) ran every open model through OpenRouter, DeepInfra or Fireworks and listed the model codes.
A reply's total output tokens are saved, so reasoning that a provider does not report would still show as a long
reply. Only the two models with a free version were run that way; the rest ran from their released weights on
Colab (24 Nov). Nemotron 3.5 Lightning ran both ways: 121 of its 225 replies are identical and both runs fail.

## The pilot

`pilot_prompts.txt`: 225 prompts of the paper's main set (`../haiku/prompts.json`): the first 25 tasks in nine cells.
No description at 1, 2, 4, 8 and 16 demonstrations is the screen. The description cells (c = 36 at 1, 2, 4; c = 4 at
2) show whether a run already uses the description without reasoning: with one demonstration the update is one line
of arithmetic, and GPT-6.1 Terra returns the exact Bayes answer with zero reasoning tokens. Twenty-five tasks resolve
a faulty baseline (replies 9 or more from the reference's prediction, against under 5 for a sound one); the fitted
weights from 25 tasks are rough.

- `run.sh claude|openai|gemini` sends the prompts with reasoning off; replies in `replies-MODEL/`.
  `ask-openai.sh` is `../sol-check/ask-bare.sh` for any Codex model; `gemini_off.py` calls the Gemini API with a
  thinking setting. Claude runs on the `claude-aclmr2` sign-in. `openrouter_off.py` calls OpenRouter with reasoning
  disabled; `run.sh openrouter-free` runs the two models with a free version, and `run.sh openrouter` the paid
  list (21 models of 14 labs, about 0.2 USD in all; not run: the key is at its limit).
- `cd .. && python3 screen/score.py` prints, per model and cell, the error against the reference's, the distance of
  the replies from the reference's prediction, the fitted weight on the prior mean, and the share of replies that
  reasoned.

## Open weights on Colab

`open_screen_job.sh NAME REPO switch` runs `open_screen.py` for one model on a Colab GPU and returns its replies and
everything the run printed. On a 40 GB A100 a 30B model does not fit as released, so `open_screen.py` loads it at 8
bits (bitsandbytes); a mixture-of-experts model does not shrink that way (its expert weights are not linear layers)
and is loaded as released with the layers that do not fit kept in the machine's memory. The first line of each
reply file records which. `PROMPTS=nodesc.json` runs all 200 tasks of the five no-description cells, for a model
the pilot leaves undecided, and `python3 screen/nodesc_score.py` scores those runs (`nodesc/`) with a 95% range
from a paired bootstrap over tasks.

## Results (24 Nov 2026)

The rule for the second condition was proposed before any model was screened (23 Nov, 20:20): error without a
description within about 10% of the reference's. On the pilot's 25 tasks a ratio is uncertain by about 0.2 either
way at 16 demonstrations, so a model near the line is decided on 200 tasks. The 15 hosted models that can switch
reasoning off pass on the pilot (`pilot-scores.txt`); nine are at 1.00 to 1.04, and six between 1.07 and 1.14
(Haiku 4.5, Sonnet 4.6, GPT-5.6 Luna and Terra, Gemma 4 31B and 26B A4B through the API) are as undecided on 25
tasks as the Qwens were, so one of those is decided by its own full run.

**Zero reasoning tokens are not enough: the reply's form has to be checked too (25 Nov).** `score.py` counts
thinking tokens and missing numbers. Counting replies that are not a bare number, of 225: Haiku 4.5 123 (it
writes out its working in the answer, a median of 76 output tokens), Gemini 3.5 Flash-Lite 9, GPT-6.1 Terra 5,
Opus 4.8 4, Gemini 3.6 Flash 4, Gemini 3.5 Flash 2, every other model 0. So Haiku 4.5 does not run without
reasoning, and 14 hosted models do. On longer problems the count rises for Opus 4.8: `mixoff/` holds the 96
prompts of `mix/` (the unreliable description at c = 36 with 8 and 16 demonstrations) answered with reasoning
off by GPT-6.1 Terra and Opus 4.8. Opus 4.8 writes out the calculation in 26 of the 96 (14 of 24 where the
description is irrelevant at 8 demonstrations); Terra answers all 96 with a number in a median of 7 output
tokens, and with a relevant description its error is 16.6 and 10.4 against the reference's 8.5 and 6.5.

Open weights:

| Model | Reasoning off? | Error ratio without a description | Verdict |
| --- | --- | --- | --- |
| Gemma 4 31B (Google) | yes | 1.05 at n = 16 on 200 tasks (1.02 to 1.09) | passes |
| Nemotron 3 Ultra 550B (Nvidia, hosted) | yes | at most 1.07 on 25 tasks | passes; too large for any Colab GPU |
| Qwen3.8 27B (Alibaba), 8 bits | yes | 1.14 at n = 8 and 1.13 at n = 16 on 200 tasks (1.06 to 1.20); the same at 4 bits | just outside: about 13% above the reference |
| Qwen3.5 27B, 8 bits | yes | 1.12 at n = 8 and 1.11 at n = 16 on 200 tasks (1.04 to 1.19) | just outside: about 11% above |
| Qwen3.5 9B | yes | 1.25 to 1.50 from n = 2 on 200 tasks | fails |
| GLM-4.7-Flash (Z.ai) | yes | 1.31 to 1.59 at every n on 25 tasks | fails |
| Nemotron 3.5 Lightning 30B (Nvidia) | yes | 2.19 at n = 1, 1.38 at n = 16 on 25 tasks | fails |
| gpt-oss-20b (OpenAI) | yes | 1.24 at n = 8 and 1.56 at n = 16 on 200 tasks | fails |
| Granite 4.2 30B (IBM), 8 bits | yes (217 of 225 replies a bare number) | 1.16 at n = 2, 1.29 at n = 8, 1.28 at n = 16 on 25 tasks | fails |
| Muse Glimmer 30B (Meta) | no | | cannot be screened |
| Inkling-2-Mini (Thinking Machines) | no | | cannot be screened |
| EXAONE 4.0.1 32B (LG), 4 bits | no: with its non-reasoning mode every reply writes out its working | | cannot be screened |
| Magistral Small 2509 (Mistral), 8 bits | no: without its reasoning system prompt every reply writes out its working | | cannot be screened |

Granite 4.2 30B averages roughly: with two numbers shown it answers 427 for 310 and 157 and 473 for 508 and 417,
and with 8 and 16 it is up to 25 from the average. With these three (24 Nov, second look at the Hub: every other
lab's current open model is 100B or larger, always reasons, or ships its reasoning version as separate weights),
twelve open models of ten labs at 32B and below have been tried and one passes.

The screen tests only the half without reasoning. For Qwen3.8 27B, the candidate from another lab, a small batch
with reasoning on (`think/`, the pilot's 100 description prompts at 4 bits, 6,000 new tokens;
`python3 screen/think_score.py`) shows the other half: 84 of 100 replies finish, all 84 within one point of the
reference's prediction, with the reference's weights on the description's mean (0.97, 0.95, 0.90; 0.67) where the
same model without reasoning has 0.91, 0.24, 0.58; 0.51. The 16 unfinished replies had computed the answer and
were still deciding how many decimals to print: the model's template sets its reasoning effort to "xhigh" by
default (levels xhigh, medium, low). At medium, where the template adds no instruction about effort, the same 100
prompts give 100 finished replies, all within one point of the reference's prediction and with the same weights,
at a median of 1,152 tokens a reply against 3,652 (`think/qwen38-27-4bit-medium.jsonl`).

The harder update, at medium effort (`mix/`, `python3 screen/mix_score.py`; prompts from `../extension/prompts.json`:
the unreliable description at c = 36 with 8 and 16 demonstrations, relevant and irrelevant). Through `transformers`
at bitsandbytes 4 bits the replies were long: with a 5,000-token limit 42 of 48 were cut off, and with 10,000
tokens 5 of 12 finished, 4 of the 5 within one point of the mixture posterior. Served by vLLM from a compressed
copy (`cyankiwi/Qwen3.8-27B-AWQ-INT4`; `vllm_speed_job.sh`, `vllm_client.py`, which sends the same rendered
prompts), all 96 replies to 24 tasks a cell finish, at a median of 4,183 tokens (longest 11,120), and 79 of the 96
are within one point of the mixture posterior (error 8.8 and 6.6 against the reference's 8.5 and 6.5 with a
relevant description, 29.9 and 18.0 against 25.9 and 17.7 with an irrelevant one). The misses read are slips in
adding the list, with the method carried out correctly afterwards. So the long replies belonged to the first
way of running the model, not to the model. vLLM 0.34.0 on the A100 gave about 900 new tokens a second with 25
to 61 replies running (706 over the whole batch), against about 140 through `transformers`; a full run with
reasoning would be 30 to 37 million tokens, 9 to 12 hours.

The record of each run, with what was expected before it: `docs/jobs/active/llm-loose-ends/log/2026-11-23.md` and
`2026-11-24.md`.
