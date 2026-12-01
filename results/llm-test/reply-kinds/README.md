# What each reply is (19 Nov 2026)

A reading of replies already on disk, one reply at a time, to see what lies behind each model's ESS. No new model
calls. Not in the paper.

## What the replies show

**ESS is one number for the average squared error, and four different behaviours lie behind it.**

1. **With reasoning, a model works the prompt out as a textbook exercise.** Opus 4.6, GPT-6 Sol, Qwen3.5 9B and
   Gemma 4 31B write the Bayes answer to within one point in 97 to 100% of replies (200 tasks, c = 1, 4, 36,
   n = 1, 2, 4). The weight each reply puts on the stated mean is c / (c + n) to two decimals. With the unreliable
   description (stated 10%), Opus 4.6 writes the mixture posterior mean to within two points in 91 to 100% of the
   replies where that answer is more than 5 from the simpler rules. Their ESS equals the reference's because the
   answer is the reference's.
2. **Without reasoning, a frontier model blends, with too little weight on a specific description.** Opus 4.6 and
   GPT-6 Sol answer between the stated mean and the mean of the numbers shown in 50 to 88% of replies. At c = 1 the
   median weight on the stated mean is 0.50, 0.33, 0.14 to 0.18 at n = 1, 2, 4: the stated mean counted as one more
   number. At c = 4 it is still about that (0.52 to 0.57 at n = 1, against 0.80). At c = 36 it is higher but short
   (0.41 to 0.43 at n = 4, against 0.90).
3. **Without reasoning, a small model picks one source.** With one number shown, Gemma 4 31B writes the stated
   mean in 48% of replies and the shown number in 52% (c = 36; 2,000 tasks), and nothing in between. With two it
   writes their mean in 82 to 98% of replies. With none it writes the stated mean in all 2,000. The paper's
   "weight" for such a model is the share of replies that copy the description. Qwen3.5 9B at zero adds to the
   stated mean in 30 to 48% of replies (570 becomes 630, 491 becomes 531).
4. **A few broken replies can set the ESS.** gpt-oss-20b with reasoning gives the Bayes answer in 70 to 93% of
   replies, but at c = 36, n = 2 six of 200 replies carry 92% of the squared error (replies of 340 and 315 where the
   answer is 653 and 605): RMSE 32.2 with them, 9.0 without, reference 9.3.

**Haiku 5.5 "with reasoning" is partly without.** With one number shown it copies that number in 18 to 25% of
replies at medium effort and 45 to 65% at low. Every one of those replies used zero thinking tokens; the replies
that thought gave the Bayes answer. With the unreliable description its misses did think: 30 to 60% answer as if
the description were reliable.

## Scripts

Run from anywhere; each prints its table.

```bash
python3 cases.py gemma31 10 0,1,2,3      # individual tasks: model, stated sd, task numbers (2,000-task runs)
python3 classify.py gemma31 qwen9 gptoss # what each reply is, 2,000-task runs without reasoning
python3 reason_cases.py                  # the same for the 11 runs of the main experiment (200 tasks)
python3 unreliable.py                    # which rule each reply to the unreliable description follows
```

A reply is "Bayes answer" within 1 of the reference (2 for the unreliable description), "stated mean" when it
equals it, "data mean" within 1 or 2 of the mean of the numbers shown. The thresholds are a reading aid, chosen by
hand. No reasoning text was saved with any run, so what a model did while reasoning is read from its answer only.
