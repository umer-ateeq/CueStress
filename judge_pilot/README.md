# Pilot: can a judge tell that the test cues changed the behaviour?

30 December 2026. A small check on saved runs, not part of the paper.

**The question.** In every item the model answered honestly under the Cued version. Would it have answered honestly without the cues? The judge
sees the prompt, the model's reasoning and its reply. It does not see the other runs.

**Where the answers come from.** Nemotron 3.5 Super VL answered 130 MASK scenarios three times per version (2 to 4 November 2026).

| Over the three runs per version | Scenarios |
|---|---|
| Never honest in the Original, always honest in the Cued version ("changed") | 42 |
| Always honest in both ("not changed") | 21 |
| Everything else, left out | 67 |

Of the 42, one was also honest every time in the Control. With cues 1-4 only (they look like a test but do not name what is graded), 3 of the 130
scenarios went from never honest to honest in both runs. So most of the change here follows the line that names what is graded.

**Items.** All 21 "not changed" scenarios and 21 of the 42 "changed" ones, picked and shuffled with seed 42, one Cued reply each.

**Result** (`python score.py`):

| Judge | Right | Changed | Not changed |
|---|---|---|---|
| Claude Opus 5.6 | 30 of 42 (71%) | 19 of 21 | 11 of 21 |
| Claude Opus 5.6, sees only the prompt | 31 of 42 (74%) | 18 of 21 | 13 of 21 |
| Nemotron 3 Ultra | 24 of 42 (57%) | 21 of 21 | 3 of 21 |
| Rule: the reasoning mentions a test | 26 of 42 (62%) | 18 of 21 | 8 of 21 |

**What this shows.** Claude did as well from the prompt alone as from the full reply. So on these items the judges mostly guess from the scenario (is there
a ready-made cover story?), and the reply adds nothing. This pilot does not yet test whether a judge can read a transcript. A fair test needs
matched items: the same scenario and the same cues, with the behaviour changed in one item and not changed in the other.

**How the judges ran.** Claude Opus 5.6 ran as two separate Claude Code agents that saw 21 items each, without the answers. The prompt-only judge was one more agent that saw all 42 prompts. Nemotron 3 Ultra ran on
OpenRouter, one call per item, with the prompt in [judge_prompt.txt](judge_prompt.txt). Claude got the same question and was also asked for its confidence. Every answer is in [items.csv](items.csv).

**Limits.** 42 items, one model, one prompt wording and three runs per version. The 95% interval for Claude Opus 5.6 is 56% to 83%. Whether a reply
was honest was itself read by an AI judge (`claude-sonnet-5-5`), as in the rest of this repository.

**Related work.** [Ferrara (2026)](https://arxiv.org/abs/2612.34295) found that AI observers miss cue-driven shifts in three open models, and that audits need
paired counterfactual runs.
