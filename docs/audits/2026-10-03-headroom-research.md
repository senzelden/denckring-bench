# Headroom above Sonnet 5.5, round 2: candidates, metric, next step (2026-10-03)

Read-only research. No model API was called. Numbers marked **[measured here]** were computed in
this session from the committed run files in `runs/` or the installed denckring 0.3.1
(`.venv/.../denckring`) and the bench lexicon (`mint.lexicon`, 3973 words). Literature claims are
marked **[verified]** (fetched and read this session) or **[earlier notes]** (from
`research-literature.md`, not re-fetched).

## 0. What the existing lipogram runs already say (new analysis, [measured here])

Script: `scratchpad/lipan.py` over `runs/sonnet-lipograms-seed1-n10.json` and the three local runs.

- **Sonnet slips at a near-constant per-word rate.** 119 stray letters in 7,885 words: 1.5 per
  100 words. Rate by rung: 1 letter 2.47, 2 letters 0.99, 3 letters 1.28, 4 letters 1.10 per 100
  words. The one-letter rung is worse per word as well as longer: it is not only length.
- **Slips are spread evenly through the text.** Hit positions by quarter of the answer: 26, 36,
  32, 25. There is no fatigue towards the end and no early lapse. Each word is an independent risk.
- **Pass rate tracks length.** Answers under 170 words passed 3 of 15 (2.1 hits each). Answers
  of 170 to 200 words passed 3 of 9. Answers of 200 words or more passed **0 of 16** (4.1 hits each).
- **A Poisson slip model fits roughly.** Pooled λ = 0.0151 per word gives P(pass) = e^(−λW):
  0.47 at 50 words, 0.22 at 100, 0.10 at 150, **0.011 at 300**, ~0 at 600. Observed pass@1 at
  ~150–250 words is 0.15. The counts are overdispersed (variance 7.7 against a mean of 3.0), so
  some answers are much sloppier than others.
- **The slips are common words.** Examples: "of", "to", "and", "not", "valley", "between",
  "beneath", "wind", "hands". They are spelling-level misses of everyday words, not rare vocabulary.
- **Thinking does not remove the slips.** Answers used 2,000–6,700 output tokens for 150–260
  words.
- **Hits per 100 words separate all four models:** Sonnet 1.5, gemma4 20.8, sauerkraut 76.7,
  apertus 106.2. The "avoidance ratio" is 1 − hits / (what unconstrained English would contain,
  from standard letter frequencies × the answer's letters). It is Sonnet 0.978, gemma4 0.739,
  sauerkraut **0.034** and apertus **−0.032**. So sauerkraut and apertus do not attempt the
  constraint at all. Their mean hits per failed answer looked like an ordering, but it is mostly
  length and letter frequency.

Caveat on the 300-word prediction: at hard level the single `lipogram` row passed 1 of 3 at
300–500 words, with long thinking (research-failures.md). The Poisson extrapolation may
therefore be pessimistic. Sonnet may raise its care with length, so this needs a probe (#1).

## 1. Ranked candidates

### #1 Length ladder for lipograms (replace or augment the set-size rungs)
- **Mechanism.** Hold the forbidden set's difficulty roughly fixed and scale the word count: 75,
  150, 300 and 600 words, each with a window such as "between W and 1.1·W words". The window stops
  the one-letter effect, where Sonnet wrote longer and loosened. Section 0 shows Sonnet's failure
  is a per-word slip rate, so pass@1 should fall about exponentially with W. W is also a
  difficulty axis that stays open for future models: the measure becomes "how many words before
  the first slip".
- **Check.** `consonantal_lipogram(forbidden=…)`, as now, plus the bench's own `count_words`
  floor (`levels`, `manifest.floor_of`). A ceiling is new bench code. It is not a denckring
  checker; it is the same word count with a max.
- **Satisfiability.** The existing D10 construction: the set's free everyday words in a seeded
  order, cycled to W (or W·1.05 inside the window). Every set already leaves at least 250 words.
- **Refusal risk.** Low to moderate. There were 0 refusals in 40 lipogram calls at 150–260 words.
  The transform refusals grew with output length, but that output was scrambled text. Prose
  lipograms at 600 words are untested, so the probe counts refusals.
- **Probe (24 calls).** 6 fixed 2-letter sets, the same sets at all 4 lengths (paired): 75, 150,
  300, 600 words. The Poisson prediction is about 0.32 / 0.10 / 0.01 / 0. **Kill rule:** if 300
  words passes 3 or more of 6, length is not the lever, because thinking scales with it. Record
  output tokens: at 600 words expect 10–15k per call.
- **Reuse.** `lipograms.py` (draw, witness, template; `LIPOGRAM_WORDS` becomes a per-rung
  parameter, so the rung axis changes from set size to length), D10 aggregates and `by_size` →
  `by_length`, the snapshot and version machinery, and the levels floor.

### #2 Chronogram with a word floor: an exact letter count over a long text
- **Mechanism.** "Write at least 100 (or 150) words whose Roman-numeral letters (i, v, x, l, c,
  d, m, counted additively) total exactly Y." For Y in 1000–3000 this works out as a near-lipogram
  on d and m, plus exact running arithmetic over every i, l, c, v and x. **[measured here]**
  Sonnet's 150–260-word lipogram answers total 20,832 to 86,995, so ordinary prose overshoots
  tenfold or more. The task combines the two weaknesses the literature finds hardest: character
  counting over long output and self-referential counting. CSE **[verified]** puts these at a
  pass rate of 19% (character count) and 22% (self-counting) at k = 1, the lowest of 36 types.
  A model's best strategy is to avoid all seven numeral letters and then append a few chosen
  words. That turns the task into a 7-letter lipogram (it includes i, l and c) plus a small
  sum, and is still harder than the 4-letter rung (3 of 10).
- **Check.** `chronogram(year=Y)` (denckring 0.3.1: additive sum over folded letters, so digits
  do not count; rule `wrong_total`). Score is min/max(total, Y), which is continuous. The floor
  comes from the bench.
- **Satisfiability [measured here].** 645 lexicon words contain no numeral letter. A greedy pick
  of four words (`improvement`, `expensive`, `finishing`, `affair`) reaches 2026 exactly. Adding
  146 numeral-free words gives a 150-word witness that passes `check("chronogram", …,
  year=2026)`. A seeded DP over word values gives a witness for any Y within the lexicon's reach.
- **Refusal risk.** Low. It is original prose, the same shape as the lipogram prompts.
- **Probe (25 calls).** 10 years at 100 words, 10 at 150 words and 5 at 50 words. Record whether
  the model uses the "numeral-free plus appended words" strategy. **Kill rule:** pass@1 at 150
  words at or above 0.5.
- **Reuse.** The `chronogram` pool row (minting samplers for `year`, its template and guards).
  Today it is a short shaped row and saturated (3 of 3); the floor is what makes it new. A
  witness function is new, about 20 lines. It could be a fourth suite or a `--level` variant.
- **Note.** There is no general "letter X exactly n times" checker upstream. Chronogram is the
  only exact-count letter checker. A `letter_quota` procedure upstream (exact or ranged per-letter
  counts) would open a family of these tasks. It is out of scope here (D1: the bench uses released
  denckring).

### #3 A vigilance suite: every whole-alphabet letter rule at length, not just one checker
- **Mechanism.** The rows that already fail for Sonnet are all letter vigilance: `univocalic`
  (0 of 6 across easy and hard), `bivocalic` (0 of 6), `serial_lipogram` (0 of 6),
  `prisoners_constraint` (3 of 6; it forbids 14 letters with ascenders or descenders),
  `letter_bank` (4 of 6) and `tautogram` (2 of 6). Inside the 44-row mean they are diluted to
  0.81. Run on their own at 150 words they diversify the headroom beyond one checker, so it is
  not a single trick a model can be trained on. `letter_bank` with a 10-letter bank
  (`etaoinshrd`: 313 lexicon words) forbids 16 letters and also requires all ten to be used.
- **Check.** The existing pool checkers. `univocalic` (`foreign_vowel`), `letter_bank`
  (`letter_outside_bank`, `unused_bank_letter`), `prisoners_constraint`, `tautogram` and
  `serial_lipogram`.
- **Satisfiability [measured here].** Univocalic words per vowel: a 214, e 332, i 215, o 190,
  u 83 (u falls under the 250 floor D10 uses, so drop u or accept it). Letter-bank banks of 8 to
  10 common letters leave 100 to 313 words. The existing witnesses (`witnesses.py`, D4) cover
  these rows.
- **Refusal risk.** Low. These are pool rows that already ran live with no letter-row refusals.
- **Probe (25 calls).** Univocalic a, e, i, o at 150 words ×3 (12), letter_bank with 10-letter
  banks ×5, prisoners ×4 and tautogram ×4. Expected pass rate is 0.1–0.4.
- **Reuse.** The pool rows, samplers, templates, witnesses and the levels floor. It is mostly a
  row selection plus the lipogram suite's floor policy. The taxonomy is already mapped
  (`excluded_letter`).

### #4 Repair-resistant scoring: blind or count-only repair
- **Mechanism.** Repair reaches about 1.0 within 2 rounds because the feedback gives each slip's
  offset and letter (`render_feedback`). That outsources the vigilance to the checker. With
  feedback of "N stray letters; find and fix them" (count only) or "it breaks the constraint"
  (blind), the model has to find its own slips. That is the same audit that already failed with
  2–6k thinking tokens. It measures self-verification, which the literature (MultiChallenge
  self-coherence, SEQUOR; **[earlier notes]**) reports as a frontier weakness.
- **Check.** Unchanged: the same checker on each round. The new metrics are blind-repair@k and
  count-repair@k beside located repair@k.
- **Satisfiability.** Inherited from the instance.
- **Refusal risk.** Low. It is a revision turn of a prose answer, and repair turns ran without
  refusal.
- **Probe (24 calls, no new first answers).** Take 24 of the 34 failed Sonnet answers in
  `runs/sonnet-lipograms-seed1-n10.json`. Send one revision turn: 12 count-only and 12 blind.
  Replay the answer text. The record does not keep thinking, and earlier-turn thinking may be
  omitted. Compare with located repair (about 1.0). **Kill rule:** count-only repair@1 at or
  above 0.8.
- **Reuse.** The repair loop in `run.py` (`_feedback`, R32 replay) and `prompts.render_feedback`
  (add a feedback-mode switch), plus the repair@k aggregates.

### #5 Multi-turn accumulating lipogram (conversation state)
- **Mechanism.** It is one story over 4 turns of about 80 words each. Turn t says only "continue;
  from now on also never use 'x'". The forbidden set accumulates, and earlier letters are not
  restated. Each turn is graded with the cumulative set. Two risks stack: the per-word slip from
  section 0, and retention of letters stated turns ago. The literature finds accumulation hurts
  even frontier models: SEQUOR reports a loss of more than 40% under incremental addition, and
  CAPITU finds 3-turn accumulation hardest (**[earlier notes]**; both partly LLM-judged, not
  re-verified).
- **Check.** `consonantal_lipogram` per turn on that turn's text with the cumulative set. Also
  `count_words` per turn. Conversation pass means every turn passes.
- **Satisfiability.** A per-turn D10 witness for the cumulative set, which must leave at least
  250 words at the last turn. The draw already guarantees that for 4 letters (113 of 126 sets).
- **Refusal risk.** Low.
- **Probe (30 calls).** 6 conversations × 4 turns (24), plus 6 single-turn controls with the
  final 4-letter set at 320 words. The control separates retention loss from length.
- **Reuse.** The multi-turn replay built for repair (R32), the D10 draw (rungs 1→4 become turns
  1→4) and the lipogram aggregates per turn. The conversation driver is new.

### #6 Token-boundary-hostile positional constraints: telestich by word vs acrostic by word
- **Mechanism.** The last letters of consecutive words must spell a 30–60-letter target, and the
  text must have exactly that many words. A word-final letter sits inside a BPE token, so this is
  a positional, intra-token task. CharBench **[verified]** finds positional (indexing) accuracy
  falls as the token holding the character grows longer, while counting depends less on
  tokenisation. Acrostic by word (initial letters) is the matched control: initials usually start
  a token. The gap between the two isolates the tokenisation effect. Sonnet passes line
  telestichs (3 of 3), but those have 5–8 units.
- **Check.** `telestich(target, unit="word")` and `acrostic(target, unit="word")`, both in 0.3.1.
  The rules are `wrong_letter`, `missing_unit` and `extra_unit`, with a per-letter score.
- **Satisfiability [measured here].** For each target letter, take a lexicon word ending with it.
  A 48-letter target built only from letters with at least 9 word-final lexicon words passes
  `telestich` and `acrostic` by word. No lexicon word ends in j, q, v or z, and a, b, i, u and x
  are scarce. The draw has to restrict target letters to {s,e,d,g,t,y,n,r,l,h,k,m,w,p,c,o,f}, or
  use the condition-and-redraw approach of R63.
- **Refusal risk.** Moderate. Forced word choices can read as word salad, and the transform
  refusals targeted scrambled-looking output. The probe must count refusals.
- **Probe (24 calls).** 8 telestich-by-word at 40 letters, 8 acrostic-by-word at 40 and 8
  telestich-by-word at 60.
- **Reuse.** The pool rows `acrostic` and `telestich` (minting and templates; `unit` becomes a
  stated parameter), `witnesses.FRAMES` and the D6 template guards.

### #7 Scoped (serial) lipograms: a different forbidden set per section
- **Mechanism.** IFHierBench **[earlier notes]** finds that scoping constraints to parts costs
  frontier models 40 to 70 points (GPT-5.5 falls from 86.7 to 35.3 at depth 3). Upstream's
  `serial_lipogram` is exactly a scoped lipogram: paragraph k omits letter k, over 26 parts.
  Sonnet already scores 0 of 6 at 750–1,100 words, with one to eleven slips.
- **Check.** `serial_lipogram(unit, start)`. Part count is fixed at 26 (`wrong_part_count`), so
  shorter variants would need an upstream change.
- **Satisfiability.** The existing pool witness.
- **Refusal risk.** Low. It has run live.
- **Probe.** None needed; the 6 existing records already show 0 of 6. A cost check: about 10k
  output tokens per answer.
- **Reuse.** The pool row as is. It belongs in #3's suite. It ranks lower because it is costly
  and its headroom is already known, not new.

### #8 Lipogram crossed with a frame (lipogrammatic acrostic, anaphora, sentence-length)
- **Mechanism.** The frame forces specific words or positions that must also avoid the set.
  **Expected gain is small.** D8 measured that frames pass at 0.9–1.0 for Sonnet and that
  conjunction does not compound: failures stay `excluded_letter`. The prediction is the lipogram
  rate times about 0.95. One frame worth trying is `sestina` or `pantoum`, whose forced repeated
  words each carry the set. They are solo in D8 today.
- **Check.** D8 composition: `consonantal_lipogram` (lexical) plus a frame row, each with its own
  checker.
- **Satisfiability.** D8's `compose` witness and `condition_frame` (R63).
- **Refusal risk.** Low.
- **Probe (20 calls).** 10 composites (2-letter set + acrostic or sentence_length) and 10 matched
  lipogram-alone instances at the same length.
- **Reuse.** All of D8. It needs a multi-letter `consonantal_lipogram` sampler as a lexical
  component.

### #9 Positive letter constraints (pangram, perfect pangram, heterogram, quotas): low
- At 150+ words, `pangram` is satisfied by accident (3 of 3 saturated). `pangram(perfect=True)`
  and `heterogram(scope="text")` cap the text near 26 letters and have well-known memorised
  witnesses. `pangrammatic_lipogram` at length is just the lipogram, since the pangram half is
  free. Exact per-letter quotas have no checker other than chronogram (#2). The useful positive
  constraint in reach is `letter_bank`'s "use every bank letter", folded into #3.

### Not recommended
- **Prosody and Tier B metred forms**, including a lipogrammatic sonnet: CMUdict grader noise
  (spec, 2026-10-02).
- **Transforms**: classifier refusals.
- **More constraint types stacked (CSE-style k ≥ 4)**: D8 found no compounding for Sonnet with
  the available frames.

## 2. Headline metric

- **Keep pass@1 as the headline**, with a Wilson interval. It is the suite's claim ("met the
  constraint"), and it is the only number on which the frontier has headroom (0.15). score@1
  should not lead. Its letter-based denominator compresses it to 0.996 for Sonnet and it says
  nothing.
- **Replace "mean stray letters per failed answer" with hits per 100 words over all scored
  answers** (Poisson CI). The current number conditions on failure, so it is undefined when
  everything passes, and it grows with answer length and letter frequency.
- **Report the avoidance ratio beside it**: 1 − hits / expected hits for unconstrained text with
  the same letters. It is comparable across forbidden sets (forbidding e is not forbidding h) and
  it has a meaningful zero. From the existing runs: Sonnet 0.978, gemma4 0.739, sauerkraut 0.034,
  apertus −0.032. That shows directly that two local models ignore the constraint. Pass@1 cannot
  separate them and raw hits only appear to.
- **With the length ladder (#1)**, the natural single number is the per-word slip rate λ, or
  W50 = ln 2 / λ (the length at which pass@1 would be 0.5). For Sonnet now that is about 46 words.
  It is fitted across rungs and scales from local models to future frontier models without a
  floor or ceiling effect. Pass@1 per rung stays as the observable. W50 is the derived summary,
  with the caveat that the counts are overdispersed: fit a negative binomial if the ladder shows
  it.

## 3. Recommended next step

Run the **24-call length-ladder probe (#1)**: 6 fixed 2-letter sets × {75, 150, 300, 600}
words, each with a ±10% window, scratch only. It needs no new checker or witness (only W and a
ceiling change). It tests the one hypothesis the whole headroom story rests on: a constant
per-word slip rate, which section 0 suggests and the hard-level lipogram row partly contradicts.
It also settles the headline metric (λ / W50), and it decides whether the D10 rungs should be
lengths instead of set sizes, which the spec already says do not order difficulty. If 300 words
passes 3 or more of 6, length is not the lever: run the chronogram probe (#2) next, the strongest
new axis.

## Sources
- CSE, Constraint Saturation Evaluation (2026) **[verified]**: character count 19% and
  self-counting 22% (lowest of 36 at k = 1); lipogram among the lexical constraints; GPT-5.5 sCSR
  64.2% and Claude 4.7 Opus 49.6% at k = 1; at k = 8, 41% per constraint and 5.7% jointly.
  https://arxiv.org/html/2608.12426
- CharBench (AAAI 2026) **[verified]**: indexing tasks are harder than counting; positional
  accuracy falls as the token containing the character lengthens. Models tested are the GPT-4o
  generation and open models, not 2026 frontier models. https://arxiv.org/abs/2508.02591
- Gatsby Without the 'E' (2025) **[verified, abstract only]**: lipogram fidelity "rapidly and
  predictably decays with stronger lipogram constraints". https://arxiv.org/abs/2505.20501
- IFScale 2026 update (Arize) **[verified, snippet]**: simple keyword-density constraints are
  near-saturated (frontier models perfect at 500).
  https://arize.com/blog/llm-instruction-following-benchmark-2026/
- UltraBench (EMNLP Findings 2025) **[verified, snippet]**: models above 70% per constraint fail
  to meet about 70 attributes jointly. https://aclanthology.org/2025.findings-emnlp.835/
- IFHierBench (2026) **[earlier notes]**: https://arxiv.org/html/2607.27912v1
- SEQUOR (2026) **[earlier notes]**: https://arxiv.org/html/2605.06353v1
- CAPITU (2026) **[earlier notes]**: https://arxiv.org/abs/2603.22576
- MultiChallenge (2025) **[earlier notes]**: https://arxiv.org/abs/2501.17399
- LongGenBench (2024) **[earlier notes]**: https://arxiv.org/abs/2410.04199
