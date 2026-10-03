# What denckring should change upstream, learned from denckring-bench

Read-only audit, 2026-10-03. Bench `985fcf8` (main, clean), pinned to PyPI `denckring[en]==0.3.1`.
Upstream `/home/senzelden/code/denckring` at `c2b8261` (main, 23 commits past `v0.3.1`, version still
0.3.1). PR #34 (templated hints, ADR 0050) is merged there. Every upstream claim below was checked on main,
and every behavioural claim was re-run against the installed 0.3.1 (the checkers involved are unchanged
between `v0.3.1` and main; `git diff v0.3.1 HEAD -- src/denckring/procedures` touches only
`multiple_constraint`, `portmanteau` and `s_plus_7` docs, plus new rows).

Paths: `B/` = `denckring-bench/`, `U/` = `denckring/` (main), `EN/` =
`U/packages/denckring-en-data/src/denckring_en_data/__init__.py`, `SPEC` =
`B/docs/specs/2026-09-07-constraints-benchmark-design.md`.

Labels: **P1** lets the bench delete a workaround or fixes a wrong verdict. **P2** removes a
hand-curated burden or unblocks rows. **P3** is quality or docs. **Breaking** means it changes a verdict,
a score, a default or a parameter shape that a 0.3.1 caller can observe. **Main** says whether `c2b8261`
already fixes the item.

## 0. Leads that did not hold up (read these first)

- **"owl" counted as two syllables is wrong.** CMUdict has `owl` as `AW1 L`, so it counts 1 (also
  `Owl`, `owls`, `owl's`). The failing probe line was *"The owl awakes and calls across the glen,"*.
  The 11th syllable comes from **`awakes`**: the word is not in CMUdict, so the spelling heuristic
  estimates it as 3 (the report says `estimated_words: 2`). SPEC:1004-1005 misattributes this. The real
  defects are A3 and A4. The first-pronunciation problem is real: `every family sings` counts 7 and
  fails a haiku line with `estimated_words: 0`.
- **Most of the "private imports" are public already.** `Lang`, `Meta`, `get` and `all_procedures` have
  been in `denckring.__all__` since v0.3.1 (`U/src/denckring/__init__.py`, `__all__`). The bench imports
  them from `denckring.core.protocol` and `denckring.core.registry` (`B/CLAUDE.md:39-47`). That is a bench
  fix with no upstream change. `denckring.lang.get_pack` is in `denckring.lang.__all__`
  (`U/src/denckring/lang/__init__.py:151-157`). Only `core.errors`, `eval.harness` and
  `core.text._CLAUSE_BREAK` are truly internal (B2, B4, B8).
- **`LanguagePack.nouns()` and `graded_words()` are protocol members.** They are documented in
  `U/src/denckring/core/protocol.py:383,387` and `U/docs/api/packs.md`. The gap is that the README never
  says the protocol is stable (E1), not that the methods are unpublished.
- **The rhyme cases are mostly defensible.** `someday` does not rhyme with `bay` because `_rhyme_of` keys
  on the last primary stress (`EN:315-320`), and CMUdict puts `someday`'s `EY` at secondary stress. In
  the sonnet, `gone`/`dawn`/`on` all share `AO1 N` in CMUdict. One asymmetry is real (A8).
- **The tier logic does not need upstream help.** The bench's prosodic test (`B/src/denckring_bench/tiers.py:16-21`)
  can use `describe(pid).reading.determinacy` (`U/src/denckring/core/describe.py:55-57,216`), which is
  already public.

## A. Checker correctness defects

**A1. `consonantal_lipogram` does not fold its `forbidden` letters, so an accented letter passes vacuously.**
- Evidence: measured. `check("consonantal_lipogram", "Le garçon chante.", lang="fr", forbidden="ç")`
  returns satisfied with no violations, and so does `lang="de", forbidden="ä"` on `Mädchen`. With
  `fold_diacritics=False` it fails correctly. `lipogram` on the same input fails correctly. The bench
  draws only ASCII letters (`B/src/denckring_bench/lipograms.py:54-55`), so its runs are not affected.
  Its guard (`B/tests/test_lipograms.py:499-505`) covers accented *text*, not an accented *parameter*.
- Upstream: `U/src/denckring/procedures/consonantal_lipogram.py:35`. `banned = set(params.forbidden)`
  is compared with folded `letter_spans`. `lipogram.py:39-45` folds through `single_letter`
  (`core/text.py:101-131`; ADR 0035 D3 fixed exactly this for `lipogram`). The row declares
  `languages: [en, fr]` (`catalogue.yaml:1058`).
- Main: not fixed.
- Change: map each character through `single_letter(..., whole=params.forbidden)`, as `bivocalic` does,
  and build `banned` from the folded letters. Add a French golden case with `ç`.
- Non-breaking as a bug fix: the verdict becomes correct.
- **P1** (wrong verdict).

**A2. `boustrophedon` compares turned lines byte for byte and unturned lines stripped and casefolded.**
- Evidence: ruling R74 (`SPEC:722-724`). The workaround is `B/src/denckring_bench/transforms.py:222-244`
  (`graded_text` and `raw_text_offset`) plus `B/src/denckring_bench/run.py:263,304`. Measured: a trailing
  space on a turned line gives `line_not_turned` (score 0.75). The same space on an unturned line passes.
- Upstream: `U/src/denckring/procedures/boustrophedon.py:69` (`if line == expected`).
  `core/source_compare.py:167-168` strips and casefolds the parts.
- Main: not fixed.
- Change: compare `line.strip()` with `expected.strip()`. Pick one case policy for both checks; casefolding
  matches `rearrangement_report`. Add a golden case with an indented or trailing-space turned line.
- Non-breaking: a bug fix that only turns false failures into passes.
- **P1**: the bench can delete `graded_text`, `raw_text_offset` and the offset remapping.

**A3. Syllable counting reads only the first CMUdict pronunciation, while stress and rhyme read every variant.**
- Evidence: `B/scratchpad/research-denckring.md` §1b. Re-measured: 92 of the 3,973 band-10 words have
  variant syllable counts (`every`, `family`, `different`, `actually`, …). `check("haiku", "every family
  sings\n…")` fails with `7 syllables` and `estimated_words 0`, so D3's "unscore estimated" rule
  (SPEC:150-153) cannot catch it. The 2-syllable `every` and `family` are both in CMUdict. This is the
  Tier B blocker (SPEC:1003-1006).
- Upstream: `EN:197-202` (`syllable_count` uses `pronunciations()`, the first form, `EN:66-68`).
  `stress_patterns` and `rhyme_keys` use every form (`EN:257,263-270`). The metre scanner already
  accepts any combination (`U/src/denckring/core/prosody.py:64-104`). `line_syllables` and
  `syllable_evidence` (`U/src/denckring/lang/base.py:150-190`) sum single counts.
- Main: not fixed.
- Change:
  - Add `syllable_counts(word) -> (frozenset[int], exact)` to the pack. It is an optional protocol member,
    since the protocol is `runtime_checkable`, as `provenance.py:79-87` explains.
  - Make the line-count rows (haiku, tanka, syllable_count, cinquain, …) satisfied when some combination
    of counts meets the target. That is the satisfiability reading ADR 0014 already applies to metre.
  - Add an `Evidence.basis` value for "dictionary, ambiguous" so a caller can see when the verdict rested
    on a variant.
  - Record the reading change in an ADR.
- **Breaking**: lenient verdict changes on syllable rows.
- **P1** (wrong verdict).

**A4. The English spelling heuristic counts the `e` of `-es`, and lookup has no inflection fallback.**
- Evidence: §0. `awakes` is estimated as 3 syllables. `awake` is in CMUdict; `awakes` is not.
- Upstream: `U/src/denckring/lang/en.py:47-65` drops a silent `e` only when it is the last letter.
  `EN:197-202` looks up the exact letters. `glosses` already tries `_inflections` (`EN:229,273-291`).
- Main: not fixed.
- Change:
  - Treat a final `-es` or `-ed` after a consonant-e stem like the silent `e`.
  - In `syllable_count`, try `lemma + s` / `es` before falling back to the heuristic, reporting the result
    as estimated or with a new basis.
  - Measure the effect on the golden corpus with `denckring eval --all`.
- Non-breaking: estimated counts change, and they are flagged as estimates.
- P2.

**A5. Many source rows accept the unchanged source as a correct answer.**
- Evidence: SPEC D9 (`SPEC:676-681`) and `B/src/denckring_bench/transforms.py:83-85` (`FIXED_PARAMS`
  forces `ambiguous_nouns="strict"`). Re-measured with defaults, `check(pid, src, source=src)` is
  satisfied for: `n_plus_7`, `s_plus_7`, `anagram`, `transposal`, `homovocalism`, `homoconsonantism`,
  `cut_up`, `recombination`, `melting_text`, `mesostic`, `mathews_algorithm`, `cent_mille_milliards`
  and `larding`. `antigram` already refuses identity (`unchanged`).
- Upstream: `U/src/denckring/procedures/n_plus_7.py:105-112` (default `ambiguous_nouns="free"`, so
  every listed noun left unchanged counts as good, lines 189-197). The precedent is
  `antigram.py:38-47`.
- Main: not fixed.
- Change, in two steps:
  - 0.3.2: add `allow_identity: bool = True` to these rows, plus a `no_displacement` violation for N+7
    when no listed noun changed under any reading. A text with zero displacements is not an N+7 even if
    every unchanged noun is "ambiguous".
  - 0.4.0: flip `allow_identity` to `False` and make N+7's `ambiguous_nouns` default `"strict"` when a
    `dictionary` is supplied.
- 0.3.2 is non-breaking (opt-in). 0.4.0 is **breaking** (default flip).
- **P1** for `n_plus_7`/`s_plus_7` (wrong verdict; deletes `FIXED_PARAMS`). P2 for the rest, which the
  bench excludes.

**A6. Positional transform checkers compare index by index, so one dropped token cascades.**
- Evidence: `SPEC:692-694` ("score@1 is reported but harsh"). Also `research-denckring.md` §1a.
- Upstream:
  - `U/src/denckring/procedures/slenderizing.py:53-63`;
  - `every_nth_word.py:38-48`;
  - `core/source_compare.py:63-74` (`letter_class_report`) and `:205-221` (`positional_report`);
  - `n_plus_7.py:152-164`, where a word-count mismatch scores the whole text 0/1.
- Main: not fixed.
- Change: align with an LCS (`difflib.SequenceMatcher` on tokens or letters). Make `good` the matched
  count and emit substitution, insertion and deletion violations at their offsets. Verdicts stay the same
  (only an exact match scores 1.0). Record it in an ADR beside ADR 0005 (continuous score).
- **Breaking**: scores change.
- P2.

**A7. Violations without an offset where the checker has one.**
- Evidence: R73 and `SPEC:714-719`. `B/src/denckring_bench/prompts.py:355-366` collapses offset-less
  violations into one counted line per rule. `B/src/denckring_bench/composition.py:235-236` refuses
  offset-less violations.
- Upstream: `slenderizing.py:59-60,68-69` (`wrong_letter`, `extra_letters` set `offset=None`, though
  `letter_spans` yields offsets, line 51). `every_nth_word.py:44-45,53-54` (`wrong_word`, `extra_words`
  likewise from `word_spans`). `positional_report` (`source_compare.py:213-228`) already keeps them.
  `missing_part` stays offset-less by design (`source_compare.py:109-113`).
- Main: not fixed.
- Change: keep the spans and pass the offset. A missing tail can point at the end of the text.
- Non-breaking.
- **P1**: the bench can drop the "unplaced" path for these rules.

**A8. A "must not rhyme" pair fails if *any* variant pair rhymes.**
- Evidence: `SPEC:1005-1006` (the Tier B probe, `unwanted_rhyme` on a sonnet using `gone`/`on`/`dawn`).
- Upstream: `U/src/denckring/core/prosody.py:429`, where `does_rhyme = bool(keys[i][2] & keys[j][2])`
  serves both directions (rule at :459). Under the satisfiability reading, a pair need not rhyme if some
  variant choice keeps it apart. Secondary-stress endings (`someday`) are excluded by `_rhyme_of`
  (`EN:315-320`) and the docs do not say so.
- Main: not fixed.
- Change: for `unwanted_rhyme`, fail only when every variant pairing rhymes (or solve the scheme
  jointly). Document the primary-stress keying in `describe().reading`.
- **Breaking** (lenient).
- P3: the bench does not run Tier B.

**A9. Trivial passes.**
- Evidence: `B/docs/audits/2026-09-29-hint-audit.md:103-107`; `B/src/denckring_bench/data/prompt_omissions.toml:247-248`.
  Re-measured: `word_ladder` passes `cold` alone and passes a ladder that ends off its `target`.
  `eodermdrome` passes `dead`. `chronogram` passes `MMXXVI`.
- Upstream: `word_ladder.py:104-137` (`check` never reads `target`), `eodermdrome.py` (only
  `MIN_LETTERS=2`), and `chronogram`.
- Main: not fixed.
- Change: opt-in `min_steps` and "end at `target` when given" for `word_ladder`, and `min_letters` for
  `eodermdrome` and `chronogram`. Defaults keep today's behaviour.
- Non-breaking.
- P3.

**A10. Tokenisation quirks that read as checker errors.**
- Evidence: `B/docs/audits/2026-09-29-hint-audit.md:96-102`.
- Upstream:
  - `snowball.py:39` measures `len(word)` with `WORD_RE` (`lang/base.py:38`), which keeps apostrophes,
    so `I'm` counts 3;
  - `lang/en.py:19` (`_VOWELS = "aeiou"`) makes `y` a consonant for `monoconsonantal`;
  - a hyphen splits words in `sentence_length_constraint` and `snowball_sentence`.
- Main: not fixed.
- Change: count letters (not characters) in `rhopalic_violations`. State the `y` and hyphen readings in
  `describe().reading.tokenization` (E6).
- The snowball change is **breaking** (verdict); the rest is docs.
- P3.

## B. API and contract gaps (things to publish)

**B1. Publish each procedure's `violation.rule` vocabulary.**
- Evidence: `B/src/denckring_bench/taxonomy.py:9-45`, a ~400-line AST scanner over checker source with a
  list of constructions it cannot follow. `B/src/denckring_bench/data/failure_classes.toml:4-9` and
  SPEC:270-276 and 342-344 describe the maintenance cost per release.
- Upstream: `U/README.md:209-211` says rule strings are not stable. `Violation.rule` is a free `str`
  (`core/protocol.py:67`). Development feedback §11 (`U/docs/feedback/denckring-development-feedback.md:279-295`)
  asks for the same.
- Main: not fixed.
- Change:
  - Declare `rules: tuple[str, ...]` per procedure (on `Meta` or a class attribute) and check every
    emitted `violation.rule` against it in `BaseProcedure._report`. An upstream test can reuse the
    golden corpus.
  - Export `denckring.rules(procedure_id)`.
  - In 0.4.0, add rule ids to the README's stable list, with renames kept as aliases like procedure ids.
- Non-breaking (additive); the stability promise comes in 0.4.0.
- **P1**: the bench can delete the scanner and keep only the class map.

**B2. Export the error types from `denckring`.**
- Evidence: the bench imports `denckring.core.errors` (`InvalidParams`, `MissingCapability`,
  `UnknownLanguage`, `UnknownProcedure`; `B/CLAUDE.md:42-44`; `mint.py:38`, `cli.py:10`).
- Upstream: `U/docs/api/errors.md` documents every error as `denckring.core.errors.X`, while
  `U/README.md:209-210` calls everything under `denckring.core` unstable. `__init__.py` already imports
  `NoPromptHint` and `NotConstructive` but does not list them in `__all__`.
- Main: not fixed.
- Change: re-export `DenckringError` and all subclasses from `denckring` and add them to `__all__`.
- Non-breaking.
- **P1**: the bench drops a `core` import.

**B3. Say that the pack surface is a contract.**
- Evidence: the bench uses `get_pack(lang).alphabet/vowels/tokenize/graded_words/nouns/is_word`
  everywhere (`mint.py`, `witnesses.py`, `levels.py:153-155`). `B/CLAUDE.md:50-53` lists this as "no API
  promises".
- Upstream: `get_pack` is in `U/src/denckring/lang/__init__.py:151-157`. `LanguagePack` lives under
  `core.protocol` (`:330-388`) and is documented in `U/docs/api/packs.md`. The README's stable list
  (`U/README.md:181-207`) names the entry-point group and capability names only.
- Main: not fixed.
- Change: list `denckring.lang.get_pack` and the `LanguagePack` protocol as stable, and re-export
  `LanguagePack` and `get_pack` from `denckring`.
- Non-breaking.
- P2.

**B4. A public golden-case API.**
- Evidence: `B/src/denckring_bench/tiers.py:7,137-144`, which uses `golden_cases`, `unmet_requirements`
  and `GoldenCase` as the existence proof (D4).
- Upstream: `U/src/denckring/eval/harness.py:48,151,186`.
- Main: not fixed.
- Change: export `denckring.golden_cases(lang=None, *, runnable=True)` returning a documented `GoldenCase`
  with `provenance`, `requires`, `params` and `satisfied`.
- Non-breaking.
- P2.

**B5. Schemas that can be drawn from.**
- Evidence: rows that cannot be minted: `rhyme_scheme`, `syllable_count`, `sonnet`, `renga`,
  `proteus_verse`, `assonance_constraint`, `rondeau`, `quenina`, `calculator_word`, `kangaroo_word`
  and `llull_figure` (`B/scratchpad/research-denckring.md` §1, §1b, §3; `B/src/denckring_bench/mint.py:597-616,660-680`).
  `arca_musarithmica`, `hemeling`, `paronomasia` and `portmanteau` need a source or data document.
- Upstream: schemas on main lack:
  - patterns: `scheme` and `metre` are bare strings;
  - bounds: `syllable_count.pattern` is an unbounded `array[int]`, and `assonance_constraint.minimum`
    and `rondeau.rentrement_words` have no maximum;
  - enums: `proteus_verse.metre`, `llull_figure.figure`;
  - `quenina.n` (`quenina.py:74`) accepts any int, though only spiral sizes 1, 2, 3, 5, 6, 9, 11, …
    are valid (`quenina.py:30-41`).
- Main: not fixed.
- Change:
  - Add JSON-Schema `pattern`, `enum`, `maximum` and `examples` where the checker already refuses other
    values, and an `x-denckring-valid` list (or enum up to a cap) for `quenina.n`.
  - Optionally add a public `sample_params(procedure_id, rng, lang)` for rows whose space is closed.
- Non-breaking where the schema only restates what validation already refuses.
- P2 (unblocks rows).

**B6. A public renderer for templates the caller owns.**
- Evidence: `B/src/denckring_bench/templates.py:218-270` re-implements `prompt_hint`'s rule.
  `show_letters` (`:225-237`, R77) exists because `show` renders a letter-set string raw (`"et"`).
- Upstream: `prompt_hint` (`U/src/denckring/__init__.py`) renders catalogue hints only.
  `core/hints.py:47-79` (`placeholders`, `show`, `render`) are private.
- Main: partly. Templated `prompt_hint` and `UnsetHintParameter` are on main, unreleased.
- Change: `denckring.render_hint(procedure_id, template, *, lang, **params)`, validating as `check` does.
  Let a field declare how it reads in a sentence (for example `x-denckring-show: letters` renders
  `"e", "t"`), so `consonantal_lipogram`'s own hint stops saying `"et"`.
- Non-breaking.
- P2.

**B7. Publish text-unit definitions.**
- Evidence: `B/tests/test_templates.py:18,268-275` imports `core.text._CLAUSE_BREAK` so the clause guard
  follows the checker.
- Upstream: `U/src/denckring/core/text.py:177` (`_CLAUSE_BREAK`), `:210` (`_SENTENCE_END`),
  `lang/base.py:38` (`WORD_RE`). `describe().reading` (`core/describe.py:71-87`) carries
  `normalization` and `tokenization` but no units.
- Main: not fixed.
- Change: add `units: dict[str, str]` to `Reading` (clause: `, ; :` and line break; sentence:
  `. ! ? …`), or export the constants without underscores.
- Non-breaking.
- **P1**: the bench deletes a private import.

**B8. A stable uncertainty signal.**
- Evidence: D3's exclusion rule reads `metrics["estimated_words"]` (SPEC:150-153), and metrics keys are
  unstable (`U/README.md:209`).
- Upstream: `Report.evidence` and `Evidence.basis` (`core/protocol.py:74-122`) exist but are not in the
  README's stable `Report` field list (`U/README.md:192-197`).
- Main: not fixed.
- Change: add `evidence` to the promised fields. Add a basis for variant ambiguity (A3) so a consumer can
  decide "unscored" without a metrics key.
- Non-breaking.
- P2.

**B9. Pack data provenance.**
- Evidence: `B/src/denckring_bench/mint.py:206-212` reads `getattr(pack, "data_distributions")`.
- Upstream: `core/provenance.py:79-95` does the same `getattr` (by design: the protocol is
  `runtime_checkable`). `lang/base.py:68`.
- Main: not fixed.
- Change: export `denckring.pack_provenance(lang)` (it exists, privately).
- Non-breaking.
- P3.

**B10. `multiple_constraint` is too coarse to build on.**
- Evidence: SPEC D8 (`SPEC:569-573`): the score is 0, 0.5 or 1; parameters are keyed by id, so no row can
  appear twice; there are no per-delegate reports.
- Upstream: `U/src/denckring/procedures/multiple_constraint.py:81-86,115-136`. `hint_delegates` is on
  main (`core/base.py`).
- Main: hints fixed (ADR 0050). Score and shape are not.
- Change: `constraints: list[{id, params}]`, score as the product or mean of delegate scores, and
  delegate reports in `metrics` or a new field.
- **Breaking** (parameter shape).
- P3: the bench composes in its own code.

**B11. `expected` text for letter sets.**
- Evidence: R80 (`SPEC:815-817`). Repair feedback prints `any letter outside 'et'`.
- Upstream: `consonantal_lipogram.py:42`.
- Main: not fixed.
- Change: render the set as quoted letters (`none of "e", "t"`), as `show_letters` does. Wording is not
  under the stability promise.
- Non-breaking.
- P3.

## C. Metadata the bench hand-curated that belongs upstream

**C1. Typed parameter roles.**
- Evidence:
  - `B/src/denckring_bench/composition.py:265-269` treats every `None` default as "inferred";
  - `B/CLAUDE.md:50-52`;
  - `B/src/denckring_bench/data/prompt_omissions.toml:1-248` gives each unstated parameter a reason in
    prose (reading policy, leniency, switch, material, tolerance, search budget, apply-only).
- Upstream: `None` means several things:
  - inferred (`tautogram.py:14`, `univocalic.py:16`);
  - "all units" (`anaphora.py:28-30`);
  - apply-only (`word_ladder.py:110-112`);
  - a default dictionary (`n_plus_7.py:82-89`);
  - optional data (`arca_musarithmica.py:24`).
- Main: partly. `Meta.hint_omits` (`core/protocol.py:270-273`) and `core/hints.py:27-46`
  (`UNSTATED_PARAMS`) are on main, unreleased, written as prose, and private.
- Change: `json_schema_extra={"x-denckring-role": ...}` on every field, with a closed set: `task`,
  `inferred`, `policy`, `leniency`, `switch`, `material`, `tolerance`, `budget`, `apply_only`. Derive
  `hint_omits` and `UNSTATED_PARAMS` from it, and guard it in `tests/test_prompt_hints.py`.
- Non-breaking.
- **P1**: the bench deletes `inferred_params` and most of `prompt_omissions.toml`.

**C2. Word-locality, which is what composition roles really are.**
- Evidence: `B/src/denckring_bench/data/composition.toml:1-17,19-193` (44 roles with reasons).
  `B/src/denckring_bench/composition.py:224-262` recovers a lexical row's admissible words by checking
  the whole lexicon and bisecting violation offsets.
- Upstream: nothing.
- Main: not fixed.
- Change: `Meta.scope: word | line | sentence | text`, and for word-scoped rows an `admits(word, params,
  pack)` predicate. Combined, the two prove a joined text passes.
- Non-breaking.
- P2. The bench keeps its own frame/solo choices and the measured exclusions.

**C3. Failure categories for rules.**
- Evidence: `B/src/denckring_bench/data/failure_classes.toml:19-128`: 8 classes over about 75 rules.
- Upstream: nothing.
- Main: not fixed.
- Change: with B1, give each declared rule a category from a small upstream set (excluded letter,
  inventory, word choice, position, structure, count, length, transcription).
- Non-breaking.
- P2.

**C4. Transform suitability flags.**
- Evidence: `B/src/denckring_bench/transforms.py:53-60` hand-picks six rows. SPEC D9 (`SPEC:675-681`) and
  `research-denckring.md` §1a say which rows accept a copy, have a unique answer, or need material the
  model cannot see (`definitional_*` glosses, the default N+7 dictionary).
- Upstream: none in `Meta`.
- Main: not fixed.
- Change: `Meta` flags `unique_answer: bool` (`apply` is the only passing text), `accepts_source_copy`
  (until A5 lands), and `hidden_material` (a parameter whose default data a reader cannot see).
- Non-breaking.
- P2.

**C5. What kind of string a parameter is.**
- Evidence: ruling R23 (`B/src/denckring_bench/mint.py:242-245`). Samplers are registered per
  `(row, param)` because `forbidden` is a letter on one row and a word on another.
- Upstream: every such field is a bare `{"type": "string"}`.
- Main: not fixed.
- Change: `json_schema_extra={"x-denckring-kind": "letter" | "letters" | "vowel" | "vowels" |
  "consonant" | "word" | "phrase" | "name" | "scheme" | "metre"}`.
- Non-breaking.
- P2.

**C6. Proof of satisfiability above defaults.**
- Evidence: `B/src/denckring_bench/data/levels.toml:12-19` and `B/src/denckring_bench/witnesses.py`
  (655 lines of constructions for 37 rows).
- Upstream: golden cases prove the defaults only. `Constructive` exists for about 32 rows, mostly
  transforms.
- Main: not fixed.
- Change: a `witness(params, vocabulary)` hook for restrictive rows, starting with word-local ones (C2),
  or golden cases spanning parameter ranges.
- Non-breaking.
- P3 (large).

## D. Data and lexicon

**D1. No "everyday words" view, and band 10 holds non-words.**
- Evidence: `B/src/denckring_bench/mint.py:61,167-178,300-326`. The bench filters
  `band <= 10, ascii, isalpha, islower`. It curates `COMMON_WORDS` because band 10 holds fragments
  (`cs`, `re`, `pi`, `hes`, `cums`, `payed`, `numbest`), and it uses the Brown top 10 for frequency.
- Upstream: `EN:106` (SCOWL bands). ADR 0028:77-81 says bands are size classes, not frequency.
  ADR 0028:105-112 says single letters other than `a` are band 40, so the pronoun `i` is missing.
- Main: not fixed.
- Change: `pack.words(max_band=..., letters_only=True)` plus a curated `everyday` exclusion list in
  `denckring-en-data`, recorded in an ADR as an editorial override of SCOWL.
- Non-breaking (new method; the data ships in lockstep).
- P2.

**D2. `graded_words()` and `is_word()` disagree.**
- Evidence: measured. 10 band-10 words fail `is_word` (`chars`, `cums`, `deeming`, `hes`, `inputted`,
  `inputting`, `leaved`, `numbest`, `payed`, `sophisticating`).
- Upstream: `EN:106` against `EN:125,205`.
- Main: not fixed.
- Change: build `known_words` as a superset of the graded table, or document why not.
- Non-breaking.
- P3.

**D3. No English frequency.**
- Evidence: `B/src/denckring_bench/mint.py:300-304` (`FREQUENT_WORDS`, typed in from Kučera–Francis).
- Upstream: German has a frequency source (ADR 0038). English has none.
- Main: not fixed.
- Change: an English frequency capability, with a licensed source recorded in an ADR.
- Non-breaking.
- P3.

**D4. CMUdict coverage.**
- Evidence: 12 band-10 words are missing from CMUdict (`chars`, `cs`, `cums`, `deeming`, …), and
  inflected forms like `awakes` are missing (A4).
- Upstream: `EN:48-63`.
- Main: not fixed.
- Change: inflection fallback (A4), and a small vendored supplement for band-10 gaps.
- Non-breaking.
- P2.

**D5. N+7's default dictionary is invisible to a reader.**
- Evidence: SPEC D9 (`SPEC:676-679`). The bench prints a 30-60 noun list and builds sources whose every
  noun is listed (`B/src/denckring_bench/transforms.py:118-153`). 1,818 of the 3,973 band-10 words are
  in the 56,468-noun WordNet list.
- Upstream: `EN:72` (`noun_list`) and `n_plus_7.py:82-89`. The hint says "the dictionary"
  (`catalogue.yaml:292,319`).
- Main: not fixed.
- Change: `pack.nouns(max_band=...)`, and a hint or docs note that a prompt must print the dictionary
  (C4 `hidden_material`).
- Non-breaking.
- P2.

## E. Docs

**E1. The stability promise contradicts the API docs.**
- Evidence: B2 and B3.
- Upstream: `U/README.md:181-211` against `U/docs/api/errors.md`, `types.md` and `packs.md` (which
  document `denckring.core.*` paths). `U/docs/api/functions.md` omits `apply` and `produce`.
- Main: not fixed.
- Change: name the contract surface exactly (top-level `__all__`, `denckring.lang.get_pack`, the
  `LanguagePack` protocol, `Report.evidence`) and document from the top-level paths.
- Non-breaking.
- P2.

**E2. `deterministic` is undocumented.**
- Evidence: SPEC:397-402. The bench measured that the flag describes `apply`, not `check`, and runs a
  check-twice test.
- Upstream: `core/protocol.py:265` (no comment). It is `false` on 33 catalogue rows.
- Main: not fixed.
- Change: add a field comment and README line ("generation is reproducible from a seed; every `check` is
  deterministic"), or split it into `check_deterministic` and `apply_deterministic`.
- Non-breaking.
- P3.

**E3. `consonantal_lipogram` is documented as consonants but is a general letter-set lipogram.**
- Evidence: SPEC D10 (`SPEC:752-756,832-833`). The whole lipogram suite rests on vowels being accepted.
  `lipogram` takes one letter only.
- Upstream:
  - `consonantal_lipogram.py:14` ("The consonants the text must avoid.");
  - `:16-21` accepts any letters;
  - `catalogue.yaml:1048-1051,1063`;
  - `lipogram.py:16-21` (single letter).
- Main: not fixed.
- Change: say "letters" in the field description, definition note and hint, and add a golden case with a
  vowel. Alternatively, give `lipogram` a `forbidden` letter set, then deprecate the alias role. Either
  way, do not "fix" the validator to consonants without a deprecation.
- Non-breaking.
- **P1**: it protects the contract a published suite depends on.

**E4. Transform hints on main still read looser than, or contrary to, their checkers.**
- Evidence: SPEC D9 (`SPEC:683-686`); `B/src/denckring_bench/data/transforms.en.toml:7-13`.
- Upstream (`catalogue.yaml`):
  - `haikuization` says "rhyming words" (`:1709`), against its own module docstring
    (`haikuization.py:1-17`, line-final words);
  - `every_nth_word` (`:3214`) does not say "the nth, 2nth, …, and nothing else";
  - `boustrophedon` (`:3635`) does not say "character by character";
  - `slenderizing` (`:1670`) says "read what the remaining letters now say";
  - `quenina` (`:2301`) omits the spiral order (`quenina.py:13-27`).
- Main: no. PR #34 audited the 44 pool rows only.
- Change: extend the hint audit to transforms, `quenina` and Tier B rows, using the bench's wording as a
  starting point.
- Non-breaking.
- P2.

**E5. German and French hints.**
- Evidence: SPEC D6 (`SPEC:363-367`). Tier C waits.
- Upstream: measured on main, 41 of 46 `de` rows and 43 of 44 `fr` rows that declare the language have
  no hint.
- Main: no.
- Change: author-written hints.
- Non-breaking.
- P3.

**E6. Reading notes.**
- Evidence: A10 and B7.
- Upstream: `describe().reading` (`core/describe.py:71-87`). Several fields say "inferred if unset" and
  others in the same situation do not (`bivocalic.py:18`, `monoconsonantal.py:16`,
  `serial_lipogram.py:20`, `snowball_sentence.py:17`).
- Main: no.
- Change: state the apostrophe, hyphen and `y` readings and the units. Make every `None`-default
  description say what `None` means (C1 makes this mechanical).
- Non-breaking.
- P3.

## Suggested release plan (denckring conventions)

Conventions: Keep a Changelog under `[Unreleased]`, SemVer with `0.x` minor releases allowed to break
(0.3.0 put `Meta` tuple types and `Report` validation under "Changed"). The seven distributions release
in lockstep with `==` pins. A changed reading gets an ADR whose Consequences admit the cost (ADR 0015 is
the model). Each release passes the four-command gate plus `denckring eval --all` and `denckring status`.
0.3.1 shipped a new row (`chimera`) as a patch, so additive work fits a patch.

**0.3.2 (patch): what is on main, plus additive and bug-fix items.**
- Already on main: templated hints (ADR 0050, PR #34), `perverb`, the five #22 rows. Note under
  "Changed" that `Meta.prompt_hints` now holds templates.
- Fixed: A1 (fold `consonantal_lipogram`), A2 (strip turned lines), A4 (`-es` heuristic and inflection
  lookup), A7 (offsets), D2.
- Added (opt-in, defaults unchanged): A5's `allow_identity=True` and N+7 `no_displacement`; A9's minimum
  parameters; B1's `rules` declaration and `denckring.rules()`; B2's error re-exports; B3's
  `get_pack`/`LanguagePack` re-exports; B4 `golden_cases`; B5 schema patterns, bounds and enums (only
  where validation already refuses); B6 `render_hint`; B7 `reading.units`; B9 `pack_provenance`;
  C1-C5 metadata fields; D1/D5 `words(max_band=)` and `nouns(max_band=)`.
- Docs: E1, E2, E3, E4 (hint rewording only; hints are not under the stability promise), E6.
- What the bench gains after a pin bump: it deletes `graded_text`/`raw_text_offset` (R74),
  `inferred_params`, the AST scanner (keeping the class map), the `core.errors`, `eval.harness` and
  `_CLAUSE_BREAK` imports, and most of `prompt_omissions.toml`.

**0.4.0 (minor): reading changes and default flips, each with an ADR.**
- A3: syllable variants satisfiable, plus the new `Evidence.basis`.
- A5: `allow_identity` defaults to `False`; N+7's `ambiguous_nouns` defaults to `strict` with a supplied
  dictionary.
- A6: aligned scoring for the positional transforms.
- A8: rhyme distinctness under variants.
- A10: snowball counts letters.
- B10: `multiple_constraint` takes a list of `{id, params}`.
- Promote rule ids (B1) and `Report.evidence` (B8) into the README's stable list.
- Re-measure golden-corpus verdicts and record any that move. The bench re-runs its gate and the taxonomy
  and composition regenerators on the pin bump, as its CLAUDE.md requires.

Counts: A 10, B 11, C 6, D 5, E 6 (38 items). P1: A1, A2, A3, A5 (N+7), A7, B1, B2, B7, C1, E3.
