# Hint audit, 2026-09-29

Audit of the English prompt hint of each of the 44 rows `uv run denckring-bench pool` lists as
eligible, done on 2026-09-29 against upstream `denckring` branch `feature/hint-audit`, ending at
commit `d503994` (hint wording last changed at `8af1e3a`; base `479c995`,
`feature/templated-prompt-hints`). **Method:** for each row I
read the hint template, the catalogue definition and `hint_omits`, the params model and the
checker's `_check` (plus the shared span helpers in `core/text.py`). The question for each row:
would a competent writer who follows the hint literally, and adds only the bench's fence
wrapper, produce text this checker accepts? Being hard is not a defect. Each defect was confirmed
by running the checker on a literal-reading text, and each fix by running it on a text that
follows the new hint. The smoke-run evidence is in `runs/smoke-seed1-limit5.json`. No checker,
golden fixture, params schema or placeholder was changed, so minting and
`denckring eval --all` (682 passed, 0 failed) are unaffected.

**Counts: 26 ok, 18 fixed, 0 flagged** (after fix round 1).

| row | verdict | reason |
|---|---|---|
| acrostic | fixed | The checker adds an extra_unit violation for every unit past the target's length. The smoke answer had 8 lines for "prevent", and with unit=word a longer poem that cycles the letters fails. `Write a poem whose {unit}s begin with the letters of "{target}", in order.` → `Write a poem of exactly one {unit} per letter of "{target}", whose {unit}s begin with those letters, in order.` |
| anaphora | fixed | With unit=clause, the checker cuts clauses at every `,` `;` `:` and line break. A comma inside a clause makes a new clause that the hint never mentioned. `Begin every {unit} with "{opening}".` → `Begin every {unit} with "{opening}". A line starts only after a line break; a clause starts after every comma, semicolon, colon or line break.` |
| charade | fixed | The checker checks every word ("a" and "beneath" failed in the smoke run), but the hint said to build the line *around* the qualifying words. `Choose words that split cleanly into {parts} smaller words each and build the line around them.` → `Write a line in which every word, however short, splits cleanly into exactly {parts} smaller words.` |
| eodermdrome | fixed | The checker reads every letter of the text as one walk. The smoke run's annotated list of 25 words gave 268 edges, 190 of them repeated. `Find words whose letter pairs trace a closed graph without repeating an edge.` → `Write a word or phrase, and nothing else, whose letters, read as one run, trace a closed walk: the run ends on the letter it begins with and never repeats a pair of adjacent letters, in either order.` (Fix round 1 widened "a single word" so the hint doesn't steer to the shortest answers.) |
| epistrophe | fixed | Uses the same clause cutting as anaphora. In the smoke run, "…the old mill, moving, while…" gave clause ends "mill" and "hills". `End every {unit} with "{closing}".` → `End every {unit} with "{closing}". A line ends only at a line break; a clause ends at every comma, semicolon, colon or line break.` |
| heterogram | ok | The whole text is checked, and "no letter appears more than once" in a phrase says that. |
| lipogram | ok | Any case or accented form is stated. |
| palindrome | ok | The `{unit}` by `{unit}` mirror is stated. Case and punctuation are ignored, which is the lenient side. |
| pangram | ok | The checker counts letters only. "One sentence" is stricter than the checker, which is harmless. |
| pangrammatic_window | ok | The letter bar is stated. "Find" allows a quotation, and the fence wrapper keeps any attribution out. |
| reverse_snowball | fixed | "Ending in a single letter" can't be reached when the start is even and the step is -2, which the bench's draw ranges produce, and the checker doesn't require it. `…change length by {step} each, ending in a single letter.` → `…change length by {step} each, stopping before a word would need fewer than one letter.` |
| sator_square | ok | Lines are rows and only letters count. The hint's five-by-five is stricter than the checker's any n-by-n. |
| semordnilap | fixed | The checker checks every word in the text. "Find words" left the output form open, and the example "stressed"/"desserts" was itself a passing answer. `Find words that read as a different word backwards, such as stressed and desserts.` → `Write a list of words and nothing else, every one of them spelling a different word backwards.` |
| snowball | ok | Letter counts are stated. The checker counts an apostrophe as a letter and splits at a hyphen (see the checker notes below). |
| supervocalic | fixed | The checker counts vowels over the whole text. "Words containing a, e, i, o and u exactly once each" reads per word, so "education sequoia" fails. `Use words containing a, e, i, o and u exactly once each.` → `Write a word or phrase in which each of a, e, i, o and u appears exactly once in the whole text.` |
| tautogram | ok | "Every single word" matches the checker. |
| tmesis | fixed | The checker only sees hyphen-joined splits, and any other hyphenated word ("well-known") is a violation. `Split words apart and wedge other words inside them, at least {minimum} time(s).` → `Split words apart and wedge other words inside them, at least {minimum} time(s), writing each split as one hyphen-joined run: the word's first piece, the inserted word(s), then its last piece. Use no other hyphens.` The hint has no example, because "abso-bloody-lutely" passes on its own at every minimum. |
| univocalic | ok | English vowels are a, e, i, o and u, and y isn't restricted. |
| word_ladder | fixed | "From the first word to the last" pointed at words the prompt never gives (`target` is used only by apply). The checker judges every word as a step. `Move from the first word to the last, changing one letter at a time, each step a real word.` → `Write a chain of real words and nothing else, each the same length as the one before it and differing from it in exactly one letter.` |
| word_square | ok | Rows are lines, and the rows must be real words ("a square of words"). |
| abecedarian | ok | The start letter and the sequence are stated. The checker wraps after z, and a writer who stops at z still passes. |
| alliterative_verse | ok | The hint states the checker's actual rule (at least {minimum} words per line sharing an initial). |
| alphabetical_sentence | ok | Equal neighbours are allowed. The order check is case- and punctuation-free. |
| beau_present | ok | "Using only the letters that appear in that name" covers the whole dedication. require_all is omitted at its default. |
| belle_absente | fixed | "Uses all the others" could mean the other letters of the name, but the checker wants the other 25 letters of the alphabet. `…each line omits that letter and uses all the others.` → `…each line omits that letter and uses every other letter of the alphabet.` |
| bivocalic | ok | "No vowels but the two in X" matches, and it isn't required to use both. |
| chronogram | fixed | The checker adds up every i, v, x, l, c, d and m in either case. Tradition counts only the marked capitals, so the hint needed to say which reading applies. `Write a phrase whose Roman-numeral letters add up to {year}.` → `Write a phrase whose Roman-numeral letters add up to {year}, counting every i, v, x, l, c, d and m in either case.` |
| consonantal_lipogram | ok | Every listed consonant is banned, and the hint says so. |
| double_acrostic | ok | The line count is fixed by the two words, and "initials" and "final letters" skip punctuation. |
| homoteleuton | ok | "Every word ends with the letter X" matches. |
| letter_bank | ok | "Only the letters" and "every one at least once" match. |
| liponym | fixed | "Describe the subject" pointed at a subject the prompt never gives, which invites a clarifying question instead of text. The checker only bans the word. `Describe the subject at length without ever using the word "{forbidden}".` → `Write a passage that never uses the word "{forbidden}".` |
| monoconsonantal | ok | "Only consonant" matches, but the checker treats y as a consonant (see the checker notes below). |
| pangrammatic_lipogram | ok | Both halves are stated. |
| pantoum | ok | The interlock is stated in full. The checker ignores the final stanza's return, and it passes one quatrain vacuously. |
| paragram | fixed | The checker counts distinct pairs of words one letter apart that are both in the text. A pun that shows only the changed word ("the whole tooth") scores 0 pairs, and a repeated pair counts once. `…at least {minimum} time(s), and build the sentence on the swaps.` → `…at least {minimum} time(s) with a different pair each time, and build the sentence on the swaps, keeping both words of each pair in it.` |
| prisoners_constraint | ok | The hint's list matches en ascenders ∪ descenders exactly. Capitals are lowered first. |
| sentence_length_constraint | ok | "Exactly N words" matches. A hyphenated word counts as two, which is noted as a small risk. |
| serial_lipogram | fixed | The checker always wants 26 parts and wraps from z to a. "Starting from k" can be read as k to z. `…starting from "{start}", each omitting…` → `…26 in all, starting from "{start}" and wrapping from z back to a, each omitting…` |
| sestina | fixed | The prompt never named the form, the six stanzas or "the fixed order". The checker wants six sestets in a 6-1-5-2-4-3 rotation and ignores any envoi. `Use the same six end-words in every stanza, rotating them in the fixed order.` → `Write six six-line stanzas on the same six end-words, each stanza taking the previous one's end-words in the order 6, 1, 5, 2, 4, 3; a closing tercet may follow.` |
| single_sentence | ok | Any `.` `!` or `?` before the end fails. "One unbroken sentence" says so. |
| snowball_sentence | ok | Word counts per sentence are stated. |
| tautonym | fixed | The checker checks every word by its letter halves, and a hyphenated "tom-tom" becomes two "tom"s. `Use words built from one syllable-string written twice over.` → `Write only words built from one letter-string written twice over, each spelled as one unhyphenated word.` The hint has no example, because "couscous" passes on its own. |
| telestich | fixed | Same count rule as acrostic, at the other end. `Write a poem whose {unit}s end with the letters of "{target}", in order.` → `Write a poem of exactly one {unit} per letter of "{target}", whose {unit}s end with those letters, in order.` |

**Guard added:** `tests/test_prompt_hints.py::test_a_clause_unit_hint_names_every_mark_that_ends_a_clause`.
It requires every English hint of a row with a `clause` unit to name each mark in
`core.text._CLAUSE_BREAK`. It was red on anaphora and epistrophe before the rewording. Since fix round 1 it also requires
"line break".

**Guard added in fix round 1 and widened in fix round 2:**
`tests/test_prompt_hints.py::test_no_example_in_a_hint_is_itself_a_passing_answer`. Every
example an English hint offers must fail its row's checker when checked alone. An example is
any of these:

- a quoted literal (straight or curly, double or single quotes) that isn't a placeholder;
- an item after "such as", "as in", "e.g.", "for example", "for instance" or "like";
- a worked example of the form "as X spells/becomes/reads/turns into Y".

The guard checks with the params the render test uses. **Correction:** the round-1 claim that
the guard was "red on the old semordnilap hint" was made against the pre-task wording "such as
stressed and desserts". Against the `88d8b49` wording ("as stressed spells desserts") the
round-1 extractor found nothing. After fix round 2, with the `88d8b49` wording of all three
rows restored, the guard is red on:

- tautonym (`'couscous' passes`)
- tmesis (`'abso-bloody-lutely' passes`)
- semordnilap (`'stressed' passes`)

No current hint yields any example, so it needs no allowlist.

## Checker notes for the user

These are checker behaviours that no hint change can fix cleanly. They are listed for the
user's decision, and the hints are unchanged.

- **snowball and reverse_snowball:** `rhopalic_violations` measures a word with `len(word)`,
  and `WORD_RE` joins an apostrophe into the word. So "I'm" counts as 3 letters, and a writer
  counting only letters fails.
- **monoconsonantal:** y isn't in the English `vowels()`, so y counts as a consonant. "You are
  rare" fails for `consonant=r`.
- **sentence_length_constraint and snowball_sentence:** a hyphen splits a word in two, so
  "well-known" counts as two words.
- **Trivial passes (final review, 2026-09-29):** a single word passes `word_ladder` (the hint's
  "a chain" implies at least two); a short word such as `tent` passes `eodermdrome` (the live
  run's passing answer was `dead`); the bare numeral `MMXXVI` passes `chronogram` for 2026,
  though the hint asks for a phrase. These are checker leniencies, not leaks: a pass on these
  rows says little until the checkers require a minimum size.

## de/fr items left for the user

None of the 44 rows has a German or French hint. The catalogue carries 5 German and 1 French hint
in total, all on rows outside this pool, so there was nothing to fix mechanically and nothing is
left over.

## After the audit: the first full live run

`runs/full-seed1-n1.json` (git-ignored): `claude-sonnet-5-5`, effort high, seed 1, n=1, the 44
rows, upstream `8af1e3a` clean. The five smoke-run instances, with identical parameters, went
from 1 of 5 satisfied to 5 of 5 under the reworded hints. At n=1 this does not separate the
rewording from sampling variance; it shows the reworded prompts are answerable, not by how much
the rewording moved the score.
