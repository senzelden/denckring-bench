# German headline set (spec D20, R205)

Spec: `docs/specs/2026-09-07-constraints-benchmark-design.md` (D13 headline, D18 German, R194
"a headline set is in one language"). The user chose on 2026-12-01: a German set lives in its own
file with its own versions.

## Global Constraints

- Gate, all four must pass: `uv run pytest -q`, `uv run mypy --strict src tests`,
  `uv run ruff check .`, `uv run ruff format --check .`. Line length 100.
- Commits end with exactly one trailer: `Assisted-by: Claude:<model-id>`. Never
  `Co-Authored-By:` or `Claude-Session:`. Stage files by name, never `git add -A`.
- Append-only histories: never edit an existing headline version's suites; English
  `headline.toml` stays version "5" byte-for-byte except nothing (do not touch it).
- Tests never spend API money and never read `runs/`.
- A test that fails without each change (red-proof it by breaking the rule).

## Task 1: per-language headline sets in code, with the German set "1"

Files: `src/denckring_bench/headline.py`, `src/denckring_bench/cli.py`,
`src/denckring_bench/compare.py` (only if needed), new `src/denckring_bench/data/headline.de.toml`,
`tests/test_headline.py`, `tests/test_compare.py` (only if needed).

Behaviour:

1. **Files.** English stays `data/headline.toml`. Each other language `L` has
   `data/headline.<L>.toml` with the same keys (`version`, `provisional`, `protocol`,
   `reference_models`, `[suites]`). Every suite in a language's file must carry that language
   (`pooling.label_lang(label) == L`); a file whose suites are in another language is refused
   (`MalformedTemplateFile`).
2. **Loading.** `load_set(lang: str = "en") -> HeadlineSet` reads that language's file;
   `load_sets() -> dict[str, HeadlineSet]` returns every shipped set keyed by language, English
   first. `HEADLINE_VERSIONS: dict[str, str] = {"en": "5", "de": "1"}`; keep
   `HEADLINE_VERSION = HEADLINE_VERSIONS["en"]` for existing callers.
3. **Protocol rule per language.** Today the validator requires a protocol from version "3" and
   forbids one before "3"; that threshold is English history. For any other language every
   chosen version (not "0") must name a protocol of `protocol.versions()`. The language of a set
   is its suites' language (`label_lang`); version "0" has no suites and is English-agnostic.
4. **`Headline` gains `lang: str`** (the set's language), filled by `headline()`.
5. **`report`.** For each subject, print the English headline line exactly as today (always).
   Then, for each other shipped language set with suites, print that language's line only when
   the subject has at least one pooled suite in that language. The non-English line reads
   `headline-<lang> v<version>: ...`, otherwise formatted like the English line (same `none (...)`
   reasons, same interval format, same `provisional` mark). Example:
   `headline-de v1: 0.543 (0.507-0.580)`.
6. **Protocol per pooled line.** Today `judged_under = chosen.protocol or PROTOCOL_VERSION` uses
   the English set for every pooled line. Make each pooled line judged under the protocol of the
   set of its own label's language (`label_lang(suite.label)`), falling back to the newest
   protocol when that language has no set or the set names none.
7. **`--compare`.** Compare lines: the English headline difference line exactly as today, then
   the same for each other shipped language set, printed only when both subjects have at least
   one pooled suite in that language, with `headline-<lang> v<version>` in place of
   `headline v<version>` in that line.
8. **`--out` JSON.** Keep `"headline_set"` (the English set) and `"headlines"` (now every
   printed headline, each with its `lang`). Add `"headline_sets": {lang: set}`.
9. **The German set**, `data/headline.de.toml`, written verbatim:

```toml
# The German headline set (spec D20, R205): the -de suites whose strict pass@1 the German
# headline averages, chosen by `denckring-bench report --criterion` on the reference models'
# German runs, never by hand. Its versions are its own, from "1"; English is headline.toml.
# A new set is a new version; never edit a version's suites. Every version names a protocol.
version = "1"
provisional = false
protocol = "2"
reference_models = [
  "claude-haiku-5-5",
  "claude-sonnet-5-5",
  "gemma4:e4b-it-q4_K_M",
  "gpt-6-luna",
  "gpt-oss:20b",
  "mistral-small-2603",
]

# Version "1" (2026-12-01): the criterion at `high` on the German protocol 2 matrix, seeds 1-3,
# bench d13963c, six reference models; all five -de suites enter.
[suites]
chronogram-de = "71293b9914cfd371"
constraints-hard-de = "0b1e834a12897e9b"
lipograms-de = "48487a787a23c5ce"
lipograms-length-de = "b7bf14b2aa118b3f"
vigilance-de = "e5d0a02b314cf796"
```

Tests (in `tests/test_headline.py` unless noted):

- A `HISTORY_DE` dict beside `HISTORY` (append-only, same shape) with version "1" exactly as the
  file above; the shipped German set equals its recorded version; `HEADLINE_VERSIONS["de"]` is
  the newest in `HISTORY_DE`; `load_sets()` has exactly the languages whose files ship.
- A German set file with an English label is refused; a German set with no protocol is refused;
  the English pre-"3" rule still refuses a protocol on English versions "1"/"2".
- `report` on fake German runs whose fingerprints match a monkeypatched German set prints a
  `headline-de v1: ...` line with the mean; a subject with only English runs prints no
  `headline-de` line; a subject with German runs still prints its English line.
- A pooled German line is judged under the German set's protocol: monkeypatch an English set
  naming protocol "1" and a German set naming "2" and assert the German pooled line ends
  `protocol 2` while an English one ends `protocol 1`.
- `--compare` of two subjects with German runs prints a `headline-de v1` compare line.
- Existing monkeypatches of `denckring_bench.cli.headline.load_set` must keep working or be
  updated to patch the new loader consistently; keep every existing test's assertion intent.

Commit: `feat(headline): per-language sets; German set version 1 (R205)`.

## Task 2: docs

Files: the spec, `CLAUDE.md`, `docs/usage.md`, `docs/roadmap.md`.

- Spec: a new section `### D20. Headline sets per language (added 2026-12-01; R205)` placed
  directly before `## Risks, stated rather than discovered later`. State R205: each language has
  its own set file and version line (English `headline.toml`, versions continue at "5";
  German `headline.de.toml` from "1"); every non-English version names a protocol; `report`
  prints a language's headline for a model with runs in it, `headline-<lang> v<N>`; each pooled
  line is judged under its own language's set's protocol; R194 stands (no set mixes languages,
  and the two languages are never averaged together). Then "Validation, German headline 1"
  recording the set (fingerprints as in the toml), the six reference models, and the German
  means from the D17 protocol 2 validation table (Sonnet 0.543, Haiku 0.391, gpt-oss 0.375,
  luna 0.210, Mistral Small 0.110, gemma4 0.094) with intervals from `report` if the task has
  them, else without. Also amend D18's sentence "A German headline is a later version chosen by
  `--criterion` on German power runs. No German headline set is written by this section." by
  appending "(D20, R205, writes it.)".
- `CLAUDE.md`: in the headline paragraph, name `data/headline.de.toml` and `HEADLINE_VERSIONS`
  and the German test history; keep lines <= 100 chars.
- `docs/usage.md`: where `report`'s headline line is described, add the `headline-de` line.
- `docs/roadmap.md`: status date 2026-12-01; the "Open" list loses "a German headline set" and
  the protocol 2 paragraph says German headline "1" is recorded.

Commit: `docs: German headline set 1 (D20, R205)`.
