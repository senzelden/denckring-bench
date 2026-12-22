"""Command-line interface."""

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, cast, get_args

import denckring
import typer
from denckring import Lang, UnknownLanguage, get_pack

from denckring_bench import (
    __version__,
    answers,
    audit,
    compare,
    exclusions,
    frozen,
    headline,
    pooling,
    prices,
)
from denckring_bench import charts as charting
from denckring_bench import export as exporting
from denckring_bench import external as externals
from denckring_bench import outcomes as outcoming
from denckring_bench import rescore as rescoring
from denckring_bench.chronograms import RUNGS, NoChronogramDraw
from denckring_bench.composition import COMPOSE_SIZES, NoComposite
from denckring_bench.fakes import apply_fake, golden_fake, turn_witness_fake, witness_fake
from denckring_bench.gemini import GeminiModel
from denckring_bench.letters import LetterAvoidance
from denckring_bench.levels import LEVELS, Level
from denckring_bench.limits import check_plan, limit_refusal
from denckring_bench.lipograms import LENGTHS, NoLipogramDraw, ceiling_of
from denckring_bench.manifest import (
    Aggregates,
    Distance,
    Manifest,
    PairedGap,
    PositionsCell,
    RunResult,
    TurnBreakdown,
)
from denckring_bench.mint import Instance, mintable_pool
from denckring_bench.mistral import MistralModel
from denckring_bench.models import (
    DEFAULT_NUM_CTX,
    DEFAULT_OLLAMA_URL,
    AnthropicModel,
    Model,
    ModelCallError,
    ModelSetupError,
    OllamaClient,
    OllamaModel,
    OllamaSetupError,
    SamplingParams,
)
from denckring_bench.openai_backend import OpenAIModel
from denckring_bench.pooling import PooledSuite
from denckring_bench.positions import LENGTHS as POSITION_LENGTHS
from denckring_bench.positions import NoPositionsDraw
from denckring_bench.prompts import FEEDBACK_MODES, PROMPT_LANGS, FeedbackMode
from denckring_bench.protocol import PROMPT_RESERVE, PROTOCOL_VERSION
from denckring_bench.protocol import load as load_protocol
from denckring_bench.reasoning import DEFAULT as DEFAULT_REASONING
from denckring_bench.reasoning import LEVELS as REASONING_LEVELS
from denckring_bench.reasoning import Level as ReasoningLevel
from denckring_bench.reasoning import level_of
from denckring_bench.run import (
    FirstAnswersMismatch,
    Origin,
    language_refusal,
    plan_instances,
    run,
    select_rows,
)
from denckring_bench.templates import LADDERS, SUITES, Ladder, Suite
from denckring_bench.transforms import SOURCE_WORDS
from denckring_bench.turns import CONTROL_WORDS, TURN_CEILING, TURN_WORDS, TURNS
from denckring_bench.upstream import upstream_source
from denckring_bench.vigilance import VIGILANCE_WORDS, NoVigilanceDraw

#: The run protocol's token budget, the `--max-tokens` default (spec D14, R159).
PROTOCOL_MAX_TOKENS = load_protocol().max_tokens

BACKENDS = ("anthropic", "ollama", "openai", "gemini", "mistral")

app = typer.Typer(help="denckring-bench: an LLM constraints benchmark.", no_args_is_help=True)


@app.callback()
def main() -> None:
    """denckring-bench command group."""


@app.command()
def version() -> None:
    """Print the bench and denckring versions."""
    typer.echo(f"denckring-bench {__version__}")
    typer.echo(f"denckring {denckring.__version__}")


def _lang(value: str, *, prompts_only: bool = False) -> Lang:
    """`--lang`, checked against the languages denckring knows and the packs installed."""
    if value not in get_args(Lang):
        raise typer.BadParameter(f"must be one of {', '.join(get_args(Lang))}", param_hint="--lang")
    try:
        get_pack(value)
    except UnknownLanguage as error:
        raise typer.BadParameter(f"no installed pack for {value!r}", param_hint="--lang") from error
    if prompts_only and value not in PROMPT_LANGS:
        raise typer.BadParameter(
            f"Phase 1 prompts exist only for {', '.join(PROMPT_LANGS)}", param_hint="--lang"
        )
    return cast(Lang, value)


def _level(value: str) -> Level:
    if value not in LEVELS:
        raise typer.BadParameter(f"must be one of {', '.join(LEVELS)}", param_hint="--level")
    return value


def _suite(value: str) -> Suite:
    if value not in SUITES:
        raise typer.BadParameter(f"must be one of {', '.join(SUITES)}", param_hint="--suite")
    return value


def _ladder(value: str) -> Ladder:
    if value not in LADDERS:
        raise typer.BadParameter(f"must be one of {', '.join(LADDERS)}", param_hint="--ladder")
    return value


def _feedback(value: str) -> FeedbackMode:
    for mode in FEEDBACK_MODES:
        if mode == value:
            return mode
    raise typer.BadParameter(f"must be one of {', '.join(FEEDBACK_MODES)}", param_hint="--feedback")


def _backend(value: str) -> str:
    if value not in BACKENDS:
        raise typer.BadParameter(f"must be one of {', '.join(BACKENDS)}", param_hint="--backend")
    return value


def _reasoning(value: str) -> ReasoningLevel:
    for level in REASONING_LEVELS:
        if level == value:
            return level
    raise typer.BadParameter(
        f"must be one of {', '.join(REASONING_LEVELS)}", param_hint="--reasoning"
    )


@app.command()
def pool(
    lang: Annotated[
        str,
        typer.Option(
            help="Language code. Lists the easy pool; at medium and hard German also leaves out "
            "the rows in levels.LEVEL_UNPROVEN."
        ),
    ] = "en",
) -> None:
    """List the eligible Phase 1 rows (the easy pool) and the exclusions, grouped by reason."""
    eligible, excluded = mintable_pool(_lang(lang))
    typer.echo(f"eligible: {len(eligible)}")
    for row in eligible:
        typer.echo(f"  {row.procedure_id}{' [external proof]' if row.external_proof else ''}")
    by_reason: dict[str, list[str]] = {}
    for exclusion in excluded:
        by_reason.setdefault(exclusion.reason, []).append(exclusion.procedure_id)
    typer.echo(f"excluded: {len(excluded)}")
    for reason, ids in sorted(by_reason.items()):
        typer.echo(f"  {reason} ({len(ids)})")
        for pid in sorted(ids):
            typer.echo(f"    {pid}")


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _default_out(model_id: str, seed: int) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", model_id)
    return Path("runs") / f"{stamp}-{safe}-seed{seed}.json"


@app.command(name="run")
def run_command(
    seed: Annotated[
        int,
        typer.Option(
            help="Run seed; runs are only comparable with one. Fixture instances do not use it."
        ),
    ],
    model: Annotated[
        str | None,
        typer.Option(
            help="Model id: an Anthropic model (default claude-sonnet-5-5), with --backend "
            "openai an OpenAI model (required), with --backend gemini a Gemini model "
            "(required), with --backend mistral a Mistral model (required), or, with "
            "--backend ollama, a model the Ollama server lists (required)."
        ),
    ] = None,
    backend: Annotated[
        str, typer.Option(help="anthropic, openai, gemini, mistral or ollama (a local server).")
    ] = "anthropic",
    ollama_url: Annotated[
        str | None, typer.Option(help=f"Ollama server URL (default {DEFAULT_OLLAMA_URL}).")
    ] = None,
    num_ctx: Annotated[
        int | None,
        typer.Option(
            min=1,
            help=f"Ollama only: options.num_ctx (default {DEFAULT_NUM_CTX}); at least "
            f"--max-tokens + {PROMPT_RESERVE}, at most the model's context length.",
        ),
    ] = None,
    n: Annotated[
        int,
        typer.Option(
            min=1,
            help="Instances minted per row (per rung with --suite lipograms or chronogram, per "
            "row with --suite vigilance, conversations and their controls with --suite turns, "
            "per kind and target length with --suite positions); "
            "only 1 with "
            "--fixture-params.",
        ),
    ] = 1,
    lang: Annotated[str, typer.Option(help="Language code.")] = "en",
    limit: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Run only the first N instances. A paired plan keeps whole groups, so N is a "
            "multiple of one: 2 with --suite turns (a conversation and its control) or "
            f"positions (both kinds), {len(RUNGS)} with --suite chronogram and {len(LENGTHS)} "
            "with --ladder length (a seed's every rung).",
        ),
    ] = None,
    num_gpu: Annotated[
        int | None,
        typer.Option(
            min=0,
            help="Ollama only: options.num_gpu, the layers offloaded to the GPU (default: the "
            "model's own setting).",
        ),
    ] = None,
    # Ruling R167: one scale for every backend; the default is explicit because a provider's own
    # default is model-dependent, and the manifest states the knob a number was measured at.
    reasoning: Annotated[
        str,
        typer.Option(
            help="Reasoning level: off, low, medium or high (spec D15, R167); default high."
        ),
    ] = DEFAULT_REASONING,
    max_tokens: Annotated[
        int,
        typer.Option(min=1, help="Thinking and answer together (default: protocol 1's 32000)."),
    ] = PROTOCOL_MAX_TOKENS,
    level: Annotated[
        str,
        typer.Option(
            help="easy, medium or hard: medium and hard draw harder parameters and give open "
            "rows a word floor (100, 300)."
        ),
    ] = "easy",
    fake: Annotated[
        bool,
        typer.Option(
            help="Use an offline fake, no model calls: golden texts at easy, witnesses above."
        ),
    ] = False,
    fixture_params: Annotated[
        bool, typer.Option(help="Use the golden cases' fixture instances instead of minting.")
    ] = False,
    out: Annotated[Path | None, typer.Option(help="Result JSON path.")] = None,
    repair_rounds: Annotated[
        int,
        typer.Option(
            min=0,
            help="Rounds of violation feedback per unsatisfied answer (repair@k); each round is "
            "another API call per instance still unsatisfied.",
        ),
    ] = 0,
    feedback: Annotated[
        str,
        typer.Option(
            help="With --repair-rounds: what each round's feedback tells. located (default): "
            "the score and each violation with its place and values; count: the score and the "
            "number of violations per rule; blind: only that the text fails the task."
        ),
    ] = "located",
    first_answers: Annotated[
        Path | None,
        typer.Option(
            help="With --repair-rounds: a saved result of the same model and settings whose "
            "first answers are replayed (no round-0 calls) and re-graded; only repairs are "
            "asked for. Anthropic replays them as text, without their thinking."
        ),
    ] = None,
    compose: Annotated[
        int,
        typer.Option(
            min=1,
            max=max(COMPOSE_SIZES),
            help="Rows per instance: 1 (default) is the single-row benchmark; 2 or 3 asks for one "
            "text meeting that many constraints at once (composites, as many as a single run).",
        ),
    ] = 1,
    suite: Annotated[
        str,
        typer.Option(
            help="constraints (default): write a text under a constraint; transforms: rewrite a "
            "given source text by a mechanical rule (its own headline; --level sets the source "
            "length: 40, 120 or 300 words); lipograms: 150 words without 1 to 4 drawn letters "
            "(its own headline; --n instances per size, easy only); chronogram: at least "
            + " or ".join(map(str, RUNGS))
            + " words whose Roman-numeral letters total a drawn year (its own headline; --n "
            "instances per length, easy only); vigilance: the pool's whole-alphabet letter rows "
            f"at {VIGILANCE_WORDS} words, serial_lipogram without a floor (its own headline; "
            f"--n instances per row, easy only); turns: a story over {TURNS} turns of "
            f"{TURN_WORDS}-{TURN_CEILING} words, each forbidding one more letter without "
            f"restating the earlier ones, with a single-turn control at {CONTROL_WORDS}-"
            f"{ceiling_of(CONTROL_WORDS)} words (its own headline; --n conversations, easy only, "
            "no repair); positions: a text whose words' last letters (telestich) or first "
            "letters (acrostic) spell a drawn target of "
            + " or ".join(map(str, POSITION_LENGTHS))
            + " letters, one word per letter (its own headline; --n instances per kind and "
            "length, easy only)."
        ),
    ] = "constraints",
    ladder: Annotated[
        str,
        typer.Option(
            help="With --suite lipograms: size (default; 1 to 4 letters at 150 words) or length "
            "(2 letters at "
            + ", ".join(f"{w}-{ceiling_of(w)}" for w in LENGTHS)
            + " words, the same sets at every length; --n instances per length)."
        ),
    ] = "size",
    allow_excluded: Annotated[
        bool,
        typer.Option(help="Run a suite excluded on this backend (spec D14, R164), as a probe."),
    ] = False,
    samples: Annotated[
        int,
        typer.Option(
            min=1,
            help="Ask each planned instance K times (spec D16, R180), each sample its own chain "
            "and seed; K times the calls. A unit is then the mean of its samples, and report "
            "gives the sampling share of the variance. Default 1.",
        ),
    ] = 1,
    allow_unreleased_upstream: Annotated[
        bool,
        typer.Option(
            help="Allow a live run while denckring is a path/editable (unreleased) install."
        ),
    ] = False,
) -> None:
    """Run the benchmark and write the result JSON.

    Without --fake this spends API money (Anthropic, OpenAI, Gemini, Mistral) or local compute
    (--backend ollama).
    """
    checked_lang = _lang(lang, prompts_only=True)
    checked_level = _level(level)
    checked_suite = _suite(suite)
    checked_ladder = _ladder(ladder)
    if (why := language_refusal(checked_suite, checked_lang, compose)) is not None:
        # Spec D18, R195: before any option is weighed further and before any call.
        typer.echo(f"error: {why}; nothing written", err=True)
        raise typer.Exit(2)
    checked_feedback = _feedback(feedback)
    if checked_feedback != "located" and not repair_rounds:
        # Spec D11 §4: a single-turn run sends no feedback, so the mode would do nothing.
        raise typer.BadParameter("needs --repair-rounds", param_hint="--feedback")
    saved: RunResult | None = None
    if first_answers is not None:
        if not repair_rounds:
            # Ruling R116: replayed first answers ask for nothing but repairs.
            raise typer.BadParameter("needs --repair-rounds", param_hint="--first-answers")
        try:
            saved = RunResult.load(first_answers)
        except (OSError, ValueError) as error:
            raise typer.BadParameter(
                f"cannot load: {error}", param_hint="--first-answers"
            ) from error
    transforms = checked_suite == "transforms"
    lipograms = checked_suite == "lipograms"
    chronogram = checked_suite == "chronogram"
    vigilance = checked_suite == "vigilance"
    turned = checked_suite == "turns"
    positioned = checked_suite == "positions"
    checked_backend = _backend(backend)
    local = checked_backend == "ollama"
    if fake and checked_backend != "anthropic":
        raise typer.BadParameter("a fake run has no backend; omit it", param_hint="--backend")
    if not local:
        for given, hint in (
            (ollama_url is not None, "--ollama-url"),
            (num_ctx is not None, "--num-ctx"),
            (num_gpu is not None, "--num-gpu"),
        ):
            if given:
                raise typer.BadParameter("only with --backend ollama", param_hint=hint)
    checked_reasoning = _reasoning(reasoning)
    if checked_backend != "anthropic" and model is None:
        raise typer.BadParameter(
            f"--backend {checked_backend} needs a model name", param_hint="--model"
        )
    context = num_ctx if num_ctx is not None else DEFAULT_NUM_CTX
    if local and context < max_tokens + PROMPT_RESERVE:
        raise typer.BadParameter(
            f"must be at least --max-tokens + {PROMPT_RESERVE} ({max_tokens + PROMPT_RESERVE})",
            param_hint="--num-ctx",
        )
    if fixture_params and n != 1:
        # A fixture plan is every fixture instance once; a larger `n` would silently do nothing.
        raise typer.BadParameter("a fixture run has no n; omit it", param_hint="--n")
    if fixture_params and compose != 1:
        # A fixture instance is one golden case's task; composites are minted.
        raise typer.BadParameter("a fixture run does not compose", param_hint="--compose")
    if transforms and compose != 1:
        # Spec D9: transforms are their own suite and are not composed.
        raise typer.BadParameter("transforms are not composed", param_hint="--compose")
    if transforms and fixture_params:
        # A transform is minted with its source; no golden case carries one to the prompt.
        raise typer.BadParameter("transforms are minted only", param_hint="--fixture-params")
    if lipograms and compose != 1:
        # Spec D10: the suite is its own headline, not composed.
        raise typer.BadParameter("lipograms are not composed", param_hint="--compose")
    if lipograms and fixture_params:
        # Its instances are drawn letter sets, proven by their witnesses; no golden case.
        raise typer.BadParameter("lipograms are minted only", param_hint="--fixture-params")
    if lipograms and checked_level != "easy":
        # Spec D10: not levelled; its length is its own floor.
        raise typer.BadParameter("the lipogram suite is easy only", param_hint="--level")
    if chronogram and compose != 1:
        # Spec D11 §2: the suite is its own headline, not composed.
        raise typer.BadParameter("chronograms are not composed", param_hint="--compose")
    if chronogram and fixture_params:
        # Its instances are drawn years, proven by their witnesses; no golden case.
        raise typer.BadParameter("chronograms are minted only", param_hint="--fixture-params")
    if chronogram and checked_level != "easy":
        # Spec D11 §2: not levelled; its length is its rung.
        raise typer.BadParameter("the chronogram suite is easy only", param_hint="--level")
    if vigilance and compose != 1:
        # Spec D11 §3: the suite is its own headline, not composed.
        raise typer.BadParameter("vigilance rows are not composed", param_hint="--compose")
    if vigilance and fixture_params:
        # Its instances are drawn and proven by their witnesses at the suite's floor.
        raise typer.BadParameter("vigilance rows are minted only", param_hint="--fixture-params")
    if vigilance and checked_level != "easy":
        # Spec D11 §3: not levelled; its length is the suite's floor.
        raise typer.BadParameter("the vigilance suite is easy only", param_hint="--level")
    if turned and compose != 1:
        # Spec D11 §5: the suite is its own headline, not composed.
        raise typer.BadParameter("turns are not composed", param_hint="--compose")
    if turned and fixture_params:
        # Its instances are drawn letter sets, proven by their witnesses; no golden case.
        raise typer.BadParameter("turns are minted only", param_hint="--fixture-params")
    if turned and checked_level != "easy":
        # Spec D11 §5: not levelled; its lengths are its windows.
        raise typer.BadParameter("the turns suite is easy only", param_hint="--level")
    if turned and repair_rounds:
        # Ruling R119: repair feedback would restate the letters the suite withholds.
        raise typer.BadParameter("the turns suite has no repair", param_hint="--repair-rounds")
    if positioned and compose != 1:
        # Spec D11 §6: the suite is its own headline, not composed.
        raise typer.BadParameter("positions are not composed", param_hint="--compose")
    if positioned and fixture_params:
        # Its instances are drawn targets, proven by their witnesses; no golden case.
        raise typer.BadParameter("positions are minted only", param_hint="--fixture-params")
    if positioned and checked_level != "easy":
        # Spec D11 §6: not levelled; its length is its target's.
        raise typer.BadParameter("the positions suite is easy only", param_hint="--level")
    if checked_ladder != "size" and not lipograms:
        # Spec D11 §1: the ladder is the lipogram suite's.
        raise typer.BadParameter("only with --suite lipograms", param_hint="--ladder")
    if fixture_params and checked_level != "easy":
        # A fixture instance is its golden case's own task, which has no floor.
        raise typer.BadParameter("a fixture run is easy only", param_hint="--level")
    if not fake and not allow_excluded:
        # Spec D14, R164: refused before any model or client is built.
        label = pooling.label_of(
            checked_suite,
            checked_level,
            None if compose == 1 else compose,
            checked_ladder,
            checked_lang,
        )
        if (why := exclusions.reason(backend, label)) is not None:
            raise typer.BadParameter(
                f"{label} is excluded on {backend}: {why}; --allow-excluded runs it as a probe",
                param_hint="--suite",
            )
    params = SamplingParams(
        max_tokens=max_tokens,
        # Protocol 1 reads Anthropic's effort, so a level still sets it there (`off` sends none);
        # another backend records its setting in `backend.reasoning_sent` alone.
        effort=None
        if checked_backend != "anthropic" or checked_reasoning == "off"
        else checked_reasoning,
        # A fake has no reasoning: it records no level (`reasoning.level_of` is `None`), as a
        # fake run made before the scale.
        reasoning=None if fake else checked_reasoning,
    )
    origin: Origin = "fixture" if fixture_params else "minted"
    # The same selection `rescore` repeats from a stored manifest (`run.rows_for`, R185).
    rows, excluded = select_rows(checked_suite, checked_lang, checked_ladder, checked_level)
    if not rows and excluded:
        # Nothing to run, and why: each row's exclusion, before any call.
        typer.echo(
            f"error: --suite {checked_suite} has no rows in {checked_lang}; nothing written",
            err=True,
        )
        for exclusion in excluded:
            typer.echo(f"  {exclusion.procedure_id}: {exclusion.reason}", err=True)
        raise typer.Exit(2)
    # Rulings R124, R133, R134: a paired plan's limit keeps every seed's group whole; a
    # positions group is one instance per kind the language offers (final re-review I3).
    kinds = len(rows) if positioned else None
    if (why := limit_refusal(checked_suite, checked_ladder, limit, kinds)) is not None:
        raise typer.BadParameter(why, param_hint="--limit")
    try:
        plan = plan_instances(
            rows,
            lang=checked_lang,
            seed=seed,
            n=n,
            origin=origin,
            level=checked_level,
            compose=compose,
            suite=checked_suite,
            ladder=checked_ladder,
        )
    except NoComposite as error:
        # Before any model call: an error, never a silent skip (spec D8).
        typer.echo(f"error: cannot plan --compose {compose}: {error}; nothing written", err=True)
        raise typer.Exit(2) from error
    except NoLipogramDraw as error:
        # Before any model call: the lexicon no longer leaves enough words for a set (spec D10;
        # the turns suite draws its sets as D10 does, D11 §5).
        typer.echo(
            f"error: cannot plan --suite {checked_suite}: {error}; nothing written", err=True
        )
        raise typer.Exit(2) from error
    except NoChronogramDraw as error:
        # Before any model call: no year in range had a witness (spec D11 §2).
        typer.echo(f"error: cannot plan --suite chronogram: {error}; nothing written", err=True)
        raise typer.Exit(2) from error
    except NoVigilanceDraw as error:
        # Before any model call: no letter bank left enough words (spec D11 §3).
        typer.echo(f"error: cannot plan --suite vigilance: {error}; nothing written", err=True)
        raise typer.Exit(2) from error
    except NoPositionsDraw as error:
        # Before any model call: no letter had enough words for a target (spec D11 §6).
        typer.echo(f"error: cannot plan --suite positions: {error}; nothing written", err=True)
        raise typer.Exit(2) from error
    if limit is not None:
        plan = plan[:limit]
    if not plan:
        typer.echo("error: the plan is empty (no instances to run); nothing written", err=True)
        raise typer.Exit(1)
    try:
        check_plan(plan, checked_suite, checked_ladder, kinds)
    except ValueError as error:
        # Before any model call: a result that splits a group would be refused once paid for.
        typer.echo(f"error: {error}; nothing written", err=True)
        raise typer.Exit(2) from error
    # Ruling R26: a paid number from unreleased upstream code needs a deliberate opt-in; the
    # manifest then records which code (`upstream_source`), fake, live or local. A local run
    # spends no money, so it needs no opt-in.
    if (
        not fake
        and not local
        and not allow_unreleased_upstream
        and (source := upstream_source()) is not None
    ):
        typer.echo(
            f"error: denckring is not a released install ({source.direct_url.get('url')}); "
            "a live run needs --allow-unreleased-upstream",
            err=True,
        )
        raise typer.Exit(2)
    client: Model
    # Each repair round is one more call for every instance still unsatisfied; a conversation is
    # one call per turn (spec D11 §5); each of K samples asks it all again (R180).
    asks = samples * sum(task.turns or 1 if isinstance(task, Instance) else 1 for task in plan)
    most = asks * (1 + repair_rounds)
    calls = f"{asks}" if most == asks else f"{asks} to {most}"
    instances = f"{len(plan)} instances" + (f" x {samples} samples" if samples > 1 else "")
    # A fake answers the calls in the order they come: each instance's samples, adjacent.
    asked = [task for task in plan for _ in range(samples)]
    if fake and turned:
        # A turn's or a control's answer is the witness it was proven by (spec D11 §5).
        client = turn_witness_fake(asked)
    elif fake and transforms:
        # A transform's answer is `apply`'s, proven when it was minted.
        client = apply_fake(asked)
    elif fake and (lipograms or chronogram or vigilance or positioned):
        # A lipogram's, chronogram's, vigilance row's or positions instance's answer is the
        # witness it was proven by.
        client = witness_fake(asked)
    elif fake:
        # A composite has no golden text; its witness is the one it was proven by.
        golden = checked_level == "easy" and compose == 1
        client = golden_fake(asked) if golden else witness_fake(asked)
    elif local:
        assert model is not None  # checked above
        ollama = _connect_ollama(
            model, ollama_url or DEFAULT_OLLAMA_URL, checked_reasoning, context, num_gpu
        )
        client, info = ollama, ollama.info
        sent = ollama.backend.reasoning_sent
        thinking = f", reasoning {checked_reasoning} ({sent or 'no think sent'})"
        if info.num_gpu is not None:
            thinking += f", num_gpu {info.num_gpu}"
        typer.echo(
            f"planned: {instances} against {info.model} ({info.digest[:12]}) on "
            f"Ollama {info.server_version} at {info.url}, num_ctx {info.num_ctx}{thinking} "
            f"({calls} local calls)"
        )
    elif checked_backend == "openai":
        assert model is not None  # checked above
        try:
            client = OpenAIModel.from_env(model, checked_reasoning)
        except ModelSetupError as error:
            typer.echo(f"error: {model}: {error}; nothing written", err=True)
            raise typer.Exit(2) from error
        typer.echo(
            f"planned: {instances} against {model} on OpenAI ({calls} real API "
            f"calls), reasoning {checked_reasoning} ({client.backend.reasoning_sent})"
        )
    elif checked_backend == "gemini":
        assert model is not None  # checked above
        try:
            client = GeminiModel.from_env(model, checked_reasoning)
        except ModelSetupError as error:
            typer.echo(f"error: {model}: {error}; nothing written", err=True)
            raise typer.Exit(2) from error
        typer.echo(
            f"planned: {instances} against {model} on Gemini ({calls} real API "
            f"calls), reasoning {checked_reasoning} ({client.backend.reasoning_sent})"
        )
    elif checked_backend == "mistral":
        assert model is not None  # checked above
        try:
            client = MistralModel.from_env(model, checked_reasoning)
        except ModelSetupError as error:
            typer.echo(f"error: {model}: {error}; nothing written", err=True)
            raise typer.Exit(2) from error
        typer.echo(
            f"planned: {instances} against {model} on Mistral ({calls} real API "
            f"calls), reasoning {checked_reasoning} ({client.backend.reasoning_sent})"
        )
    else:
        anthropic_model = model or "claude-sonnet-5-5"
        client = AnthropicModel(anthropic_model, reasoning=checked_reasoning)
        typer.echo(
            f"planned: {instances} against {anthropic_model} ({calls} real API calls), "
            f"reasoning {checked_reasoning}"
        )
    path = out if out is not None else _default_out(client.id, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Records land here as they complete, so a crash or Ctrl-C keeps the paid completions; it
    # is removed once the result JSON, which holds the same records, is written.
    journal = path.with_name(path.name + ".jsonl")
    if path.exists():
        # An earlier result may be a paid run; never overwrite it.
        typer.echo(f"error: {path} exists; move it aside or choose another --out", err=True)
        raise typer.Exit(2)
    if journal.exists():
        # A leftover journal is an earlier run that crashed; it may hold paid completions.
        typer.echo(
            f"error: {journal} exists (a crashed earlier run); "
            "move it aside or choose another --out",
            err=True,
        )
        raise typer.Exit(2)
    try:
        result = run(
            rows,
            client,
            params,
            lang=checked_lang,
            seed=seed,
            n=n,
            origin=origin,
            limit=limit,
            excluded=excluded,
            journal=journal,
            repair_rounds=repair_rounds,
            level=checked_level,
            compose=compose,
            suite=checked_suite,
            ladder=checked_ladder,
            feedback=checked_feedback,
            first_answers=saved,
            samples=samples,
        )
    except FirstAnswersMismatch as error:
        # Raised before any model call and before the journal is opened: nothing written.
        typer.echo(f"error: --first-answers {first_answers}: {error}; nothing written", err=True)
        raise typer.Exit(2) from error
    except ModelSetupError as error:
        typer.echo(
            f"error: {client.id}: {error}; the journal {journal} keeps any records made", err=True
        )
        raise typer.Exit(2) from error
    result.write(path)
    journal.unlink()
    _summary(result, path)


@app.command()
def rescore(
    path: Annotated[Path, typer.Argument(help="A result JSON file to re-check.")],
    out: Annotated[Path, typer.Option(help="Write the re-scored run here (must not exist).")],
) -> None:
    """Re-check a stored run under the installed denckring (R185); refuse on any difference."""
    if out.resolve() == path.resolve():
        typer.echo(f"error: --out {out} is the source run; it is never written", err=True)
        raise typer.Exit(2)
    if out.exists():
        # It may be a paid run; never overwrite it.
        typer.echo(f"error: {out} exists; move it aside or choose another --out", err=True)
        raise typer.Exit(2)
    try:
        source = RunResult.load(path)
    except (OSError, ValueError) as error:
        typer.echo(f"error: cannot load {path}: {error}", err=True)
        raise typer.Exit(2) from error
    try:
        result, notes = rescoring.rescore_run(source, path)
    except rescoring.RescoreRefused as refused:
        for move in refused.moves:
            typer.echo(f"{move.where}: {move.field} {move.before!r} -> {move.after!r}", err=True)
        typer.echo(f"error: {refused}; nothing written", err=True)
        raise typer.Exit(2) from refused
    except (
        rescoring.RescoreUnsupported,
        NoComposite,
        NoLipogramDraw,
        NoChronogramDraw,
        NoVigilanceDraw,
        NoPositionsDraw,
    ) as error:
        typer.echo(f"error: cannot rescore {path}: {error}; nothing written", err=True)
        raise typer.Exit(2) from error
    except ValueError as error:
        # Anything else the re-check raised: reported, never a traceback.
        typer.echo(f"error: cannot rescore {path}: {error}; nothing written", err=True)
        raise typer.Exit(2) from error
    result.write(out)
    # Record fields taken from the installed pool: informational, not moves (R185, amended).
    for note in notes:
        typer.echo(f"note: {note.where} {note.field} {note.before} -> {note.after}")
    count = f"{len(notes)} record note{'' if len(notes) == 1 else 's'}"
    typer.echo(f"rescored {path} -> {out}: {len(result.records)} records, nothing moved, {count}")


def _connect_ollama(
    model: str, url: str, reasoning: ReasoningLevel, num_ctx: int, num_gpu: int | None
) -> OllamaModel:
    """The Ollama model, checked against the server before any instance runs."""
    try:
        return OllamaModel.connect(
            model, client=OllamaClient(url), reasoning=reasoning, num_ctx=num_ctx, num_gpu=num_gpu
        )
    except OllamaSetupError as error:
        raise typer.BadParameter(str(error), param_hint=error.option) from error
    except ModelCallError as error:
        typer.echo(f"error: cannot use {model!r} on Ollama at {url}: {error}", err=True)
        raise typer.Exit(2) from error


#: The commonest violation rules a transform summary prints (review M9).
SUMMARY_RULES = 8


def _transform_summary(agg: Aggregates) -> None:
    """A transform run's breakdowns: by row, pass@1 among fenced answers (ruling R75) and the
    commonest rules, since its shape is always `shaped` and its classes mostly `transcription`
    (review M9)."""
    rows = " ".join(f"{k}={b.scored}/{_pct(b.pass_at_1)}" for k, b in (agg.by_row or {}).items())
    typer.echo(f"pass@1 by row (scored/pass@1): {rows or 'n/a'}")
    typer.echo(
        f"pass@1 among fenced={_pct(agg.pass_at_1_fenced)} "
        f"(fenced={agg.extraction.get('fenced', 0)} bare={agg.extraction.get('bare', 0)})"
    )
    top = list(agg.violation_rules.items())[:SUMMARY_RULES]
    rules = " ".join(f"{k}={n}" for k, n in top)
    more = len(agg.violation_rules) - len(top)
    typer.echo(f"top rules: {rules or 'none'}" + (f" (+{more} more)" if more > 0 else ""))


def _lipogram_summary(agg: Aggregates) -> None:
    """A lipogram run's breakdowns (spec D10): pass@1 by rung and its Wilson interval, the mean
    forbidden letters per failed answer, hits per 100 words and the avoidance ratio with their
    answer-level intervals (D11); its failure classes stay, its shape (always `open`) does not."""
    if agg.by_words is None:
        sizes = " ".join(
            f"{k}={b.scored}/{_pct(b.pass_at_1)}" for k, b in (agg.by_size or {}).items()
        )
        typer.echo(f"pass@1 by size (scored/pass@1): {sizes or 'n/a'}")
    else:
        _length_ladder_summary(agg)
    typer.echo(f"pass@1 95% Wilson interval={_pct(agg.pass_at_1_low)}-{_pct(agg.pass_at_1_high)}")
    typer.echo(f"mean forbidden letters per failed answer={_pct(agg.mean_forbidden_hits)}")
    if (letters := agg.letter_avoidance) is not None:
        typer.echo(
            f"forbidden letters per 100 words={_pct(letters.hits_per_100_words)} "
            f"(95% interval {_pct(letters.hits_per_100_words_low)}"
            f"-{_pct(letters.hits_per_100_words_high)}; {letters.hits} in {letters.words} words) "
            f"avoidance ratio={_pct(letters.avoidance_ratio)} "
            f"({_pct(letters.avoidance_ratio_low)}-{_pct(letters.avoidance_ratio_high)})"
        )
    classes = " ".join(f"{k}={n}" for k, n in agg.failure_classes.items())
    typer.echo(f"failure classes: {classes or 'none'}")


def _length_ladder_summary(agg: Aggregates) -> None:
    """The length ladder's lines (spec D11 §1): per rung its window, pass@1 with its Wilson
    interval and hits per 100 words with their answer-level interval, then λ and W50."""
    for rung in (agg.by_words or {}).values():
        letters = rung.letter_avoidance
        typer.echo(
            f"rung {rung.floor}-{rung.ceiling} words: scored={rung.scored} "
            f"pass@1={_pct(rung.pass_at_1)} "
            f"({_pct(rung.pass_at_1_low)}-{_pct(rung.pass_at_1_high)}) "
            f"forbidden letters per 100 words={_pct(letters.hits_per_100_words)} "
            f"({_pct(letters.hits_per_100_words_low)}-{_pct(letters.hits_per_100_words_high)})"
        )
    if (slip := agg.slip_rate) is not None:
        w50 = "n/a" if slip.rate is None else _words(slip.w50)
        bounds = (
            "n/a" if slip.rate_low is None else f"{_words(slip.w50_low)}-{_words(slip.w50_high)}"
        )
        typer.echo(
            f"slip rate per word={_rate(slip.rate)} "
            f"(95% interval {_rate(slip.rate_low)}-{_rate(slip.rate_high)}; "
            f"{slip.hits} in {slip.words} words) "
            f"W50 at a constant slip rate={w50} words ({bounds})"
        )


def _chronogram_summary(agg: Aggregates) -> None:
    """A chronogram run's lines (spec D11 §2): pass@1 with its Wilson interval per rung and
    overall, the checker's exact-total rate, and the totals' distance from the year."""
    parts = agg.chronogram
    if parts is None:
        typer.echo("pass@1 by rung: n/a")
        return
    for rung in parts.by_words.values():
        typer.echo(
            f"rung {rung.floor} words: scored={rung.scored} pass@1={_pct(rung.pass_at_1)} "
            f"({_pct(rung.pass_at_1_low)}-{_pct(rung.pass_at_1_high)}) "
            f"{_distance(rung.distance)}"
        )
    typer.echo(f"pass@1 95% Wilson interval={_pct(agg.pass_at_1_low)}-{_pct(agg.pass_at_1_high)}")
    typer.echo(
        f"exact total (floor ignored)={_pct(parts.exact_total_rate)} {_distance(parts.distance)}"
    )
    classes = " ".join(f"{k}={n}" for k, n in agg.failure_classes.items())
    typer.echo(f"failure classes: {classes or 'none'}")


def _vigilance_summary(agg: Aggregates) -> None:
    """A vigilance run's lines (spec D11 §3): per row its floor, pass@1 with its Wilson interval
    and, for a letter row, hits per 100 words and the avoidance ratio; then the letter rows
    pooled and the failure classes."""
    parts = agg.vigilance
    if parts is None:
        typer.echo("pass@1 by row: n/a")
        return
    for name, row in parts.by_row.items():
        line = (
            f"row {name} floor={row.floor or 'none'}: scored={row.scored} "
            f"pass@1={_pct(row.pass_at_1)} ({_pct(row.pass_at_1_low)}-{_pct(row.pass_at_1_high)})"
        )
        if row.letter_avoidance is not None:
            line += f" forbidden letters {_letters(row.letter_avoidance)}"
        typer.echo(line)
    typer.echo(f"pass@1 95% Wilson interval={_pct(agg.pass_at_1_low)}-{_pct(agg.pass_at_1_high)}")
    if (letters := parts.letter_avoidance) is not None:
        typer.echo(
            f"letter rows: forbidden letters per 100 words={_pct(letters.hits_per_100_words)} "
            f"(95% interval {_pct(letters.hits_per_100_words_low)}"
            f"-{_pct(letters.hits_per_100_words_high)}; {letters.hits} in {letters.words} words) "
            f"avoidance ratio={_pct(letters.avoidance_ratio)} "
            f"({_pct(letters.avoidance_ratio_low)}-{_pct(letters.avoidance_ratio_high)})"
        )
    classes = " ".join(f"{k}={n}" for k, n in agg.failure_classes.items())
    typer.echo(f"failure classes: {classes or 'none'}")


def _cell(name: str, cell: PositionsCell) -> str:
    return (
        f"{name}: scored={cell.scored} pass@1={_pct(cell.pass_at_1)} "
        f"({_pct(cell.pass_at_1_low)}-{_pct(cell.pass_at_1_high)}) score@1={_pct(cell.score_at_1)}"
    )


def _gap(gap: PairedGap) -> str:
    return (
        f"pairs={gap.pairs} acrostic={_pct(gap.acrostic_pass_at_1)} "
        f"telestich={_pct(gap.telestich_pass_at_1)} gap={_signed(gap.pass_at_1_gap)} "
        f"score gap={_signed(gap.score_at_1_gap)} discordant: only acrostic passed="
        f"{gap.only_acrostic_passed} only telestich passed={gap.only_telestich_passed} "
        f"McNemar exact p={_p(gap.mcnemar_p)}"
    )


def _p(value: float | None) -> str:
    """A p-value to 3 significant figures, so a small one never prints as 0.000 (review M7);
    `n/a` where none is taken (a paired gap with `--samples` K > 1, R180)."""
    return "n/a" if value is None else f"{value:.3g}"


def _positions_summary(agg: Aggregates) -> None:
    """A positions run's lines (spec D11 §6): pass@1 with its Wilson interval per kind and
    length, by kind and by length, then the paired gap (acrostic minus telestich) overall and
    per length, and the failure classes."""
    parts = agg.positions
    if parts is None:
        typer.echo("pass@1 by kind: n/a")
        return
    for key, cell in parts.by_kind_and_length.items():
        kind, length = key.split(":")
        typer.echo(_cell(f"{kind} {length} letters", cell))
    for kind, cell in parts.by_kind.items():
        typer.echo(_cell(f"kind {kind}", cell))
    for length, cell in parts.by_target_length.items():
        typer.echo(_cell(f"target {length} letters", cell))
    typer.echo(f"pass@1 95% Wilson interval={_pct(agg.pass_at_1_low)}-{_pct(agg.pass_at_1_high)}")
    typer.echo(f"paired gap (acrostic minus telestich): {_gap(parts.paired_gap)}")
    for length, gap in parts.paired_gap_by_length.items():
        typer.echo(f"  at {length} letters: {_gap(gap)}")
    classes = " ".join(f"{k}={n}" for k, n in agg.failure_classes.items())
    typer.echo(f"failure classes: {classes or 'none'}")


def _signed(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.3f}"


def _letters(letters: LetterAvoidance | None) -> str:
    """D11's letter metrics on one line: hits per 100 words and the avoidance ratio, each with
    its interval."""
    if letters is None:
        return "n/a"
    return (
        f"per 100 words={_pct(letters.hits_per_100_words)} "
        f"({_pct(letters.hits_per_100_words_low)}-{_pct(letters.hits_per_100_words_high)}; "
        f"{letters.hits} in {letters.words} words) "
        f"avoidance ratio={_pct(letters.avoidance_ratio)} "
        f"({_pct(letters.avoidance_ratio_low)}-{_pct(letters.avoidance_ratio_high)})"
    )


def _turn_line(name: str, part: TurnBreakdown) -> str:
    return (
        f"{name} ({part.floor}-{part.ceiling} words): scored={part.scored} "
        f"pass@1={_pct(part.pass_at_1)} ({_pct(part.pass_at_1_low)}-{_pct(part.pass_at_1_high)}) "
        f"forbidden letters {_letters(part.letter_avoidance)}"
    )


def _turns_summary(agg: Aggregates) -> None:
    """A turns run's lines (spec D11 §5): the conversations' pass@1 with its Wilson interval,
    each turn's pass@1 and letter metrics, retention (the letters a turn no longer states
    against the one it names), and the control's."""
    parts = agg.turns
    if parts is None:
        typer.echo("conversations: n/a")
        return
    talks = parts.conversations
    typer.echo(
        f"conversations={talks.conversations} scored={talks.scored} "
        f"pass@1={_pct(talks.pass_at_1)} (95% Wilson interval {_pct(talks.pass_at_1_low)}-"
        f"{_pct(talks.pass_at_1_high)}) pass@1 strict={_pct(talks.pass_at_1_strict)} "
        f"score@1={_pct(talks.score_at_1)}"
    )
    for number, turn in parts.by_turn.items():
        typer.echo(_turn_line(f"turn {number}", turn))
        if turn.earlier_letters is not None:
            typer.echo(
                f"  earlier letters {_letters(turn.earlier_letters)}; "
                f"newest letter {_letters(turn.newest_letter)}"
            )
    typer.echo(
        f"retention, later turns pooled: earlier letters {_letters(parts.earlier_letters)}; "
        f"newest letter {_letters(parts.newest_letter)}"
    )
    if parts.control is None:
        typer.echo("control: n/a")
    else:
        typer.echo(_turn_line("control", parts.control))
    classes = " ".join(f"{k}={n}" for k, n in agg.failure_classes.items())
    typer.echo(f"failure classes (answers): {classes or 'none'}")


def _distance(distance: Distance) -> str:
    """The totals' distance from the year (total minus year): signed, then absolute."""

    def show(value: float | None) -> str:
        return "n/a" if value is None else f"{value:+.1f}"

    def size(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.1f}"

    return (
        f"distance from the year: median {show(distance.signed_median)} "
        f"mean {show(distance.signed_mean)}, absolute median {size(distance.absolute_median)} "
        f"mean {size(distance.absolute_mean)}"
    )


def _rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.5f}"


def _words(value: float | None) -> str:
    """A W50 or a bound of it, where the rate it comes from is known: `unbounded` at a rate
    of 0."""
    return "unbounded" if value is None else f"{value:.0f}"


def _has_length_rule(manifest: Manifest) -> bool:
    """Whether the run grades a word floor or window (review M7): one floor for every open row
    (`word_floor`), or one per rung, turn or control (the length ladder, chronogram, turns)."""
    return (
        manifest.word_floor is not None
        or manifest.lipogram_ladder == "length"
        or manifest.suite in ("chronogram", "turns")
    )


def _suite_summary(manifest: Manifest, agg: Aggregates) -> None:
    """The suite's own lines (by `manifest.suite`) on `agg`, a run's or a pooled one's."""
    if manifest.suite == "transforms":
        _transform_summary(agg)
    elif manifest.suite == "lipograms":
        _lipogram_summary(agg)
    elif manifest.suite == "chronogram":
        _chronogram_summary(agg)
    elif manifest.suite == "vigilance":
        _vigilance_summary(agg)
    elif manifest.suite == "turns":
        _turns_summary(agg)
    elif manifest.suite == "positions":
        _positions_summary(agg)
    else:
        shapes = " ".join(f"{k}={b.scored}/{_pct(b.pass_at_1)}" for k, b in agg.by_shape.items())
        typer.echo(f"pass@1 by shape (scored/pass@1): {shapes or 'n/a'}")
        classes = " ".join(f"{k}={n}" for k, n in agg.failure_classes.items())
        typer.echo(f"failure classes: {classes or 'none'}")


def _summary(result: RunResult, path: Path) -> None:
    agg = result.aggregates
    level = result.manifest.level
    if result.manifest.suite == "transforms":
        typer.echo(f"suite=transforms level={level} source words={SOURCE_WORDS[level]}")
    elif result.manifest.lipogram_ladder == "length":
        windows = " ".join(f"{b.floor}-{b.ceiling}" for b in (agg.by_words or {}).values())
        typer.echo(f"suite=lipograms ladder=length windows={windows or 'n/a'}")
    elif result.manifest.suite == "lipograms":
        typer.echo(f"suite=lipograms word floor={result.manifest.word_floor}")
    elif result.manifest.suite == "chronogram":
        rungs = (result.manifest.chronogram_constants or {}).get("rungs", [])
        typer.echo(f"suite=chronogram word floors={','.join(map(str, rungs)) or 'n/a'}")
    elif result.manifest.suite == "vigilance":
        unfloored = (result.manifest.vigilance_constants or {}).get("unfloored", [])
        typer.echo(
            f"suite=vigilance word floor={result.manifest.word_floor} "
            f"(none for {', '.join(unfloored) or 'no row'})"
        )
    elif result.manifest.suite == "turns":
        found = result.manifest.turns_constants or {}
        typer.echo(
            f"suite=turns turns={found.get('turns')} turn window={found.get('turn_words')}-"
            f"{found.get('turn_ceiling')} control window={found.get('control_words')}-"
            f"{found.get('control_ceiling')}"
        )
    elif result.manifest.suite == "positions":
        found = result.manifest.positions_constants or {}
        typer.echo(
            f"suite=positions unit={found.get('unit')} "
            f"kinds={','.join(found.get('kinds', [])) or 'n/a'} "
            f"target lengths={','.join(map(str, found.get('lengths', []))) or 'n/a'}"
        )
    else:
        typer.echo(f"level={level} word floor={result.manifest.word_floor}")
    # Ruling R121: a turns run's single-row aggregates count answers, not conversations.
    typer.echo(
        ("answers (each turn and control): " if result.manifest.suite == "turns" else "")
        + f"instances={agg.instances} scored={agg.scored} pass@1={_pct(agg.pass_at_1)} "
        f"pass@1 strict={_pct(agg.pass_at_1_strict)} score@1={_pct(agg.score_at_1)} "
        f"extraction failure rate={_pct(agg.extraction_failure_rate)} "
        f"refusal rate={_pct(agg.refusal_rate)} "
        f"stopped by server={_pct(agg.server_stop_rate)} truncated={agg.truncated}"
    )
    if _has_length_rule(result.manifest):
        by_length = " ".join(
            f"{key}={b.scored}/{_pct(b.pass_at_1)}" for key, b in agg.by_length.items()
        )
        typer.echo(
            f"checker pass@1={_pct(agg.checker_pass_at_1)} "
            f"length met rate={_pct(agg.length_met_rate)} "
            f"checker pass by length (scored/pass@1): {by_length}"
        )
        if result.manifest.suite is None:
            proofs = " ".join(f"{k}={_pct(b.pass_at_1)}" for k, b in agg.by_level_proof.items())
            typer.echo(f"pass@1 by level proof: {proofs}")
    if (parts := agg.composite) is not None:
        typer.echo(
            f"compose={result.manifest.compose} joint pass@1={_pct(agg.pass_at_1)} "
            f"mean component pass rate={_pct(parts.component_pass_rate)} "
            f"draws={parts.attempts} redraws={parts.redraws}"
        )
        rows = " ".join(f"{k}={b.scored}/{_pct(b.pass_at_1)}" for k, b in parts.by_row.items())
        typer.echo(f"component pass@1 by row (scored/pass@1): {rows}")
    _suite_summary(result.manifest, agg)
    if result.manifest.repair_rounds:
        rates = " ".join(f"repair@{k}={_pct(v)}" for k, v in enumerate(agg.repair_at_k))
        strict = " ".join(f"strict@{k}={_pct(v)}" for k, v in enumerate(agg.repair_at_k_strict))
        # Spec D11 §4: a count or blind run names its mode; a located run prints as before.
        mode = result.manifest.feedback_mode
        typer.echo(
            ("" if mode is None else f"feedback={mode} ")
            + f"{rates or 'repair@k=n/a'} {strict} repairs={agg.repairs} "
            f"repair unscored={agg.repair_unscored} repair truncated={agg.repair_truncated}"
        )
    typer.echo(f"wrote {path}")


def _accounting(pooled: PooledSuite, cost: float | None, table: prices.PriceTable) -> str:
    """Latency, thinking and cost of a pooled suite (R175, R176); each part only where known.
    Ollama (local) prints no cost."""
    parts = []
    if pooled.latency_median is not None and pooled.latency_p95 is not None:
        parts.append(f"latency median={pooled.latency_median:.1f}s p95={pooled.latency_p95:.1f}s")
    if pooled.first_token_median is not None:
        parts.append(f"first token median={pooled.first_token_median:.1f}s")
    if pooled.thinking_per_answer is not None:
        parts.append(f"thinking per answer={pooled.thinking_per_answer:.0f}")
    if pooled.backend not in prices.UNPRICED_BACKENDS:
        parts.append("cost n/a" if cost is None else f"cost=${cost:.2f} (prices v{table.version})")
    return " ".join(parts)


def _wall_clock(results: list[RunResult]) -> str:
    """`H:MM` of the runs' `finished_at - started_at` where both exist; empty when none."""
    seconds = [
        (
            datetime.fromisoformat(m.finished_at) - datetime.fromisoformat(m.started_at)
        ).total_seconds()
        for r in results
        if (m := r.manifest).finished_at is not None
    ]
    if not seconds:
        return ""
    minutes = round(sum(seconds) / 60)
    return f", wall clock {minutes // 60}:{minutes % 60:02d}"


def _key_of(result: RunResult) -> tuple[str, ReasoningLevel | None, str]:
    m = result.manifest
    return (m.model_id, level_of(m), pooling.suite_label(m))


def _subject_of(result: RunResult) -> str:
    return pooling.subject_of(result.manifest.model_id, level_of(result.manifest))


def _group_cost(runs: list[RunResult], table: prices.PriceTable) -> float | None:
    """The runs' summed cost; `None` when any run has no price (or none is billed)."""
    costs = [prices.run_cost(r, table) for r in runs]
    return None if any(c is None for c in costs) else sum(cast(list[float], costs))


def _model_line(
    runs: list[RunResult],
    suites: list[PooledSuite],
    costs: dict[tuple[str, ReasoningLevel | None, str], float | None],
    table: prices.PriceTable,
) -> str:
    """`runs: N, wall clock H:MM` and the model's total cost (R175, R176); Ollama prints none."""
    line = f"runs: {len(runs)}{_wall_clock(runs)}"
    if all(s.backend in prices.UNPRICED_BACKENDS for s in suites):
        return line
    own = [costs[(s.model_id, s.level, s.label)] for s in suites]
    if any(c is None for c in own):
        return f"{line}, cost n/a"
    return f"{line}, cost=${sum(cast(list[float], own)):.2f} (prices v{table.version})"


def _pooled_line(pooled: PooledSuite, protocol_version: str, accounting: str = "") -> str:
    """A pooled suite's headline line: the strict rate over every seed's units, its Wilson
    interval and each seed's own (spec D13, R150), and its compliance with protocol
    `protocol_version`, which the line names (R161). With `samples` K > 1 the line names K and
    the sampling share, and the interval is Wilson's over the units' fractional sum (R180)."""
    agg = pooled.aggregates
    per_seed = " ".join(f"{seed}={_pct(p)}" for seed, p in pooled.per_seed_strict.items())
    found = pooled.departures_by_protocol[protocol_version]
    protocol = (
        f" protocol {protocol_version}"
        if not found
        else f" off protocol {protocol_version}: {'; '.join(found)}"
    )
    sampled = ""
    if pooled.samples > 1:
        # R180: a unit is its samples' mean; how much of the variance is the sampling's.
        share = "n/a" if pooled.sampling_share is None else f"{pooled.sampling_share:.2f}"
        sampled = f"samples={pooled.samples} sampling share={share} "
    return (
        f"{pooled.label} seeds={','.join(map(str, pooled.seeds))} units={len(pooled.units)} "
        f"{sampled}"
        f"strict={_pct(pooled.strict)} ({_pct(pooled.strict_low)}-{_pct(pooled.strict_high)}) "
        f"per seed: {per_seed} refusal rate={_pct(agg.refusal_rate)} "
        f"stopped by server={_pct(agg.server_stop_rate)} "
        f"truncated={agg.truncated}/{agg.instances} "
        f"({_pct(agg.truncated / agg.instances if agg.instances else None)})"
        f"{' ' + accounting if accounting else ''}"
        f"{protocol}"
    )


def _headline_line(scored: headline.Headline | None) -> str:
    """A model's headline (spec D13, R156), printed after its profile; `None` before a set is
    chosen (R158). Another language's headline is named `headline-<lang>` (R205)."""
    if scored is None:
        return "headline: not yet chosen (spec D13, R158)"
    name = headline.title(scored.lang)
    if scored.mean is None:
        why = [
            f"{kind}: {', '.join(labels)}"
            for kind, labels in (
                ("missing", scored.missing),
                ("mismatched", scored.mismatched),
                ("off protocol", scored.off_protocol),
            )
            if labels
        ]
        return f"{name} v{scored.version}: none ({'; '.join(why)})"
    mark = " provisional" if scored.provisional else ""
    return (
        f"{name} v{scored.version}{mark}: {_pct(scored.mean)} "
        f"({_pct(scored.low)}-{_pct(scored.high)})"
    )


def _criterion_lines(pooled: list[PooledSuite]) -> list[str]:
    """Each label against the criterion's clauses (R157), then the labels it cannot judge."""

    def ok(clause: bool) -> str:
        return "ok" if clause else "NO"

    lines = [
        f"criterion (spec D13, R157; at reasoning {headline.CRITERION_LEVEL}, D15 R177; "
        f"compliance under protocol {PROTOCOL_VERSION}):"
    ]
    for v in headline.criterion(pooled):
        lines.append(
            f"{v.label} fingerprint={v.fingerprint} refusal={ok(v.refusal_ok)} "
            f"headroom={ok(v.headroom_ok)} floor={ok(v.floor_ok)} separates={ok(v.separates)} -> "
            f"{'enters' if v.enters else 'stays out'}"
        )
    for label, reason in headline.unjudged(pooled).items():
        lines.append(f"{label} skipped: {reason}")
    for subject, reason in headline.not_at_criterion_level(pooled).items():
        lines.append(f"{subject} skipped: {reason}")
    for model in headline.without_criterion_level(pooled):
        lines.append(
            f"{model}: no run at reasoning {headline.CRITERION_LEVEL}; "
            "it leaves the reference set (R177)"
        )
    return lines


def _compare_line(a: str, b: str, c: compare.SuiteComparison) -> str:
    """One suite's (or the headline's) paired comparison (R179)."""
    head = f"compare {a} - {b} {c.label}:"
    unshared = f"(only A={c.only_a}, only B={c.only_b})"
    if c.mismatched:
        return f"{head} different fingerprints (A={c.fingerprint_a} B={c.fingerprint_b})"
    if not c.shared:
        return f"{head} no shared units {unshared}"
    line = (
        f"{head} shared={c.shared} {unshared} A={_pct(c.a)} B={_pct(c.b)} "
        f"difference={_signed(c.difference)} ({_signed(c.low)}..{_signed(c.high)})"
    )
    if c.mcnemar_p is not None and c.discordant is not None:
        line += f" McNemar p={_p(c.mcnemar_p)} (discordant {c.discordant[0]}/{c.discordant[1]})"
    return line


def _langs_of(subject: str, pooled: list[PooledSuite]) -> set[str]:
    """The languages `subject` has at least one pooled suite in (`pooling.label_lang`)."""
    return {pooling.label_lang(s.label) for s in pooled if s.subject == subject}


def _compare_lines(
    a: str, b: str, pooled: list[PooledSuite], sets: dict[str, headline.HeadlineSet]
) -> list[str]:
    """`a` against `b` per suite they share, then on the English headline, then on each other
    language's chosen headline both have a suite in (spec D16, R179; R205)."""
    comparisons = compare.compare(a, b, pooled)
    lines = [_compare_line(a, b, c) for c in comparisons]
    shared = _langs_of(a, pooled) & _langs_of(b, pooled)
    for lang, chosen in sets.items():
        if lang != "en" and (not chosen.suites or lang not in shared):
            continue
        name = headline.title(lang)
        if not chosen.suites:
            lines.append(f"compare {a} - {b} {name}: not yet chosen (spec D13, R158)")
        elif gaps := compare.headline_gaps(comparisons, chosen):
            why = "; ".join(f"{kind}: {', '.join(labels)}" for kind, labels in gaps.items())
            lines.append(f"compare {a} - {b} {name} v{chosen.version}: none ({why})")
        elif (head := compare.headline_difference(comparisons, chosen)) is not None:
            lines.append(_compare_line(a, b, head))
    return lines


def _not_run_lines(own: list[PooledSuite]) -> list[str]:
    """The suites a model's backends exclude (R164) that it has no pooled result for."""
    ran = {suite.label for suite in own}
    lines: list[str] = []
    for backend in dict.fromkeys(suite.backend for suite in own):
        for label, why in exclusions.load().get(backend, {}).items():
            if label not in ran:
                lines.append(f"{label}: not run on {backend}, {why}")
    return lines


@app.command()
def report(
    paths: Annotated[list[Path], typer.Argument(help="Result JSON files, one run each.")],
    out: Annotated[Path | None, typer.Option(help="Write the pooled suites here as JSON.")] = None,
    criterion: Annotated[
        bool,
        typer.Option(
            "--criterion",
            help="Judge each suite pooled for two or more models against the headline "
            "criterion (spec D13, R157); every model given is a reference model.",
        ),
    ] = False,
    compare_subjects: Annotated[
        tuple[str, str] | None,
        typer.Option(
            "--compare",
            metavar="A B",
            help="Compare two subjects (model@level, or a model with one subject) on the instances "
            "they share: per suite and for the headline, the paired difference A - B, its "
            "cluster-bootstrap interval and McNemar's p (spec D16, R179).",
        ),
    ] = None,
) -> None:
    """Pool runs of one model and suite over seeds (spec D13, R150) and print each suite, each
    model's headline (R156), with --criterion each suite against the criterion (R157), and with
    --compare two subjects paired on their shared instances (R179)."""
    if out is not None and out.exists():
        typer.echo(f"error: {out} exists; move it aside or choose another --out", err=True)
        raise typer.Exit(2)
    results = []
    for path in paths:
        try:
            results.append(RunResult.load(path))
        except (OSError, ValueError) as error:
            typer.echo(f"error: cannot load {path}: {error}", err=True)
            raise typer.Exit(2) from error
    for path, result in zip(paths, results, strict=True):
        source = result.manifest.bench_source
        if source is None or source.dirty:
            state = "records no bench checkout" if source is None else "ran on a dirty checkout"
            typer.echo(
                f"warning: {path} {state}; its bench code is not a commit anyone can check out",
                err=True,
            )
    try:
        pooled = pooling.pool(results)
    except pooling.IncompatibleRuns as error:
        typer.echo(f"error: {error}; nothing pooled", err=True)
        raise typer.Exit(2) from error
    manifests = {
        (r.manifest.model_id, level_of(r.manifest), pooling.suite_label(r.manifest)): r.manifest
        for r in results
    }
    sets = headline.load_sets()
    chosen = sets["en"]

    def judged_under(label: str) -> str:
        # A pooled line is judged under the protocol its headline is (R161): that of its own
        # language's set (R205), else the newest.
        own_set = sets.get(pooling.label_lang(label))
        return (own_set.protocol if own_set is not None else None) or PROTOCOL_VERSION

    subjects = list(dict.fromkeys(suite.subject for suite in pooled))
    paired: tuple[str, str] | None = None
    if compare_subjects is not None:
        try:
            first, second = (compare.resolve_subject(n, pooled) for n in compare_subjects)
        except compare.UnknownSubject as error:
            typer.echo(f"error: {error}", err=True)
            raise typer.Exit(2) from error
        if first == second:
            typer.echo(f"error: --compare names the same subject twice ({first})", err=True)
            raise typer.Exit(2)
        paired = (first, second)
    table = prices.load()
    costs: dict[tuple[str, ReasoningLevel | None, str], float | None] = {}
    scored = {s: headline.headline(s, pooled, chosen) for s in subjects} if chosen.suites else {}
    # Another language's headline, for each subject with a suite in that language (R205).
    scored_other = {
        (s, lang): headline.headline(s, pooled, other)
        for s in subjects
        for lang, other in sets.items()
        if lang != "en" and other.suites and lang in _langs_of(s, pooled)
    }
    for subject in subjects:
        typer.echo(f"model={subject}")
        own = [suite for suite in pooled if suite.subject == subject]
        for suite in own:
            key = (suite.model_id, suite.level, suite.label)
            suite_cost = _group_cost([r for r in results if _key_of(r) == key], table)
            costs[key] = suite_cost
            typer.echo(
                _pooled_line(
                    suite, judged_under(suite.label), _accounting(suite, suite_cost, table)
                )
            )
            _suite_summary(manifests[key], suite.aggregates)
        for line in _not_run_lines(own):
            typer.echo(line)
        typer.echo(_headline_line(scored.get(subject)))
        for lang in sets:
            if (subject, lang) in scored_other:
                typer.echo(_headline_line(scored_other[(subject, lang)]))
        typer.echo(
            _model_line([r for r in results if _subject_of(r) == subject], own, costs, table)
        )
    if criterion:
        for line in _criterion_lines(pooled):
            typer.echo(line)
    if paired is not None:
        for line in _compare_lines(*paired, pooled, sets):
            typer.echo(line)
    if out is not None:
        data = {
            "pooled": [
                {
                    **suite.model_dump(mode="json"),
                    # Computed now, never stored in a result (R176).
                    "cost": costs[(suite.model_id, suite.level, suite.label)],
                }
                for suite in pooled
            ],
            "prices_version": table.version,
            "headline_set": chosen.model_dump(mode="json"),
            "headline_sets": {lang: s.model_dump(mode="json") for lang, s in sets.items()},
            # Every printed headline, in print order, each with its language (R205).
            "headlines": [
                h.model_dump(mode="json")
                for subject in subjects
                for h in [scored.get(subject)]
                + [scored_other.get((subject, lang)) for lang in sets]
                if h is not None
            ],
        }
        out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
        typer.echo(f"wrote {out}")


@app.command(name="audit-sample")
def audit_sample(
    paths: Annotated[list[Path], typer.Argument(help="Result JSON files to draw answers from.")],
    out: Annotated[Path, typer.Option(help="Write the sample here as JSON.")],
    quota: Annotated[
        list[str],
        typer.Option(help="LANG=N: draw N answers in that language (repeat per language)."),
    ],
    seed: Annotated[int, typer.Option(help="The draw's seed.")] = audit.AUDIT_SEED,
) -> None:
    """Draw the checker audit's sample of judged answers (spec D19, R198)."""
    if out.exists():
        typer.echo(f"error: {out} exists; move it aside or choose another --out", err=True)
        raise typer.Exit(2)
    quotas: dict[str, int] = {}
    for entry in quota:
        lang, _, n = entry.partition("=")
        if not n.isdigit() or int(n) < 1:
            typer.echo(f"error: --quota {entry!r} is not LANG=N with N >= 1", err=True)
            raise typer.Exit(2)
        quotas[lang] = int(n)
    try:
        sample = audit.draw([RunResult.load(p) for p in paths], quotas, seed)
    except (OSError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from error
    data = {"seed": seed, "quotas": quotas, "items": [i.model_dump(mode="json") for i in sample]}
    out.write_text(
        json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    typer.echo(f"wrote {len(sample)} items to {out}")


@app.command(name="audit-score")
def audit_score(
    sample_path: Annotated[Path, typer.Argument(help="The sample `audit-sample` wrote.")],
    verdicts_path: Annotated[Path, typer.Argument(help="The reader's verdicts, by item id.")],
) -> None:
    """Print the reader's agreement with the bench on the audit sample (spec D19, R199)."""
    try:
        items = json.loads(sample_path.read_text(encoding="utf-8"))["items"]
        sample = [audit.AuditItem.model_validate(i) for i in items]
        raw = json.loads(verdicts_path.read_text(encoding="utf-8"))
        verdicts = {k: audit.ReaderVerdict.model_validate(v) for k, v in raw.items()}
        result = audit.score(sample, verdicts)
    except (OSError, KeyError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from error

    def line(name: str, a: audit.Agreement) -> str:
        return (
            f"{name}: {a.items} items, blind {a.blind_agree}/{a.blind_judged}, "
            f"final {a.final_agree}/{a.final_judged}"
        )

    typer.echo(line("overall", result.overall))
    for title, groups in (
        ("suite", result.by_suite),
        ("lang", result.by_lang),
        ("bench verdict", result.by_checker),
    ):
        for name, agreement in groups.items():
            typer.echo(line(f"{title} {name}", agreement))
    for d in result.disagreements:
        bench = "pass" if d.checker_passed else "fail"
        typer.echo(f"disagree {d.id} {d.suite} {d.model_id}: bench {bench}, reader {d.final}")
        if d.note:
            typer.echo(f"  note: {d.note}")
    if result.missing:
        typer.echo(f"missing verdicts: {len(result.missing)} ({', '.join(result.missing)})")


@app.command()
def freeze(
    out: Annotated[Path, typer.Option(help="Write the frozen set into this new directory.")],
) -> None:
    """Write the frozen set (spec D19, R203): each headline label's instances of seeds 1-3 with
    their first prompts, one JSONL file per label, and its manifest."""
    if out.exists():
        typer.echo(f"error: {out} exists; move it aside or choose another --out", err=True)
        raise typer.Exit(2)
    content = frozen.write_set(out)
    lines = sum(entry["lines"] for entry in content["files"].values())
    typer.echo(f"wrote frozen set v{frozen.FROZEN_VERSION}: {lines} items in {out}")


@app.command()
def score(
    frozen_file: Annotated[Path, typer.Argument(help="One label's frozen file (frozen/v1/).")],
    answers_file: Annotated[
        Path, typer.Argument(help='JSONL answers, each line {"unit_key": ..., "answer": ...}.')
    ],
    model_id: Annotated[str, typer.Option(help="The name the results record as the model.")],
    out_dir: Annotated[Path, typer.Option(help="Write one result per seed into this new dir.")],
) -> None:
    """Grade answers made by your own harness to a frozen file's prompts (spec D19, R204): one
    ordinary result file per seed, which `report` reads. Such results are always off-protocol:
    the bench did not make the calls, so they never count toward a headline."""
    try:
        paths = answers.score_files(frozen_file, answers_file, model_id, out_dir)
    except (OSError, answers.AnswersRefused, ModelSetupError) as error:
        typer.echo(f"error: {error}; nothing written", err=True)
        raise typer.Exit(2) from error
    for path in paths:
        result = RunResult.load(path)
        errors = sum(r.error is not None for r in result.records)
        typer.echo(
            f"wrote {path}: {len(result.records)} units, {errors} without an answer "
            "(off protocol: answers scored from outside)"
        )


@app.command(name="export")
def export_command(
    paths: Annotated[list[Path], typer.Argument(help="Result JSON files, one run each.")],
    out: Annotated[Path, typer.Option(help="Write the dataset into this new directory.")],
) -> None:
    """Write the publishable dataset from result files (spec D21, R207): answers, runs and
    headlines as JSONL, the files byte for byte, and the card. Refuses any run that is not part
    of the protocol 2 matrix (R206), and writes nothing then."""
    if out.exists():
        typer.echo(f"error: {out} exists; move it aside or choose another --out", err=True)
        raise typer.Exit(2)
    try:
        dataset = exporting.build(paths)
        exporting.write(dataset, paths, out)
    except (OSError, exporting.ExportRefused) as error:
        typer.echo(f"error: {error}; nothing written", err=True)
        raise typer.Exit(2) from error
    models = {row["model_id"] for row in dataset.headlines}
    typer.echo(
        f"wrote {out}: {len(models)} models, {len(dataset.runs)} runs, "
        f"{len(dataset.answers)} answers"
    )


@app.command(name="analyse")
def analyse_command(
    dataset: Annotated[Path, typer.Argument(help="An exported dataset directory.")],
    external: Annotated[
        Path | None,
        typer.Option(help="A TOML file of published scores to print beside the headlines."),
    ] = None,
) -> None:
    """Print what became of each answer (spec R216): per language, the outcome shares per model
    (the Pass column is the headline), the most broken rules, and with --external the published
    scores of another benchmark beside the headlines. Markdown on stdout; nothing is written."""
    try:
        headlines, answers_rows = charting.read(dataset)
        order = charting.model_order(headlines)
        shares = outcoming.breakdown(headlines, answers_rows)
        rules = outcoming.broken_rules(headlines, answers_rows)
        scores = externals.load(external) if external is not None else None
    except (OSError, ValueError, KeyError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from error
    langs = [lang for lang in charting.LANGUAGES if any(h["lang"] == lang for h in headlines)]
    for lang in langs:
        name = charting.LANGUAGE_NAMES[lang]
        typer.echo(f"## {name}: outcomes\n\n{outcoming.table(lang, shares, order)}")
        typer.echo(f"## {name}: most broken rules\n\n{outcoming.rules_table(lang, rules, order)}")
    if scores is not None:
        typer.echo(f"## Published scores\n\n{externals.table(scores, headlines, order)}")


@app.command(name="charts")
def charts_command(
    dataset: Annotated[Path, typer.Argument(help="An exported dataset directory.")],
    out: Annotated[Path, typer.Option(help="Write the chart files into this directory.")],
) -> None:
    """Draw the charts of a dataset's own rows (spec D21, R212, R216): the headline per model, the
    suite heatmap, the lipogram length ladder and the outcomes, each in three themes. Only those
    files in `--out` are written or overwritten."""
    try:
        headlines, answers_rows = charting.read(dataset)
        drawn = charting.draw_all(headlines, answers_rows)
        out.mkdir(parents=True, exist_ok=True)
        for name, svg in drawn.items():
            (out / name).write_bytes(svg.encode("utf-8"))
    except (OSError, ValueError, KeyError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from error
    for name in drawn:
        typer.echo(f"wrote {out / name}")
