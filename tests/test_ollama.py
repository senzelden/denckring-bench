"""`OllamaModel` over a mock transport (plan Task O, rulings R57, R58). No socket is opened."""

import json
import random
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pytest
from typer.testing import CliRunner

from denckring_bench import cli as cli_module
from denckring_bench import run as run_module
from denckring_bench.cli import app
from denckring_bench.manifest import RunResult
from denckring_bench.mint import from_fixture, mint, mintable_pool
from denckring_bench.models import (
    DEFAULT_NUM_CTX,
    OLLAMA_TIMEOUT,
    FakeModel,
    ModelCallError,
    OllamaClient,
    OllamaModel,
    OllamaSetupError,
    SamplingParams,
    Turn,
)
from denckring_bench.prompts import TURN_PLACEHOLDER, render_prompt
from denckring_bench.reasoning import Level
from denckring_bench.run import CALL_SEED_RULE, call_seed, plan_instances, run
from denckring_bench.turns import turn_instance, turns_rows
from denckring_bench.turns import witness as turns_witness
from denckring_bench.upstream import UpstreamSource

PARAMS = SamplingParams(max_tokens=64)
THINKER = "gemma4:e4b-it-q4_K_M"
PLAIN = "apertus-8b:latest"
LEVELLED = "gpt-oss:20b"
DIGESTS = {
    THINKER: "c6eb396dbd59" + "0" * 52,
    PLAIN: "4d665be9317f" + "1" * 52,
    LEVELLED: "17052f91a42e" + "2" * 52,
}


def _tag(name: str, family: str, size: str, quant: str) -> dict[str, Any]:
    return {
        "name": name,
        "model": name,
        "modified_at": "2026-05-20T23:02:04+02:00",
        "size": 1,
        "digest": DIGESTS[name],
        "details": {
            "parent_model": "",
            "format": "gguf",
            "family": family,
            "families": [family],
            "parameter_size": size,
            "quantization_level": quant,
        },
    }


TAGS = {
    "models": [
        _tag(THINKER, "gemma4", "8.0B", "Q4_K_M"),
        _tag(PLAIN, "apertus", "8.1B", "Q8_0"),
        _tag(LEVELLED, "gptoss", "20.9B", "MXFP4"),
    ]
}
#: As the 0.24.0 server returns them for the two models (apertus's are `num_gpu 0` and stops).
GEMMA_PARAMETERS = (
    "temperature                    1\ntop_k                          64\n"
    "top_p                          0.95"
)
APERTUS_PARAMETERS = (
    'num_gpu                        0\nstop                           "<|assistant_end|>"'
)

SHOW = {
    THINKER: {
        "capabilities": ["completion", "vision", "audio", "tools", "thinking"],
        "model_info": {"general.architecture": "gemma4", "gemma4.context_length": 131072},
        "parameters": GEMMA_PARAMETERS,
        "details": TAGS["models"][0]["details"],
    },
    PLAIN: {
        "capabilities": ["completion"],
        "model_info": {"general.architecture": "apertus", "apertus.context_length": 65536},
        "parameters": APERTUS_PARAMETERS,
        "details": TAGS["models"][1]["details"],
    },
    LEVELLED: {
        "capabilities": ["completion", "tools", "thinking"],
        "model_info": {"general.architecture": "gptoss", "gptoss.context_length": 131072},
        "details": TAGS["models"][2]["details"],
    },
}


def _chat(
    content: str = "```\nhello\n```",
    *,
    done_reason: str = "stop",
    thinking: str | None = "I weigh it.",
    **overrides: Any,
) -> dict[str, Any]:
    """A non-streamed `/api/chat` body, fields as the 0.24.0 server sends them."""
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if thinking is not None:
        message["thinking"] = thinking
    data: dict[str, Any] = {
        "model": THINKER,
        "created_at": "2026-09-30T21:07:25.665024922Z",
        "message": message,
        "done": True,
        "done_reason": done_reason,
        "total_duration": 6476702635,
        "load_duration": 6302056636,
        "prompt_eval_count": 19,
        "prompt_eval_duration": 12490670,
        "eval_count": 16,
        "eval_duration": 97251410,
    }
    data.update(overrides)
    return data


Handler = Callable[[dict[str, Any]], httpx.Response]


def _ndjson(chat: dict[str, Any], pieces: int = 3) -> httpx.Response:
    """`chat` as the 0.24.0 server streams it: the content in `pieces` chunks with `done`
    false (thinking first, as its own chunk), then a final chunk with `done` and the counts and
    an empty content. A `done` false `chat` streams no final chunk."""
    message = chat.get("message", {})
    lines: list[dict[str, Any]] = []
    base = {"model": chat.get("model"), "created_at": chat.get("created_at")}
    if message.get("thinking"):
        lines.append(
            {
                **base,
                "message": {"role": "assistant", "content": "", "thinking": message["thinking"]},
                "done": False,
            }
        )
    content = message.get("content", "")
    step = max(1, -(-len(content) // pieces))
    for i in range(0, len(content), step):
        lines.append(
            {
                **base,
                "message": {"role": "assistant", "content": content[i : i + step]},
                "done": False,
            }
        )
    if chat.get("done", True):
        final = {k: v for k, v in chat.items() if k != "message"}
        final["message"] = {"role": "assistant", "content": ""}
        lines.append(final)
    body = "".join(json.dumps(line) + "\n" for line in lines)
    return httpx.Response(200, text=body, headers={"content-type": "application/x-ndjson"})


class Server:
    """A fake Ollama server: answers the setup endpoints, and `/api/chat` with `chat`."""

    def __init__(self, chat: Handler | list[dict[str, Any]] | None = None) -> None:
        self.chats: list[dict[str, Any]] = []
        self.paths: list[str] = []
        #: The URLs the CLI built clients for (`local_server`).
        self.urls: list[str] = []
        if chat is None:
            chat = [_chat()]
        self._chat = chat

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.paths.append(path)
        body = json.loads(request.content) if request.content else None
        if path == "/api/version":
            return httpx.Response(200, json={"version": "0.24.0"})
        if path == "/api/tags":
            return httpx.Response(200, json=TAGS)
        if path == "/api/show":
            assert body is not None
            name = body["model"] if ":" in body["model"] else f"{body['model']}:latest"
            if name not in SHOW:
                return httpx.Response(404, json={"error": f"model '{name}' not found"})
            return httpx.Response(200, json=SHOW[name])
        assert path == "/api/chat", path
        assert body is not None
        self.chats.append(body)
        if callable(self._chat):
            return self._chat(body)
        chat = self._chat[min(len(self.chats), len(self._chat)) - 1]
        if body.get("stream"):
            return _ndjson(chat)
        return httpx.Response(200, json=chat)

    def client(self) -> OllamaClient:
        return OllamaClient("http://ollama.test", transport=httpx.MockTransport(self.handle))


def _model(
    server: Server,
    model_id: str = THINKER,
    *,
    reasoning: Level = "off",
    num_ctx: int = 4096,
    num_gpu: int | None = None,
) -> OllamaModel:
    return OllamaModel.connect(
        model_id, client=server.client(), reasoning=reasoning, num_ctx=num_ctx, num_gpu=num_gpu
    )


# --- connect: what the manifest records, and what the model can serve ----------------------


def test_connect_records_what_reproduces_a_local_run() -> None:
    server = Server()
    model = _model(server, reasoning="high", num_ctx=32768)
    info = model.info
    assert model.id == THINKER
    assert (info.url, info.server_version, info.model) == ("http://ollama.test", "0.24.0", THINKER)
    assert info.digest == DIGESTS[THINKER]
    assert (info.family, info.parameter_size, info.quantization_level) == (
        "gemma4",
        "8.0B",
        "Q4_K_M",
    )
    assert (info.context_length, info.think, info.num_ctx) == (131072, True, 32768)
    assert "thinking" in info.capabilities
    assert info.parameters == GEMMA_PARAMETERS and info.num_gpu is None
    assert model.backend.name == "ollama" and model.backend.seeded
    assert model.backend.ollama == info
    assert server.chats == []  # connecting asks, it never generates


def test_the_modelfile_parameters_are_recorded_as_returned_or_none() -> None:
    assert _model(Server(), PLAIN).info.parameters == APERTUS_PARAMETERS
    original = SHOW[PLAIN]
    SHOW[PLAIN] = {k: v for k, v in original.items() if k != "parameters"}
    try:
        assert _model(Server(), PLAIN).info.parameters is None
    finally:
        SHOW[PLAIN] = original


def test_a_level_is_refused_for_a_model_without_the_thinking_capability() -> None:
    for level in ("low", "medium", "high"):
        with pytest.raises(
            OllamaSetupError,
            match=r"apertus-8b:latest has no thinking .*run it with --reasoning off",
        ) as info:
            _model(Server(), PLAIN, reasoning=level)
        assert info.value.option == "--reasoning"


def test_a_model_without_thinking_takes_off_and_gets_no_think_field() -> None:
    server = Server()
    model = _model(server, PLAIN, reasoning="off")
    assert model.info.think is None and model.info.think_levels is None
    assert model.backend.reasoning_sent is None
    model.complete("p", params=PARAMS, seed=1)
    assert "think" not in server.chats[0]


def test_off_is_sent_explicitly_to_a_thinking_model() -> None:
    server = Server()
    model = _model(server, reasoning="off")
    model.complete("p", params=PARAMS, seed=1)
    assert server.chats[0]["think"] is False and model.backend.reasoning_sent == "think=false"


def test_high_is_think_true_on_a_thinking_model_without_levels() -> None:
    server = Server()
    model = _model(server, reasoning="high")
    model.complete("p", params=PARAMS, seed=1)
    assert server.chats[0]["think"] is True and model.info.think_levels is None
    assert model.backend.reasoning_sent == "think=true"


@pytest.mark.parametrize("level", ["low", "medium"])
def test_a_thinking_model_without_levels_refuses_the_middle_levels(level: Level) -> None:
    with pytest.raises(OllamaSetupError, match=r"takes off, high") as info:
        _model(Server(), reasoning=level)
    assert info.value.option == "--reasoning"


@pytest.mark.parametrize(
    ("level", "sent"),
    [("off", False), ("low", "low"), ("medium", "medium"), ("high", "high")],
)
def test_a_model_with_levels_gets_the_level_name(level: Level, sent: bool | str) -> None:
    server = Server()
    model = _model(server, LEVELLED, reasoning=level)
    model.complete("p", params=PARAMS, seed=1)
    assert server.chats[0]["think"] == sent and model.info.think == sent
    assert model.info.think_levels == ["low", "medium", "high"]
    assert model.backend.reasoning_sent == f"think={json.dumps(sent)}"


def test_the_servers_reported_levels_decide_regardless_of_family() -> None:
    original = SHOW[THINKER]
    SHOW[THINKER] = {**original, "thinking": {"values": ["low", "high", True]}}
    try:
        server = Server()
        model = _model(server, reasoning="low")
        assert (model.info.think, model.info.think_levels) == ("low", ["low", "high"])
        with pytest.raises(OllamaSetupError, match=r"takes off, low, high"):
            _model(server, reasoning="medium")
    finally:
        SHOW[THINKER] = original


def test_num_ctx_beyond_the_models_context_length_is_refused() -> None:
    with pytest.raises(OllamaSetupError, match="context length") as info:
        _model(Server(), PLAIN, num_ctx=65537)
    assert info.value.option == "--num-ctx"
    assert _model(Server(), PLAIN, num_ctx=65536).info.num_ctx == 65536


def test_an_untagged_name_is_the_latest_tag() -> None:
    assert _model(Server(), "apertus-8b").id == PLAIN


def test_an_unknown_model_is_a_model_call_error() -> None:
    with pytest.raises(ModelCallError, match="HTTP 404 .*not found"):
        _model(Server(), "no-such-model:latest")


# --- request shape (ruling R57) --------------------------------------------------------------


def test_request_shape_sets_only_seed_num_predict_and_num_ctx() -> None:
    server = Server()
    _model(server, num_ctx=8192).complete("Say hi", params=SamplingParams(max_tokens=123), seed=7)
    (body,) = server.chats
    assert body["model"] == THINKER
    assert body["stream"] is True
    assert body["messages"] == [{"role": "user", "content": "Say hi"}]
    # The model's own sampling defaults: no temperature, top_p, top_k or anything else.
    assert body["options"] == {"seed": 7, "num_predict": 123, "num_ctx": 8192}
    assert set(body) == {"model", "messages", "stream", "options", "think"}


def test_num_gpu_is_sent_only_when_set() -> None:
    server = Server()
    model = _model(server, PLAIN, num_gpu=99)
    assert model.info.num_gpu == 99
    model.complete("p", params=SamplingParams(max_tokens=123), seed=7)
    _model(server, PLAIN).complete("p", params=SamplingParams(max_tokens=123), seed=7)
    with_gpu, without = (body["options"] for body in server.chats)
    assert with_gpu == {"seed": 7, "num_predict": 123, "num_ctx": 4096, "num_gpu": 99}
    assert without == {"seed": 7, "num_predict": 123, "num_ctx": 4096}


def test_without_a_seed_none_is_sent() -> None:
    server = Server()
    _model(server).complete("p", params=PARAMS)
    assert "seed" not in server.chats[0]["options"]


def test_an_effort_is_a_bench_bug() -> None:
    server = Server()
    with pytest.raises(ValueError, match="effort"):
        _model(server).complete("p", params=SamplingParams(effort="high"))
    assert server.chats == []


# --- conversations (repair) ------------------------------------------------------------------


def test_a_repair_chain_replays_each_answers_content_and_never_its_thinking() -> None:
    server = Server([_chat("draft one", thinking="t1"), _chat("draft two", thinking="t2"), _chat()])
    model = _model(server, reasoning="high")
    turn1 = model.converse((), "write", params=PARAMS, seed=5)
    turn2 = model.converse([turn1], "fix it", params=PARAMS, seed=5)
    model.converse([turn1, turn2], "again", params=PARAMS, seed=5)
    assert server.chats[2]["messages"] == [
        {"role": "user", "content": "write"},
        {"role": "assistant", "content": "draft one"},
        {"role": "user", "content": "fix it"},
        {"role": "assistant", "content": "draft two"},
        {"role": "user", "content": "again"},
    ]
    sent = [body["messages"] for body in server.chats]
    for earlier, later in zip(sent, sent[1:], strict=False):
        assert later[: len(earlier)] == earlier  # append-only
    assert all(body["options"]["seed"] == 5 and body["think"] is True for body in server.chats)


def test_a_turns_conversation_carries_its_four_turn_history() -> None:
    """Spec D11 §5 through the run loop: each turn goes after every earlier prompt and answer's
    content, its thinking never (ruling R58), every call with the instance's seed; the control
    is a conversation of its own."""
    rows = turns_rows("en")[0]
    plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted", suite="turns")
    conversation, control = plan
    tasks = [*(turn_instance(conversation, t) for t in range(1, 5)), control]
    answers = [f"```\n{turns_witness(task)}\n```" for task in tasks]
    server = Server([_chat(answer, thinking=f"t{i}") for i, answer in enumerate(answers)])
    model = _model(server, reasoning="high", num_ctx=32768)
    result = run(rows, model, PARAMS, lang="en", seed=1, n=1, origin="minted", limit=None,
                 excluded=[], suite="turns")  # fmt: skip
    prompts = [render_prompt(task) for task in tasks]
    sent = [body["messages"] for body in server.chats]
    assert [len(m) for m in sent] == [1, 3, 5, 7, 1]
    expected = []
    for prompt, answer in zip(prompts[:3], answers[:3], strict=True):
        expected += [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ]
    assert sent[3] == [*expected, {"role": "user", "content": prompts[3]}]
    assert sent[4] == [{"role": "user", "content": prompts[4]}]
    assert {body["options"]["seed"] for body in server.chats} == {conversation.seed}
    assert result.aggregates.turns is not None
    assert result.aggregates.turns.conversations.pass_at_1 == 1.0


def test_an_empty_turn_goes_back_as_the_placeholder() -> None:
    """Ruling R125: an empty answer mid-conversation is sent back as the fixed placeholder and
    the conversation runs on; the record keeps the empty answer and marks the turn."""
    rows = turns_rows("en")[0]
    plan = plan_instances(rows, lang="en", seed=1, n=1, origin="minted", suite="turns")
    conversation, control = plan
    tasks = [*(turn_instance(conversation, t) for t in range(1, 5)), control]
    answers = [f"```\n{turns_witness(task)}\n```" for task in tasks]
    answers[0] = "  "
    server = Server([_chat(answer) for answer in answers])
    result = run(rows, _model(server), PARAMS, lang="en", seed=1, n=1, origin="minted",
                 limit=None, excluded=[], suite="turns")  # fmt: skip
    sent = [body["messages"] for body in server.chats]
    assert [len(m) for m in sent] == [1, 3, 5, 7, 1]
    placeholder = {"role": "assistant", "content": TURN_PLACEHOLDER["en"]}
    assert sent[1][1] == placeholder and sent[3][1] == placeholder
    assert sent[3][3] == {"role": "assistant", "content": answers[1]}
    talk = result.records[0]
    assert talk.placeholder_turns == [1]
    assert talk.completion is not None and talk.completion.text == "  "


def test_a_turn_from_another_model_cannot_be_replayed() -> None:
    foreign = FakeModel({"p": "x"}).converse((), "p", params=PARAMS)
    server = Server()
    with pytest.raises(ValueError, match="replay"):
        _model(server).converse([foreign], "q", params=PARAMS)
    assert server.chats == []


# --- response mapping ------------------------------------------------------------------------


def test_an_answer_records_its_content_tokens_and_model() -> None:
    server = Server([_chat("Hello, world", prompt_eval_count=19, eval_count=16)])
    c = _model(server, reasoning="high").complete("p", params=PARAMS, seed=1)
    assert (c.text, c.stop_reason, c.refusal_category) == ("Hello, world", "end_turn", None)
    assert (c.input_tokens, c.output_tokens, c.model) == (19, 16, THINKER)
    assert c.latency_s >= 0.0


def test_length_is_max_tokens_so_truncated_counts_it() -> None:
    server = Server([_chat("", done_reason="length")])
    c = _model(server).complete("p", params=PARAMS, seed=1)
    assert c.stop_reason == "max_tokens"


def test_omitted_counts_are_zero() -> None:
    body = _chat()
    del body["prompt_eval_count"], body["eval_count"]
    c = _model(Server([body])).complete("p", params=PARAMS, seed=1)
    assert (c.input_tokens, c.output_tokens) == (0, 0)


# --- errors: ModelCallError for HTTP, transport and malformed bodies; the rest propagates ----


def _failing(response: httpx.Response) -> Server:
    return Server(lambda body: response)


@pytest.mark.parametrize(
    ("server", "match"),
    [
        (
            _failing(httpx.Response(500, json={"error": "model runner crashed"})),
            "HTTP 500 .*model runner crashed",
        ),
        (_failing(httpx.Response(502, text="<html>bad gateway</html>")), "HTTP 502 .*bad gateway"),
        (_failing(httpx.Response(200, text="{not json")), "malformed body"),
        (_failing(httpx.Response(200, json=[1, 2])), "not a JSON object"),
        (_failing(httpx.Response(200, json={"model": THINKER, "done": True})), "not finished"),
        (_failing(httpx.Response(200, json=_chat(eval_count="16"))), "malformed"),
        (_failing(httpx.Response(200, json=_chat(done=False))), "not finished"),
        (_failing(httpx.Response(200, json=_chat(done_reason="unload"))), "not finished"),
    ],
)
def test_a_failed_or_malformed_answer_is_a_model_call_error(server: Server, match: str) -> None:
    with pytest.raises(ModelCallError, match=match):
        _model(server).complete("p", params=PARAMS, seed=1)


def test_a_chat_is_streamed_and_assembled() -> None:
    server = Server([_chat("```\nhello world\n```", eval_count=16)])
    completion = _model(server).complete("p", params=PARAMS, seed=1)
    assert server.chats[-1]["stream"] is True
    assert completion.text == "```\nhello world\n```"
    assert completion.stop_reason == "end_turn" and completion.output_tokens == 16


def test_a_stream_without_its_final_chunk_is_a_model_call_error() -> None:
    server = Server([_chat(done=False)])
    with pytest.raises(ModelCallError, match="not finished"):
        _model(server).complete("p", params=PARAMS, seed=1)


def test_an_error_line_in_the_stream_is_a_model_call_error() -> None:
    def broken(body: dict[str, Any]) -> httpx.Response:
        text = (
            json.dumps(
                {"model": THINKER, "message": {"role": "assistant", "content": "a"}, "done": False}
            )
            + "\n"
            + json.dumps({"error": "runner died"})
            + "\n"
        )
        return httpx.Response(200, text=text)

    with pytest.raises(ModelCallError, match="runner died"):
        _model(Server(broken)).complete("p", params=PARAMS, seed=1)


def test_a_malformed_stream_line_is_a_model_call_error() -> None:
    def broken(body: dict[str, Any]) -> httpx.Response:
        return httpx.Response(200, text="{not json\n")

    with pytest.raises(ModelCallError, match="malformed"):
        _model(Server(broken)).complete("p", params=PARAMS, seed=1)


@pytest.mark.parametrize(
    "message", [{"role": "assistant", "content": None}, "oops", ["x"], {"content": 5}]
)
def test_a_stream_chunk_with_a_malformed_message_is_a_model_call_error(message: object) -> None:
    def broken(body: dict[str, Any]) -> httpx.Response:
        lines = [
            {"model": THINKER, "message": message, "done": False},
            {"model": THINKER, "done": True, "done_reason": "stop"},
        ]
        return httpx.Response(200, text="".join(json.dumps(line) + "\n" for line in lines))

    with pytest.raises(ModelCallError, match="malformed body from Ollama /api/chat"):
        _model(Server(broken)).complete("p", params=PARAMS, seed=1)


class _StallingStream(httpx.SyncByteStream):
    """One chunk, then the read timeout that a stalled server would end in."""

    def __iter__(self) -> Iterator[bytes]:
        yield b'{"message": {"role": "assistant", "content": "a"}, "done": false}\n'
        raise httpx.ReadTimeout("stalled")


def test_a_stalled_stream_is_a_model_call_error() -> None:  # R162
    def stall(body: dict[str, Any]) -> httpx.Response:
        return httpx.Response(200, stream=_StallingStream())

    with pytest.raises(ModelCallError, match="ReadTimeout"):
        _model(Server(stall)).complete("p", params=PARAMS, seed=1)


def test_the_stream_waits_at_most_600_seconds_between_chunks() -> None:
    assert OLLAMA_TIMEOUT.read == 600.0


def test_a_transport_error_is_a_model_call_error() -> None:
    def refuse(body: dict[str, Any]) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with pytest.raises(ModelCallError, match="ConnectError") as info:
        _model(Server(refuse)).complete("p", params=PARAMS, seed=1)
    assert isinstance(info.value.__cause__, httpx.ConnectError)


def test_an_answer_that_filled_the_context_is_a_model_call_error() -> None:
    server = Server([_chat(prompt_eval_count=96, eval_count=4000)])
    with pytest.raises(ModelCallError, match="context full"):
        _model(server, num_ctx=4096).complete("p", params=PARAMS, seed=1)


def test_any_other_exception_propagates() -> None:
    def broken(body: dict[str, Any]) -> httpx.Response:
        raise RuntimeError("a bug")

    with pytest.raises(RuntimeError, match="a bug"):
        _model(Server(broken)).complete("p", params=PARAMS, seed=1)


def test_the_network_guard_covers_ollama() -> None:
    with pytest.raises(pytest.fail.Exception, match="network"):
        OllamaClient("http://127.0.0.1:9").get("/api/version")


# --- the run loop: seeds and manifest --------------------------------------------------------


def test_call_seed_is_the_instances_seed_or_a_stand_in_from_what_defines_it() -> None:
    minted = mint("lipogram", "en", 12345)
    assert call_seed(minted) == 12345
    fixtures = [i for row in mintable_pool("en")[0] for i in from_fixture(row.procedure_id, "en")]
    first = fixtures[0]
    params = json.dumps(first.params, sort_keys=True)
    expected = random.Random(f"fixture:{first.procedure_id}:en:{params}").getrandbits(63)
    assert first.seed is None and call_seed(first) == expected
    # The seed is a function of (procedure, params), so fixtures that share both (more golden
    # cases per row since denckring 0.5.0/0.6.0) share a seed; distinct ones never do.
    distinct = {(i.procedure_id, json.dumps(i.params, sort_keys=True)) for i in fixtures}
    assert len({call_seed(i) for i in fixtures}) == len(distinct)


def _answer_every_prompt(body: dict[str, Any]) -> httpx.Response:
    return httpx.Response(200, json=_chat("A plain little text."))


@pytest.mark.parametrize("origin", ["minted", "fixture"])
def test_a_local_run_seeds_every_call_and_records_the_backend(origin: str) -> None:
    rows, excluded = mintable_pool("en")
    server = Server(_answer_every_prompt)
    model = _model(server, reasoning="high")
    result = run(
        rows,
        model,
        PARAMS,
        lang="en",
        seed=3,
        n=1,
        origin="minted" if origin == "minted" else "fixture",
        limit=3,
        excluded=excluded,
        repair_rounds=1,
    )
    manifest = result.manifest
    assert manifest.backend == model.backend and manifest.backend.ollama == model.info
    assert manifest.call_seed_rule == CALL_SEED_RULE
    assert manifest.sampling.effort is None
    # One seed per instance, on every call of its chain, repairs included.
    by_prompt = {render_prompt(r.instance): call_seed(r.instance) for r in result.records}
    first_calls = [b for b in server.chats if len(b["messages"]) == 1]
    assert len(first_calls) == len(result.records) == 3
    for body in first_calls:
        assert body["options"]["seed"] == by_prompt[body["messages"][0]["content"]]
    for body in server.chats:
        assert body["options"]["seed"] == by_prompt[body["messages"][0]["content"]]
    assert any(len(b["messages"]) == 3 for b in server.chats)  # a repair was sent
    if origin == "minted":
        assert all(r.instance.seed == by_prompt[r.prompt] for r in result.records)


def test_an_ollama_error_is_recorded_against_its_instance() -> None:
    rows, excluded = mintable_pool("en")
    server = Server(lambda body: httpx.Response(500, json={"error": "out of memory"}))
    result = run(
        rows,
        _model(server),
        PARAMS,
        lang="en",
        seed=1,
        n=1,
        origin="minted",
        limit=2,
        excluded=excluded,
    )
    assert [r.error is not None and "out of memory" in r.error for r in result.records] == [
        True,
        True,
    ]
    assert result.aggregates.error == 2


def test_an_unseeded_backend_records_no_seed_rule() -> None:
    rows, excluded = mintable_pool("en")
    result = run(
        rows,
        FakeModel(lambda p: "x"),
        PARAMS,
        lang="en",
        seed=1,
        n=1,
        origin="minted",
        limit=1,
        excluded=excluded,
    )
    assert result.manifest.backend is not None and result.manifest.backend.name == "fake"
    assert result.manifest.call_seed_rule is None


# --- the CLI ---------------------------------------------------------------------------------

_PATH_INSTALL = UpstreamSource(
    direct_url={"url": "file:///somewhere/denckring", "dir_info": {"editable": True}},
    git_head="0" * 40,
    dirty=False,
)


@pytest.fixture
def local_server(monkeypatch: pytest.MonkeyPatch) -> Server:
    """The CLI's Ollama client talks to a fake server; denckring is a path install."""
    server = Server(_answer_every_prompt)

    def client(url: str) -> OllamaClient:
        server.urls.append(url)
        return OllamaClient(url, transport=httpx.MockTransport(server.handle))

    monkeypatch.setattr(cli_module, "OllamaClient", client)
    monkeypatch.setattr(cli_module, "upstream_source", lambda: _PATH_INSTALL)
    monkeypatch.setattr(run_module, "upstream_source", lambda: _PATH_INSTALL)
    return server


def test_a_local_run_needs_no_upstream_flag_and_says_local_calls(
    local_server: Server, tmp_path: Path
) -> None:
    out = tmp_path / "run.json"
    args = ["run", "--backend", "ollama", "--model", THINKER, "--reasoning", "high", "--seed", "1"]
    result = CliRunner().invoke(app, [*args, "--limit", "2", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "(2 local calls)" in result.output and "API" not in result.output
    assert "Ollama 0.24.0" in result.output and "think=true" in result.output
    manifest = RunResult.load(out).manifest
    assert manifest.backend is not None and manifest.backend.ollama is not None
    info = manifest.backend.ollama
    assert (info.digest, info.think, info.num_ctx) == (DIGESTS[THINKER], True, DEFAULT_NUM_CTX)
    assert manifest.sampling.effort is None and manifest.call_seed_rule == CALL_SEED_RULE
    assert manifest.upstream_source == _PATH_INSTALL
    assert local_server.urls == ["http://localhost:11434"]
    assert all(b["options"]["num_predict"] == 32000 for b in local_server.chats)
    assert info.num_gpu is None and info.parameters == GEMMA_PARAMETERS
    assert all("num_gpu" not in b["options"] for b in local_server.chats)


def test_a_local_run_with_num_gpu_sends_and_records_it(
    local_server: Server, tmp_path: Path
) -> None:
    out = tmp_path / "run.json"
    args = ["run", "--backend", "ollama", "--model", PLAIN, "--reasoning", "off", "--num-gpu", "99"]
    args += ["--seed", "1"]
    result = CliRunner().invoke(app, [*args, "--limit", "2", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "num_gpu 99" in result.output
    manifest = RunResult.load(out).manifest
    assert manifest.backend is not None and manifest.backend.ollama is not None
    assert manifest.backend.ollama.num_gpu == 99
    assert manifest.backend.ollama.parameters == APERTUS_PARAMETERS
    assert len(local_server.chats) == 2
    assert all(b["options"]["num_gpu"] == 99 for b in local_server.chats)


def test_the_cli_refuses_a_level_for_a_model_without_thinking(
    local_server: Server, tmp_path: Path
) -> None:
    out = tmp_path / "run.json"
    args = ["run", "--backend", "ollama", "--model", PLAIN, "--reasoning", "low", "--seed", "1"]
    result = CliRunner().invoke(app, [*args, "--out", str(out)])
    assert result.exit_code == 2, result.output
    said = " ".join(result.output.replace("│", " ").split())  # the error box wraps lines
    assert "--reasoning" in said and "has no thinking" in said
    assert local_server.chats == [] and not out.exists()


def test_a_local_run_records_its_level(local_server: Server, tmp_path: Path) -> None:
    out = tmp_path / "run.json"
    args = ["run", "--backend", "ollama", "--model", LEVELLED, "--reasoning", "medium"]
    result = CliRunner().invoke(app, [*args, "--seed", "1", "--limit", "1", "--out", str(out)])
    assert result.exit_code == 0, result.output
    manifest = RunResult.load(out).manifest
    assert manifest.sampling.reasoning == "medium" and manifest.sampling.effort is None
    assert manifest.backend is not None and manifest.backend.reasoning_sent == 'think="medium"'
    assert local_server.chats[0]["think"] == "medium" and 'think="medium"' in result.output


def test_the_cli_reports_an_unreachable_server_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(
        cli_module,
        "OllamaClient",
        lambda url: OllamaClient(url, transport=httpx.MockTransport(refuse)),
    )
    out = tmp_path / "run.json"
    args = ["run", "--backend", "ollama", "--model", PLAIN, "--seed", "1", "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2
    assert "cannot use" in result.output and "ConnectError" in result.output
    assert not out.exists()


@pytest.mark.parametrize(
    ("args", "hint"),
    [
        (["--backend", "ollama"], "--model"),
        (["--backend", "ollama", "--model", PLAIN, "--num-ctx", "16000"], "--num-ctx"),
        (["--backend", "ollama", "--fake"], "--backend"),
        (["--backend", "openai"], "--backend"),
        (["--num-ctx", "8192"], "--num-ctx"),
        (["--num-gpu", "99"], "--num-gpu"),
        (["--backend", "anthropic", "--num-gpu", "0"], "--num-gpu"),
        (["--ollama-url", "http://x"], "--ollama-url"),
    ],
)
def test_backend_options_that_do_not_fit_are_usage_errors(
    local_server: Server, args: list[str], hint: str, tmp_path: Path
) -> None:
    out = tmp_path / "run.json"
    result = CliRunner().invoke(app, ["run", "--seed", "1", *args, "--out", str(out)])
    assert result.exit_code == 2, result.output
    assert hint in result.output
    assert local_server.chats == [] and not out.exists()


def test_a_turn_is_opaque_outside_its_model() -> None:
    # The replay is Ollama's own type, so an Anthropic-style list is refused too.
    turn = Turn(prompt="p", completion=FakeModel({"p": "x"}).complete("p", params=PARAMS))
    with pytest.raises(ValueError, match="replay"):
        _model(Server()).converse(
            [Turn(turn.prompt, turn.completion, replay=[])], "q", params=PARAMS
        )


def test_reasoning_defaults_to_high() -> None:
    server = Server()
    model = OllamaModel.connect(THINKER, client=server.client(), num_ctx=4096)
    assert model.info.think is True
    with pytest.raises(OllamaSetupError, match="has no thinking"):
        OllamaModel.connect(PLAIN, client=server.client(), num_ctx=4096)
