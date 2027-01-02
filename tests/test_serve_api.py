"""The HTTP layer (trnrt/serve/api.py) over a scripted stand-in for the engine, so it runs anywhere in seconds.

The stand-in implements exactly the engine API the server uses (add_request, has_work, step, abort, flush_cache,
dead_ranks, close_failed, close, tokenizer, cfg.tp, cfg.max_model_len, cfg.page_size, cfg.model_path, mcfg.vocab_size,
scheduler, pool, radix) with real Request objects, and generates a fixed GLM-format output one token per step. Its tokenizer is a word-level one whose words are
GLM's tags and a few phrases, decoded by plain concatenation, and whose chat template opens `<think>` in the prompt
unless enable_thinking is false. That switch is the stand-in's: GLM-5.3-Flash's own template has no enable_thinking and
always opens `<think>` (tests/test_glm53_template.py runs the server on it). The real engine behind the same server:
tests/test_api*.py.
"""

from __future__ import annotations

import json
import os
import time
import types

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")  # fastapi.testclient

from trnrt.engine.request import Request, Status, unsupported

WORDS = [
    "<unk>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
    "The user wants weather.",
    "Let me check.",
    "get_weather",
    "city",
    "Paris",
    "Hello",
    " there",
    " again",
    "!",
]
ID = {w: i for i, w in enumerate(WORDS)}
TEMPLATE = (
    "{% for m in messages %}{{ m['content'] }} {% endfor %}"
    "{% if enable_thinking is defined and not enable_thinking %}</think>{% else %}<think>{% endif %}"
)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }
]
# Thinking on: the prompt opened the reasoning block, so the output starts inside it.
TOOL_TURN = [
    ID[w]
    for w in (
        "The user wants weather.",
        "</think>",
        "Let me check.",
        "<tool_call>",
        "get_weather",
        "<arg_key>",
        "city",
        "</arg_key>",
        "<arg_value>",
        "Paris",
        "</arg_value>",
        "</tool_call>",
    )
]
PLAIN = [ID[w] for w in ("Hello", " there", " again", "!")]


def _tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    tk = Tokenizer(models.WordLevel(ID, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tk.decoder = decoders.Fuse()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, clean_up_tokenization_spaces=False)
    tok.chat_template = TEMPLATE
    return tok


class ScriptedEngine:
    """Every request generates `script` (finish "stop"), cut at its max_new_tokens (finish "length")."""

    def __init__(self, script: list[int]):
        self.tokenizer = _tokenizer()
        self.cfg = types.SimpleNamespace(tp=1, max_model_len=64, page_size=4, model_path="org/glm-test")
        self.mcfg = types.SimpleNamespace(vocab_size=len(self.tokenizer))
        self.scheduler = types.SimpleNamespace(running=[], waiting=[], num_preemptions=0)
        self.pool = types.SimpleNamespace(num_usable=100, num_free=90)
        self.radix = types.SimpleNamespace(evictable_pages=4)
        self.script = script
        self.dead: list[int] = []
        self.aborted: list[str] = []
        self.added: list[Request] = []
        self.closed = False
        self.step_delay = 0.0
        self.flushes: list[int] = []  # at each flush_cache: the requests the engine held (LLMEngine.flush_cache)

    def add_request(self, prompt_ids, params, rid=None, session_id=None):
        why = unsupported(params)  # the engine's own refusal (LLMEngine.add_request)
        if why:
            raise ValueError(f"{why} is not supported; send the request without it")
        if len(prompt_ids) >= self.cfg.max_model_len:
            raise ValueError(f"prompt of {len(prompt_ids)} tokens does not fit max_model_len=64")
        req = Request(rid, list(prompt_ids), params, session_id=session_id)
        req.num_cached_tokens = 2
        self.scheduler.running.append(req)
        self.added.append(req)
        return req

    def has_work(self) -> bool:
        return bool(self.scheduler.running)

    def step(self) -> None:
        time.sleep(self.step_delay)
        for req in list(self.scheduler.running):
            n = len(req.output_ids)
            t = self.script[n]
            req.token_ids.append(t)
            if req.params.logprobs is not None:
                req.logprobs.append((-0.25, [t, 0], [-0.25, -2.0]))
            req.status = Status.RUNNING
            now = time.monotonic()
            if req.first_token_time is None:
                req.first_token_time = now
            if n + 1 == len(self.script) or n + 1 == req.params.max_new_tokens:
                req.status, req.finish_time = Status.FINISHED, now
                req.finish_reason = "stop" if n + 1 == len(self.script) else "length"
                self.scheduler.running.remove(req)

    def abort(self, req) -> None:
        self.aborted.append(req.rid)
        self.scheduler.running.remove(req)
        req.status, req.finish_reason = Status.FINISHED, "abort"

    def flush_cache(self) -> None:
        self.flushes.append(len(self.scheduler.running) + len(self.scheduler.waiting))

    def dead_ranks(self) -> list[int]:
        return list(self.dead)

    def close_failed(self) -> None:
        self.closed = True

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def serve():
    from fastapi.testclient import TestClient

    from trnrt.serve import api

    started = []

    def start(script, tp=1):
        eng = ScriptedEngine(script)
        eng.cfg.tp = tp  # tp > 1 starts the rank watch (EngineLoop._watch_ranks), the only background dead-rank check
        client = TestClient(api.build_app(eng, "glm"))
        client.__enter__()
        started.append((client, eng))
        return client, eng

    yield start
    for client, eng in started:
        client.__exit__(None, None, None)
        for lp in [lp for lp in api._LOOPS if lp.engine is eng]:
            lp.stop()


def _events(client, body) -> list:
    with client.stream("POST", "/v1/chat/completions" if "messages" in body else "/v1/completions", json=body) as r:
        assert r.status_code == 200, r.read()
        lines = [ln for ln in r.iter_lines() if ln.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    return [json.loads(ln[6:]) for ln in lines[:-1]]


def test_chat_returns_reasoning_content_and_a_tool_call(serve):
    client, _ = serve(TOOL_TURN)
    r = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "weather?"}], "tools": TOOLS, "max_tokens": 64},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    (choice,) = body["choices"]
    msg = choice["message"]
    assert msg["reasoning_content"] == "The user wants weather." and msg["content"] == "Let me check."
    (call,) = msg["tool_calls"]
    assert call["function"]["name"] == "get_weather" and json.loads(call["function"]["arguments"]) == {"city": "Paris"}
    assert choice["finish_reason"] == "tool_calls" and body["object"] == "chat.completion" and body["model"] == "glm"
    assert body["usage"] == {
        "prompt_tokens": 2,
        "completion_tokens": len(TOOL_TURN),
        "total_tokens": 2 + len(TOOL_TURN),
        "prompt_tokens_details": {"cached_tokens": 2},
    }


def test_malformed_tools_and_parallel_tool_calls_are_400(serve):
    """A tools entry the template or parser cannot read, and a non-boolean parallel_tool_calls, are refused before
    the engine. The first was a template 500 (or, where the template ignores tools, a silently different prompt);
    the second silently kept parallel calls (AGENTS.md invariant 7)."""
    client, eng = serve(PLAIN)
    body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}
    for tools in (
        "notalist",
        [1],
        [{"type": "function"}],
        [{"type": "function", "function": {}}],
        [{"type": "function", "function": {"name": ""}}],
        [{"type": "function", "function": {"name": "bad name"}}],
        [{"type": "function", "function": {"name": "f", "parameters": "x"}}],
        [{"type": "function", "function": {"name": "f", "parameters": {"properties": ["x"]}}}],
        [{"type": "function", "function": {"name": "f", "description": 1}}],
        [{"type": "function", "function": {"name": "f", "strict": True}}],
        [{"type": "function", "function": {"name": "f", "strict": "true"}}],
        [{"type": "function", "function": {"name": "f", "strict": 1}}],
        [{"type": "function", "function": {"name": "f", "strict": {}}}],
        [{"type": "nope", "function": {"name": "f"}}],
    ):
        r = client.post("/v1/chat/completions", json={**body, "tools": tools})
        assert r.status_code == 400, (tools, r.status_code, r.text)
        assert "tools" in r.json()["detail"], (tools, r.json())
    for value in ("false", 0, 1, {}):
        r = client.post("/v1/chat/completions", json={**body, "parallel_tool_calls": value})
        assert r.status_code == 400, (value, r.status_code, r.text)
        assert "parallel_tool_calls" in r.json()["detail"], (value, r.json())
    r = client.post("/v1/chat/completions", json={**body, "tools": "notalist", "tool_choice": "none"})
    assert r.status_code == 400 and "tools" in r.json()["detail"], r.text  # malformed, whatever tool_choice says
    r = client.post("/v1/chat/completions", json={**body, "messages": {"role": "user", "content": "hi"}})
    assert r.status_code == 400 and "messages must be an array" in r.json()["detail"], r.text  # was a 500
    for messages in ("", 0):  # falsy, but sent: still the wrong type
        r = client.post("/v1/chat/completions", json={**body, "messages": messages})
        assert r.status_code == 400 and "messages must be an array" in r.json()["detail"], (messages, r.text)
    r = client.post(
        "/v1/chat/completions", json={**body, "tools": [{"type": "function", "function": {"name": "f" * 129}}]}
    )
    assert r.status_code == 400 and "1-128" in r.json()["detail"], r.text
    assert eng.added == []  # none reached the engine
    r = client.post("/v1/chat/completions", json={**body, "tools": TOOLS, "tool_choice": "none"})
    assert r.status_code == 200, r.text  # well-formed tools are discarded with tool_choice "none"
    for value in (False, None):  # null is unset, as every other field: parallel calls stay on
        r = client.post("/v1/chat/completions", json={**body, "tools": TOOLS, "parallel_tool_calls": value})
        assert r.status_code == 200, (value, r.text)
    for tools in (  # what OpenAI's schema allows: an empty array, null, no type, no parameters
        [],
        None,
        [{"function": {"name": "f"}}],
        [{"type": "function", "function": {"name": "f", "parameters": None}}],
        [{"type": "function", "function": {"name": "f" * 128}}],  # the Messages API's longest name
    ):
        r = client.post("/v1/chat/completions", json={**body, "tools": tools})
        assert r.status_code == 200, (tools, r.text)
    for neutral_strict in (False, None):
        neutral = [{"type": "function", "function": {"name": "f", "strict": neutral_strict}}]
        r = client.post("/v1/chat/completions", json={**body, "tools": neutral})
        assert r.status_code == 200, (neutral_strict, r.text)  # false and null are neutral, not unsupported


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hello \ud83d"}]}),
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hello"}], "\ude00": 1}),
        ("/v1/completions", {"prompt": "Hello \ud83d"}),
        ("/v1/responses", {"input": "Hello \ud83d"}),
        ("/v1/responses", {"input": "Hello", "metadata": {"k": "\ud83d"}}),  # echoed: failed after the engine ran
        ("/v1/messages", {"messages": [{"role": "user", "content": "Hello \ud83d"}], "max_tokens": 8}),
        ("/v1/messages/count_tokens", {"messages": [{"role": "user", "content": "Hello \ud83d"}]}),
        ("/tokenize", {"prompt": "Hello \ud83d"}),
        ("/generate", {"text": "Hello \ud83d"}),
    ],
)
def test_half_of_an_emoji_is_400_on_every_endpoint(serve, path, body):
    """A lone surrogate, as a client sends that cuts a string inside an emoji, was a 500 from whatever encoded it first
    (the tokenizer or the response). The whole emoji, escaped as a surrogate pair, is served."""
    client, eng = serve(PLAIN)
    headers = {"content-type": "application/json"}
    cut = json.dumps(body)  # ASCII: the surrogate goes out as its \\u escape
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8", "surrogatepass")  # and here as its own bytes
    for content in (cut, cut.replace("\\ud", "\\uD"), raw):
        r = client.post(path, content=content, headers=headers)
        assert r.status_code == 400 and "lone surrogate" in r.text, (content, r.status_code, r.text)
    assert eng.added == []  # none reached the engine
    if "\\ud83d" in cut:
        r = client.post(path, content=cut.replace("\\ud83d", "\\ud83d\\ude00"), headers=headers)
        assert r.status_code == 200, r.text


def test_streamed_chat_gives_the_same_message_and_a_usage_chunk_when_asked(serve):
    client, _ = serve(TOOL_TURN)
    body = {
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": TOOLS,
        "max_tokens": 64,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    events = _events(client, body)
    usage = events.pop()
    assert usage["choices"] == [] and usage["usage"]["completion_tokens"] == len(TOOL_TURN)
    deltas = [e["choices"][0]["delta"] for e in events]
    assert "".join(d.get("reasoning_content", "") for d in deltas) == "The user wants weather."
    assert "".join(d.get("content", "") for d in deltas) == "Let me check."
    calls = [c for d in deltas for c in d.get("tool_calls", ())]
    assert calls[0]["function"]["name"] == "get_weather" and calls[0]["id"].startswith("call_")
    assert json.loads("".join(c["function"]["arguments"] for c in calls)) == {"city": "Paris"}
    assert events[-1]["choices"][0]["finish_reason"] == "tool_calls"
    assert all(e["object"] == "chat.completion.chunk" and "usage" not in e for e in events)
    body.pop("stream_options")
    assert all("usage" not in e for e in _events(client, body))


def test_thinking_off_is_plain_content(serve):
    client, _ = serve(PLAIN)
    r = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"enable_thinking": False}},
    )
    msg = r.json()["choices"][0]["message"]
    assert msg == {"role": "assistant", "content": "Hello there again!"}
    assert r.json()["choices"][0]["finish_reason"] == "stop"


def test_completion_logprobs_length_and_stop_string(serve):
    client, _ = serve(PLAIN)
    r = client.post("/v1/completions", json={"prompt": [3, 4, 5], "max_tokens": 3, "logprobs": 1})
    choice = r.json()["choices"][0]
    assert choice["text"] == "Hello there again" and choice["finish_reason"] == "length"
    lp = choice["logprobs"]
    assert lp["tokens"] == ["Hello", " there", " again"] and lp["token_logprobs"] == [-0.25] * 3
    assert lp["top_logprobs"][0] == {"Hello": -0.25, "<unk>": -2.0}
    r = client.post("/v1/completions", json={"prompt": "Hello", "stop": " again"})
    assert r.json()["choices"][0]["text"] == "Hello there"
    events = _events(client, {"prompt": [3], "stop": [" again"], "stream": True})
    assert "".join(e["choices"][0]["text"] for e in events) == "Hello there"  # never a partial stop string


def test_refused_requests_are_4xx_not_a_stream(serve):
    client, _ = serve(PLAIN)
    long = {"prompt": list(range(1, 17)) * 5, "stream": True}
    assert client.post("/v1/completions", json=long).status_code == 400  # the engine's ValueError
    assert client.post("/v1/completions", json={"prompt": []}).status_code == 400
    assert client.post("/v1/completions", json={"prompt": [1], "session_id": 7}).status_code == 400
    assert client.post("/v1/completions", json={"prompt": [1], "logprobs": 21}).status_code == 400
    bad_choice = {
        "messages": [{"role": "user", "content": "x"}],
        "tools": TOOLS,
        "tool_choice": {"type": "function", "function": {"name": "nope"}},
    }
    assert client.post("/v1/chat/completions", json=bad_choice).status_code == 400
    assert client.post("/v1/chat/completions", json={"messages": []}).status_code == 400
    # What no served graph computes is refused, not ignored; a plain-text response_format is no request at all.
    msg = {"messages": [{"role": "user", "content": "x"}]}
    for extra in (
        {"response_format": {"type": "json_object"}},
        {"guided_json": {"type": "object"}},
        {"prompt_logprobs": 1},
    ):
        r = client.post("/v1/chat/completions", json={**msg, **extra})
        assert r.status_code == 400 and "not supported" in r.text, (extra, r.text)
    assert client.post("/v1/chat/completions", json={**msg, "response_format": {"type": "text"}}).status_code == 200


# What an OpenAI SDK or an agent harness sends by default: every field at its neutral value.
SDK_CHAT = {
    "model": "glm",
    "temperature": 0.7,
    "top_p": 1,
    "n": 1,
    "presence_penalty": 0,
    "frequency_penalty": 0,
    "logprobs": False,
    "top_logprobs": None,
    "logit_bias": None,
    "stop": None,
    "seed": None,
    "user": "u-1",
    "max_completion_tokens": 64,
    "response_format": {"type": "text"},
    "tool_choice": "auto",
    "parallel_tool_calls": True,
    "metadata": {},
    "store": False,
    "service_tier": "auto",
    "prompt_logprobs": None,
    "thinking_token_budget": None,
    "repetition_penalty": 1.0,
    "top_k": -1,
    "min_p": 0,
}
SDK_COMPLETION = {
    "model": "glm",
    "prompt": "Hello",
    "max_tokens": 8,
    "n": 1,
    "best_of": 1,
    "echo": False,
    "suffix": None,
    "logprobs": None,
    "logit_bias": {},
    "presence_penalty": 0,
    "frequency_penalty": 0,
    "stop": None,
    "temperature": 1,
    "top_p": 1,
    "user": "u-1",
}


def test_an_sdk_request_with_every_neutral_field_is_served(serve):
    """Neutral values are accepted, so ordinary clients work; the same fields at a value that would change the output
    are refused. GLM's thinking switch works both ways; only a thinking budget is refused."""
    client, _ = serve(PLAIN)
    msgs = {"messages": [{"role": "user", "content": "hi"}], "tools": TOOLS}
    for thinking in (True, False):
        body = {**SDK_CHAT, **msgs, "chat_template_kwargs": {"enable_thinking": thinking}}
        r = client.post("/v1/chat/completions", json=body)
        assert r.status_code == 200, (thinking, r.text)
        msg = r.json()["choices"][0]["message"]
        assert (msg.get("reasoning_content"), msg.get("content")) == (
            ("Hello there again!", None) if thinking else (None, "Hello there again!")
        ), msg
        events = _events(client, {**body, "stream": True, "stream_options": {"include_usage": True}})
        assert events[-1]["usage"]["completion_tokens"] == len(PLAIN)
    r = client.post("/v1/completions", json=SDK_COMPLETION)
    assert r.status_code == 200 and r.json()["choices"][0]["text"] == "Hello there again!", r.text
    for field, value in (
        ("presence_penalty", 0.5),
        ("frequency_penalty", -0.2),
        ("repetition_penalty", 1.1),
        ("thinking_token_budget", 128),
        ("logit_bias", {"13": 5}),
        ("response_format", {"type": "json_object"}),
        ("prompt_logprobs", 0),
    ):
        r = client.post("/v1/chat/completions", json={**SDK_CHAT, **msgs, field: value})
        assert r.status_code == 400 and "not supported" in r.text, (field, r.text)
    for field, value in (("echo", True), ("best_of", 2), ("suffix", "!")):
        r = client.post("/v1/completions", json={**SDK_COMPLETION, field: value})
        assert r.status_code == 400 and "not supported" in r.text, (field, r.text)


def test_health_stats_models_and_metrics(serve):
    client, _ = serve(PLAIN)
    assert client.get("/health").json() == {"status": "ok"}
    gauges = client.get("/v1/stats").json()["gauges"]
    assert (gauges["kv_pages_used"], gauges["kv_pages_total"]) == (6, 100) and "spec" not in gauges  # the router's
    assert client.get("/v1/models").json()["data"][0]["id"] == "glm"
    client.post("/v1/completions", json={"prompt": [1, 2]})
    m = client.get("/metrics").text
    assert "trnrt:kv_cache_usage_perc 0.060000" in m and "trnrt:generation_tokens_total 4" in m
    assert 'trnrt:request_success_total{finished_reason="stop"} 1' in m
    assert "trnrt:time_to_first_token_seconds_count 1" in m


def test_a_dead_rank_turns_health_503_and_refuses_new_requests(serve):
    from trnrt.serve import api

    client, eng = serve(PLAIN, tp=2)
    loop = next(lp for lp in api._LOOPS if lp.engine is eng)
    eng.dead = [1]
    h = client.get("/health")  # at once: /health asks the engine itself
    assert h.status_code == 503 and "rank(s) [1] exited" in h.json()["error"]
    assert client.post("/v1/completions", json={"prompt": [1]}).status_code == 503
    loop.thread.join(10)  # the rank watch fails the engine and the loop's thread ends
    assert not loop.thread.is_alive() and loop.failed == "tensor-parallel rank(s) [1] exited"
    assert eng.closed and eng.aborted == []


def test_request_fields_are_checked_before_the_engine(serve):
    """api._params and EngineLoop.submit: a value the engine would only fail on in a step (numpy's seed, the int64
    sampling arrays, the embedding's rows, a NaN reaching the device's top-k) is a 400 before anything is queued, since
    at tp > 1 one failed step fails the engine for every request (tests/test_api_request_checks.py, on a real engine).
    A null is the field's default."""
    client, eng = serve(PLAIN)
    base = {"prompt": [1, 2], "temperature": 1.0}
    bad = [
        ("seed", -1),
        ("seed", "abc"),
        ("seed", 1.5),
        ("seed", 2**63),
        ("seed", True),
        ("top_k", 2**63),
        ("top_k", -2),
        ("top_k", "5"),
        ("temperature", -0.5),
        ("temperature", "hot"),
        ("top_p", 0),
        ("top_p", 1.5),
        ("min_p", 2),
        ("max_tokens", 0),
        ("max_tokens", -3),
        ("max_tokens", "16"),
        ("logprobs", 1.5),
        ("stop", ""),
        ("stop", [3]),
        ("stop_token_ids", [-1]),
        ("ignore_eos", "yes"),
        ("stream", "false"),
        ("prompt", [-1]),
        ("prompt", [len(WORDS)]),
        ("prompt", [1, True]),
        ("min_tokens", -1),
        ("min_tokens", 100),  # above max_tokens (16, the completions default)
        ("include_stop_str_in_output", "yes"),
        ("thinking_token_budget", "lots"),
        ("temperature", 10**400),
    ]
    for field, value in bad:
        r = client.post("/v1/completions", json={**base, field: value})
        assert r.status_code == 400, (field, value, r.text)
    for raw in (
        b'{"prompt": [1], "temperature": NaN}',
        b'{"prompt": [1], "top_p": Infinity}',
        b'{"prompt": [1],',
        b"[1, 2]",
    ):
        r = client.post("/v1/completions", content=raw, headers={"content-type": "application/json"})
        assert r.status_code == 400, (raw, r.text)
    assert eng.added == []  # none reached the engine
    ok = {
        **base,
        "seed": 2**63 - 1,
        "top_k": 2**63 - 1,
        "max_tokens": 4.0,
        "temperature": None,
        "top_p": None,
        "min_p": None,
        "frequency_penalty": None,
        "prompt": [0, len(WORDS) - 1],
    }
    r = client.post("/v1/completions", json=ok)
    assert r.status_code == 200, r.text
    p = eng.added[-1].params
    assert (p.seed, p.top_k, p.max_new_tokens, p.temperature, p.top_p, p.min_p) == (
        2**63 - 1,
        2**63 - 1,
        4,
        1.0,
        1.0,
        0.0,
    )
    for k in (-1, 0):  # both turn top-k off
        assert client.post("/v1/completions", json={**base, "top_k": k}).status_code == 200
        assert eng.added[-1].params.top_k == 0
    assert client.post("/v1/completions", json={"prompt": [1]}).status_code == 200
    assert eng.added[-1].params.max_new_tokens == 16  # the OpenAI completions default


def test_chat_fields_default_max_tokens_and_the_role_chunk(serve):
    """Chat: max_tokens defaults to the rest of the context (no hidden small default that reasoning could use up);
    top_logprobs needs logprobs; chat_template_kwargs is an object, cannot set apply_chat_template's own arguments and
    names only variables the template reads (a top-level reasoning_effort too: the stand-in's template has none); the
    first streamed chunk names the role, as OpenAI's does."""
    client, eng = serve(PLAIN)
    msg = {"messages": [{"role": "user", "content": "hi"}]}
    r = client.post("/v1/chat/completions", json=msg)
    assert r.status_code == 200, r.text
    req = eng.added[-1]
    assert req.params.max_new_tokens == eng.cfg.max_model_len - len(req.prompt_ids)
    for extra in (
        {"top_logprobs": 3},
        {"logprobs": "yes"},
        {"chat_template_kwargs": "x"},
        {"chat_template_kwargs": {"tools": []}},
        {"chat_template_kwargs": {"add_generation_prompt": False}},
        {"chat_template_kwargs": {"no_such_variable": 1}},
        {"reasoning_effort": "low"},
        {"add_generation_prompt": False},
        {"continue_final_message": True},
    ):
        r = client.post("/v1/chat/completions", json={**msg, **extra})
        assert r.status_code == 400, (extra, r.text)
    r = client.post("/v1/chat/completions", json={**msg, "top_logprobs": 0, "logprobs": False})
    assert r.status_code == 200 and "logprobs" not in r.json()["choices"][0]
    events = _events(client, {**msg, "stream": True})
    assert events[0]["choices"][0] == {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}


def test_tool_choice_required_or_named_is_refused(serve):
    """No guided decoding runs, so "required" and a named function cannot be enforced: 400, never a 200 with whatever
    the model chose. "auto" and "none" are served."""
    client, eng = serve(PLAIN)
    msg = {"messages": [{"role": "user", "content": "x"}], "tools": TOOLS}
    for choice in ("required", {"type": "function", "function": {"name": "get_weather"}}):
        r = client.post("/v1/chat/completions", json={**msg, "tool_choice": choice})
        assert r.status_code == 400 and "guided decoding" in r.text, (choice, r.text)
    for choice in ("auto", "none", None):
        assert client.post("/v1/chat/completions", json={**msg, "tool_choice": choice}).status_code == 200
    assert len(eng.added) == 3


def test_a_tool_call_cut_off_by_max_tokens_finishes_length(serve):
    """A call the token limit cut short is returned with finish_reason "length", streamed or not, so an agent does not
    run a truncated call as complete; a call the model finished is "tool_calls"."""
    client, _ = serve(TOOL_TURN)
    body = {"messages": [{"role": "user", "content": "weather?"}], "tools": TOOLS, "max_tokens": len(TOOL_TURN) - 2}
    r = client.post("/v1/chat/completions", json=body)
    choice = r.json()["choices"][0]
    assert choice["message"].get("tool_calls") and choice["finish_reason"] == "length", choice
    events = _events(client, {**body, "stream": True})
    assert any(e["choices"][0]["delta"].get("tool_calls") for e in events)
    assert events[-1]["choices"][0]["finish_reason"] == "length"
    r = client.post("/v1/chat/completions", json={**body, "max_tokens": len(TOOL_TURN)})
    assert r.json()["choices"][0]["finish_reason"] == "tool_calls"


def test_engine_errors_are_5xx_and_refusals_400(serve):
    """An error inside the engine is the server's (500; 503 once the engine has failed: the dead-rank test above), so
    SDKs retry it and the router can fail over; a request the engine refuses stays 400."""
    client, eng = serve(PLAIN)
    real_step = eng.step

    def failing_step():
        raise RuntimeError("device fault")

    eng.step = failing_step
    r = client.post("/v1/completions", json={"prompt": [1], "max_tokens": 4})
    assert r.status_code == 500 and "device fault" in r.text, r.text
    eng.step = real_step
    real_add = eng.add_request

    def failing_add(*a, **k):
        raise RuntimeError("allocator bug")

    eng.add_request = failing_add
    assert client.post("/v1/completions", json={"prompt": [1]}).status_code == 500
    eng.add_request = real_add
    assert client.post("/v1/completions", json={"prompt": [1]}).status_code == 200  # tp 1: the engine still serves
    assert client.post("/v1/completions", json={"prompt": [1] * 64}).status_code == 400  # does not fit


@pytest.mark.parametrize("stream", [False, True])
def test_a_client_that_disconnects_aborts_its_request(stream):
    """Non-streaming too: nothing cancels a plain response's handler when its client goes away, so without the server's
    own watch the request would hold its seat until max_tokens. Real uvicorn (the TestClient never disconnects)."""
    import socket
    import threading

    import uvicorn

    from trnrt.serve import api

    eng = ScriptedEngine(PLAIN * 40)
    eng.step_delay = 0.05  # 160 tokens: 8 s to finish on its own
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(api.build_app(eng, "glm"), host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    try:
        deadline = time.monotonic() + 30
        while not srv.started and time.monotonic() < deadline:
            time.sleep(0.02)
        assert srv.started
        body = json.dumps({"prompt": [1], "max_tokens": 160, "stream": stream}).encode()
        c = socket.create_connection(("127.0.0.1", port))
        c.sendall(
            b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
            b"Content-Length: %d\r\n\r\n%s" % (len(body), body)
        )
        deadline = time.monotonic() + 10
        while not eng.scheduler.running and time.monotonic() < deadline:
            time.sleep(0.02)
        (req,) = eng.scheduler.running
        c.close()
        deadline = time.monotonic() + 3
        while not eng.aborted and time.monotonic() < deadline:
            time.sleep(0.02)
        assert eng.aborted == [req.rid] and len(req.output_ids) < 160
    finally:
        srv.should_exit = True
        th.join(timeout=30)
        for lp in [lp for lp in api._LOOPS if lp.engine is eng]:
            lp.stop()


def test_the_checkpoints_generation_config_sets_the_sampling_defaults(serve, tmp_path):
    """A request that sets no temperature or top_p samples at the checkpoint's generation_config.json values
    (GLM-5.3-Flash's: temperature 1.0, top_p 0.95); it sampled at top_p 1.0. A request's own
    values win; a value out of range in the file is not used; no file, the server's defaults (1.0, 1.0)."""
    from fastapi.testclient import TestClient

    from trnrt.serve import api

    msgs = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}

    def params_with(gen: dict | None, body: dict, path: str = "/v1/chat/completions"):
        d = tmp_path / str(len(list(tmp_path.iterdir())))
        d.mkdir()
        if gen is not None:
            (d / "generation_config.json").write_text(json.dumps(gen))
        eng = ScriptedEngine(PLAIN)
        eng.model_path = str(d)
        with TestClient(api.build_app(eng, "glm")) as c:
            r = c.post(path, json=body)
            assert r.status_code == 200, r.text
        for lp in [lp for lp in api._LOOPS if lp.engine is eng]:
            lp.stop()
        p = eng.added[-1].params
        return p.temperature, p.top_p, p.top_k, p.min_p

    glm = {"eos_token_id": [1], "temperature": 1.0, "top_p": 0.95, "do_sample": True}
    assert params_with(glm, msgs) == (1.0, 0.95, 0, 0.0)
    assert params_with(glm, {"prompt": [1], "max_tokens": 2}, "/v1/completions") == (1.0, 0.95, 0, 0.0)
    assert params_with(glm, {**msgs, "top_p": 0.5, "temperature": 0}) == (0.0, 0.5, 0, 0.0)
    assert params_with(glm, {**msgs, "top_p": None}) == (1.0, 0.95, 0, 0.0)  # null: unset
    assert params_with({"temperature": 0.6, "top_k": 20, "min_p": 0.05}, msgs) == (0.6, 1.0, 20, 0.05)
    assert params_with({"top_p": 0, "temperature": -1, "top_k": "x"}, msgs) == (1.0, 1.0, 0, 0.0)
    assert params_with(None, msgs) == (1.0, 1.0, 0, 0.0)


def test_the_checkpoints_max_new_tokens_caps_a_request_without_a_token_limit(serve, tmp_path):
    """A request that sets neither max_tokens nor max_completion_tokens generates at most the checkpoint's
    generation_config.json max_new_tokens; a chat request ran to the end of the context. A request's own
    limit wins, larger or smaller; a value that is not a positive integer is not used; a completion keeps its default
    of 16 under a larger value."""
    from fastapi.testclient import TestClient

    from trnrt.serve import api

    chat = {"messages": [{"role": "user", "content": "hi"}]}
    text = {"prompt": [1]}

    def max_new(gen: dict | None, body: dict, path: str = "/v1/chat/completions") -> int:
        d = tmp_path / str(len(list(tmp_path.iterdir())))
        d.mkdir()
        if gen is not None:
            (d / "generation_config.json").write_text(json.dumps(gen))
        eng = ScriptedEngine(PLAIN)
        eng.model_path = str(d)
        with TestClient(api.build_app(eng, "glm")) as c:
            r = c.post(path, json=body)
            assert r.status_code == 200, r.text
        for lp in [lp for lp in api._LOOPS if lp.engine is eng]:
            lp.stop()
        return eng.added[-1].params.max_new_tokens

    room = max_new(None, chat)  # no file: the rest of the context
    assert room > 6
    assert max_new({"max_new_tokens": 4}, chat) == 4
    assert max_new({"max_new_tokens": 4}, {**chat, "max_tokens": None}) == 4  # null: unset
    assert max_new({"max_new_tokens": 4}, {**chat, "max_tokens": 6}) == 6
    assert max_new({"max_new_tokens": 4}, {**chat, "max_completion_tokens": 2}) == 2
    assert max_new({"max_new_tokens": 4}, {**chat, "max_completion_tokens": 6}) == 6  # larger: still the request's
    assert max_new({"max_new_tokens": 4}, {**chat, "max_completion_tokens": None}) == 4
    assert max_new({"max_new_tokens": room + 1000}, chat) == room  # never past the context
    for bad in (0, -5, 4.0, "4", True):
        assert max_new({"max_new_tokens": bad}, chat) == room
    assert max_new({"max_new_tokens": 8}, text, "/v1/completions") == 8
    assert max_new({"max_new_tokens": 32}, text, "/v1/completions") == 16  # the completions default is the smaller
    assert max_new({"max_new_tokens": 8}, {**text, "max_tokens": 20}, "/v1/completions") == 20

    d = tmp_path / "info"
    d.mkdir()
    (d / "generation_config.json").write_text(json.dumps({"max_new_tokens": 4, "temperature": 0.6}))
    for kw, want_max, want_info in (({}, 4, {"temperature": 0.6}), ({"generation_config": "none"}, room, None)):
        eng = ScriptedEngine(PLAIN)
        eng.model_path = str(d)
        with TestClient(api.build_app(eng, "glm", **kw)) as c:
            assert c.post("/v1/chat/completions", json=chat).status_code == 200
            # /model_info gives sampling defaults only: a client sending max_new_tokens back would set a limit
            assert c.get("/model_info").json()["preferred_sampling_params"] == want_info
        for lp in [lp for lp in api._LOOPS if lp.engine is eng]:
            lp.stop()
        assert eng.added[-1].params.max_new_tokens == want_max  # none drops the cap with the other defaults


def test_generation_config_none_keeps_the_servers_sampling_defaults(tmp_path):
    """--generation-config none: a checkpoint's generation_config.json sets no default (temperature and top_p stay
    1.0), for an operator or benchmark that relied on them; auto, the default, takes the file's. A request's own
    values win either way, and another setting is refused."""
    from fastapi.testclient import TestClient

    from trnrt.serve import api

    (tmp_path / "generation_config.json").write_text(
        json.dumps({"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.05})
    )
    msgs = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}

    def params_with(body: dict, **kw):
        eng = ScriptedEngine(PLAIN)
        eng.model_path = str(tmp_path)
        with TestClient(api.build_app(eng, "glm", **kw)) as c:
            r = c.post("/v1/chat/completions", json=body)
            assert r.status_code == 200, r.text
        for lp in [lp for lp in api._LOOPS if lp.engine is eng]:
            lp.stop()
        p = eng.added[-1].params
        return p.temperature, p.top_p, p.top_k, p.min_p

    assert params_with(msgs, generation_config="none") == (1.0, 1.0, 0, 0.0)
    assert params_with({**msgs, "top_p": 0.5}, generation_config="none") == (1.0, 0.5, 0, 0.0)
    assert params_with(msgs, generation_config="auto") == (0.6, 0.95, 20, 0.05)
    assert params_with(msgs) == (0.6, 0.95, 20, 0.05)  # auto is the default
    with pytest.raises(ValueError, match="generation_config"):
        api.build_app(ScriptedEngine(PLAIN), "glm", generation_config="vllm")

    def preferred(**kw):
        eng = ScriptedEngine(PLAIN)
        eng.model_path = str(tmp_path)
        with TestClient(api.build_app(eng, "glm", **kw)) as c:
            got = c.get("/model_info").json()["preferred_sampling_params"]
        for lp in [lp for lp in api._LOOPS if lp.engine is eng]:
            lp.stop()
        return got

    assert preferred(generation_config="none") is None  # the native endpoints read the same defaults
    assert preferred()["temperature"] == 0.6


@pytest.mark.parametrize("prefix", ["", "/v1"])
def test_tokenize_counts_what_the_engine_would_be_sent(serve, prefix):
    """A chat request's tokens are the prompt /v1/chat/completions sends the engine for the same body (tools and
    template arguments included); a prompt's are /v1/completions' encoding. No request reaches the engine."""
    client, eng = serve(PLAIN)
    chat = {
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": TOOLS,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    r = client.post(prefix + "/tokenize", json=chat)
    assert r.status_code == 200, r.text
    assert eng.added == []
    assert client.post("/v1/chat/completions", json={**chat, "max_tokens": 2}).status_code == 200
    sent = eng.added[-1].prompt_ids
    assert r.json() == {"tokens": sent, "count": len(sent), "max_model_len": 64}

    r = client.post(prefix + "/tokenize", json={"prompt": "Hello !", "return_token_strs": True})
    assert r.json() == {"tokens": [ID["Hello"], ID["!"]], "count": 2, "max_model_len": 64, "token_strs": ["Hello", "!"]}
    r = client.post(prefix + "/tokenize", json={"prompt": ["Hello", "Hello !"], "add_special_tokens": False})
    assert r.json() == {"tokens": [[ID["Hello"]], [ID["Hello"], ID["!"]]], "count": [1, 2], "max_model_len": 64}


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"prompt": "Hello", "messages": [{"role": "user", "content": "hi"}]},
        {"prompt": [ID["Hello"]]},  # token ids: nothing to tokenize
        {"prompt": []},
        {"prompt": ["Hello", 3]},
        {"prompt": "Hello", "add_special_tokens": "yes"},
        {"messages": []},
        {"messages": [{"role": "user", "content": "hi"}], "continue_final_message": True},
        {"messages": [{"role": "user", "content": "hi"}], "add_generation_prompt": False},
        {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"unread": 1}},
    ],
)
def test_tokenize_refuses_what_it_cannot_answer_with_a_400(serve, body):
    client, eng = serve(PLAIN)
    r = client.post("/tokenize", json=body)
    assert r.status_code == 400, r.text
    assert eng.added == []


@pytest.mark.parametrize("prefix", ["", "/v1"])
def test_detokenize_answers_text_and_prompt(prefix):
    from fastapi.testclient import TestClient

    from trnrt.serve import api

    eng = ScriptedEngine(PLAIN)
    # <unk> registered as a special token (its id stays 0), so skip_special_tokens has one to drop
    eng.tokenizer.add_special_tokens({"unk_token": "<unk>"})
    with TestClient(api.build_app(eng, "glm")) as client:
        _detokenize_checks(client, prefix)
    for lp in [lp for lp in api._LOOPS if lp.engine is eng]:
        lp.stop()


def _detokenize_checks(client, prefix: str) -> None:
    r = client.post(prefix + "/detokenize", json={"tokens": [ID["<unk>"], ID["Hello"], ID[" there"]]})
    assert r.status_code == 200, r.text
    assert r.json() == {"text": "Hello there", "prompt": "Hello there"}  # <unk> is special: skipped by default
    r = client.post(prefix + "/detokenize", json={"tokens": [ID["<unk>"], ID["Hello"]], "skip_special_tokens": False})
    assert r.json()["text"] == "<unk>Hello"
    r = client.post(prefix + "/detokenize", json={"tokens": [[ID["Hello"]], [ID["Hello"], ID["!"]]]})
    assert r.json() == {"text": ["Hello", "Hello!"], "prompt": ["Hello", "Hello!"]}
    assert client.post(prefix + "/detokenize", json={"tokens": []}).json()["text"] == ""


@pytest.mark.parametrize(
    "tokens", [None, "Hello", [-1], [len(WORDS)], [True], [1.0], [[1], 2], [[1], [len(WORDS)]]], ids=repr
)
def test_detokenize_refuses_ids_outside_the_vocabulary(serve, tokens):
    client, _ = serve(PLAIN)
    r = client.post("/detokenize", json={} if tokens is None else {"tokens": tokens})
    assert r.status_code == 400, r.text


@pytest.mark.parametrize(
    "extra",
    [
        {"bogus_field": 1},
        {"top_a": 0.3},
        {"prediction": {"type": "content", "content": "x"}},
        {"audio": {"voice": "x"}},
        {"web_search_options": {}},
        {"max_token": 5},  # a typo of max_tokens
    ],
)
def test_an_unknown_field_is_refused_with_a_400_that_names_it(serve, extra):
    """AGENTS.md invariant 7: a field the server does not know was answered 200 as if it had been applied. Now 400,
    naming the field; no request reaches the engine. The fields an SDK sends by default (SDK_CHAT, SDK_COMPLETION)
    are still served (test_an_sdk_request_with_every_neutral_field_is_served)."""
    client, eng = serve(PLAIN)
    (name,) = extra
    for path, base in (
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
        ("/v1/completions", {"prompt": [1]}),
    ):
        r = client.post(path, json={**base, "max_tokens": 2, **extra})
        assert r.status_code == 400 and name in r.json()["detail"] and "unknown" in r.json()["detail"], r.text
    assert eng.added == []


def test_a_field_of_the_other_endpoint_is_refused(serve):
    """`prompt` on a chat request, `messages` or `tools` on a completion: the endpoint would ignore them."""
    client, eng = serve(PLAIN)
    msgs = [{"role": "user", "content": "hi"}]
    for extra in ({"prompt": "x"}, {"echo": False}, {"suffix": ""}):  # a completion's fields, neutral there or not
        r = client.post("/v1/chat/completions", json={"messages": msgs, **extra})
        assert r.status_code == 400 and next(iter(extra)) in r.json()["detail"], r.text
    r = client.post("/v1/chat/completions", json={"prompt": "x"})  # named before "messages is required"
    assert r.status_code == 400 and "unknown field prompt" in r.json()["detail"], r.text
    for extra in (
        {"messages": msgs},
        {"tools": TOOLS},
        {"reasoning_effort": "low"},
        {"top_logprobs": 2},
        {"functions": []},
    ):
        r = client.post("/v1/completions", json={"prompt": [1], **extra})
        assert r.status_code == 400 and next(iter(extra)) in r.json()["detail"], r.text
    assert eng.added == []
    for extra in (
        {"user": "u"},
        {"model": "glm"},
        {"metadata": {"a": "b"}},
        {"prompt_cache_key": "k"},
        {"prompt_cache_retention": "24h"},
        {"store": False},
        {"modalities": ["text"]},
        {"modalities": None},
    ):
        assert client.post("/v1/chat/completions", json={"messages": msgs, "max_tokens": 2, **extra}).status_code == 200
    for path, base in (("/v1/chat/completions", {"messages": msgs}), ("/v1/completions", {"prompt": [1]})):
        for store in (True, 0, "false"):  # only false or null: nothing is kept to retrieve later, and 0 is not false
            r = client.post(path, json={**base, "store": store})
            assert r.status_code == 400 and "store" in r.json()["detail"], (path, store, r.text)
        assert client.post(path, json={**base, "max_tokens": 2, "store": None}).status_code == 200
        assert client.post(path, json={**base, "max_tokens": 2, "min_new_tokens": 0.0}).status_code == 200  # 0.0 is 0


def test_an_unknown_field_sent_as_null_is_unset_and_served(serve):
    """null means unset for every field: an SDK sends it for an argument passed as None (prediction, audio,
    web_search_options are nullable in OpenAI's schema), so it is not refused as unknown; any other value still is. A
    modality other than text is refused, and modalities is a chat field only."""
    client, eng = serve(PLAIN)
    msgs = [{"role": "user", "content": "hi"}]
    nulls = {"prediction": None, "audio": None, "web_search_options": None, "max_token": None}
    for path, base in (("/v1/chat/completions", {"messages": msgs}), ("/v1/completions", {"prompt": [1]})):
        r = client.post(path, json={**base, "max_tokens": 2, **nulls})
        assert r.status_code == 200, (path, r.text)
        r = client.post(path, json={**base, "max_tokens": 2, **nulls, "audio": {"voice": "x"}})
        assert r.status_code == 400 and "unknown field audio" in r.json()["detail"], r.text
    assert len(eng.added) == 2
    for modalities in (["audio"], ["text", "audio"], "text", []):
        r = client.post("/v1/chat/completions", json={"messages": msgs, "modalities": modalities})
        assert r.status_code == 400 and "modalities" in r.json()["detail"], (modalities, r.text)
    r = client.post("/v1/completions", json={"prompt": [1], "modalities": ["text"]})
    assert r.status_code == 400 and "unknown field modalities" in r.json()["detail"], r.text
    r = client.post("/v1/completions", json={"prompt": [1], "prompt_cache_retention": "in-memory", "max_tokens": 2})
    assert r.status_code == 200, r.text
    assert len(eng.added) == 3


def test_every_field_the_openai_endpoints_read_is_known():
    """A field the chat or completion path reads but the accept lists (api._KNOWN) miss would refuse every request that
    sends it: each `body.get("x")`, `_int(body, "x", ...)` and the like in serve/api.py and serve/structured.py is known
    to at least one of the two endpoints. /tokenize's and /detokenize's own fields are theirs alone."""
    import re
    from pathlib import Path

    from trnrt.serve import api

    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "trnrt", "serve")
    read = set()
    for name in ("api.py", "structured.py"):
        src = Path(root, name).read_text()
        for pat in (
            r'body\.get\("([a-z_]+)"',
            r'body\["([a-z_]+)"\]',
            r'\(\s*body,\s*"([a-z_]+)"',
            r'\(\s*"([a-z_]+)",\s*lambda',
        ):
            read |= set(re.findall(pat, src))
    tokenize_only = {"add_special_tokens", "return_token_strs", "tokens"}
    assert read - tokenize_only - api._KNOWN[True] - api._KNOWN[False] == set()
