"""A chat request's prompt is rendered and tokenized on a worker thread with its own tokenizer (trnrt/serve/api.py
build_app prompt_pool), not on the event loop: the prompt ids are the ones chat_prompt gives on the engine's tokenizer
and the greedy output equals a completion over them; and while one chat prompt waits on the worker, another request's
stream keeps arriving over HTTP. A tiny random GLM-5.3-Flash-architecture model
(tests/test_glm5_next.py) on CPU, a WordLevel tokenizer whose chat template joins the messages' words (word t<i> is
token i), served by uvicorn on a local port (Starlette's TestClient hands a streamed body over only once it is
complete, so it cannot show concurrent delivery)."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing

import pytest

TEMPLATE = "{% for m in messages %}{{ m['content'] }} {% endfor %}"
CHAT = {
    "messages": [{"role": "system", "content": "t5 t17 t42"}, {"role": "user", "content": "t99 t7 t3 t250 t11"}],
    "max_tokens": 8,
    "temperature": 0,
    "ignore_eos": True,
}


def _save_tokenizer(path, vocab: int) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    tk = Tokenizer(models.WordLevel({f"t{i}": i for i in range(vocab)}, unk_token="t0"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    t = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="t0")
    t.chat_template = TEMPLATE
    t.save_pretrained(str(path))


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    import uvicorn

    from trnrt.serve import api

    glm = pytest.importorskip("tests.test_glm5_next")
    d = tmp_path_factory.mktemp("prompt_thread")
    glm.build(str(d))
    _save_tokenizer(d, 384)
    eng = glm.engine(str(d), max_model_len=512, max_prefill_tokens=16)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(
        uvicorn.Config(api.build_app(eng, "test-model"), host="127.0.0.1", port=port, log_level="warning")
    )
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    deadline = time.perf_counter() + 60
    while not srv.started and time.perf_counter() < deadline:
        time.sleep(0.05)
    assert srv.started
    yield types.SimpleNamespace(url=f"http://127.0.0.1:{port}", engine=eng)
    srv.should_exit = True
    th.join(timeout=30)


def test_the_prompt_and_the_output_are_the_loops(server, monkeypatch):
    from trnrt.serve import api

    want, _ = api.chat_prompt(server.engine.tokenizer, CHAT)
    assert want == [5, 17, 42, 99, 7, 3, 250, 11]
    seen, real = [], api.chat_prompt

    def spy(tok, *a):
        seen.append((threading.current_thread().name, tok is server.engine.tokenizer))
        return real(tok, *a)

    monkeypatch.setattr(api, "chat_prompt", spy)
    import httpx

    r = httpx.post(server.url + "/v1/chat/completions", json=CHAT, timeout=60)
    assert r.status_code == 200, r.text
    assert seen == [("trnrt-prompt_0", False)]  # the worker thread, its own tokenizer
    assert r.json()["usage"]["prompt_tokens"] == len(want)
    c = httpx.post(
        server.url + "/v1/completions",
        json={"prompt": want, "max_tokens": 8, "temperature": 0, "ignore_eos": True},
        timeout=60,
    )
    assert r.json()["choices"][0]["message"]["content"] == c.json()["choices"][0]["text"]


def test_another_stream_flows_while_a_prompt_renders(server, monkeypatch):
    import httpx

    from trnrt.serve import api

    render, deliveries = api.chat_prompt, api.Run.deliveries
    rendering, progress = threading.Event(), threading.Event()
    overlapped = []

    def slow(*args):
        rendering.set()
        # If rendering moves back onto the event loop, no more chunks can reach the client until this expires.
        overlapped.append(progress.wait(timeout=30))
        return render(*args)

    async def gated(run):
        # Let the client receive one chunk before it submits the chat. Hold back the rest until rendering
        # starts so bytes already in the socket cannot satisfy the check, even on a fast machine.
        async with aclosing(deliveries(run)) as items:
            async for item in items:
                yield item
                if item[1] and not rendering.is_set():
                    assert await asyncio.to_thread(rendering.wait, 30), "chat prompt never started rendering"

    monkeypatch.setattr(api, "chat_prompt", slow)
    monkeypatch.setattr(api.Run, "deliveries", gated)
    body = {"prompt": [5, 17, 42, 99], "max_tokens": 64, "temperature": 0, "ignore_eos": True, "stream": True}

    def chunks(response):
        for line in response.iter_lines():
            if line == "data: [DONE]":
                return
            if line.startswith("data: "):
                choice = json.loads(line[6:])["choices"][0]
                if choice["text"]:
                    yield choice["text"]

    with (
        ThreadPoolExecutor(max_workers=1) as pool,
        httpx.stream("POST", server.url + "/v1/completions", json=body, timeout=60) as stream,
    ):
        stream.raise_for_status()
        text = chunks(stream)
        assert next(text, None), "stream did not start"
        chat = pool.submit(httpx.post, server.url + "/v1/chat/completions", json=CHAT, timeout=60)
        try:
            for _ in range(20):
                assert next(text, None), "stream ended before delivering 20 more chunks"
        finally:
            progress.set()
        assert next(text, None), "stream did not continue after the progress check"
        list(text)  # drain the response before the fixture shuts the server down
        response = chat.result(timeout=60)
    assert response.status_code == 200, response.text
    assert overlapped == [True], "the stream stalled while the chat prompt was rendering"
