"""A request's sampling parameters and its state as the scheduler moves it through the engine."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .grammar import GrammarSpec
    from .radix_cache import RadixNode


@dataclass(frozen=True)
class SamplingParams:
    max_new_tokens: int = 128
    temperature: float = 0.0  # 0 means greedy
    top_p: float = 1.0
    top_k: int = 0  # 0 means disabled
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    logprobs: int | None = None  # None: off; n >= 0: chosen token plus top-n (n <= 20)
    stop: tuple[str, ...] = ()  # stop strings, matched on detokenized output
    stop_token_ids: tuple[int, ...] = ()
    ignore_eos: bool = False
    seed: int | None = None
    # Reasoning tokens before the engine forces the reasoning's end (engine/engine.py).
    thinking_token_budget: int | None = None
    # Guided decoding (engine/grammar.py), and min_tokens: no end-of-sequence or stop id
    # among the first min_tokens output tokens.
    grammar: GrammarSpec | None = None
    min_tokens: int = 0
    # Prompt logprobs (vLLM `prompt_logprobs`; engine-level, for tools: the API refuses the field): for every prompt
    # position from prompt_logprobs_start on (SGLang `logprob_start_len`), the prompt token's logprob and rank plus the
    # top-n alternatives, from the prefill path. Position 0 has none. Only PlainDecoder models score them. Declared last,
    # so every field before them keeps its position.
    prompt_logprobs: int | None = None
    prompt_logprobs_start: int = 0

    @property
    def has_penalties(self) -> bool:
        return self.repetition_penalty != 1.0 or self.frequency_penalty != 0.0 or self.presence_penalty != 0.0

    @property
    def needs_mask(self) -> bool:
        """Whether the request needs the graphs that take a token mask: a grammar, a thinking budget's forced tokens,
        or min_tokens."""
        return self.grammar is not None or self.thinking_token_budget is not None or self.min_tokens > 0


def unsupported(params: SamplingParams, structured: bool = False, penalties: bool = False) -> str | None:
    """What in a request's sampling this engine does not serve, or None. The served graphs sample on the device from the
    logits alone; a token mask (guided decoding, a thinking budget's forced tokens, min_tokens) and penalties need graph
    variants with host inputs, which an engine compiles and warms only when started with --structured-outputs
    (`structured`) or --penalties (`penalties`). add_request refuses the rest before anything is queued (the API answers
    400)."""
    # Only values that change the output are refused: clients send the neutral ones (penalties of 1 / 0 / 0, no
    # budget) by default.
    if params.has_penalties and not penalties:
        return "repetition / frequency / presence penalties (on an engine started without --penalties)"
    if not structured:
        if params.grammar is not None:
            return "guided decoding (on an engine started without --structured-outputs)"
        if params.thinking_token_budget is not None:
            return "a thinking token budget (on an engine started without --structured-outputs)"
        if params.min_tokens > 0:
            return "min_tokens (on an engine started without --structured-outputs)"
    return None


class Status(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass(eq=False)
class Request:
    rid: str
    prompt_ids: list[int]
    params: SamplingParams
    arrival_time: float = field(default_factory=time.monotonic)
    # A finished request's prefix stays referenced by its session (soft eviction protection) until the session
    # is closed.
    session_id: str | None = None
    session_gen: int = -1
    # The per-request priority (engine/scheduler.py: priority scheduling, the priority eviction); None: none given.
    priority: int | None = None
    # (HTTP status, message) when the scheduler ended the request without serving it (a full queue's displacement).
    error: tuple[int, str] | None = None

    # Prompt followed by generated tokens. After a preemption the whole list is the
    # "prompt" of the recompute, so it is kept as one list.
    token_ids: list[int] = field(init=False)
    status: Status = Status.WAITING
    # Pages holding KV for positions [0, num_computed), in position order.
    pages: list[int] = field(default_factory=list)
    num_computed: int = 0
    # Deepest radix node this request has locked, if any.
    node: RadixNode | None = None
    # Tokens of the prompt served from the prefix cache at first admission.
    num_cached_tokens: int = -1
    num_preemptions: int = 0
    finish_reason: str | None = None
    # Per output token, when params.logprobs is set: (logprob, top ids, top logprobs).
    logprobs: list[tuple[float, list[int], list[float]]] = field(default_factory=list)
    # Per prompt position >= max(1, params.prompt_logprobs_start), when prompt_logprobs is set:
    # position -> (logprob, rank, top ids, top logprobs).
    prompt_logprobs: dict[int, tuple[float, int, list[int], list[float]]] = field(default_factory=dict)
    first_token_time: float | None = None
    finish_time: float | None = None
    # Thinking budget state: inside the reasoning span, its token count, output tokens
    # already scanned, tokens still to force, and whether the span has ended.
    think_in: bool = False
    think_count: int = 0
    think_seen: int = 0
    think_force: list[int] = field(default_factory=list)
    think_done: bool = False
    # Guided decoding: the request's grammar matcher (engine/grammar.py), and whether it constrains the output yet. Under a
    # reasoning block the prompt opened, it waits for the block's end.
    matcher: Any = None  # an xgrammar GrammarMatcher
    grammar_armed: bool = True
    grammar_seen: int = 0  # output tokens its matcher has been given
    grammar_dead: bool = False  # its grammar reached a dead end and was ended (engine/host_inputs.py)
    # Recurrent-state checkpoints (engine/scheduler.py): prefill positions still to save at, and
    # saved rows waiting for their pages to enter the radix tree, as (position, row, from decode).
    ckpt_targets: list[int] = field(default_factory=list)
    ckpt_pending: list[tuple[int, int, bool]] = field(default_factory=list)
    ckpt_restore: int | None = None  # the checkpoint row a prefix hit restores, until the copy is launched
    # Speculative decoding (engine/spec_async.py, engine/engine.py).
    spec_proposed: int = 0  # draft tokens proposed for this request, and how many verification accepted
    spec_accepted: int = 0
    spec_inflight: int = 0  # blind speculative steps launched and not yet committed
    spec_ready: bool = False  # its speculative board row is the device's (else the host initializes it)
    # Index (into its state rows) of the row that holds its state after its last collected blind step; None: the state
    # pool's own current row (dynamic speculation, EngineConfig.spec_max_batch).
    spec_cur: int | None = None

    def __post_init__(self) -> None:
        if not self.prompt_ids:
            raise ValueError("empty prompt")
        self.token_ids = list(self.prompt_ids)

    @property
    def host_bound(self) -> bool:
        """Whether its next step needs its newest token on the host (the scheduler then leaves it out of a step while
        that token is in flight, engine/scheduler.py): penalties count every output token; a grammar's matcher must
        accept the newest token before it masks the next (and, before it is armed, see the reasoning's end first); a
        thinking budget whose next token may be forced (a forced token pending, or at most one reasoning token left: the
        count rises by at most one a step, so further from the budget no step can need the force)."""
        if self.params.has_penalties or self.grammar_active:
            return True
        b = self.params.thinking_token_budget
        return b is not None and not self.think_done and (bool(self.think_force) or self.think_count + 1 >= b)

    @property
    def grammar_active(self) -> bool:
        m = self.matcher
        return m is not None and not m.is_terminated()

    @property
    def needs_host_inputs(self) -> bool:
        """Whether a step of it may still take a mask or penalties, so it never speculates (a verify takes neither):
        penalties, a grammar not terminated, a thinking budget not done, or min_tokens not reached."""
        p = self.params
        return (
            p.has_penalties
            or self.grammar_active
            or (p.thinking_token_budget is not None and not self.think_done)
            or self.num_tokens - self.num_prompt < p.min_tokens
        )

    @property
    def has_penalties(self) -> bool:
        return self.params.has_penalties

    @property
    def num_prompt(self) -> int:
        return len(self.prompt_ids)

    @property
    def prompt_logprob_rows(self) -> tuple[int, int] | None:
        """[first, last) positions whose prefill rows yield the prompt logprobs still missing (row q scores prompt token
        q + 1), or None when none is asked for or pending."""
        p = self.params
        if p.prompt_logprobs is None:
            return None
        first = max(1, p.prompt_logprobs_start) - 1
        if first >= self.num_prompt - 1 or len(self.prompt_logprobs) >= self.num_prompt - 1 - first:
            return None
        return first, self.num_prompt - 1

    @property
    def output_ids(self) -> list[int]:
        """Generated tokens known on the host. Under overlap scheduling the newest entries
        of token_ids can be placeholders (-1) for steps still in flight; they are left out."""
        out = self.token_ids[self.num_prompt :]
        while out and out[-1] == -1:
            out = out[:-1]
        return out

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def is_decoding(self) -> bool:
        """Every known token except the newest has KV in cache, so the next step is one
        query token. After a preemption the recompute is a prefill over every known token."""
        return self.num_computed == self.num_tokens - 1

    @property
    def remaining_prefill(self) -> int:
        return self.num_tokens - self.num_computed
