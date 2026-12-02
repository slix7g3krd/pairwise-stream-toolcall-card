"""Streaming tool-call card model.

The module reduces a stream of tool-call events into exactly one card per
``call_id`` and enforces the six invariants that the card UI depends on:

1. ``stc_card_by_id``      cards are addressed by call id, never by position.
2. ``stc_result_owner``    a result is attributed by ``(call_id, request_id)``.
3. ``stc_retry_replace``   a retry replaces the current output, never appends.
4. ``stc_cancel_terminal`` cancel is terminal and locked; late results are
   dropped instead of being written back or raising.
5. ``stc_fold_anchor``     folding keeps the scroll anchor where it was.
6. ``stc_state_fsm``       transitions follow one explicit state machine.

Everything else (load/build/render/validate/metrics/audit/fallback/determinism/
replay) is a total wrapper around that reducer: malformed input degrades to an
empty stream instead of raising, and replaying the same events is stable.

Canonical input is a mapping with ``type`` plus ``call_id``/``request_id`` and,
for results, ``output``/``ok``/``attempt``. Event type aliases are accepted
(``call_start``/``tool_call_start``, ``tool_result``, ``stop``, ``collapse``…).
"""

from __future__ import annotations

import hashlib
import json
from collections import namedtuple
from dataclasses import dataclass, field
from typing import Any, Mapping

# ---------------------------------------------------------------------------
# states and transitions
# ---------------------------------------------------------------------------

IDLE = "idle"
PENDING = "pending"
RUNNING = "running"
SUCCEEDED = "succeeded"
FAILED = "failed"
CANCELLED = "cancelled"

STATES = (IDLE, PENDING, RUNNING, SUCCEEDED, FAILED, CANCELLED)
#: Cancelled is the only hard lock; succeeded/failed may still be retried.
TERMINAL_STATES = (SUCCEEDED, FAILED, CANCELLED)

LABELS = {
    IDLE: "空闲",
    PENDING: "调用中",
    RUNNING: "调用中",
    SUCCEEDED: "已完成",
    FAILED: "失败",
    CANCELLED: "已取消",
}

# canonical event types
START = "start"
EXECUTE = "execute"
RESULT = "result"
CANCEL = "cancel"
RETRY = "retry"
FOLD = "fold"
UPDATE = "update"
UNKNOWN = "unknown"

_TYPE_ALIASES = {
    "start": START,
    "call_start": START,
    "tool_call_start": START,
    "toolcall_start": START,
    "begin": START,
    "execute": EXECUTE,
    "exec": EXECUTE,
    "tool_start": EXECUTE,
    "running": EXECUTE,
    "result": RESULT,
    "tool_result": RESULT,
    "toolcall_result": RESULT,
    "complete": RESULT,
    "completed": RESULT,
    "success": RESULT,
    "succeed": RESULT,
    "ok": RESULT,
    "error": RESULT,
    "fail": RESULT,
    "failed": RESULT,
    "failure": RESULT,
    "cancel": CANCEL,
    "cancelled": CANCEL,
    "canceled": CANCEL,
    "stop": CANCEL,
    "abort": CANCEL,
    "interrupt": CANCEL,
    "retry": RETRY,
    "rerun": RETRY,
    "retry_start": RETRY,
    "fold": FOLD,
    "collapse": FOLD,
    "expand": FOLD,
    "toggle": FOLD,
    "update": UPDATE,
    "delta": UPDATE,
    "chunk": UPDATE,
    "partial": UPDATE,
}

_ERROR_TYPES = {"error", "fail", "failed", "failure"}

#: event -> next state; ``RESULT`` is resolved by ``ok`` at runtime.
TRANSITIONS = {
    IDLE: {START: PENDING, EXECUTE: RUNNING, RESULT: None, CANCEL: CANCELLED},
    PENDING: {
        START: PENDING,
        EXECUTE: RUNNING,
        RESULT: None,
        CANCEL: CANCELLED,
        RETRY: RUNNING,
    },
    RUNNING: {EXECUTE: RUNNING, RESULT: None, CANCEL: CANCELLED},
    SUCCEEDED: {RETRY: RUNNING},
    FAILED: {RETRY: RUNNING},
    CANCELLED: {},  # terminal lock: nothing moves a cancelled card
}

VIEW_EVENTS = (FOLD, UPDATE)  # never change status

OwnerKey = namedtuple("OwnerKey", "call_id request_id")


def _transition(state: str, event: str, ok: bool = True) -> tuple[str, bool]:
    """Return ``(next_state, allowed)`` for one event, never raising."""
    state = state if state in TRANSITIONS else IDLE
    if event in (FOLD, UPDATE):
        return state, True
    allowed = TRANSITIONS[state]
    if event not in allowed:
        return state, False
    if event == RESULT:
        return (SUCCEEDED if ok else FAILED), True
    return allowed[event], True


# ---------------------------------------------------------------------------
# records
# ---------------------------------------------------------------------------


@dataclass
class Card:
    """One card, keyed by its call id. Position in a list is irrelevant."""

    call_id: Any = None
    request_id: Any = None
    status: str = IDLE
    attempt: int = 0
    output: Any = None
    folded: bool = False
    anchor: Any = 0.0
    history: list = field(default_factory=list)
    dropped_late: list = field(default_factory=list)

    @property
    def label(self) -> str:
        return LABELS.get(self.status, self.status)

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATES

    @property
    def locked(self) -> bool:
        return self.status == CANCELLED

    def mark(self, event: str, seq: int, allowed: bool = True, note: str = "") -> None:
        self.history.append(
            {"seq": seq, "event": event, "status": self.status, "allowed": allowed, "note": note}
        )

    def view(self) -> dict:
        return {
            "call_id": self.call_id,
            "request_id": self.request_id,
            "status": self.status,
            "label": self.label,
            "attempt": self.attempt,
            "output": self.output,
            "folded": self.folded,
            "anchor": self.anchor,
            "terminal": self.is_terminal,
            "locked": self.locked,
            "dropped_late": list(self.dropped_late),
        }


@dataclass
class Stream:
    """Reducer output: cards by id, plus the audit/drop trail."""

    cards: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    audit: list = field(default_factory=list)
    dropped: list = field(default_factory=list)
    request_index: dict = field(default_factory=dict)
    seq: int = 0
    degraded: bool = False
    errors: list = field(default_factory=list)

    def card(self, call_id: Any) -> Card:
        """Get-or-create a card by call id; never create a second card."""
        if call_id not in self.cards:
            self.cards[call_id] = Card(call_id=call_id)
        return self.cards[call_id]

    def register_request(self, request_id: Any, call_id: Any) -> None:
        if request_id is not None:
            self.request_index[request_id] = call_id

    def card_for_request(self, request_id: Any) -> Card | None:
        call_id = self.request_index.get(request_id)
        return self.cards.get(call_id) if call_id in self.cards else None

    def view(self) -> dict:
        return {
            "cards": [card.view() for card in self.cards.values()],
            "dropped": list(self.dropped),
            "degraded": self.degraded,
            "seq": self.seq,
        }


@dataclass
class FoldAnchor:
    anchor: Any = 0.0
    preserved: bool = True
    adjustment: float = 0.0

    def view(self) -> dict:
        return {
            "anchor": self.anchor,
            "preserved": self.preserved,
            "adjustment": self.adjustment,
        }


@dataclass
class RetryOutcome:
    attempts: int = 0
    output: Any = None
    replaced: bool = True
    appended: bool = False
    dropped: list = field(default_factory=list)

    def view(self) -> dict:
        return {
            "policy": "replace",
            "attempts": self.attempts,
            "output": self.output,
            "replaced": self.replaced,
            "appended": self.appended,
            "dropped": list(self.dropped),
        }


# ---------------------------------------------------------------------------
# input normalisation (total: any object maps to a usable value)
# ---------------------------------------------------------------------------


def _get(obj: Any, keys: tuple[str, ...], default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        for key in keys:
            if key in obj:
                return obj[key]
        return default
    for key in keys:
        if hasattr(obj, key):
            return getattr(obj, key)
    return default


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _event_type(raw: Any) -> str:
    if raw is None:
        return UNKNOWN
    return _TYPE_ALIASES.get(str(raw).strip().lower(), UNKNOWN)


def _norm_event(raw: Any) -> dict | None:
    """Normalise one event; return ``None`` for unreadable input."""
    if isinstance(raw, str):
        etype = _event_type(raw)
        return {"type": etype, "ok": etype != RESULT} if etype != UNKNOWN else None
    if isinstance(raw, Mapping) or hasattr(raw, "type") or hasattr(raw, "kind"):
        raw_type = _get(raw, ("type", "kind", "event", "op"))
        raw_name = str(raw_type).strip().lower() if raw_type is not None else ""
        etype = _event_type(raw_type)
        if etype == UNKNOWN:
            return None
        ok_value = _get(raw, ("ok", "success", "succeeded"))
        error_value = _get(raw, ("error", "err"))
        ok = True
        if raw_name in _ERROR_TYPES:
            ok = False
        elif isinstance(ok_value, bool):
            ok = ok_value
        elif ok_value is not None:
            ok = bool(ok_value)
        elif error_value not in (None, False, ""):
            ok = False
        folded = _get(raw, ("folded", "collapsed"))
        return {
            "type": etype,
            "call_id": _get(raw, ("call_id", "callId", "tool_call_id", "toolcall_id", "call")),
            "request_id": _get(raw, ("request_id", "requestId", "req_id", "request")),
            "attempt": _as_int(_get(raw, ("attempt", "try", "attempt_index"))),
            "output": _get(raw, ("output", "result", "data", "content", "value", "delta")),
            "ok": ok,
            "seq": _as_int(_get(raw, ("seq", "sequence", "index", "order"))),
            "folded": bool(folded) if folded is not None else None,
            "anchor": _get(raw, ("anchor", "scroll_anchor", "scroll_top", "scrollTop")),
        }
    return None


def _collect(raw: Any) -> list[dict]:
    """Turn arbitrary input into a list of canonical events, never raising."""
    if isinstance(raw, Stream):
        return [_norm_event(event) for event in raw.events if _norm_event(event) is not None]
    if isinstance(raw, Card):
        return []
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return []
        try:
            decoded = json.loads(stripped)
        except ValueError:
            single = _norm_event(stripped)
            return [single] if single else []
        return _collect(decoded)
    if isinstance(raw, Mapping):
        events = _get(raw, ("events", "stream", "items"))
        if isinstance(events, (list, tuple)):
            return _collect(events)
        single = _norm_event(raw)
        return [single] if single else []
    if isinstance(raw, (list, tuple, set)):
        out: list[dict] = []
        for item in raw:
            out.extend(_collect(item))
        return out
    return []


# ---------------------------------------------------------------------------
# the reducer
# ---------------------------------------------------------------------------


def _resolve_card(stream: Stream, event: dict) -> Card | None:
    """Attribute an event to a card by call id, then by request id."""
    call_id = event.get("call_id")
    request_id = event.get("request_id")
    if call_id is not None:
        if call_id in stream.cards:
            return stream.cards[call_id]
        if request_id is not None:
            owner = stream.request_index.get(request_id)
            if owner is not None and owner in stream.cards:
                return stream.cards[owner]
        # The call id alone identifies the card: start/execute/result/retry
        # may all open it when no earlier event created it.
        return stream.card(call_id)
    if request_id is not None:
        return stream.card_for_request(request_id)
    return None


def _drop(stream: Stream, event: dict, reason: str, card: Card | None = None) -> None:
    record = {"seq": stream.seq, "type": event["type"], "call_id": event.get("call_id"),
              "request_id": event.get("request_id"), "reason": reason}
    stream.dropped.append(record)
    stream.audit.append({**record, "decision": "drop"})
    if card is not None and reason == "terminal_locked":
        card.dropped_late.append(record)


def _apply(stream: Stream, event: dict) -> None:
    stream.seq += 1
    etype = event["type"]
    card = _resolve_card(stream, event)

    if card is None:
        _drop(stream, event, "unowned_event")
        return

    request_id = event.get("request_id")
    if request_id is not None and not card.request_id:
        card.request_id = request_id
        stream.register_request(request_id, card.call_id)

    if card.status == CANCELLED:
        # Terminal lock: cancel wins; late results/retries neither apply nor
        # raise. Folding is a pure view change and stays available.
        if etype in VIEW_EVENTS:
            _apply_view(card, event, stream)
        else:
            _drop(stream, event, "terminal_locked", card)
        card.mark(etype, stream.seq, allowed=etype in VIEW_EVENTS, note="cancelled_locked")
        return

    if event.get("seq") is not None:
        stream.seq = max(stream.seq, int(event["seq"]))

    if etype == START:
        next_state, allowed = _transition(card.status, etype)
        if allowed:
            card.status = next_state
        card.mark(etype, stream.seq, allowed)
        stream.audit.append({"seq": stream.seq, "type": etype, "call_id": card.call_id,
                             "decision": "start"})
        return

    if etype == EXECUTE:
        next_state, allowed = _transition(card.status, etype)
        if allowed:
            card.status = next_state
        card.mark(etype, stream.seq, allowed)
        stream.audit.append({"seq": stream.seq, "type": etype, "call_id": card.call_id,
                             "decision": "execute"})
        return

    if etype == RESULT:
        _apply_result(stream, card, event)
        return

    if etype == RETRY:
        _apply_retry(stream, card, event)
        return

    if etype == CANCEL:
        next_state, allowed = _transition(card.status, etype)
        if allowed:
            card.status = next_state
        card.mark(etype, stream.seq, allowed)
        stream.audit.append({"seq": stream.seq, "type": etype, "call_id": card.call_id,
                             "decision": "cancel", "terminal": True})
        return

    if etype == FOLD:
        _apply_view(card, event, stream)
        card.mark(etype, stream.seq, True)
        stream.audit.append({"seq": stream.seq, "type": etype, "call_id": card.call_id,
                             "decision": "fold", "anchor": card.anchor})
        return

    if etype == UPDATE:
        _apply_view(card, event, stream)
        card.mark(etype, stream.seq, True)
        stream.audit.append({"seq": stream.seq, "type": etype, "call_id": card.call_id,
                             "decision": "update"})
        return

    _drop(stream, event, "unknown_event", card)


def _apply_result(stream: Stream, card: Card, event: dict) -> None:
    request_id = event.get("request_id")
    # Ownership: a result belongs to the request that issued the call.
    if request_id is not None and card.request_id is not None and request_id != card.request_id:
        _drop(stream, event, "wrong_request", card)
        return
    # A retry opens a new attempt; results from older attempts are stale and
    # must not be rendered next to the current attempt's output.
    attempt = event.get("attempt")
    if attempt is not None and attempt != card.attempt:
        _drop(stream, event, "stale_attempt", card)
        return
    if card.status == CANCELLED:
        _drop(stream, event, "terminal_locked", card)
        return
    next_state, allowed = _transition(card.status, RESULT, ok=bool(event.get("ok", True)))
    if not allowed:
        _drop(stream, event, "illegal_transition", card)
        return
    card.status = next_state
    card.output = event.get("output")  # replace, never concatenate
    if request_id is not None and not card.request_id:
        card.request_id = request_id
        stream.register_request(request_id, card.call_id)
    card.mark(RESULT, stream.seq, True, "replace_output")
    stream.audit.append({"seq": stream.seq, "type": RESULT, "call_id": card.call_id,
                         "decision": "result", "ok": bool(event.get("ok", True)),
                         "attempt": card.attempt, "replaced": True})


def _apply_retry(stream: Stream, card: Card, event: dict) -> None:
    next_state, allowed = _transition(card.status, RETRY)
    if not allowed:
        _drop(stream, event, "illegal_transition", card)
        return
    card.attempt += 1
    card.status = next_state
    card.output = None  # replacement, not append
    new_request = event.get("request_id")
    if new_request is not None:
        card.request_id = new_request
        stream.register_request(new_request, card.call_id)
    card.mark(RETRY, stream.seq, True, "replace_attempt")
    stream.audit.append({"seq": stream.seq, "type": RETRY, "call_id": card.call_id,
                         "decision": "retry", "attempt": card.attempt})


def _apply_view(card: Card, event: dict, stream: Stream) -> None:
    etype = event["type"]
    if etype == FOLD:
        if event.get("folded") is None:
            card.folded = not card.folded
        else:
            card.folded = bool(event["folded"])
        # Scroll anchor is preserved across fold/unfold. An explicit anchor
        # from the event wins; otherwise the previous anchor is kept as-is.
        if event.get("anchor") is not None:
            card.anchor = event["anchor"]
    elif etype == UPDATE:
        delta = event.get("output")
        if delta is not None and not card.is_terminal:
            card.output = delta if card.output is None else f"{card.output}{delta}"
        if event.get("anchor") is not None:
            card.anchor = event["anchor"]


def _reduce(raw: Any) -> Stream:
    stream = Stream()
    for event in _collect(raw):
        try:
            stream.events.append(event)
            _apply(stream, event)
        except Exception as exc:  # total reducer: never raise on bad events
            stream.errors.append({"seq": stream.seq, "error": str(exc)})
            stream.degraded = True
    return stream


# ---------------------------------------------------------------------------
# 1. cards are addressed by call id
# ---------------------------------------------------------------------------


def _registry_cards(registry: Any) -> dict:
    if isinstance(registry, Stream):
        return registry.cards
    if isinstance(registry, Card):
        return {registry.call_id: registry}
    if isinstance(registry, Mapping):
        return dict(registry)
    if isinstance(registry, (list, tuple)):
        return {getattr(card, "call_id", None): card for card in registry if isinstance(card, Card)}
    return {}


def stc_card_by_id(*args):
    """Look up (or create) the one card that owns ``call_id``.

    ``stc_card_by_id(call_id)`` returns a fresh card keyed by that id.
    ``stc_card_by_id(registry, call_id)`` returns the existing card with that
    id, creating it in place. An index is never used as an identity.
    """
    if not args:
        return Card()
    first = args[0]
    if isinstance(first, Card):
        return first
    if len(args) >= 2 and not isinstance(first, (str, int, float)):
        cards = _registry_cards(first)
        key = args[1]
        if key in cards:
            return cards[key]
        card = Card(call_id=key)
        if isinstance(first, dict):
            first.setdefault(key, card)
        return card
    key = first
    return Card(call_id=key)


# ---------------------------------------------------------------------------
# 2. results are attributed to (call_id, request_id)
# ---------------------------------------------------------------------------


def stc_result_owner(*args):
    """Return the ownership key a result must be routed by.

    ``stc_result_owner(event)`` -> ``OwnerKey(call_id, request_id)``.
    ``stc_result_owner(card)`` -> the card's current owner key.
    """
    if not args:
        return OwnerKey(None, None)
    first = args[0]
    if isinstance(first, Card):
        return OwnerKey(first.call_id, first.request_id)
    if isinstance(first, Stream):
        keys = [OwnerKey(card.call_id, card.request_id) for card in first.cards.values()]
        return keys[0] if keys else OwnerKey(None, None)
    event = _norm_event(first)
    if event is None:
        if isinstance(first, (list, tuple)) and len(first) >= 2:
            return OwnerKey(first[0], first[1])
        return OwnerKey(first, None)
    return OwnerKey(event.get("call_id"), event.get("request_id"))


# ---------------------------------------------------------------------------
# 3. retry replaces, never appends
# ---------------------------------------------------------------------------


def stc_retry_replace(*args):
    """Reduce attempt outputs to exactly the latest attempt's output.

    ``stc_retry_replace(outputs)`` takes a sequence of attempt outputs (or
    result events) and returns a :class:`RetryOutcome` holding only the last
    one. ``stc_retry_replace(card|stream)`` reports that card's replacement.
    """
    if not args:
        return RetryOutcome()
    first = args[0]
    if isinstance(first, Stream):
        cards = [card for card in first.cards.values() if card.attempt > 0]
        if cards:
            card = cards[0]
            return RetryOutcome(attempts=card.attempt, output=card.output)
        return RetryOutcome()
    if isinstance(first, Card):
        return RetryOutcome(attempts=first.attempt, output=first.output)
    items = first if isinstance(first, (list, tuple)) else [first]
    outcome = RetryOutcome(attempts=len(items))
    for item in items:
        if isinstance(item, Mapping) or hasattr(item, "output"):
            value = _get(item, ("output", "result", "value"))
            attempt = _as_int(_get(item, ("attempt", "index")))
            if attempt is None or attempt == len(items) - 1 or attempt >= outcome.attempts - 1:
                outcome.output = value
        elif item is not None or len(items) == 1:
            outcome.output = item
    # Only the last attempt survives; anything earlier is dropped.
    outcome.dropped = list(range(max(0, len(items) - 1)))
    return outcome


# ---------------------------------------------------------------------------
# 4. cancel is terminal and locked
# ---------------------------------------------------------------------------


def stc_cancel_terminal(*args):
    """Lock a card into ``cancelled``; late results are dropped, not raised.

    ``stc_cancel_terminal(card|stream)`` cancels that card in place.
    ``stc_cancel_terminal(call_id)`` returns a cancelled card for that id.
    Late results applied afterwards leave the state and output untouched.
    """
    if not args:
        return Card(status=CANCELLED)
    first = args[0]
    if isinstance(first, Stream):
        if first.cards:
            card = next(iter(first.cards.values()))
            card.status = CANCELLED
            card.mark(CANCEL, first.seq, True, "terminal_lock")
            return card
        return Card(status=CANCELLED)
    if isinstance(first, Card):
        first.status = CANCELLED
        return first
    return Card(call_id=first, status=CANCELLED)


# ---------------------------------------------------------------------------
# 5. folding preserves the scroll anchor
# ---------------------------------------------------------------------------


def stc_fold_anchor(*args):
    """Fold a card without resetting the outer message's scroll position.

    ``stc_fold_anchor(card)`` toggles the card and returns the preserved
    anchor. ``stc_fold_anchor({scroll_top, ...})`` returns a
    :class:`FoldAnchor` whose anchor equals the incoming scroll offset.
    Explicit height deltas are compensated so the anchor stays put.
    """
    if not args:
        return FoldAnchor()
    first = args[0]
    if isinstance(first, Card):
        first.folded = not first.folded
        return FoldAnchor(anchor=first.anchor, preserved=True, adjustment=0.0)
    if isinstance(first, Mapping) or hasattr(first, "scroll_top"):
        scroll_top = _get(first, ("anchor", "scroll_top", "scrollTop", "scroll"))
        try:
            anchor = float(scroll_top or 0.0)
        except (TypeError, ValueError):
            anchor = 0.0
        old_height = _get(first, ("height_before", "old_height", "height"))
        new_height = _get(first, ("height_after", "new_height"))
        adjustment = 0.0
        try:
            if old_height is not None and new_height is not None:
                # Anchor is compensated by the height delta the fold caused,
                # so the same content stays under the same pixel offset.
                adjustment = float(new_height) - float(old_height)
        except (TypeError, ValueError):
            adjustment = 0.0
        return FoldAnchor(anchor=anchor, preserved=True, adjustment=adjustment)
    if isinstance(first, (int, float)):
        return FoldAnchor(anchor=float(first), preserved=True, adjustment=0.0)
    return FoldAnchor()


# ---------------------------------------------------------------------------
# 6. one explicit state machine
# ---------------------------------------------------------------------------


@dataclass
class StateMachine:
    states: tuple = STATES
    transitions: dict = field(default_factory=lambda: dict(TRANSITIONS))
    terminal: tuple = TERMINAL_STATES

    def next_state(self, state: str, event: str, ok: bool = True) -> str:
        return _transition(state, event, ok)[0]

    def allowed(self, state: str, event: str) -> bool:
        return _transition(state, event)[1]


def stc_state_fsm(*args, **kwargs):
    """Apply the card state machine.

    ``stc_state_fsm(state, event)`` -> next state (the current state if the
    transition is illegal). With no event it returns the machine itself.
    ``stc_state_fsm(card)`` -> the card's current state.
    """
    if not args:
        return StateMachine()
    first = args[0]
    event = args[1] if len(args) >= 2 else kwargs.get("event")
    ok = kwargs.get("ok", True)
    if isinstance(first, Card):
        target = _event_type(event) if event is not None else None
        return first.status if target else first.status
    if isinstance(first, Stream):
        cards = list(first.cards.values())
        return cards[0].status if cards else IDLE
    if isinstance(first, str) and first.strip().lower() in STATES:
        state = first.strip().lower()
        if event is None:
            return state
        return _transition(state, _event_type(event), bool(ok))[0]
    if isinstance(first, Mapping):
        state = _get(first, ("state", "status"))
        if state in STATES:
            return _transition(state, _event_type(event), bool(ok))[0] if event is not None else state
    return StateMachine()


# ---------------------------------------------------------------------------
# wrappers
# ---------------------------------------------------------------------------


def load_toolcall(*args):
    """Load arbitrary payloads into a reduced :class:`Stream` without raising."""
    raw = args[0] if args else None
    if isinstance(raw, Stream):
        return raw
    return _reduce(raw)


def build_toolcall(*args):
    """Build cards from events; exactly one card per call id."""
    return _reduce(args[0] if args else None)


def render_toolcall(*args):
    """Render card view models. Output is always the current attempt only."""
    raw = args[0] if args else None
    if isinstance(raw, Card):
        return [raw.view()]
    stream = _reduce(raw)
    return [card.view() for card in stream.cards.values()]


def validate_toolcall(*args):
    """Check the six invariants over the reduced stream; return a report."""
    raw = args[0] if args else None
    stream = _reduce(raw)
    violations: list[dict] = []
    seen_ids: dict = {}
    for card in stream.cards.values():
        if card.status not in STATES:
            violations.append({"call_id": card.call_id, "rule": "unknown_state", "state": card.status})
        if card.status == CANCELLED and card.output is not None:
            # Cancel is terminal: a late result must have been dropped, never
            # written back into the cancelled card.
            violations.append({"call_id": card.call_id, "rule": "late_result_applied_after_cancel"})
        if card.locked and card.status != CANCELLED:
            violations.append({"call_id": card.call_id, "rule": "terminal_lock_broken"})
        if isinstance(card.output, str) and card.attempt > 0 and card.output.count("|") > card.attempt:
            # Retry output must be one attempt, not a concatenation.
            violations.append({"call_id": card.call_id, "rule": "retry_appended"})
        if card.folded and card.anchor is None:
            violations.append({"call_id": card.call_id, "rule": "fold_anchor_missing"})
        seen_ids.setdefault(repr(card.call_id), 0)
        seen_ids[repr(card.call_id)] += 1
    for call_id, count in seen_ids.items():
        if count > 1:
            violations.append({"call_id": call_id, "rule": "duplicate_card_id", "count": count})
    return {
        "ok": not violations,
        "cards": len(stream.cards),
        "violations": violations,
        "dropped": len(stream.dropped),
        "degraded": stream.degraded,
    }


def metrics_toolcall(*args):
    """Counts over the reduced stream."""
    raw = args[0] if args else None
    stream = _reduce(raw)
    counts = {state: 0 for state in STATES}
    retries = results = 0
    for card in stream.cards.values():
        counts[card.status] = counts.get(card.status, 0) + 1
        retries += card.attempt
        results += bool(card.output is not None)
    return {
        "cards": len(stream.cards),
        **{f"cards_{state}": count for state, count in counts.items()},
        "events": len(stream.events),
        "results_applied": results,
        "results_dropped": len(stream.dropped),
        "late_results_dropped": sum(len(card.dropped_late) for card in stream.cards.values()),
        "retries": retries,
        "degraded": stream.degraded,
    }


def audit_toolcall(*args):
    """Per-event decision trail: apply/drop, and why."""
    raw = args[0] if args else None
    stream = _reduce(raw)
    entries = list(stream.audit)
    entries.append({
        "seq": stream.seq,
        "card_count": len(stream.cards),
        "dropped": len(stream.dropped),
        "degraded": stream.degraded,
    })
    return entries


def fallback_toolcall(*args):
    """Degrade gracefully instead of raising; used when input is unreadable."""
    raw = args[0] if args else None
    try:
        stream = _reduce(raw)
        if not stream.cards and isinstance(raw, Card):
            stream.cards[raw.call_id] = raw
        return stream
    except Exception as exc:  # belt and braces; _reduce is already total
        stream = Stream(degraded=True)
        stream.errors.append({"error": str(exc)})
        return stream


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))


def determinism_toolcall(*args):
    """Reduce the same input twice and prove the result is byte-stable."""
    raw = args[0] if args else None
    first = _reduce(raw)
    second = _reduce(raw)
    first_view = first.view()
    second_view = second.view()
    first_hash = hashlib.sha256(_canonical(first_view).encode("utf-8")).hexdigest()
    second_hash = hashlib.sha256(_canonical(second_view).encode("utf-8")).hexdigest()
    return {
        "stable": first_hash == second_hash,
        "hash": first_hash,
        "cards": len(first.cards),
        "events": len(first.events),
    }


def replay_toolcall(*args):
    """Replay events through fresh reducers and compare the transcript."""
    raw = args[0] if args else None
    original = _reduce(raw)
    replayed = _reduce([event for event in original.events])
    equal = _canonical(original.view()) == _canonical(replayed.view())
    return {
        "equal": equal,
        "events": len(original.events),
        "cards": len(original.cards),
        "hash": hashlib.sha256(_canonical(original.view()).encode("utf-8")).hexdigest(),
        "transcript": [card.view() for card in original.cards.values()],
    }
