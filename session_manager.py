from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from pipeline import ACK_BODY, AccountState, BankLedger
from rule_compiler import CompilationError, CompiledRuleset, compile_ruleset
from validator import ValidationError, validate_envelope, validate_event_body


def canonical_json(obj: dict[str, Any]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@dataclass(slots=True)
class CachedResponse:
    canonical: str
    status: int
    body: dict[str, Any]


@dataclass(slots=True)
class PendingEntry:
    seq: int
    ev_type: str
    ts_dt: datetime
    payload: dict[str, Any]
    canonical: str
    future: asyncio.Future[tuple[int, dict[str, Any]]]


@dataclass
class SessionState:
    session_id: str
    ledger: BankLedger
    gap_timeout_sec: float
    next_expected_seq: int = 1
    cache: dict[int, CachedResponse] = field(default_factory=dict)
    pending: dict[int, PendingEntry] = field(default_factory=dict)
    cond: asyncio.Condition = field(default_factory=asyncio.Condition)
    gap_seq: int | None = None
    gap_deadline: float = 0.0
    gap_watcher_task: asyncio.Task[None] | None = None
    wake_event: asyncio.Event = field(default_factory=asyncio.Event)

    def _execute_in_order_locked(
        self,
        seq: int,
        ev_type: str,
        ts_dt: datetime,
        payload: dict[str, Any],
        canonical: str,
    ) -> tuple[int, dict[str, Any]]:
        if ev_type == "RULES_UPDATE":
            try:
                new_ruleset = compile_ruleset(payload["rules"])
                self.ledger.ruleset = new_ruleset
                status, body = 200, dict(ACK_BODY)
            except CompilationError:
                status, body = 422, {"error": "COMPILATION_FAILED"}
            self.ledger._record_event(seq, ev_type, ts_dt, payload)
        else:
            body = self.ledger.process_event(seq, ev_type, ts_dt, payload)
            status = 200

        self.cache[seq] = CachedResponse(canonical=canonical, status=status, body=body)
        self.next_expected_seq += 1
        return status, body

    def _drain_pending_locked(self) -> None:
        while self.next_expected_seq in self.pending:
            entry = self.pending.pop(self.next_expected_seq)
            status, body = self._execute_in_order_locked(
                entry.seq,
                entry.ev_type,
                entry.ts_dt,
                entry.payload,
                entry.canonical,
            )
            if not entry.future.done():
                entry.future.set_result((status, body))

    def _ensure_gap_watcher_locked(self) -> None:
        if not self.pending:
            self.gap_seq = None
            self.wake_event.set()
            return

        loop = asyncio.get_running_loop()
        if self.gap_seq != self.next_expected_seq:
            self.gap_seq = self.next_expected_seq
            self.gap_deadline = loop.time() + self.gap_timeout_sec
            self.wake_event.set()

        if self.gap_watcher_task is None or self.gap_watcher_task.done():
            self.gap_watcher_task = loop.create_task(self._run_gap_watcher())

    async def _run_gap_watcher(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            async with self.cond:
                if not self.pending:
                    self.gap_seq = None
                    self.gap_watcher_task = None
                    return

                if self.gap_seq != self.next_expected_seq:
                    self.gap_seq = self.next_expected_seq
                    self.gap_deadline = loop.time() + self.gap_timeout_sec

                now = loop.time()
                remaining = self.gap_deadline - now
                if remaining <= 0:
                    # Gap timed out: skip missing next_expected_seq
                    self.next_expected_seq += 1
                    self._drain_pending_locked()
                    if not self.pending:
                        self.gap_seq = None
                        self.gap_watcher_task = None
                        return
                    self.gap_seq = self.next_expected_seq
                    self.gap_deadline = loop.time() + self.gap_timeout_sec
                    continue

                self.wake_event.clear()

            try:
                await asyncio.wait_for(self.wake_event.wait(), timeout=remaining)
            except asyncio.TimeoutError:
                pass


class SessionManager:
    """Thread/async-safe manager isolating per-session state, ordering, and idempotency."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}
        self._sessions_lock = asyncio.Lock()

    async def handle_event(self, payload: Any) -> tuple[int, dict[str, Any]]:
        session_id, seq, ev_type, ts_dt, _recv_dt = validate_envelope(payload)
        canonical = canonical_json(payload)

        if ev_type == "SESSION_START":
            return await self._handle_session_start(session_id, seq, ts_dt, payload, canonical)

        async with self._sessions_lock:
            session = self._sessions.get(session_id)

        if session is None:
            raise ValidationError(400, "UNKNOWN_SESSION")

        known_accounts = set(session.ledger.accounts.keys())
        validate_event_body(payload, ev_type, known_accounts=known_accounts)

        wait_future: asyncio.Future[tuple[int, dict[str, Any]]] | None = None
        async with session.cond:
            cached = session.cache.get(seq)
            if cached is not None:
                if cached.canonical != canonical:
                    return 409, {"error": "PAYLOAD_MISMATCH"}
                return cached.status, cached.body

            if seq < session.next_expected_seq:
                return 409, {"error": "STALE_SEQ"}

            if seq == session.next_expected_seq:
                status, body = session._execute_in_order_locked(
                    seq, ev_type, ts_dt, payload, canonical
                )
                session._drain_pending_locked()
                session._ensure_gap_watcher_locked()
                return status, body

            # Out-of-order: seq > session.next_expected_seq
            existing_pending = session.pending.get(seq)
            if existing_pending is not None:
                if existing_pending.canonical != canonical:
                    return 409, {"error": "PAYLOAD_MISMATCH"}
                wait_future = existing_pending.future
            else:
                loop = asyncio.get_running_loop()
                entry = PendingEntry(
                    seq=seq,
                    ev_type=ev_type,
                    ts_dt=ts_dt,
                    payload=payload,
                    canonical=canonical,
                    future=loop.create_future(),
                )
                session.pending[seq] = entry
                session._ensure_gap_watcher_locked()
                wait_future = entry.future

        assert wait_future is not None
        return await asyncio.shield(wait_future)

    async def _handle_session_start(
        self,
        session_id: str,
        seq: int,
        ts_dt: datetime,
        payload: dict[str, Any],
        canonical: str,
    ) -> tuple[int, dict[str, Any]]:
        validate_event_body(payload, "SESSION_START", known_accounts=None)

        async with self._sessions_lock:
            existing = self._sessions.get(session_id)
            if existing is not None:
                # Existing session: treat under normal idempotency/seq rules
                session = existing
                create_new = False
            else:
                create_new = True
                config = payload["config"]
                accounts = {
                    acc["account_id"]: AccountState(
                        account_id=acc["account_id"],
                        customer_id=acc["customer_id"],
                        available_balance=acc["balance"],
                    )
                    for acc in config["accounts"]
                }
                rules_cfg = config["rules"]
                try:
                    compiled = compile_ruleset(rules_cfg)
                    status, body = 200, dict(ACK_BODY)
                except CompilationError:
                    default_obj = rules_cfg["default"]
                    compiled = CompiledRuleset(
                        version=rules_cfg["version"],
                        default_decision=default_obj["decision"],
                        default_reason=default_obj["reason"],
                        rules=[],
                        active_fact_names=[],
                    )
                    status, body = 422, {"error": "COMPILATION_FAILED"}

                ledger = BankLedger(
                    accounts=accounts,
                    hold_capacity_per_hour=config["hold_capacity_per_hour"],
                    ruleset=compiled,
                )
                ledger._record_event(seq, "SESSION_START", ts_dt, payload)
                session = SessionState(
                    session_id=session_id,
                    ledger=ledger,
                    gap_timeout_sec=config["gap_timeout_ms"] / 1000.0,
                    next_expected_seq=seq + 1,
                )
                session.cache[seq] = CachedResponse(canonical=canonical, status=status, body=body)
                self._sessions[session_id] = session
                return status, body

        assert not create_new
        async with session.cond:
            cached = session.cache.get(seq)
            if cached is not None:
                if cached.canonical != canonical:
                    return 409, {"error": "PAYLOAD_MISMATCH"}
                return cached.status, cached.body
            if seq < session.next_expected_seq:
                return 409, {"error": "STALE_SEQ"}
            return 409, {"error": "PAYLOAD_MISMATCH"}
