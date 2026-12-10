from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from feature_engine import BUILTIN_FACTS, KNOWN_FEATURES, HistoryRecord, compute_fact
from main import app, session_manager
from rule_compiler import compile_ruleset, eval_condition

DHAKA_TZ = timezone(timedelta(hours=6))


@pytest.fixture(autouse=True)
def reset_sessions() -> None:
    session_manager._sessions.clear()


def _make_client() -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://testserver")


def _base_customer(cid: str = "C-1", avg_monthly_out: int = 30000, home_geo: str = "Dhaka") -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 400,
        "last_active_days": 2,
        "avg_monthly_out": avg_monthly_out,
        "home_geo": home_geo,
    }


def _session_start(
    session_id: str,
    accounts: list[dict[str, Any]] | None = None,
    rules: list[dict[str, Any]] | None = None,
    hold_cap: int = 2,
    gap_ms: int = 200,
    default_decision: str = "APPROVE",
    default_reason: str = "NONE",
) -> dict[str, Any]:
    if accounts is None:
        accounts = [{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}]
    if rules is None:
        rules = []
    return {
        "session_id": session_id,
        "seq": 1,
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "type": "SESSION_START",
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": hold_cap,
            "gap_timeout_ms": gap_ms,
            "accounts": accounts,
            "rules": {
                "version": "R-1",
                "default": {"decision": default_decision, "reason": default_reason},
                "rules": rules,
            },
        },
    }


def _transfer(
    session_id: str,
    seq: int,
    ts: str,
    amount: int = 1000,
    account_id: str = "A-1",
    cid: str = "C-1",
    rail: str = "NPSB",
    cp_id: str = "X-99",
    first_seen: str | None = None,
    geo: str = "Dhaka",
    device_id: str = "D-1",
    memo: str | None = "test",
) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "session_id": session_id,
        "seq": seq,
        "ts": ts,
        "received_at": ts,
        "type": "TRANSFER",
        "customer": _base_customer(cid),
        "account_id": account_id,
        "amount": amount,
        "rail": rail,
        "device_id": device_id,
        "geo": geo,
        "counterparty": {
            "account_id": cp_id,
            "bank": "Test Bank",
            "name": "Receiver",
            "first_seen": first_seen,
        },
    }
    if memo is not None:
        ev["memo"] = memo
    return ev


def test_health_endpoint() -> None:
    async def run() -> None:
        async with _make_client() as client:
            resp = await client.get("/health")
            assert resp.status_code == 200
            assert resp.json() == {"status": "ok"}

    asyncio.run(run())


def test_night_0_replay_exact() -> None:
    data = json.loads(Path(__file__).with_name("Night_Watch_Night_0.json").read_text(encoding="utf-8"))
    deliveries = data["deliveries"]

    async def run() -> None:
        async with _make_client() as client:
            # Wave 1: seq 1, seq 2 sequentially
            for d in deliveries[:2]:
                resp = await client.post("/decide", json=d["event"])
                assert resp.status_code == d["status"]
                assert resp.json() == d["body"]

            # Wave 2: out-of-order [4, 3] sent concurrently (4 before 3)
            d3 = deliveries[2]
            d4 = deliveries[3]
            assert d3["event"]["seq"] == 3
            assert d4["event"]["seq"] == 4

            async def send_4() -> httpx.Response:
                return await client.post("/decide", json=d4["event"])

            async def send_3() -> httpx.Response:
                await asyncio.sleep(0.03)
                return await client.post("/decide", json=d3["event"])

            r4, r3 = await asyncio.gather(send_4(), send_3())
            assert r4.status_code == d4["status"]
            assert r4.json() == d4["body"]
            assert r3.status_code == d3["status"]
            assert r3.json() == d3["body"]

            # Wave 3: seq 5, 6, 7 sequentially
            for d in deliveries[4:]:
                resp = await client.post("/decide", json=d["event"])
                assert resp.status_code == d["status"]
                got = resp.json()
                exp = d["body"]
                for key in ("decision", "reason_codes", "matched_rules", "actions"):
                    assert got[key] == exp[key]
                if "balance_after" in exp:
                    assert got["balance_after"] == exp["balance_after"]
                if "facts" in exp:
                    assert got["facts"] == exp["facts"]
                if "explanation" in exp:
                    assert isinstance(got["explanation"], str) and len(got["explanation"]) > 0

    asyncio.run(run())


def test_validation_errors_and_no_seq_consumption() -> None:
    async def run() -> None:
        async with _make_client() as client:
            # 1. MALFORMED_JSON
            r = await client.post("/decide", content=b"{bad json", headers={"Content-Type": "application/json"})
            assert r.status_code == 400 and r.json() == {"error": "MALFORMED_JSON"}

            r = await client.post("/decide", content=b"[1, 2, 3]", headers={"Content-Type": "application/json"})
            assert r.status_code == 400 and r.json() == {"error": "MALFORMED_JSON"}

            r = await client.post("/decide", content=b'{"a": NaN}', headers={"Content-Type": "application/json"})
            assert r.status_code == 400 and r.json() == {"error": "MALFORMED_JSON"}

            # 2. UNKNOWN_SESSION before SESSION_START
            r = await client.post("/decide", json=_transfer("S-NOPE", 2, "2026-12-10T22:01:00+06:00"))
            assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_SESSION"}

            # 3. Start valid session S-VAL
            r = await client.post("/decide", json=_session_start("S-VAL"))
            assert r.status_code == 200

            # 4. UNKNOWN_TYPE
            bad_type = _transfer("S-VAL", 2, "2026-12-10T22:01:00+06:00")
            bad_type["type"] = "WIRE_MAGIC"
            r = await client.post("/decide", json=bad_type)
            assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_TYPE"}

            # 5. MISSING_FIELD (null counterparty.first_seen key absent, null amount)
            miss_fs = _transfer("S-VAL", 2, "2026-12-10T22:01:00+06:00")
            del miss_fs["counterparty"]["first_seen"]
            r = await client.post("/decide", json=miss_fs)
            assert r.status_code == 400 and r.json() == {"error": "MISSING_FIELD"}

            # 6. INVALID_FIELD (bool as int, non-positive amount, bad rail, bad ts)
            bad_amt = _transfer("S-VAL", 2, "2026-12-10T22:01:00+06:00", amount=0)
            r = await client.post("/decide", json=bad_amt)
            assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

            bool_amt = _transfer("S-VAL", 2, "2026-12-10T22:01:00+06:00")
            bool_amt["amount"] = True
            r = await client.post("/decide", json=bool_amt)
            assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

            bad_rail = _transfer("S-VAL", 2, "2026-12-10T22:01:00+06:00", rail="SWIFT")
            r = await client.post("/decide", json=bad_rail)
            assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

            bad_ts = _transfer("S-VAL", 2, "not-a-timestamp")
            r = await client.post("/decide", json=bad_ts)
            assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

            # 7. UNKNOWN_ACCOUNT (sender & INTERNAL receiver)
            unk_acc = _transfer("S-VAL", 2, "2026-12-10T22:01:00+06:00", account_id="A-999")
            r = await client.post("/decide", json=unk_acc)
            assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_ACCOUNT"}

            unk_int = _transfer("S-VAL", 2, "2026-12-10T22:01:00+06:00", rail="INTERNAL", cp_id="A-999")
            r = await client.post("/decide", json=unk_int)
            assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_ACCOUNT"}

            # 8. None of those 400s consumed seq=2! Extra unknown fields are ignored!
            valid_2 = _transfer("S-VAL", 2, "2026-12-10T22:01:00+06:00", amount=1000)
            valid_2["extra_unknown_field"] = {"foo": "bar"}
            r = await client.post("/decide", json=valid_2)
            assert r.status_code == 200
            assert r.json()["decision"] == "APPROVE"
            assert r.json()["balance_after"] == 49000

    asyncio.run(run())


def test_idempotency_payload_mismatch_and_stale_seq() -> None:
    async def run() -> None:
        async with _make_client() as client:
            await client.post("/decide", json=_session_start("S-IDEM", gap_ms=100))

            ev2 = _transfer("S-IDEM", 2, "2026-12-10T22:01:00+06:00", amount=5000)
            r2 = await client.post("/decide", json=ev2)
            assert r2.status_code == 200
            first_body = r2.json()

            # Update rules at seq=3
            ru3 = {
                "session_id": "S-IDEM",
                "seq": 3,
                "ts": "2026-12-10T22:02:00+06:00",
                "received_at": "2026-12-10T22:02:00+06:00",
                "type": "RULES_UPDATE",
                "rules": {
                    "version": "R-2",
                    "default": {"decision": "DECLINE", "reason": "NONE"},
                    "rules": [],
                },
            }
            assert (await client.post("/decide", json=ru3)).status_code == 200

            # Replay seq=2 -> exact original response even after rules changed!
            r2_dup = await client.post("/decide", json=ev2)
            assert r2_dup.status_code == 200
            assert r2_dup.json() == first_body

            # Replay seq=2 with different payload -> 409 PAYLOAD_MISMATCH
            ev2_mod = _transfer("S-IDEM", 2, "2026-12-10T22:01:00+06:00", amount=6000)
            r2_mis = await client.post("/decide", json=ev2_mod)
            assert r2_mis.status_code == 409 and r2_mis.json() == {"error": "PAYLOAD_MISMATCH"}

            # Drop seq=4; send seq=5 -> waits gap_timeout (100ms), skips 4, runs 5
            ev5 = _transfer("S-IDEM", 5, "2026-12-10T22:05:00+06:00", amount=1000)
            r5 = await client.post("/decide", json=ev5)
            assert r5.status_code == 200
            assert r5.json()["decision"] == "DECLINE"  # R-2 default

            # Now dropped seq=4 arrives late -> 409 STALE_SEQ
            ev4 = _transfer("S-IDEM", 4, "2026-12-10T22:04:00+06:00", amount=1000)
            r4 = await client.post("/decide", json=ev4)
            assert r4.status_code == 409 and r4.json() == {"error": "STALE_SEQ"}

    asyncio.run(run())


def test_compilation_failed_422_semantics() -> None:
    async def run() -> None:
        async with _make_client() as client:
            # 1. Failed SESSION_START -> 422, takes seq=1, night exists with empty rules (default used)
            bad_start = _session_start(
                "S-422",
                rules=[{"id": "R-BAD", "priority": 1, "enabled": True, "text": "gibberish rule without outcome"}],
                default_decision="APPROVE",
                default_reason="NONE",
            )
            r1 = await client.post("/decide", json=bad_start)
            assert r1.status_code == 422 and r1.json() == {"error": "COMPILATION_FAILED"}

            # Duplicate of bad SESSION_START gets same 422
            r1_dup = await client.post("/decide", json=bad_start)
            assert r1_dup.status_code == 422 and r1_dup.json() == {"error": "COMPILATION_FAILED"}

            # Event seq=2 runs against default (APPROVE)
            r2 = await client.post("/decide", json=_transfer("S-422", 2, "2026-12-10T22:01:00+06:00", amount=1000))
            assert r2.status_code == 200 and r2.json()["decision"] == "APPROVE"

            # Valid RULES_UPDATE at seq=3
            ru3 = {
                "session_id": "S-422",
                "seq": 3,
                "ts": "2026-12-10T22:02:00+06:00",
                "received_at": "2026-12-10T22:02:00+06:00",
                "type": "RULES_UPDATE",
                "rules": {
                    "version": "R-2",
                    "default": {"decision": "APPROVE", "reason": "NONE"},
                    "rules": [
                        {
                            "id": "R-HOLD",
                            "priority": 10,
                            "enabled": True,
                            "text": "If the amount is 5000 Taka or more, hold it for the analysts as mule activity, and don't check any further rules.",
                        }
                    ],
                },
            }
            assert (await client.post("/decide", json=ru3)).status_code == 200

            # Failed RULES_UPDATE at seq=4 -> 422, previous rules (R-2) stay in force!
            ru4_bad = {
                "session_id": "S-422",
                "seq": 4,
                "ts": "2026-12-10T22:03:00+06:00",
                "received_at": "2026-12-10T22:03:00+06:00",
                "type": "RULES_UPDATE",
                "rules": {
                    "version": "R-3",
                    "default": {"decision": "APPROVE", "reason": "NONE"},
                    "rules": [{"id": "R-BROKEN", "priority": 1, "enabled": True, "text": "nonsense"}],
                },
            }
            r4 = await client.post("/decide", json=ru4_bad)
            assert r4.status_code == 422 and r4.json() == {"error": "COMPILATION_FAILED"}

            # seq=5 hits R-HOLD from R-2!
            r5 = await client.post("/decide", json=_transfer("S-422", 5, "2026-12-10T22:04:00+06:00", amount=6000))
            assert r5.status_code == 200
            assert r5.json()["decision"] == "HOLD"
            assert r5.json()["matched_rules"] == ["R-HOLD"]

    asyncio.run(run())


def test_rush_hour_concurrency_and_ledger_integrity() -> None:
    async def run() -> None:
        async with _make_client() as client:
            # Opening balance: 10000. 30 concurrent transfers of 1000 each -> first 10 APPROVE, next 20 DECLINE INSUFFICIENT_FUNDS!
            await client.post(
                "/decide",
                json=_session_start(
                    "S-RUSH",
                    accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
                    gap_ms=500,
                ),
            )

            async def send_idx(idx: int) -> tuple[int, dict[str, Any]]:
                # Stagger slightly out of order
                if idx % 2 == 0:
                    await asyncio.sleep(0.01)
                ev = _transfer(
                    "S-RUSH",
                    idx + 2,
                    f"2026-12-10T22:00:{idx + 1:02d}+06:00",
                    amount=1000,
                )
                r = await client.post("/decide", json=ev)
                assert r.status_code == 200
                return idx + 2, r.json()

            results = dict(await asyncio.gather(*(send_idx(i) for i in range(30))))
            for seq in range(2, 12):
                assert results[seq]["decision"] == "APPROVE"
                assert results[seq]["balance_after"] == 10000 - (seq - 1) * 1000
            for seq in range(12, 32):
                assert results[seq]["decision"] == "DECLINE"
                assert results[seq]["reason_codes"] == ["INSUFFICIENT_FUNDS"]
                assert results[seq]["balance_after"] == 0

    asyncio.run(run())


def test_money_mechanics_holds_capacity_freeze_verdict_and_internal() -> None:
    async def run() -> None:
        async with _make_client() as client:
            rules = [
                {
                    "id": "R-FRAUD-PAYEE",
                    "priority": 5,
                    "enabled": True,
                    "text": "If analysts have confirmed this payee as a fraudster, decline it as mule activity, freeze the account, and don't check any further rules.",
                },
                {
                    "id": "R-HOLD-ALL",
                    "priority": 10,
                    "enabled": True,
                    "text": "If the amount is 4000 Taka or more, hold it for the analysts as social engineering scam, and keep checking the rest.",
                },
            ]
            await client.post(
                "/decide",
                json=_session_start(
                    "S-BANK",
                    accounts=[
                        {"account_id": "A-1", "customer_id": "C-1", "balance": 20000},
                        {"account_id": "A-2", "customer_id": "C-2", "balance": 1000},
                    ],
                    rules=rules,
                    hold_cap=1,
                ),
            )

            # seq=2: INTERNAL transfer 5000 A-1 -> A-2 -> HOLD (uses 1/1 capacity in hour 22).
            # A-1 balance_after = 15000, A-2 NOT credited yet!
            r2 = await client.post(
                "/decide",
                json=_transfer("S-BANK", 2, "2026-12-10T22:10:00+06:00", amount=5000, rail="INTERNAL", cp_id="A-2"),
            )
            assert r2.json()["decision"] == "HOLD"
            assert r2.json()["balance_after"] == 15000

            # seq=3: another transfer 5000 in hour 22 -> HOLD turned into APPROVE (HOLD_CAPACITY_EXCEEDED)!
            r3 = await client.post(
                "/decide",
                json=_transfer("S-BANK", 3, "2026-12-10T22:20:00+06:00", amount=5000, cp_id="X-BAD"),
            )
            assert r3.json()["decision"] == "APPROVE"
            assert r3.json()["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
            assert r3.json()["matched_rules"] == ["R-HOLD-ALL"]
            assert r3.json()["balance_after"] == 10000

            # seq=4: ANALYST_VERDICT LEGIT on seq=2 -> A-2 credited +5000 (now 6000)
            r4 = await client.post(
                "/decide",
                json={
                    "session_id": "S-BANK",
                    "seq": 4,
                    "ts": "2026-12-10T22:25:00+06:00",
                    "received_at": "2026-12-10T22:25:00+06:00",
                    "type": "ANALYST_VERDICT",
                    "ref_seq": 2,
                    "verdict": "LEGIT",
                },
            )
            assert r4.status_code == 200 and r4.json()["decision"] == "ACK"

            # Verify A-2 has 6000 by doing a 500 transfer from A-2 -> balance_after = 5500
            r5 = await client.post(
                "/decide",
                json=_transfer("S-BANK", 5, "2026-12-10T22:26:00+06:00", amount=500, account_id="A-2", cid="C-2", cp_id="X-1"),
            )
            assert r5.json()["balance_after"] == 5500

            # seq=6: ANALYST_VERDICT FRAUD on seq=3 (even though seq=3 was APPROVE, X-BAD becomes confirmed_fraud=True!)
            await client.post(
                "/decide",
                json={
                    "session_id": "S-BANK",
                    "seq": 6,
                    "ts": "2026-12-10T22:30:00+06:00",
                    "received_at": "2026-12-10T22:30:00+06:00",
                    "type": "ANALYST_VERDICT",
                    "ref_seq": 3,
                    "verdict": "FRAUD",
                },
            )

            # seq=7: transfer to X-BAD -> R-FRAUD-PAYEE matches -> DECLINE + FREEZE!
            r7 = await client.post(
                "/decide",
                json=_transfer("S-BANK", 7, "2026-12-10T22:35:00+06:00", amount=1000, cp_id="X-BAD"),
            )
            assert r7.json()["decision"] == "DECLINE"
            assert r7.json()["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
            assert r7.json()["facts"]["counterparty.confirmed_fraud"] is True

            # seq=8: SALARY_CREDIT into frozen A-1 still credits! (10000 + 2000 = 12000)
            r8 = await client.post(
                "/decide",
                json={
                    "session_id": "S-BANK",
                    "seq": 8,
                    "ts": "2026-12-10T22:40:00+06:00",
                    "received_at": "2026-12-10T22:40:00+06:00",
                    "type": "SALARY_CREDIT",
                    "customer": _base_customer("C-1"),
                    "account_id": "A-1",
                    "amount": 2000,
                    "source": "ACME",
                },
            )
            assert r8.json()["decision"] == "APPROVE"
            assert r8.json()["balance_after"] == 12000

            # seq=9: money-out from frozen A-1 -> DECLINE ACCOUNT_FROZEN at step 2
            r9 = await client.post(
                "/decide",
                json=_transfer("S-BANK", 9, "2026-12-10T22:45:00+06:00", amount=100),
            )
            assert r9.json()["decision"] == "DECLINE"
            assert r9.json()["reason_codes"] == ["ACCOUNT_FROZEN"]
            assert r9.json()["matched_rules"] == []

    asyncio.run(run())


def test_rule_compiler_all_conventions_and_strict_eval() -> None:
    ruleset_dict = {
        "version": "R-TEST",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-DISABLED",
                "priority": 1,
                "enabled": False,
                "text": "If the customer's risk score is more than 50, decline it with no fraud reason, and keep checking the rest.",
            },
            {
                "id": "R-B",
                "priority": 10,
                "enabled": True,
                "text": (
                    'If both the memo contains any of these, ignoring case: "Invest", "বোনাস" '
                    'and it is not the case that the merchant\'s country is one of these: "BD", "SG", '
                    "hold it for the analysts as card testing, and keep checking the rest."
                ),
            },
            {
                "id": "R-A",
                "priority": 10,
                "enabled": True,
                "text": (
                    "Approve it with no fraud reason when the customer is aged 60 or more, "
                    "the transfer rail is none of an empty list of values, which is always true, "
                    'and the amount is not equal to the string "7000". Once that matches, don\'t check any further rules.'
                ),
            },
            {
                "id": "R-OUT-OF-TABLE",
                "priority": 20,
                "enabled": True,
                "text": "If the customer's risk score is at least 80, decline it as mule activity, and don't check any further rules.",
            },
        ],
    }

    compiled = compile_ruleset(ruleset_dict)
    # R-DISABLED skipped; R-A comes before R-B on priority 10 tie-break
    assert [r.id for r in compiled.rules] == ["R-A", "R-B", "R-OUT-OF-TABLE"]
    # Neither event.* nor disabled rule facts nor out-of-table facts are in active_fact_names
    assert compiled.active_fact_names == []

    # Check strict type mismatch: true == 1 -> False; missing fact neq -> False; not(false) -> True
    assert eval_condition({"fact": "x", "op": "eq", "value": 1}, {}, {"x": True}, lambda _: True) is False
    assert eval_condition({"fact": "x", "op": "neq", "value": 1}, {}, {"x": None}, lambda _: None) is False
    assert eval_condition({"not": {"fact": "x", "op": "neq", "value": 1}}, {}, {"x": None}, lambda _: None) is True
    assert eval_condition({"fact": "x", "op": "is_missing", "value": None}, {}, {"x": None}, lambda _: None) is True
    assert eval_condition({"fact": "x", "op": "contains_any", "value": ["বোনাস"]}, {}, {"x": "Free বোনাস Offer"}, lambda _: "Free বোনাস Offer") is True
    assert eval_condition({"fact": "x", "op": "in", "value": []}, {}, {"x": "BD"}, lambda _: "BD") is False
    assert eval_condition({"fact": "x", "op": "not_in", "value": []}, {}, {"x": "BD"}, lambda _: "BD") is True


def test_all_builtin_facts_and_all_section_2_features() -> None:
    t0 = datetime(2026, 12, 10, 22, 0, 0, tzinfo=DHAKA_TZ)

    def make_rec(seq: int, mins_offset: int, payload: dict[str, Any]) -> HistoryRecord:
        dt = t0 + timedelta(minutes=mins_offset)
        return HistoryRecord(
            seq=seq,
            ev_type=payload["type"],
            ts_epoch=int(dt.timestamp()),
            ts_dt=dt,
            payload=payload,
        )

    cust = _base_customer("C-1", avg_monthly_out=20000, home_geo="Rajshahi")
    history = [
        make_rec(1, 0, {"type": "LOGIN", "customer": cust, "device_id": "D-1", "geo": "Dhaka", "success": True}),
        make_rec(2, 5, {"type": "LOGIN", "customer": cust, "device_id": "D-2", "geo": "Dhaka", "success": False}),
        make_rec(3, 10, {"type": "DEVICE_CHANGE", "customer": cust, "old_device_id": "D-1", "new_device_id": "D-3"}),
        make_rec(4, 15, {"type": "PASSWORD_RESET", "customer": cust, "device_id": "D-3", "method": "CALL_CENTER"}),
        make_rec(5, 20, {"type": "SIM_SWAP", "customer": cust}),
        make_rec(6, 25, {"type": "BENEFICIARY_ADD", "customer": cust, "beneficiary": {"account_id": "X-1", "bank": "B", "name": "N"}}),
        make_rec(7, 30, {"type": "TRANSFER", "customer": cust, "account_id": "A-1", "amount": 12000, "rail": "NPSB", "device_id": "D-3", "geo": "Rajshahi", "counterparty": {"account_id": "X-1", "bank": "B", "name": "N", "first_seen": None}, "memo": "first"}),
        make_rec(8, 35, {"type": "MFS_CASHOUT", "customer": cust, "account_id": "A-1", "amount": 5000, "agent_id": "AG-1", "geo": "Dhaka", "memo": "cash1"}),
        make_rec(9, 40, {"type": "CARD_TXN", "customer": cust, "account_id": "A-1", "amount": 80, "card_id": "CARD-1", "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"}, "entry_mode": "POS"}),
        make_rec(10, 45, {"type": "BILL_PAY", "customer": cust, "account_id": "A-1", "amount": 1500, "biller_category": "ELECTRICITY"}),
        make_rec(11, 50, {"type": "TRANSFER", "customer": _base_customer("C-2"), "account_id": "A-2", "amount": 3000, "rail": "NPSB", "device_id": "D-3", "geo": "Dhaka", "counterparty": {"account_id": "X-1", "bank": "B", "name": "N", "first_seen": "2026-12-08"}, "memo": None}),
    ]

    cur_dt = t0 + timedelta(minutes=55)
    cur_event = {
        "type": "TRANSFER",
        "customer": cust,
        "account_id": "A-1",
        "amount": 15000,
        "rail": "NPSB",
        "device_id": "D-3",
        "geo": "Rajshahi",
        "counterparty": {"account_id": "X-1", "bank": "B", "name": "N", "first_seen": "2026-12-08"},
        "memo": "now",
    }

    def calc(name: str) -> Any:
        return compute_fact(
            name,
            cur_event,
            cur_dt,
            int(cur_dt.timestamp()),
            42000,
            {"X-1"},
            history,
        )

    # Built-in facts
    assert calc("account.balance") == 42000
    assert calc("txn.hour") == 22
    assert calc("txn.geo_is_home") is True
    assert calc("txn.amount_pct_of_monthly_avg") == 75
    assert calc("counterparty.is_new") is False
    assert calc("counterparty.first_seen_days") == 2
    assert calc("counterparty.confirmed_fraud") is True
    assert calc("counterparty.mins_since_beneficiary_add") == 30

    # Features for current TRANSFER
    assert calc("f.out_count_30m") == 4  # seq 7 (t=30), 8 (35), 9 (40), 10 (45)
    assert calc("f.out_count_25m") == 4  # seq 7 is at t=30 == 55-25 -> inclusive [30, 55] -> 4 events!
    assert calc("f.out_count_20m") == 3  # t=35,40,45
    assert calc("f.out_sum_30m") == 12000 + 5000 + 80 + 1500
    assert calc("f.out_sum_30m_inc") == 12000 + 5000 + 80 + 1500 + 15000
    assert calc("f.out_new_sum_90m") == 12000
    assert calc("f.tr_max_60m") == 12000
    assert calc("f.bills_20m") == 1
    assert calc("f.cash_count_60m") == 1
    assert calc("f.cashouts_10m") == 0
    assert calc("f.cash_max_45m") == 5000
    assert calc("f.cp_senders_30m") == 2  # A-2 (earlier) + A-1 (current counts)
    assert calc("f.payers_60m") == 2  # A-1 (seq 7) + A-2 (seq 11)
    assert calc("f.senders_15m") == 2  # A-2 (seq 11, t=50) + A-1 (current)
    assert calc("f.senders_to_cp_60m") == 2
    assert calc("f.cust_amt_60m") == 12000  # LOGIN has no amount, skipped
    assert calc("f.dev_big_60m") == 1  # seq 7 >= 10000
    assert calc("f.dev_fail_30m") == 0  # seq 2 is on D-2
    assert calc("f.dev_people_60m") == 2  # C-1 and C-2 on D-3
    assert calc("f.devices_60m") == 2  # D-1 and D-2
    assert calc("f.failed_logins_60m") == 1
    assert calc("f.last_memo") == "first"
    assert calc("f.last_out_memo") == "cash1"
    assert calc("f.last_reset_method") == "CALL_CENTER"
    assert calc("f.new_device") == "D-3"
    assert calc("f.mins_since_device_change") == 45
    assert calc("f.mins_since_fail") == 50
    assert calc("f.mins_since_login") == 55
    assert calc("f.mins_since_out") == 10
    assert calc("f.mins_since_reset") == 40
    assert calc("f.mins_since_sim_swap") == 35
    # Key missing on TRANSFER -> card_id is absent -> None (not 0!)
    assert calc("f.card_30m") is None

    # Check card features on a CARD_TXN event
    card_ev = {
        "type": "CARD_TXN",
        "customer": cust,
        "account_id": "A-1",
        "amount": 500,
        "card_id": "CARD-1",
        "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
        "entry_mode": "POS",
    }
    assert compute_fact("f.small_card_10m", card_ev, cur_dt, int(cur_dt.timestamp()), 42000, set(), history) == 0
    assert compute_fact("f.card_30m", card_ev, cur_dt, int(cur_dt.timestamp()), 42000, set(), history) == 1
    assert compute_fact("f.card_max_30m", card_ev, cur_dt, int(cur_dt.timestamp()), 42000, set(), history) == 80
    assert compute_fact("f.card_max_120m", card_ev, cur_dt, int(cur_dt.timestamp()), 42000, set(), history) == 500
    assert compute_fact("txn.geo_is_home", card_ev, cur_dt, int(cur_dt.timestamp()), 42000, set(), history) is None

    # Check MFS agents_90m on MFS_CASHOUT
    mfs_ev = {
        "type": "MFS_CASHOUT",
        "customer": cust,
        "account_id": "A-1",
        "amount": 1000,
        "agent_id": "AG-2",
        "geo": "Dhaka",
    }
    assert compute_fact("f.agents_90m", mfs_ev, cur_dt, int(cur_dt.timestamp()), 42000, set(), history) == 2

    # Ensure every single Section 2 keyword is registered
    assert len(BUILTIN_FACTS) == 8
    assert len(KNOWN_FEATURES) == 49


def test_compile_all_section_2_keywords_and_session_isolation() -> None:
    sample_rules = [
        ("R1", "If the customer's available balance just before this event is less than 1000 Taka, hold it for the analysts with no fraud reason, and keep checking the rest."),
        ("R2", "If the Dhaka clock hour is at least 23, hold it for the analysts as dormant reactivation, and keep checking the rest."),
        ("R3", "If the percentage of average monthly outgoing is more than 200, hold it for the analysts as social engineering scam, and keep checking the rest."),
        ("R4", "If it is not the case that geo is the customer's home geo, hold it for the analysts as account takeover, and keep checking the rest."),
        ("R5", "If the number of different MFS agents of the same account in the last 90 minutes including this event is 2 or more, decline it as mule activity, and don't check any further rules."),
        ("R6", "If the number of earlier bill payments of the same account in the 20 minutes before this event is at least 3, decline it as card testing, and don't check any further rules."),
        ("R7", "If the number of earlier card payments of the same card in the 5 minutes before this event is 3 or more, and the number of earlier small card payments (at most 100 Taka) of the same card in the 10 minutes before this event is at least 2, decline it as card testing, freeze the account, and don't check any further rules."),
        ("R8", "If the largest card payment amount of the same card in the 120 minutes before this event including this one is more than 10000 Taka, hold it for the analysts as card testing, and keep checking the rest."),
        ("R9", "If the number of different sender accounts transferring to this payee in the 60 minutes before this event including this one is at least 3, decline it as mule activity, and don't check any further rules."),
        ("R10", "If the number of earlier transfers to this same payee from different accounts in the 60 minutes before this event is 2 or more, hold it for the analysts as mule activity, and keep checking the rest."),
        ("R11", "If the total amount of outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 30 minutes before this event including this one is 50000 Taka or more, hold it for the analysts as account takeover, and keep checking the rest."),
        ("R12", "If the total amount of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 60 minutes before this event is more than 40000 Taka, hold it for the analysts as account takeover, and keep checking the rest."),
        ("R13", 'If the memo of the latest earlier transfer of the same account contains any of these, ignoring case: "crypto", "lottery", decline it as social engineering scam, and don\'t check any further rules.'),
        ("R14", 'If the reset method of the latest earlier password reset of the same customer is equal to "CALL_CENTER", and minutes since the customer added this payee as a beneficiary is 15 minutes or less, decline it as account takeover, and don\'t check any further rules.'),
        ("R15", "If the customer's account age is less than 30 days, and days since the customer was last active before tonight is 90 or more, hold it for the analysts as dormant reactivation, and keep checking the rest."),
    ]
    rs = compile_ruleset({
        "version": "R-ALL",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {"id": rid, "priority": i * 10, "enabled": True, "text": txt}
            for i, (rid, txt) in enumerate(sample_rules, start=1)
        ],
    })
    expected_facts = {
        "account.balance",
        "txn.hour",
        "txn.amount_pct_of_monthly_avg",
        "txn.geo_is_home",
        "f.agents_90m",
        "f.bills_20m",
        "f.card_cnt_5m",
        "f.small_card_10m",
        "f.card_max_120m",
        "f.senders_to_cp_60m",
        "f.payers_60m",
        "f.out_sum_30m_inc",
        "f.out_sum_60m",
        "f.last_memo",
        "f.last_reset_method",
        "counterparty.mins_since_beneficiary_add",
    }
    assert expected_facts.issubset(set(rs.active_fact_names))

    # Multi-session isolation test
    async def run() -> None:
        async with _make_client() as client:
            await client.post("/decide", json=_session_start("S-ISO-1", accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 5000}]))
            await client.post("/decide", json=_session_start("S-ISO-2", accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 20000}]))
            r1, r2 = await asyncio.gather(
                client.post("/decide", json=_transfer("S-ISO-1", 2, "2026-12-10T22:01:00+06:00", amount=4000)),
                client.post("/decide", json=_transfer("S-ISO-2", 2, "2026-12-10T22:01:00+06:00", amount=4000)),
            )
            assert r1.json()["balance_after"] == 1000
            assert r2.json()["balance_after"] == 16000

    asyncio.run(run())


def test_outcome_first_and_nested_compound_boolean_rules() -> None:
    rules = [
        {
            "id": "R-OUTCOME-FIRST-1",
            "priority": 10,
            "enabled": True,
            "text": (
                "Decline it as an account takeover and freeze the account if "
                "all of these: the amount is at least 10000 Taka, "
                "either the transfer rail is RTGS or the payee they have never paid before, "
                "and it is not the case that geo is the customer's home geo. "
                "Once that matches, don't check any further rules."
            ),
        },
        {
            "id": "R-OUTCOME-FIRST-2",
            "priority": 20,
            "enabled": True,
            "text": (
                "Hold it for review as mule activity when "
                "either both the amount is more than 2000 Taka and it is not the case that all of these: "
                "the customer is salaried, the transfer rail is NPSB "
                "or any one of these: the customer is aged 60 or more, the memo contains any of these, ignoring case: \"urgent\", \"prize\". "
                "Once that matches, keep checking the rest."
            ),
        },
    ]
    compiled = compile_ruleset({
        "version": "R-NEST",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": rules,
    })
    assert [r.id for r in compiled.rules] == ["R-OUTCOME-FIRST-1", "R-OUTCOME-FIRST-2"]

    r1 = compiled.rules[0]
    assert r1.decision == "DECLINE"
    assert r1.reason == "ACCOUNT_TAKEOVER"
    assert r1.freeze is True
    assert r1.stop is True
    assert r1.when == {
        "all": [
            {"fact": "event.amount", "op": "gte", "value": 10000},
            {
                "any": [
                    {"fact": "event.rail", "op": "eq", "value": "RTGS"},
                    {"fact": "counterparty.is_new", "op": "eq", "value": True},
                ]
            },
            {"not": {"fact": "txn.geo_is_home", "op": "eq", "value": True}},
        ]
    }

    r2 = compiled.rules[1]
    assert r2.decision == "HOLD"
    assert r2.reason == "MULE_ACTIVITY"
    assert r2.freeze is False
    assert r2.stop is False
    assert "any" in r2.when


def test_unknown_facts_compile_to_missing_and_invalid_rules_422() -> None:
    async def run() -> None:
        async with _make_client() as client:
            # Valid English referencing out-of-table facts/windows must NOT 422
            rules = [
                {
                    "id": "R-UNK-AVG",
                    "priority": 10,
                    "enabled": True,
                    "text": "If the average transaction amount in the last 30 minutes is more than 5000, decline it as mule activity, and don't check any further rules.",
                },
                {
                    "id": "R-UNK-WIN",
                    "priority": 20,
                    "enabled": True,
                    "text": "If the number of outgoing payments (transfers, MFS cash-outs, card payments or bill payments) in the 5 minutes before this event is at least 1, hold it for review as account takeover, and keep checking the rest.",
                },
                {
                    "id": "R-UNK-MISS",
                    "priority": 30,
                    "enabled": True,
                    "text": "If the customer's risk score is missing or null, hold it for review with no fraud reason, and keep checking the rest.",
                },
            ]
            r1 = await client.post("/decide", json=_session_start("S-UNK", rules=rules))
            assert r1.status_code == 200

            r2 = await client.post("/decide", json=_transfer("S-UNK", 2, "2026-12-10T22:01:00+06:00", amount=8000))
            assert r2.status_code == 200
            body2 = r2.json()
            assert body2["decision"] == "HOLD"
            assert body2["matched_rules"] == ["R-UNK-MISS"]
            assert body2["facts"] == {}  # Out-of-table facts must not be echoed

            # Genuinely unrecognized action ("block") -> 422 COMPILATION_FAILED
            r3 = await client.post(
                "/decide",
                json={
                    "session_id": "S-UNK",
                    "seq": 3,
                    "ts": "2026-12-10T22:02:00+06:00",
                    "received_at": "2026-12-10T22:02:00+06:00",
                    "type": "RULES_UPDATE",
                    "rules": {
                        "version": "R-BAD-ACT",
                        "default": {"decision": "APPROVE", "reason": "NONE"},
                        "rules": [
                            {
                                "id": "R-BLK",
                                "priority": 1,
                                "enabled": True,
                                "text": "If the amount is 5000 Taka or more, block it as mule activity, and don't check any further rules.",
                            }
                        ],
                    },
                },
            )
            assert r3.status_code == 422 and r3.json() == {"error": "COMPILATION_FAILED"}

            # Vague operator ("around") -> 422 COMPILATION_FAILED
            r4 = await client.post(
                "/decide",
                json={
                    "session_id": "S-UNK",
                    "seq": 4,
                    "ts": "2026-12-10T22:03:00+06:00",
                    "received_at": "2026-12-10T22:03:00+06:00",
                    "type": "RULES_UPDATE",
                    "rules": {
                        "version": "R-BAD-OP",
                        "default": {"decision": "APPROVE", "reason": "NONE"},
                        "rules": [
                            {
                                "id": "R-VAGUE",
                                "priority": 1,
                                "enabled": True,
                                "text": "If the amount is around 5000, hold it for review as mule activity, and keep checking the rest.",
                            }
                        ],
                    },
                },
            )
            assert r4.status_code == 422 and r4.json() == {"error": "COMPILATION_FAILED"}

    asyncio.run(run())


def test_bool_int_traps_validation_precedence_and_verdict_edge_cases() -> None:
    async def run() -> None:
        async with _make_client() as client:
            # Bool traps on SESSION_START config fields
            for field_name in ("hold_capacity_per_hour", "gap_timeout_ms"):
                bad_cfg = _session_start("S-BOOL")
                bad_cfg["config"][field_name] = True
                r = await client.post("/decide", json=bad_cfg)
                assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

            bad_bal = _session_start("S-BOOL")
            bad_bal["config"]["accounts"][0]["balance"] = False
            r = await client.post("/decide", json=bad_bal)
            assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

            # Valid start
            assert (await client.post("/decide", json=_session_start("S-PREC", gap_ms=50))).status_code == 200

            # Bool trap on seq
            bad_seq = _transfer("S-PREC", 2, "2026-12-10T22:01:00+06:00")
            bad_seq["seq"] = True
            r = await client.post("/decide", json=bad_seq)
            assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

            # Precedence: MISSING_FIELD beats INVALID_FIELD on envelope
            miss_and_inv = _transfer("S-PREC", 2, "not-a-ts")
            del miss_and_inv["received_at"]
            r = await client.post("/decide", json=miss_and_inv)
            assert r.status_code == 400 and r.json() == {"error": "MISSING_FIELD"}

            # Process valid seq=2 and skip seq=3 by sending seq=4
            assert (await client.post("/decide", json=_transfer("S-PREC", 2, "2026-12-10T22:01:00+06:00", amount=1000))).status_code == 200
            assert (await client.post("/decide", json=_transfer("S-PREC", 4, "2026-12-10T22:03:00+06:00", amount=1000))).status_code == 200

            # Precedence: 400 validation errors happen BEFORE 409 PAYLOAD_MISMATCH or 409 STALE_SEQ!
            # Different amount=9999 AND unknown account at already-processed seq=2 -> 400 UNKNOWN_ACCOUNT, not 409!
            bad_at_2 = _transfer("S-PREC", 2, "2026-12-10T22:01:00+06:00", amount=9999, account_id="A-NOPE")
            r = await client.post("/decide", json=bad_at_2)
            assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_ACCOUNT"}

            # Invalid field at stale seq=3 -> 400 INVALID_FIELD, not 409 STALE_SEQ!
            bad_at_3 = _transfer("S-PREC", 3, "2026-12-10T22:02:00+06:00", amount=-5)
            r = await client.post("/decide", json=bad_at_3)
            assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

            # Bool trap on ANALYST_VERDICT ref_seq
            bad_verdict = {
                "session_id": "S-PREC",
                "seq": 5,
                "ts": "2026-12-10T22:04:00+06:00",
                "received_at": "2026-12-10T22:04:00+06:00",
                "type": "ANALYST_VERDICT",
                "ref_seq": True,
                "verdict": "FRAUD",
            }
            r = await client.post("/decide", json=bad_verdict)
            assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

            # ANALYST_VERDICT referencing unknown/non-existent ref_seq=999 and non-HOLD ref_seq=2 -> clean 200 ACK
            for ref in (999, 2):
                v_ev = {
                    "session_id": "S-PREC",
                    "seq": 5 if ref == 999 else 6,
                    "ts": f"2026-12-10T22:0{4 if ref == 999 else 5}:00+06:00",
                    "received_at": f"2026-12-10T22:0{4 if ref == 999 else 5}:00+06:00",
                    "type": "ANALYST_VERDICT",
                    "ref_seq": ref,
                    "verdict": "LEGIT",
                }
                rv = await client.post("/decide", json=v_ev)
                assert rv.status_code == 200 and rv.json()["decision"] == "ACK"

    asyncio.run(run())
