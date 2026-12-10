from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from feature_engine import HistoryRecord, compute_fact
from rule_compiler import CompiledRuleset, eval_condition
from validator import MONEY_IN_TYPES, MONEY_TYPES


@dataclass(slots=True)
class AccountState:
    account_id: str
    customer_id: str
    available_balance: int
    frozen: bool = False


@dataclass(slots=True)
class OpenHold:
    seq: int
    ev_type: str
    account_id: str
    amount: int
    internal_cp_account_id: str | None = None
    resolved: bool = False


ACK_BODY: dict[str, Any] = {
    "decision": "ACK",
    "reason_codes": ["NONE"],
    "matched_rules": [],
    "actions": [],
}


@dataclass(slots=True)
class BankLedger:
    accounts: dict[str, AccountState]
    hold_capacity_per_hour: int
    ruleset: CompiledRuleset
    history: list[HistoryRecord] = field(default_factory=list)
    events_by_seq: dict[int, HistoryRecord] = field(default_factory=dict)
    open_holds: dict[int, OpenHold] = field(default_factory=dict)
    holds_by_hour: dict[str, int] = field(default_factory=dict)
    confirmed_fraud_payees: set[str] = field(default_factory=set)

    def _record_event(self, seq: int, ev_type: str, ts_dt: datetime, payload: dict[str, Any]) -> None:
        rec = HistoryRecord(
            seq=seq,
            ev_type=ev_type,
            ts_epoch=int(ts_dt.timestamp()),
            ts_dt=ts_dt,
            payload=payload,
        )
        self.history.append(rec)
        self.events_by_seq[seq] = rec

    def process_event(
        self,
        seq: int,
        ev_type: str,
        ts_dt: datetime,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute a validated, in-order event against the session bank state."""
        if ev_type not in MONEY_TYPES:
            if ev_type == "ANALYST_VERDICT":
                self._apply_analyst_verdict(payload)
            self._record_event(seq, ev_type, ts_dt, payload)
            return dict(ACK_BODY)

        account_id = payload["account_id"]
        amount = payload["amount"]
        acc = self.accounts[account_id]

        # Step 1: Money coming in
        if ev_type in MONEY_IN_TYPES:
            acc.available_balance += amount
            self._record_event(seq, ev_type, ts_dt, payload)
            return {
                "decision": "APPROVE",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
                "balance_after": acc.available_balance,
                "explanation": f"APPROVE {ev_type} credit of {amount}; balance_after={acc.available_balance}.",
            }

        # Step 2: Frozen account
        if acc.frozen:
            self._record_event(seq, ev_type, ts_dt, payload)
            return {
                "decision": "DECLINE",
                "reason_codes": ["ACCOUNT_FROZEN"],
                "matched_rules": [],
                "actions": [],
                "balance_after": acc.available_balance,
                "explanation": f"DECLINE {ev_type} of {amount}: account {account_id} is frozen.",
            }

        # Step 3: Insufficient funds
        if acc.available_balance < amount:
            self._record_event(seq, ev_type, ts_dt, payload)
            return {
                "decision": "DECLINE",
                "reason_codes": ["INSUFFICIENT_FUNDS"],
                "matched_rules": [],
                "actions": [],
                "balance_after": acc.available_balance,
                "explanation": (
                    f"DECLINE {ev_type} of {amount}: available balance "
                    f"{acc.available_balance} is lower than {amount}."
                ),
            }

        # Step 4: Rule engine
        ts_epoch = int(ts_dt.timestamp())
        balance_before = acc.available_balance

        def compute_fn(name: str) -> Any:
            return compute_fact(
                name,
                payload,
                ts_dt,
                ts_epoch,
                balance_before,
                self.confirmed_fraud_payees,
                self.history,
            )

        eval_cache: dict[str, Any] = {}
        facts_out: dict[str, Any] = {}
        for fact_name in self.ruleset.active_fact_names:
            val = compute_fn(fact_name)
            eval_cache[fact_name] = val
            facts_out[fact_name] = val

        matched_rules: list[str] = []
        matched_decisions: list[str] = []
        matched_reasons: list[str] = []
        any_freeze = False

        for rule in self.ruleset.rules:
            if eval_condition(rule.when, payload, eval_cache, compute_fn):
                matched_rules.append(rule.id)
                matched_decisions.append(rule.decision)
                matched_reasons.append(rule.reason)
                if rule.decision == "DECLINE" and rule.freeze:
                    any_freeze = True
                if rule.stop:
                    break

        if matched_rules:
            if "DECLINE" in matched_decisions:
                decision = "DECLINE"
            elif "HOLD" in matched_decisions:
                decision = "HOLD"
            else:
                decision = "APPROVE"

            reason_codes: list[str] = []
            for rc in matched_reasons:
                if rc != "NONE" and rc not in reason_codes:
                    reason_codes.append(rc)
            if not reason_codes:
                reason_codes = ["NONE"]
        else:
            decision = self.ruleset.default_decision
            reason_codes = [self.ruleset.default_reason]

        # Step 5: Hold capacity
        if decision == "HOLD":
            hour_key = ts_dt.strftime("%Y-%m-%dT%H")
            used = self.holds_by_hour.get(hour_key, 0)
            if used >= self.hold_capacity_per_hour:
                decision = "APPROVE"
                reason_codes = ["HOLD_CAPACITY_EXCEEDED"]
            else:
                self.holds_by_hour[hour_key] = used + 1

        # Step 6: Freeze
        if decision == "DECLINE" and any_freeze:
            actions: list[dict[str, str]] = [{"type": "FREEZE", "account_id": account_id}]
            acc.frozen = True
        else:
            actions = []

        # Step 7: Apply and store
        internal_cp: str | None = None
        if ev_type == "TRANSFER" and payload.get("rail") == "INTERNAL":
            internal_cp = payload["counterparty"]["account_id"]

        if decision == "APPROVE":
            acc.available_balance -= amount
            if internal_cp is not None:
                self.accounts[internal_cp].available_balance += amount
        elif decision == "HOLD":
            acc.available_balance -= amount
            self.open_holds[seq] = OpenHold(
                seq=seq,
                ev_type=ev_type,
                account_id=account_id,
                amount=amount,
                internal_cp_account_id=internal_cp,
            )

        self._record_event(seq, ev_type, ts_dt, payload)

        facts_str = ", ".join(f"{k}={_fmt_fact(v)}" for k, v in facts_out.items())
        rule_str = ", ".join(matched_rules) if matched_rules else "default"
        reason_str = ", ".join(reason_codes)
        explanation = f"{decision} by {rule_str} ({reason_str})"
        if facts_str:
            explanation += f"; facts: {facts_str}"
        explanation += "."

        return {
            "decision": decision,
            "reason_codes": reason_codes,
            "matched_rules": matched_rules,
            "actions": actions,
            "balance_after": acc.available_balance,
            "facts": facts_out,
            "explanation": explanation,
        }

    def _apply_analyst_verdict(self, payload: dict[str, Any]) -> None:
        ref_seq = payload["ref_seq"]
        verdict = payload["verdict"]

        ref_rec = self.events_by_seq.get(ref_seq)
        if verdict == "FRAUD" and ref_rec is not None and ref_rec.ev_type == "TRANSFER":
            cp_acc = ref_rec.payload["counterparty"]["account_id"]
            self.confirmed_fraud_payees.add(cp_acc)

        hold = self.open_holds.get(ref_seq)
        if hold is not None and not hold.resolved:
            hold.resolved = True
            if verdict == "FRAUD":
                self.accounts[hold.account_id].available_balance += hold.amount
            elif verdict == "LEGIT":
                if hold.internal_cp_account_id is not None:
                    self.accounts[hold.internal_cp_account_id].available_balance += hold.amount


def _fmt_fact(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)
