from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Callable

from validator import MONEY_OUT_TYPES

OUTGOING_TYPES = MONEY_OUT_TYPES  # TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY

BUILTIN_FACTS = {
    "account.balance",
    "txn.hour",
    "txn.geo_is_home",
    "txn.amount_pct_of_monthly_avg",
    "counterparty.is_new",
    "counterparty.first_seen_days",
    "counterparty.confirmed_fraud",
    "counterparty.mins_since_beneficiary_add",
}


@dataclass(slots=True)
class HistoryRecord:
    seq: int
    ev_type: str
    ts_epoch: int
    ts_dt: datetime
    payload: dict[str, Any]


def get_nested(obj: dict[str, Any], dotted_path: str) -> Any:
    """Resolve a dotted path inside a dict; returns None if absent or null."""
    cur: Any = obj
    for part in dotted_path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
        if cur is None:
            return None
    return cur


def resolve_event_field(event: dict[str, Any], fact_name: str) -> Any:
    if not fact_name.startswith("event."):
        return None
    return get_nested(event, fact_name[6:])


def _typed_value(val: Any) -> tuple[str, Any] | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return ("bool", val)
    if isinstance(val, int):
        return ("int", val)
    if isinstance(val, str):
        return ("str", val)
    return (type(val).__name__, str(val))


def _key_account(ev: dict[str, Any]) -> Any:
    return get_nested(ev, "account_id")


def _key_customer(ev: dict[str, Any]) -> Any:
    return get_nested(ev, "customer.id")


def _key_card(ev: dict[str, Any]) -> Any:
    return get_nested(ev, "card_id")


def _key_device(ev: dict[str, Any]) -> Any:
    return get_nested(ev, "device_id")


def _key_cp_account(ev: dict[str, Any]) -> Any:
    return get_nested(ev, "counterparty.account_id")


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    kind: str  # "count", "sum", "max", "distinct", "mins_since", "latest_field"
    event_types: frozenset[str]
    key_fn: Callable[[dict[str, Any]], Any]
    window_mins: int | None = None
    include_current: bool = False
    filter_fn: Callable[[dict[str, Any]], bool] | None = None
    value_path: str | None = None
    default: Any = 0


def _build_feature_specs() -> dict[str, FeatureSpec]:
    specs: dict[str, FeatureSpec] = {
        "f.agents_90m": FeatureSpec(
            kind="distinct",
            event_types=frozenset({"MFS_CASHOUT"}),
            key_fn=_key_account,
            window_mins=90,
            include_current=True,
            value_path="agent_id",
            default=0,
        ),
        "f.bills_20m": FeatureSpec(
            kind="count",
            event_types=frozenset({"BILL_PAY"}),
            key_fn=_key_account,
            window_mins=20,
            default=0,
        ),
        "f.card_30m": FeatureSpec(
            kind="count",
            event_types=frozenset({"CARD_TXN"}),
            key_fn=_key_card,
            window_mins=30,
            default=0,
        ),
        "f.card_cnt_5m": FeatureSpec(
            kind="count",
            event_types=frozenset({"CARD_TXN"}),
            key_fn=_key_card,
            window_mins=5,
            default=0,
        ),
        "f.card_count_10m": FeatureSpec(
            kind="count",
            event_types=frozenset({"CARD_TXN"}),
            key_fn=_key_card,
            window_mins=10,
            default=0,
        ),
        "f.card_max_120m": FeatureSpec(
            kind="max",
            event_types=frozenset({"CARD_TXN"}),
            key_fn=_key_card,
            window_mins=120,
            include_current=True,
            value_path="amount",
            default=None,
        ),
        "f.card_max_30m": FeatureSpec(
            kind="max",
            event_types=frozenset({"CARD_TXN"}),
            key_fn=_key_card,
            window_mins=30,
            value_path="amount",
            default=None,
        ),
        "f.card_txn_15m": FeatureSpec(
            kind="count",
            event_types=frozenset({"CARD_TXN"}),
            key_fn=_key_card,
            window_mins=15,
            default=0,
        ),
        "f.cash_count_60m": FeatureSpec(
            kind="count",
            event_types=frozenset({"MFS_CASHOUT"}),
            key_fn=_key_customer,
            window_mins=60,
            default=0,
        ),
        "f.cash_max_45m": FeatureSpec(
            kind="max",
            event_types=frozenset({"MFS_CASHOUT"}),
            key_fn=_key_account,
            window_mins=45,
            value_path="amount",
            default=None,
        ),
        "f.cashouts_10m": FeatureSpec(
            kind="count",
            event_types=frozenset({"MFS_CASHOUT"}),
            key_fn=_key_account,
            window_mins=10,
            default=0,
        ),
        "f.cp_senders_30m": FeatureSpec(
            kind="distinct",
            event_types=frozenset({"TRANSFER"}),
            key_fn=_key_cp_account,
            window_mins=30,
            include_current=True,
            value_path="account_id",
            default=0,
        ),
        "f.cust_amt_60m": FeatureSpec(
            kind="sum",
            event_types=frozenset({"TRANSFER", "LOGIN"}),
            key_fn=_key_customer,
            window_mins=60,
            value_path="amount",
            default=0,
        ),
        "f.dev_big_60m": FeatureSpec(
            kind="count",
            event_types=frozenset({"TRANSFER", "MFS_CASHOUT"}),
            key_fn=_key_device,
            window_mins=60,
            filter_fn=lambda ev: _is_strict_int(ev.get("amount")) and ev["amount"] >= 10000,
            default=0,
        ),
        "f.dev_fail_30m": FeatureSpec(
            kind="count",
            event_types=frozenset({"LOGIN"}),
            key_fn=_key_device,
            window_mins=30,
            filter_fn=lambda ev: ev.get("success") is False,
            default=0,
        ),
        "f.dev_people_60m": FeatureSpec(
            kind="distinct",
            event_types=frozenset({"LOGIN", "TRANSFER"}),
            key_fn=_key_device,
            window_mins=60,
            value_path="customer.id",
            default=0,
        ),
        "f.devices_60m": FeatureSpec(
            kind="distinct",
            event_types=frozenset({"LOGIN"}),
            key_fn=_key_customer,
            window_mins=60,
            value_path="device_id",
            default=0,
        ),
        "f.failed_25m": FeatureSpec(
            kind="count",
            event_types=frozenset({"LOGIN"}),
            key_fn=_key_customer,
            window_mins=25,
            filter_fn=lambda ev: ev.get("success") is False,
            default=0,
        ),
        "f.last_memo": FeatureSpec(
            kind="latest_field",
            event_types=frozenset({"TRANSFER"}),
            key_fn=_key_account,
            value_path="memo",
            default=None,
        ),
        "f.last_out_memo": FeatureSpec(
            kind="latest_field",
            event_types=frozenset({"TRANSFER", "MFS_CASHOUT"}),
            key_fn=_key_account,
            value_path="memo",
            default=None,
        ),
        "f.last_reset_method": FeatureSpec(
            kind="latest_field",
            event_types=frozenset({"PASSWORD_RESET"}),
            key_fn=_key_customer,
            value_path="method",
            default=None,
        ),
        "f.mins_since_device_change": FeatureSpec(
            kind="mins_since",
            event_types=frozenset({"DEVICE_CHANGE"}),
            key_fn=_key_customer,
            default=None,
        ),
        "f.mins_since_fail": FeatureSpec(
            kind="mins_since",
            event_types=frozenset({"LOGIN"}),
            key_fn=_key_customer,
            filter_fn=lambda ev: ev.get("success") is False,
            default=None,
        ),
        "f.mins_since_login": FeatureSpec(
            kind="mins_since",
            event_types=frozenset({"LOGIN"}),
            key_fn=_key_customer,
            filter_fn=lambda ev: ev.get("success") is True,
            default=None,
        ),
        "f.mins_since_out": FeatureSpec(
            kind="mins_since",
            event_types=frozenset(OUTGOING_TYPES),
            key_fn=_key_account,
            default=None,
        ),
        "f.mins_since_reset": FeatureSpec(
            kind="mins_since",
            event_types=frozenset({"PASSWORD_RESET"}),
            key_fn=_key_customer,
            default=None,
        ),
        "f.mins_since_sim_swap": FeatureSpec(
            kind="mins_since",
            event_types=frozenset({"SIM_SWAP"}),
            key_fn=_key_customer,
            default=None,
        ),
        "f.new_device": FeatureSpec(
            kind="latest_field",
            event_types=frozenset({"DEVICE_CHANGE"}),
            key_fn=_key_customer,
            value_path="new_device_id",
            default=None,
        ),
        "f.out_cnt_60m": FeatureSpec(
            kind="count",
            event_types=frozenset(OUTGOING_TYPES),
            key_fn=_key_account,
            window_mins=60,
            default=0,
        ),
        "f.out_new_sum_90m": FeatureSpec(
            kind="sum",
            event_types=frozenset({"TRANSFER"}),
            key_fn=_key_account,
            window_mins=90,
            filter_fn=lambda ev: get_nested(ev, "counterparty.first_seen") is None,
            value_path="amount",
            default=0,
        ),
        "f.out_sum_30m_inc": FeatureSpec(
            kind="sum",
            event_types=frozenset(OUTGOING_TYPES),
            key_fn=_key_account,
            window_mins=30,
            include_current=True,
            value_path="amount",
            default=0,
        ),
        "f.payers_60m": FeatureSpec(
            kind="distinct",
            event_types=frozenset({"TRANSFER"}),
            key_fn=_key_cp_account,
            window_mins=60,
            value_path="account_id",
            default=0,
        ),
        "f.senders_15m": FeatureSpec(
            kind="distinct",
            event_types=frozenset({"TRANSFER"}),
            key_fn=_key_cp_account,
            window_mins=15,
            include_current=True,
            value_path="account_id",
            default=0,
        ),
        "f.senders_to_cp_60m": FeatureSpec(
            kind="distinct",
            event_types=frozenset({"TRANSFER"}),
            key_fn=_key_cp_account,
            window_mins=60,
            include_current=True,
            value_path="account_id",
            default=0,
        ),
        "f.small_card_10m": FeatureSpec(
            kind="count",
            event_types=frozenset({"CARD_TXN"}),
            key_fn=_key_card,
            window_mins=10,
            filter_fn=lambda ev: _is_strict_int(ev.get("amount")) and ev["amount"] <= 100,
            default=0,
        ),
        "f.tr_max_60m": FeatureSpec(
            kind="max",
            event_types=frozenset({"TRANSFER"}),
            key_fn=_key_account,
            window_mins=60,
            value_path="amount",
            default=None,
        ),
    }

    for n in (20, 30, 45, 60):
        specs[f"f.failed_logins_{n}m"] = FeatureSpec(
            kind="count",
            event_types=frozenset({"LOGIN"}),
            key_fn=_key_customer,
            window_mins=n,
            filter_fn=lambda ev: ev.get("success") is False,
            default=0,
        )

    for n in (10, 15, 20, 25, 30):
        specs[f"f.out_count_{n}m"] = FeatureSpec(
            kind="count",
            event_types=frozenset(OUTGOING_TYPES),
            key_fn=_key_account,
            window_mins=n,
            default=0,
        )

    for n in (15, 30, 60, 90):
        specs[f"f.out_sum_{n}m"] = FeatureSpec(
            kind="sum",
            event_types=frozenset(OUTGOING_TYPES),
            key_fn=_key_account,
            window_mins=n,
            value_path="amount",
            default=0,
        )

    return specs


FEATURE_SPECS: dict[str, FeatureSpec] = _build_feature_specs()
KNOWN_FEATURES: set[str] = set(FEATURE_SPECS.keys())


def compute_builtin_fact(
    name: str,
    event: dict[str, Any],
    ts_dt: datetime,
    ts_epoch: int,
    available_balance: int | None,
    confirmed_fraud_payees: set[str],
    history: list[HistoryRecord],
) -> Any:
    ev_type = event.get("type")
    is_money_out = ev_type in MONEY_OUT_TYPES

    if name == "account.balance":
        return available_balance if is_money_out else None

    if name == "txn.hour":
        return ts_dt.hour if is_money_out else None

    if name == "txn.geo_is_home":
        if not is_money_out:
            return None
        geo = event.get("geo")
        home_geo = get_nested(event, "customer.home_geo")
        if geo is None or home_geo is None:
            return None
        return geo == home_geo

    if name == "txn.amount_pct_of_monthly_avg":
        if not is_money_out:
            return None
        amount = event.get("amount")
        avg_out = get_nested(event, "customer.avg_monthly_out")
        if not _is_strict_int(amount) or not _is_strict_int(avg_out):
            return None
        return (amount * 100) // max(1, avg_out)

    if ev_type != "TRANSFER":
        if name in {
            "counterparty.is_new",
            "counterparty.first_seen_days",
            "counterparty.confirmed_fraud",
            "counterparty.mins_since_beneficiary_add",
        }:
            return None

    if name == "counterparty.is_new":
        cp = event.get("counterparty")
        if not isinstance(cp, dict):
            return None
        return cp.get("first_seen") is None

    if name == "counterparty.first_seen_days":
        first_seen = get_nested(event, "counterparty.first_seen")
        if not isinstance(first_seen, str):
            return None
        return (ts_dt.date() - date.fromisoformat(first_seen)).days

    if name == "counterparty.confirmed_fraud":
        cp_acc = get_nested(event, "counterparty.account_id")
        if cp_acc is None:
            return None
        return cp_acc in confirmed_fraud_payees

    if name == "counterparty.mins_since_beneficiary_add":
        cust_id = _key_customer(event)
        cp_acc = _key_cp_account(event)
        if cust_id is None or cp_acc is None:
            return None
        for rec in reversed(history):
            if rec.ev_type == "BENEFICIARY_ADD":
                if (
                    _key_customer(rec.payload) == cust_id
                    and get_nested(rec.payload, "beneficiary.account_id") == cp_acc
                ):
                    return (ts_epoch - rec.ts_epoch) // 60
        return None

    return None


def compute_feature(
    name: str,
    event: dict[str, Any],
    ts_epoch: int,
    history: list[HistoryRecord],
) -> Any:
    spec = FEATURE_SPECS.get(name)
    if spec is None:
        return None

    cur_key = spec.key_fn(event)
    if cur_key is None:
        return None

    if spec.kind == "mins_since":
        for rec in reversed(history):
            if rec.ev_type not in spec.event_types:
                continue
            if spec.key_fn(rec.payload) != cur_key:
                continue
            if spec.filter_fn is not None and not spec.filter_fn(rec.payload):
                continue
            return (ts_epoch - rec.ts_epoch) // 60
        return None

    if spec.kind == "latest_field":
        assert spec.value_path is not None
        for rec in reversed(history):
            if rec.ev_type not in spec.event_types:
                continue
            if spec.key_fn(rec.payload) != cur_key:
                continue
            if spec.filter_fn is not None and not spec.filter_fn(rec.payload):
                continue
            return get_nested(rec.payload, spec.value_path)
        return None

    assert spec.window_mins is not None
    window_start = ts_epoch - spec.window_mins * 60

    candidates: list[dict[str, Any]] = []
    for rec in reversed(history):
        if rec.ts_epoch < window_start:
            break
        if rec.ts_epoch > ts_epoch:
            continue
        if rec.ev_type not in spec.event_types:
            continue
        if spec.key_fn(rec.payload) != cur_key:
            continue
        if spec.filter_fn is not None and not spec.filter_fn(rec.payload):
            continue
        candidates.append(rec.payload)

    if spec.include_current:
        cur_type = event.get("type")
        if cur_type in spec.event_types:
            if spec.filter_fn is None or spec.filter_fn(event):
                candidates.append(event)

    if spec.kind == "count":
        return len(candidates)

    if spec.kind == "sum":
        assert spec.value_path is not None
        total = 0
        for ev in candidates:
            val = get_nested(ev, spec.value_path)
            if _is_strict_int(val):
                total += val
        return total

    if spec.kind == "max":
        assert spec.value_path is not None
        best: int | None = None
        for ev in candidates:
            val = get_nested(ev, spec.value_path)
            if _is_strict_int(val):
                if best is None or val > best:
                    best = val
        return best

    if spec.kind == "distinct":
        assert spec.value_path is not None
        seen: set[tuple[str, Any]] = set()
        for ev in candidates:
            val = get_nested(ev, spec.value_path)
            tv = _typed_value(val)
            if tv is not None:
                seen.add(tv)
        return len(seen)

    return spec.default


def compute_fact(
    name: str,
    event: dict[str, Any],
    ts_dt: datetime,
    ts_epoch: int,
    available_balance: int | None,
    confirmed_fraud_payees: set[str],
    history: list[HistoryRecord],
) -> Any:
    if name.startswith("event."):
        return resolve_event_field(event, name)
    if name in BUILTIN_FACTS:
        return compute_builtin_fact(
            name,
            event,
            ts_dt,
            ts_epoch,
            available_balance,
            confirmed_fraud_payees,
            history,
        )
    if name in FEATURE_SPECS:
        return compute_feature(name, event, ts_epoch, history)
    return None
