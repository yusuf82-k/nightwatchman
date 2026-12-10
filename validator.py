from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone
from typing import Any

DHAKA_TZ = timezone(timedelta(hours=6))

VALID_EVENT_TYPES = {
    "ANALYST_VERDICT",
    "BENEFICIARY_ADD",
    "BILL_PAY",
    "CARD_TXN",
    "DEVICE_CHANGE",
    "LOGIN",
    "MFS_CASHOUT",
    "PASSWORD_RESET",
    "REMITTANCE_IN",
    "RULES_UPDATE",
    "SALARY_CREDIT",
    "SESSION_END",
    "SESSION_START",
    "SIM_SWAP",
    "TRANSFER",
}

MONEY_IN_TYPES = {"SALARY_CREDIT", "REMITTANCE_IN"}
MONEY_OUT_TYPES = {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
MONEY_TYPES = MONEY_IN_TYPES | MONEY_OUT_TYPES

CUSTOMER_REQUIRED_TYPES = {
    "BENEFICIARY_ADD",
    "BILL_PAY",
    "CARD_TXN",
    "DEVICE_CHANGE",
    "LOGIN",
    "MFS_CASHOUT",
    "PASSWORD_RESET",
    "REMITTANCE_IN",
    "SALARY_CREDIT",
    "SIM_SWAP",
    "TRANSFER",
}

VALID_SEGMENTS = {"STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"}
VALID_AGE_BANDS = {"18-25", "26-35", "36-45", "46-59", "60+"}
VALID_RAILS = {"NPSB", "BEFTN", "RTGS", "INTERNAL"}
VALID_ENTRY_MODES = {"ONLINE", "POS"}
VALID_VERDICTS = {"FRAUD", "LEGIT"}
VALID_DECISIONS = {"APPROVE", "HOLD", "DECLINE"}
VALID_REASONS = {
    "ACCOUNT_TAKEOVER",
    "MULE_ACTIVITY",
    "SOCIAL_ENGINEERING_SCAM",
    "CARD_TESTING",
    "DORMANT_REACTIVATION",
    "NONE",
}

_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2})$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ValidationError(Exception):
    """Raised when an incoming request fails schema or domain validation."""

    def __init__(self, status_code: int, error_code: str) -> None:
        super().__init__(error_code)
        self.status_code = status_code
        self.error_code = error_code


def is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def parse_timestamp(val: Any) -> datetime:
    if not isinstance(val, str):
        raise ValidationError(400, "INVALID_FIELD")
    if not _TS_RE.match(val):
        raise ValidationError(400, "INVALID_FIELD")
    try:
        dt = datetime.fromisoformat(val)
    except ValueError as exc:
        raise ValidationError(400, "INVALID_FIELD") from exc
    if dt.tzinfo is None:
        raise ValidationError(400, "INVALID_FIELD")
    return dt.astimezone(DHAKA_TZ)


def parse_date(val: Any) -> date:
    if not isinstance(val, str) or not _DATE_RE.match(val):
        raise ValidationError(400, "INVALID_FIELD")
    try:
        return date.fromisoformat(val)
    except ValueError as exc:
        raise ValidationError(400, "INVALID_FIELD") from exc


def _require_key(obj: dict[str, Any], key: str) -> Any:
    if key not in obj or obj[key] is None:
        raise ValidationError(400, "MISSING_FIELD")
    return obj[key]


def _require_str(obj: dict[str, Any], key: str, allow_empty: bool = False) -> str:
    val = _require_key(obj, key)
    if not isinstance(val, str):
        raise ValidationError(400, "INVALID_FIELD")
    if not allow_empty and val == "":
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_int(
    obj: dict[str, Any],
    key: str,
    min_value: int | None = None,
) -> int:
    val = _require_key(obj, key)
    if not is_strict_int(val):
        raise ValidationError(400, "INVALID_FIELD")
    if min_value is not None and val < min_value:
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_bool(obj: dict[str, Any], key: str) -> bool:
    val = _require_key(obj, key)
    if not isinstance(val, bool):
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_enum(obj: dict[str, Any], key: str, allowed: set[str]) -> str:
    val = _require_str(obj, key)
    if val not in allowed:
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _require_dict(obj: dict[str, Any], key: str) -> dict[str, Any]:
    val = _require_key(obj, key)
    if not isinstance(val, dict):
        raise ValidationError(400, "INVALID_FIELD")
    return val


def _validate_customer(customer: dict[str, Any]) -> None:
    _require_str(customer, "id")
    _require_enum(customer, "segment", VALID_SEGMENTS)
    _require_enum(customer, "age_band", VALID_AGE_BANDS)
    _require_int(customer, "account_age_days", min_value=0)
    _require_int(customer, "last_active_days", min_value=0)
    _require_int(customer, "avg_monthly_out", min_value=0)
    _require_str(customer, "home_geo")


def _validate_ruleset(ruleset: dict[str, Any]) -> None:
    _require_str(ruleset, "version")
    default = _require_dict(ruleset, "default")
    _require_enum(default, "decision", VALID_DECISIONS)
    _require_enum(default, "reason", VALID_REASONS)
    rules = _require_key(ruleset, "rules")
    if not isinstance(rules, list):
        raise ValidationError(400, "INVALID_FIELD")
    for item in rules:
        if not isinstance(item, dict):
            raise ValidationError(400, "INVALID_FIELD")
        _require_str(item, "id")
        _require_int(item, "priority")
        _require_bool(item, "enabled")
        _require_str(item, "text", allow_empty=True)


def _validate_config(config: dict[str, Any]) -> None:
    ns = _require_key(config, "night_start")
    ne = _require_key(config, "night_end")
    parse_timestamp(ns)
    parse_timestamp(ne)
    _require_int(config, "hold_capacity_per_hour", min_value=0)
    _require_int(config, "gap_timeout_ms", min_value=0)
    accounts = _require_key(config, "accounts")
    if not isinstance(accounts, list):
        raise ValidationError(400, "INVALID_FIELD")
    for acc in accounts:
        if not isinstance(acc, dict):
            raise ValidationError(400, "INVALID_FIELD")
        _require_str(acc, "account_id")
        _require_str(acc, "customer_id")
        _require_int(acc, "balance", min_value=0)
    rules = _require_dict(config, "rules")
    _validate_ruleset(rules)


def validate_envelope(payload: Any) -> tuple[str, int, str, datetime, datetime]:
    """Validate envelope fields in strict precedence before session lookup or state mutation."""
    if not isinstance(payload, dict):
        raise ValidationError(400, "MALFORMED_JSON")

    # 1. MISSING_FIELD across all required envelope keys
    for key in ("session_id", "seq", "type", "ts", "received_at"):
        _require_key(payload, key)

    # 2. INVALID_FIELD across envelope types/values
    session_id = _require_str(payload, "session_id")
    seq = _require_int(payload, "seq", min_value=1)

    ev_type_raw = payload["type"]
    if not isinstance(ev_type_raw, str):
        raise ValidationError(400, "INVALID_FIELD")

    ts_dt = parse_timestamp(payload["ts"])
    recv_dt = parse_timestamp(payload["received_at"])

    # 3. UNKNOWN_TYPE
    if ev_type_raw not in VALID_EVENT_TYPES:
        raise ValidationError(400, "UNKNOWN_TYPE")

    return session_id, seq, ev_type_raw, ts_dt, recv_dt


def validate_event_body(
    payload: dict[str, Any],
    ev_type: str,
    known_accounts: set[str] | None = None,
) -> None:
    """Validate type-specific fields and account existence."""
    if ev_type in CUSTOMER_REQUIRED_TYPES:
        customer = _require_dict(payload, "customer")
        _validate_customer(customer)

    if ev_type == "SESSION_START":
        config = _require_dict(payload, "config")
        _validate_config(config)
        return

    if ev_type == "SESSION_END":
        return

    if ev_type == "RULES_UPDATE":
        rules = _require_dict(payload, "rules")
        _validate_ruleset(rules)
        return

    if ev_type == "ANALYST_VERDICT":
        _require_int(payload, "ref_seq", min_value=1)
        _require_enum(payload, "verdict", VALID_VERDICTS)
        return

    if ev_type == "LOGIN":
        _require_str(payload, "device_id")
        _require_str(payload, "geo")
        _require_bool(payload, "success")
        return

    if ev_type == "DEVICE_CHANGE":
        _require_str(payload, "old_device_id")
        _require_str(payload, "new_device_id")
        return

    if ev_type == "SIM_SWAP":
        return

    if ev_type == "PASSWORD_RESET":
        _require_str(payload, "device_id")
        _require_str(payload, "method")
        return

    if ev_type == "BENEFICIARY_ADD":
        ben = _require_dict(payload, "beneficiary")
        _require_str(ben, "account_id")
        _require_str(ben, "bank")
        _require_str(ben, "name")
        return

    if ev_type in MONEY_TYPES:
        account_id = _require_str(payload, "account_id")
        _require_int(payload, "amount", min_value=1)

        if ev_type == "SALARY_CREDIT":
            _require_str(payload, "source")
        elif ev_type == "REMITTANCE_IN":
            _require_str(payload, "source_country")
        elif ev_type == "BILL_PAY":
            _require_str(payload, "biller_category")
        elif ev_type == "CARD_TXN":
            _require_str(payload, "card_id")
            _require_enum(payload, "entry_mode", VALID_ENTRY_MODES)
            merchant = _require_dict(payload, "merchant")
            _require_str(merchant, "id")
            _require_str(merchant, "category")
            _require_str(merchant, "country")
        elif ev_type == "MFS_CASHOUT":
            _require_str(payload, "agent_id")
            _require_str(payload, "geo")
            if "memo" in payload and payload["memo"] is not None:
                if not isinstance(payload["memo"], str):
                    raise ValidationError(400, "INVALID_FIELD")
        elif ev_type == "TRANSFER":
            rail = _require_enum(payload, "rail", VALID_RAILS)
            _require_str(payload, "device_id")
            _require_str(payload, "geo")
            cp = _require_dict(payload, "counterparty")
            cp_acc = _require_str(cp, "account_id")
            _require_str(cp, "bank")
            _require_str(cp, "name")
            if "first_seen" not in cp:
                raise ValidationError(400, "MISSING_FIELD")
            if cp["first_seen"] is not None:
                parse_date(cp["first_seen"])
            if "memo" in payload and payload["memo"] is not None:
                if not isinstance(payload["memo"], str):
                    raise ValidationError(400, "INVALID_FIELD")

            if known_accounts is not None:
                if account_id not in known_accounts:
                    raise ValidationError(400, "UNKNOWN_ACCOUNT")
                if rail == "INTERNAL" and cp_acc not in known_accounts:
                    raise ValidationError(400, "UNKNOWN_ACCOUNT")
            return

        if known_accounts is not None and account_id not in known_accounts:
            raise ValidationError(400, "UNKNOWN_ACCOUNT")
