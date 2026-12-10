from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

import httpx

from feature_engine import BUILTIN_FACTS, KNOWN_FEATURES, compute_fact


class CompilationError(Exception):
    """Raised when a rule text cannot be compiled into an AST."""


@dataclass(slots=True)
class CompiledRule:
    id: str
    priority: int
    enabled: bool
    when: dict[str, Any]
    decision: str
    reason: str
    freeze: bool
    stop: bool
    referenced_facts: set[str]


@dataclass(slots=True)
class CompiledRuleset:
    version: str
    default_decision: str
    default_reason: str
    rules: list[CompiledRule]  # sorted enabled rules
    active_fact_names: list[str]  # ordered, unique built-in + f.* facts read by enabled rules


_LLM_CACHE: dict[str, dict[str, Any]] = {}

_EVENT_TYPE_WORDS: dict[str, str] = {
    "login": "LOGIN",
    "log in": "LOGIN",
    "device change": "DEVICE_CHANGE",
    "sim swap": "SIM_SWAP",
    "password reset": "PASSWORD_RESET",
    "beneficiary add": "BENEFICIARY_ADD",
    "transfer": "TRANSFER",
    "mfs cash-out": "MFS_CASHOUT",
    "mfs cashout": "MFS_CASHOUT",
    "mfs cash out": "MFS_CASHOUT",
    "card payment": "CARD_TXN",
    "card transaction": "CARD_TXN",
    "card txn": "CARD_TXN",
    "bill payment": "BILL_PAY",
    "salary credit": "SALARY_CREDIT",
    "incoming remittance": "REMITTANCE_IN",
    "remittance": "REMITTANCE_IN",
    "analyst verdict": "ANALYST_VERDICT",
}

_SEGMENT_WORDS: dict[str, str] = {
    "student": "STUDENT",
    "students": "STUDENT",
    "salaried": "SALARIED",
    "business": "BUSINESS",
    "elderly": "ELDERLY",
    "expat family": "EXPAT_FAMILY",
    "expat_family": "EXPAT_FAMILY",
    "general": "GENERAL",
}

_AGE_BAND_WORDS: dict[str, str] = {
    "18-25": "18-25",
    "18 to 25": "18-25",
    "26-35": "26-35",
    "26 to 35": "26-35",
    "36-45": "36-45",
    "36 to 45": "36-45",
    "46-59": "46-59",
    "46 to 59": "46-59",
    "60+": "60+",
    "60 or more": "60+",
    "aged 60 or more": "60+",
    "60 and above": "60+",
}

_RAIL_WORDS: dict[str, str] = {
    "npsb": "NPSB",
    "beftn": "BEFTN",
    "rtgs": "RTGS",
    "internal": "INTERNAL",
}

_ENTRY_MODE_WORDS: dict[str, str] = {
    "online": "ONLINE",
    "pos": "POS",
    "point of sale": "POS",
    "point-of-sale": "POS",
}

_VERDICT_WORDS: dict[str, str] = {
    "fraud": "FRAUD",
    "legit": "LEGIT",
}

_REASON_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:as\s+an?\s+)?account\s+takeover\b", re.I), "ACCOUNT_TAKEOVER"),
    (re.compile(r"\b(?:as\s+(?:a\s+)?)?mule\s+activity\b", re.I), "MULE_ACTIVITY"),
    (re.compile(r"\b(?:as\s+(?:a\s+)?)?social\s+engineering\s+scam\b", re.I), "SOCIAL_ENGINEERING_SCAM"),
    (re.compile(r"\b(?:as\s+(?:a\s+)?)?card\s+testing\b", re.I), "CARD_TESTING"),
    (re.compile(r"\b(?:as\s+(?:a\s+)?)?dormant\s+reactivation\b", re.I), "DORMANT_REACTIVATION"),
    (re.compile(r"\b(?:with\s+)?no\s+fraud\s+reason\b", re.I), "NONE"),
]


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _same_json_type_eq(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return False
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, int) or isinstance(b, int):
        return _is_strict_int(a) and _is_strict_int(b) and a == b
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    return type(a) is type(b) and a == b


def eval_condition(
    node: dict[str, Any],
    event: dict[str, Any],
    fact_cache: dict[str, Any],
    compute_fn: Any,
) -> bool:
    """Evaluate a compiled condition AST node under strict Rule Language §1.3-1.4 semantics."""
    if "all" in node:
        return all(eval_condition(child, event, fact_cache, compute_fn) for child in node["all"])
    if "any" in node:
        return any(eval_condition(child, event, fact_cache, compute_fn) for child in node["any"])
    if "not" in node:
        return not eval_condition(node["not"], event, fact_cache, compute_fn)

    fact_name = node["fact"]
    op = node["op"]
    target = node.get("value")

    if fact_name not in fact_cache:
        fact_cache[fact_name] = compute_fn(fact_name)
    fact_val = fact_cache[fact_name]

    if op == "is_missing":
        return fact_val is None

    if fact_val is None:
        return False

    if op == "eq":
        return _same_json_type_eq(fact_val, target)
    if op == "neq":
        if type(fact_val) is not type(target):
            # In Python bool is subclass of int; handle explicitly
            return False
        if isinstance(fact_val, bool) != isinstance(target, bool):
            return False
        if target is None:
            return False
        return not _same_json_type_eq(fact_val, target)

    if op in {"gt", "gte", "lt", "lte"}:
        if not _is_strict_int(fact_val) or not _is_strict_int(target):
            return False
        if op == "gt":
            return fact_val > target
        if op == "gte":
            return fact_val >= target
        if op == "lt":
            return fact_val < target
        return fact_val <= target

    if op == "in":
        if not isinstance(target, list):
            return False
        return any(_same_json_type_eq(fact_val, elem) for elem in target)

    if op == "not_in":
        if not isinstance(target, list):
            return False
        return not any(_same_json_type_eq(fact_val, elem) for elem in target)

    if op == "contains_any":
        if not isinstance(fact_val, str) or not isinstance(target, list):
            return False
        if not target:
            return False
        norm_fact = unicodedata.normalize("NFC", fact_val).lower()
        for elem in target:
            if isinstance(elem, str):
                norm_elem = unicodedata.normalize("NFC", elem).lower()
                if norm_elem in norm_fact:
                    return True
        return False

    return False


def collect_referenced_facts(node: dict[str, Any], out: list[str] | None = None) -> list[str]:
    if out is None:
        out = []
    if "all" in node:
        for c in node["all"]:
            collect_referenced_facts(c, out)
    elif "any" in node:
        for c in node["any"]:
            collect_referenced_facts(c, out)
    elif "not" in node:
        collect_referenced_facts(node["not"], out)
    elif "fact" in node:
        f = node["fact"]
        if f not in out:
            out.append(f)
    return out


# ---------------------------------------------------------------------------
# Natural-English Rule Compiler
# ---------------------------------------------------------------------------

def _mask_quotes(text: str) -> tuple[str, list[str]]:
    """Replace double-quoted literals with __QSTR_i__ placeholders, keeping exact content."""
    # Convert typographic curly quotes outside/around strings only if unbalanced
    qstrings: list[str] = []
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ('"', "\u201c"):
            close_ch = '"' if ch == '"' else "\u201d"
            j = i + 1
            buf: list[str] = []
            while j < n and text[j] != close_ch and not (close_ch == "\u201d" and text[j] == '"'):
                if text[j] == "\\" and j + 1 < n:
                    buf.append(text[j + 1])
                    j += 2
                else:
                    buf.append(text[j])
                    j += 1
            if j < n:
                idx = len(qstrings)
                qstrings.append("".join(buf))
                out.append(f"__QSTR_{idx}__")
                i = j + 1
                continue
        out.append(ch)
        i += 1
    masked = "".join(out)
    masked = masked.replace("\u2019", "'").replace("\u2018", "'")
    masked = masked.replace("\u2013", "-").replace("\u2014", "-")
    return masked, qstrings


def _unmask_value(raw: str, qstrings: list[str], fact_hint: str | None = None) -> Any:
    s = raw.strip().rstrip(".")
    # Explicit typed literal: "the number 1", "the string __QSTR_0__", "the boolean true"
    m_num_type = re.match(r"^(?:the\s+)?number\s+(-?\d+)$", s, re.I)
    if m_num_type:
        return int(m_num_type.group(1))
    m_str_type = re.match(r"^(?:the\s+)?string\s+__QSTR_(\d+)__$", s, re.I)
    if m_str_type:
        return qstrings[int(m_str_type.group(1))]
    m_bool_type = re.match(r"^(?:the\s+)?boolean\s+(true|false)$", s, re.I)
    if m_bool_type:
        return m_bool_type.group(1).lower() == "true"

    m_q = re.fullmatch(r"__QSTR_(\d+)__", s)
    if m_q:
        return qstrings[int(m_q.group(1))]

    sl = s.lower()
    if sl == "true":
        return True
    if sl == "false":
        return False
    if sl == "null":
        return None

    m_int = re.match(r"^(-?\d+)(?:\s*(?:taka|minutes?|mins?|days?|times?|hours?|%|percent))?$", sl)
    if m_int and fact_hint != "event.customer.age_band":
        return int(m_int.group(1))

    # Published enums (case-insensitive plain words or exact enum strings)
    if fact_hint == "event.type" or sl in _EVENT_TYPE_WORDS:
        if sl in _EVENT_TYPE_WORDS:
            return _EVENT_TYPE_WORDS[sl]
    if fact_hint == "event.customer.segment" or sl in _SEGMENT_WORDS:
        if sl in _SEGMENT_WORDS:
            return _SEGMENT_WORDS[sl]
    if fact_hint == "event.customer.age_band" or sl in _AGE_BAND_WORDS:
        if sl in _AGE_BAND_WORDS:
            return _AGE_BAND_WORDS[sl]
    if fact_hint == "event.rail" or sl in _RAIL_WORDS:
        if sl in _RAIL_WORDS:
            return _RAIL_WORDS[sl]
    if fact_hint == "event.entry_mode" or sl in _ENTRY_MODE_WORDS:
        if sl in _ENTRY_MODE_WORDS:
            return _ENTRY_MODE_WORDS[sl]
    if fact_hint == "event.verdict" or sl in _VERDICT_WORDS:
        if sl in _VERDICT_WORDS:
            return _VERDICT_WORDS[sl]

    # Strip leading article for plain enum words like "a transfer" / "an elderly customer"
    sl_no_art = re.sub(r"^(?:an?|the)\s+", "", sl)
    sl_no_cust = re.sub(r"\s+customers?$", "", sl_no_art)
    for mapping in (_EVENT_TYPE_WORDS, _SEGMENT_WORDS, _AGE_BAND_WORDS, _RAIL_WORDS, _ENTRY_MODE_WORDS, _VERDICT_WORDS):
        if sl_no_art in mapping:
            return mapping[sl_no_art]
        if sl_no_cust in mapping:
            return mapping[sl_no_cust]

    return s


def _extract_stop_and_outcome(masked: str) -> tuple[str, str, str, bool, bool]:
    """Separate condition text, decision, reason, freeze, and stop flag."""
    text = re.sub(r"\s+", " ", masked).strip()

    # 1. Extract stop clause
    stop: bool | None = None
    stop_patterns = [
        (re.compile(r"(?:[.,;]\s*(?:and\s+)?|\s+)(?:once\s+(?:that|it)\s+matches,\s*|if\s+(?:that|it)\s+matches,\s*|when\s+(?:that|it)\s+matches,\s*)?(?:do\s+not|don't)\s+check\s+(?:any\s+)?further\s+rules\.?$", re.I), True),
        (re.compile(r"(?:[.,;]\s*(?:and\s+)?|\s+)(?:once\s+(?:that|it)\s+matches,\s*|if\s+(?:that|it)\s+matches,\s*|when\s+(?:that|it)\s+matches,\s*)?keep\s+checking\s+(?:the\s+rest|further\s+rules)\.?$", re.I), False),
    ]
    for pat, val in stop_patterns:
        m = pat.search(text)
        if m:
            stop = val
            text = text[: m.start()].strip().rstrip(",;.")
            break

    if stop is None:
        # Also allow stop clause right before a trailing sentence or at start
        for pat, val in [
            (re.compile(r"(?:do\s+not|don't)\s+check\s+(?:any\s+)?further\s+rules", re.I), True),
            (re.compile(r"keep\s+checking\s+(?:the\s+rest|further\s+rules)", re.I), False),
        ]:
            m = pat.search(text)
            if m:
                stop = val
                text = (text[: m.start()] + " " + text[m.end() :]).strip()
                break

    if stop is None:
        raise CompilationError("Missing stop clause")

    # 2. Extract outcome (either at start before when/if, or at end after then/comma)
    outcome_re = re.compile(
        r"\b(approve|hold|decline)\b(?:\s+(?:it|this(?:\s+\w+)?))?(?:\s+for\s+(?:the\s+)?(?:analysts|review))?",
        re.I,
    )
    matches = list(outcome_re.finditer(text))
    if not matches:
        raise CompilationError("Missing outcome decision")

    # Decide if outcome is leading or trailing
    first_m = matches[0]
    last_m = matches[-1]
    cond_text = ""
    outcome_text = ""

    if first_m.start() < 25 and re.match(r"^(?:then\s+)?(?:approve|hold|decline)\b", text, re.I):
        # Outcome first: "<outcome> when/if <cond>"
        split_m = re.search(r"\b(when|if)\b", text[first_m.end() :], re.I)
        if not split_m:
            raise CompilationError("Missing 'when'/'if' after leading outcome")
        split_pos = first_m.end() + split_m.start()
        outcome_text = text[:split_pos].strip()
        cond_text = text[first_m.end() + split_m.end() :].strip()
    else:
        # Condition first: "(If|When) <cond>,? (then)? <outcome>"
        outcome_start = last_m.start()
        prefix = text[:outcome_start].rstrip()
        m_then = re.search(r"(?:,\s*|\s+)then\s*$", prefix, re.I)
        if m_then:
            cond_text = prefix[: m_then.start()].strip()
        else:
            cond_text = prefix.rstrip(",;.").strip()
        outcome_text = text[outcome_start:].strip()
        cond_text = re.sub(r"^(?:if|when)\s+", "", cond_text, flags=re.I).strip()

    m_dec = outcome_re.search(outcome_text)
    if not m_dec:
        raise CompilationError("Missing decision word")
    decision = m_dec.group(1).upper()

    reason: str | None = None
    for pat, code in _REASON_PATTERNS:
        if pat.search(outcome_text):
            reason = code
            break
    if reason is None:
        raise CompilationError("Missing fraud reason")

    freeze = bool(re.search(r"\bfreeze\s+the\s+account\b", outcome_text, re.I))
    if decision != "DECLINE":
        freeze = False

    cond_text = cond_text.strip().rstrip(".")
    return cond_text, decision, reason, freeze, stop


def _mask_parens(text: str) -> tuple[str, list[str]]:
    """Mask parentheticals (...) so commas/'or' inside them don't split clauses."""
    parens: list[str] = []
    out: list[str] = []
    depth = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == "(":
            if depth == 0:
                start = i
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
            if depth == 0:
                idx = len(parens)
                parens.append(text[start : i + 1])
                out.append(f"__PAREN_{idx}__")
        elif depth == 0:
            out.append(ch)
    if depth != 0:
        return text, parens
    return "".join(out), parens


def _unmask_parens(text: str, parens: list[str]) -> str:
    return re.sub(r"__PAREN_(\d+)__", lambda m: parens[int(m.group(1))], text)


def _split_top_level_and_or(text: str) -> tuple[str | None, list[str]]:
    """Split on top-level structural ', and ', ' and ', ', or ', ' or ' while respecting
    both/either nesting, list clauses, and non-connective phrases ('or more', 'or less', etc.)."""
    s = text.strip()
    # Mask list clauses ("is one of: ...", "is none of: ...", "contains any of ...: ...")
    # and non-connective "or" phrases so we don't split inside them.
    protected: list[str] = []

    def _protect(pattern: str, src: str) -> str:
        def _repl(m: re.Match[str]) -> str:
            idx = len(protected)
            protected.append(m.group(0))
            return f"__PROT_{idx}__"
        return re.sub(pattern, _repl, src, flags=re.I)

    work = s
    work = _protect(
        r"\b(?:is\s+(?:one|none)\s+of(?:\s+these)?|contains\s+any\s+of(?:\s+these)?(?:\s*,\s*ignoring\s+case)?)\s*:\s*"
        r"(?:an\s+empty\s+list\s+of\s+values(?:\s*,\s*which\s+is\s+(?:never|always)\s+true)?|"
        r"(?:(?:the\s+(?:string|number|boolean)\s+)?(?:__QSTR_\d+__|[A-Za-z0-9_+-]+))"
        r"(?:\s*,\s*(?:the\s+(?:string|number|boolean)\s+)?(?:__QSTR_\d+__|[A-Za-z0-9_+-]+))*"
        r"(?:\s*(?:,\s*)?(?:and|or)\s+(?:the\s+(?:string|number|boolean)\s+)?(?:__QSTR_\d+__|[A-Za-z0-9_+-]+))?)",
        work,
    )
    work = _protect(r"\b(?:or\s+(?:more|less|fewer|higher|lower|above|below|earlier|later|null))\b", work)
    work = _protect(r"\b(?:missing\s+or\s+null|null\s+or\s+missing|city\s+or\s+district|transfers?\s+or\s+mfs\s+cash-?outs?|transfers?\s+or\s+logins?|logins?\s+or\s+transfers?|one\s+or\s+more)\b", work)

    def _restore(part: str) -> str:
        prev = None
        cur = part
        while prev != cur:
            prev = cur
            cur = re.sub(r"__PROT_(\d+)__", lambda m: protected[int(m.group(1))], cur)
        return cur.strip()

    # Scan left-to-right tracking both..and / either..or / all of these / any of these depth
    # Tokenize by structural words
    token_re = re.compile(
        r"(?:,\s*and\s+on\s+top\s+of\s+(?:both\s+of\s+those|all\s+of\s+those|that)\s+|"
        r",\s*on\s+top\s+of\s+(?:both\s+of\s+those|all\s+of\s+those|that)\s+|"
        r"\bboth\s+|\beither\s+|"
        r"\b(?:all|any(?:\s+one)?)\s+of\s+these\s*:\s*|"
        r"\b(?:two|three|four|five|\d+)\s+things\s+(?:come\s+together|are\s+true|apply)\s*:\s*|"
        r",\s*and\s+|,\s*or\s+|\s+and\s+|\s+or\s+|,\s*)",
        re.I,
    )

    tokens = list(token_re.finditer(work))
    if not tokens:
        return None, [_restore(work)]

    # Walk tokens with nesting stack for both/either and colon-lists
    stack: list[str] = []
    top_and_splits: list[int] = []
    top_or_splits: list[int] = []
    top_comma_splits: list[int] = []

    for m in tokens:
        tok = m.group(0).lower().strip()
        if tok == "both":
            stack.append("both")
        elif tok == "either":
            stack.append("either")
        elif tok.endswith(":"):
            stack.append("list")
        elif "on top of" in tok:
            if not stack:
                top_and_splits.append(m.start())
        elif tok in (", and", "and"):
            if stack and stack[-1] == "both":
                stack.pop()
            elif not stack:
                top_and_splits.append(m.start())
        elif tok in (", or", "or"):
            if stack and stack[-1] == "either":
                stack.pop()
            elif not stack:
                top_or_splits.append(m.start())
        elif tok == ",":
            if not stack:
                top_comma_splits.append(m.start())

    # Prefer splitting at top-level connectives
    if top_and_splits and not top_or_splits:
        return "all", _slice_by_matches(work, tokens, top_and_splits, _restore)
    if top_or_splits and not top_and_splits:
        return "any", _slice_by_matches(work, tokens, top_or_splits, _restore)
    if top_and_splits and top_or_splits:
        # Check if commas + and/or form a mixed list; split by "or" first if outer, else "and"
        return "all", _slice_by_matches(work, tokens, top_and_splits, _restore)

    # Colon-introduced group at top level: handle in caller via prefix check
    if top_comma_splits and work.lstrip().lower().startswith(("all of ", "any of ", "any one of ")) or re.match(r"^(?:two|three|four|five|\d+)\s+things\b", work.lstrip(), re.I):
        return None, [_restore(work)]

    return None, [_restore(work)]


def _slice_by_matches(
    work: str,
    tokens: list[re.Match[str]],
    split_starts: list[int],
    restore_fn: Any,
) -> list[str]:
    split_set = set(split_starts)
    parts: list[str] = []
    pos = 0
    for m in tokens:
        if m.start() in split_set:
            parts.append(restore_fn(work[pos : m.start()]))
            pos = m.end()
    parts.append(restore_fn(work[pos:]))
    return [p for p in parts if p]


def _split_list_items(body: str, is_or: bool) -> list[str]:
    """Split items inside 'all of these: A, B, and C' or 'any of these: A, B, or C'."""
    protected: list[str] = []

    def _protect(pattern: str, src: str) -> str:
        def _repl(m: re.Match[str]) -> str:
            idx = len(protected)
            protected.append(m.group(0))
            return f"__PROT_{idx}__"
        return re.sub(pattern, _repl, src, flags=re.I)

    work = _protect(r"\b(?:or\s+(?:more|less|fewer|null)|missing\s+or\s+null|city\s+or\s+district|transfers?\s+or\s+mfs\s+cash-?outs?|transfers?\s+or\s+logins?|logins?\s+or\s+transfers?|one\s+or\s+more)\b", body)
    work = _protect(
        r"\b(?:is\s+(?:one|none)\s+of(?:\s+these)?|contains\s+any\s+of(?:\s+these)?(?:\s*,\s*ignoring\s+case)?)\s*:\s*"
        r"(?:an\s+empty\s+list\s+of\s+values(?:\s*,\s*which\s+is\s+(?:never|always)\s+true)?|"
        r"(?:(?:the\s+(?:string|number|boolean)\s+)?(?:__QSTR_\d+__|[A-Za-z0-9_+-]+))"
        r"(?:\s*,\s*(?:the\s+(?:string|number|boolean)\s+)?(?:__QSTR_\d+__|[A-Za-z0-9_+-]+))*"
        r"(?:\s*(?:,\s*)?(?:and|or)\s+(?:the\s+(?:string|number|boolean)\s+)?(?:__QSTR_\d+__|[A-Za-z0-9_+-]+))?)",
        work,
    )

    def _restore(part: str) -> str:
        prev = None
        cur = part
        while prev != cur:
            prev = cur
            cur = re.sub(r"__PROT_(\d+)__", lambda m: protected[int(m.group(1))], cur)
        return cur.strip()

    conj = "or" if is_or else "and"
    other_conj = "and" if is_or else "or"
    token_re = re.compile(
        rf"(?:,\s*{conj}\s+|,\s*{other_conj}\s+|\s+{conj}\s+|\s+{other_conj}\s+|,\s*|\bboth\s+|\beither\s+)",
        re.I,
    )
    tokens = list(token_re.finditer(work))
    stack: list[str] = []
    splits: list[int] = []
    for m in tokens:
        tok = m.group(0).lower().strip()
        if tok == "both":
            stack.append("both")
        elif tok == "either":
            stack.append("either")
        elif tok in ("and", ", and") and stack and stack[-1] == "both":
            stack.pop()
        elif tok in ("or", ", or") and stack and stack[-1] == "either":
            stack.pop()
        elif not stack:
            if tok in (",", conj, f", {conj}"):
                splits.append(m.start())
    return _slice_by_matches(work, tokens, splits, _restore)


def _parse_condition(text: str, qstrings: list[str], parens: list[str]) -> dict[str, Any]:
    s = text.strip().rstrip(".")
    sl = s.lower()

    # Empty groups from §1.7
    if re.search(r"\ball\s+of\s+an\s+empty\s+list\s+of\s+conditions\b", sl):
        return {"all": []}
    if re.search(r"\bany\s+(?:one\s+)?of\s+an\s+empty\s+list\s+of\s+conditions\b", sl):
        return {"any": []}

    # Top-level split before checking prefixes (e.g. "A, and both B and C")
    op_kind, parts = _split_top_level_and_or(s)
    if op_kind is not None and len(parts) > 1:
        return {op_kind: [_parse_condition(p, qstrings, parens) for p in parts]}

    # Negation prefix: "it is not the case that ..."
    m_not = re.match(r"^it\s+is\s+not\s+the\s+case\s+that\s+(.+)$", s, re.I)
    if m_not:
        return {"not": _parse_condition(m_not.group(1), qstrings, parens)}

    # Colon-introduced groups: "all of these: ...", "three things come together: ...", "any one of these: ..."
    m_all_list = re.match(
        r"^(?:all\s+of\s+(?:these|the\s+following)(?:\s+are\s+true)?|(?:two|three|four|five|\d+)\s+things\s+(?:come\s+together|are\s+true|apply))\s*:\s*(.+)$",
        s,
        re.I,
    )
    if m_all_list:
        items = _split_list_items(m_all_list.group(1), is_or=False)
        return {"all": [_parse_condition(it, qstrings, parens) for it in items]}

    m_any_list = re.match(
        r"^(?:(?:any(?:\s+one)?|either|one)\s+of\s+(?:these|the\s+following)(?:\s+is\s+true)?|at\s+least\s+one\s+of\s+these)\s*:\s*(.+)$",
        s,
        re.I,
    )
    if m_any_list:
        items = _split_list_items(m_any_list.group(1), is_or=True)
        return {"any": [_parse_condition(it, qstrings, parens) for it in items]}

    # "both A and B"
    if sl.startswith("both "):
        inner = s[5:].strip()
        op2, p2 = _split_top_level_and_or(inner)
        if op2 == "all" and len(p2) > 1:
            return {"all": [_parse_condition(p, qstrings, parens) for p in p2]}
        # Fallback split on top-level 'and'
        items = _split_list_items(inner, is_or=False)
        if len(items) > 1:
            return {"all": [_parse_condition(p, qstrings, parens) for p in items]}

    # "either A or B"
    if sl.startswith("either "):
        inner = s[7:].strip()
        op2, p2 = _split_top_level_and_or(inner)
        if op2 == "any" and len(p2) > 1:
            return {"any": [_parse_condition(p, qstrings, parens) for p in p2]}
        items = _split_list_items(inner, is_or=True)
        if len(items) > 1:
            return {"any": [_parse_condition(p, qstrings, parens) for p in items]}

    # Single leaf! Restore any parenthetical hints inside it for full context
    leaf_text = _unmask_parens(s, parens)
    return _parse_leaf(leaf_text, qstrings)


def _extract_window_minutes(text: str) -> int | None:
    m = re.search(r"\b(?:in\s+the\s+(?:last|past)\s+|in\s+the\s+|last\s+|past\s+)(\d+)\s*minutes?\b", text, re.I)
    if m:
        return int(m.group(1))
    m2 = re.search(r"\b(\d+)\s*minutes?\s+before\s+this\b", text, re.I)
    if m2:
        return int(m2.group(1))
    return None


def _resolve_subject_to_fact(subject: str) -> str:
    """Map a natural-English subject phrase to its exact keyword table name,
    or '__unknown__' if it mentions something outside the keyword table."""
    sl = re.sub(r"\s+", " ", subject).strip().lower()
    # Strip leading articles / possessives for matching
    win = _extract_window_minutes(sl)
    includes_current = bool(
        re.search(r"\b(?:including\s+(?:this|the\s+current)|current\s+event\s+(?:also\s+)?counts|counting\s+this)\b", sl)
    )

    # --- 1. Built-in facts ---
    if re.search(r"\b(?:available\s+balance|could\s+still\s+spend|balance\s+(?:just\s+)?before\s+this)\b", sl):
        return "account.balance"
    if re.search(r"\b(?:dhaka\s+(?:clock\s+)?hour|hour\s+(?:a\s+clock\s+)?in\s+dhaka|hour\s+when\s+the\s+event\s+happened)\b", sl):
        return "txn.hour"
    if re.search(r"\b(?:geo\s+is\s+(?:the\s+)?(?:customer'?s?\s+)?home|from\s+(?:the\s+)?(?:customer'?s?\s+)?(?:usual|home)\s+(?:city|geo|location)|at\s+(?:the\s+)?(?:customer'?s?\s+)?home\s+(?:city|geo)|whether\s+geo\s+is\s+home)\b", sl):
        return "txn.geo_is_home"
    if re.search(r"\b(?:percent(?:age)?\s+of\s+(?:their\s+|the\s+)?(?:average\s+)?monthly\s+out|amount_pct_of_monthly_avg)", sl):
        return "txn.amount_pct_of_monthly_avg"
    if re.search(r"\b(?:whether\s+the\s+payee\s+is\s+new|payee\s+is\s+new)\b", sl):
        return "counterparty.is_new"
    if re.search(r"\b(?:days?\s+(?:ago|since)\b.*?\bfirst\s+paid\s+this\s+payee|how\s+many\s+days\s+ago\b.*?\bfirst\s+paid)\b", sl):
        return "counterparty.first_seen_days"
    if re.search(r"\b(?:confirmed\s+(?:this\s+payee\s+)?as\s+a\s+fraudster|payee\s+is\s+(?:a\s+)?confirmed\s+fraud)\b", sl):
        return "counterparty.confirmed_fraud"
    if re.search(r"\bminutes?\b.*?\badded\s+this\s+payee\s+as\s+a\s+beneficiary\b", sl):
        return "counterparty.mins_since_beneficiary_add"

    # --- 2. Mins-since features ---
    if re.search(r"\bsim\b.*?\bswap|\bsim\s+swap\b", sl):
        return "f.mins_since_sim_swap"
    if re.search(r"\bdevice\s+change|\bmoved\s+(?:the\s+)?account\s+from\s+an\s+old\s+device\b", sl) and ("minute" in sl or "ago" in sl or "since" in sl):
        return "f.mins_since_device_change"
    if re.search(r"\bpassword\s+reset|\breset\s+(?:their\s+|the\s+)?password\b", sl) and ("minute" in sl or "ago" in sl or "since" in sl):
        return "f.mins_since_reset"
    if re.search(r"\bfailed\s+(?:to\s+log\s*in|login)\b", sl) and ("ago" in sl or "since" in sl) and win is None:
        return "f.mins_since_fail"
    if re.search(r"\bsuccessful\s+log\s*in|\blogged\s+in\s+successfully\b", sl) and ("ago" in sl or "since" in sl) and win is None:
        return "f.mins_since_login"
    if re.search(r"\boutgoing\s+payment|\btransfers?,\s*mfs\s+cash-?outs?,\s*card\s+payments?\s+or\s+bill\s+payments?\b", sl) and ("ago" in sl or "since" in sl) and win is None:
        return "f.mins_since_out"

    # --- 3. Latest-field features ---
    if (
        re.search(r"\b(?:latest|last)\b.*?\bmemo\b|\bmemo\b.*?\b(?:latest|last)\b", sl)
        and "cash-out" not in sl
        and "cashout" not in sl
        and "outgoing" not in sl
    ):
        return "f.last_memo"
    if re.search(r"\b(?:latest|last)\b.*?\bmemo\b|\bmemo\b.*?\b(?:latest|last)\b", sl) and (
        "cash-out" in sl or "cashout" in sl or "outgoing" in sl
    ):
        return "f.last_out_memo"
    if re.search(r"\b(?:latest|last)\b.*?\breset\s+method|\breset\s+method\b.*?\b(?:latest|last)\b", sl):
        return "f.last_reset_method"
    if re.search(r"\b(?:latest|last)\b.*?\bnew\s+device\b|\bnew\s+device\b.*?\b(?:latest|last)\b", sl):
        return "f.new_device"

    # --- 4. Windowed features ---
    # MFS agents distinct
    if re.search(r"\bdifferent\b.*?\bagent|\bdistinct\b.*?\bagent|\bnumber\s+of\s+different\b.*?\bagent", sl):
        return "f.agents_90m" if win == 90 else "__unknown__"

    # Distinct senders to payee
    if re.search(r"\bdifferent\b.*?\b(?:account|sender|payer)|\bdistinct\b.*?\b(?:account|sender|payer)", sl) and ("payee" in sl or "counterparty" in sl or "to this payee" in sl or "same payee" in sl):
        if win == 30 and includes_current:
            return "f.cp_senders_30m"
        if win == 15 and includes_current:
            return "f.senders_15m"
        if win == 60:
            return "f.senders_to_cp_60m" if includes_current else "f.payers_60m"
        return "__unknown__"

    # Distinct customers on device
    if re.search(r"\bdifferent\b.*?\bcustomer|\bdistinct\b.*?\bcustomer", sl) and "device" in sl:
        return "f.dev_people_60m" if win == 60 else "__unknown__"

    # Distinct devices of customer
    if re.search(r"\bdifferent\b.*?\bdevice|\bdistinct\b.*?\bdevice", sl) and "customer" in sl:
        return "f.devices_60m" if win == 60 else "__unknown__"

    # Failed logins on device vs customer
    if re.search(r"\bfailed\b.*?\blog\s*in|\blog\s*in\b.*?\bfailed|\bfailed\s+to\s+log\s*in", sl):
        if "device" in sl and "customer" not in sl:
            return "f.dev_fail_30m" if win == 30 else "__unknown__"
        if win == 25:
            return "f.failed_25m"
        if win in (20, 30, 45, 60):
            return f"f.failed_logins_{win}m"
        return "__unknown__"

    # Big transfers/cashouts on device
    if "device" in sl and ("10000" in sl or "big" in sl or "at least 10000" in sl):
        return "f.dev_big_60m" if win == 60 else "__unknown__"

    # Small card payments
    if "card" in sl and ("100" in sl or "small" in sl) and ("at most 100" in sl or "100 taka or less" in sl or "small" in sl):
        return "f.small_card_10m" if win == 10 else "__unknown__"

    # Max amounts
    if re.search(r"\b(?:largest|maximum|max)\b", sl):
        if "card" in sl:
            if win == 120 and includes_current:
                return "f.card_max_120m"
            if win == 30 and not includes_current:
                return "f.card_max_30m"
            return "__unknown__"
        if "cash-out" in sl or "cashout" in sl or "mfs" in sl:
            return "f.cash_max_45m" if win == 45 else "__unknown__"
        if "transfer" in sl:
            return "f.tr_max_60m" if win == 60 else "__unknown__"
        return "__unknown__"

    # Sums
    if re.search(r"\b(?:sum|total\s+amount|total\s+taka|total\s+value)\b", sl):
        if ("transfer" in sl and "login" in sl) or ("customer" in sl and "transfer" in sl and "outgoing" not in sl):
            if "transfers or logins" in sl or "logins" in sl:
                return "f.cust_amt_60m" if win == 60 else "__unknown__"
        if "new payee" in sl or "never paid before" in sl or "first_seen" in sl:
            return "f.out_new_sum_90m" if win == 90 else "__unknown__"
        if "outgoing" in sl or "bill payment" in sl:
            if win == 30 and includes_current:
                return "f.out_sum_30m_inc"
            if win in (15, 30, 60, 90) and not includes_current:
                return f"f.out_sum_{win}m"
            return "__unknown__"
        return "__unknown__"

    # Counts: bill payments
    if "bill payment" in sl and "outgoing" not in sl and "transfer" not in sl:
        return "f.bills_20m" if win == 20 else "__unknown__"

    # Counts: card payments
    if "card payment" in sl and "outgoing" not in sl and "transfer" not in sl:
        mapping = {5: "f.card_cnt_5m", 10: "f.card_count_10m", 15: "f.card_txn_15m", 30: "f.card_30m"}
        return mapping.get(win, "__unknown__") if win is not None else "__unknown__"

    # Counts: MFS cash-outs
    if ("mfs cash-out" in sl or "mfs cashout" in sl) and "outgoing" not in sl and "transfer" not in sl:
        if win == 60 and "customer" in sl:
            return "f.cash_count_60m"
        if win == 10 and "account" in sl:
            return "f.cashouts_10m"
        return "__unknown__"

    # Counts: outgoing payments (4 types)
    if "outgoing payment" in sl or ("transfer" in sl and "bill payment" in sl and "card payment" in sl):
        if win == 60:
            return "f.out_cnt_60m"
        if win in (10, 15, 20, 25, 30):
            return f"f.out_count_{win}m"
        return "__unknown__"

    # --- 5. Event fields (event.*) ---
    if re.search(r"\b(?:average|avg)\s+monthly\s+out", sl):
        return "event.customer.avg_monthly_out"
    if win is not None or re.search(
        r"\b(?:average|mean|median|stddev|variance|score|risk|velocity|ratio|sum|total|largest|maximum|max|minimum|min|smallest)\b",
        sl,
    ):
        return "__unknown__"
    if re.search(r"\b(?:event\s+type|type\s+of\s+(?:the\s+)?event)\b", sl):
        return "event.type"
    if re.search(r"\b(?:the\s+)?(?:transaction|transfer|payment|bill|cash-out|event)?\s*amount\b", sl):
        return "event.amount"
    if re.search(r"\bcustomer'?s?\s+(?:segment|group)\b|\bsegment\b", sl):
        return "event.customer.segment"
    if re.search(r"\bage\s+(?:band|group)\b", sl):
        return "event.customer.age_band"
    if re.search(r"\baccount\s+age\b|\bdays?\s+since\s+(?:the\s+)?account\s+was\s+opened\b", sl):
        return "event.customer.account_age_days"
    if re.search(r"\blast\s+active\b|\bdays?\s+since\s+(?:the\s+customer\s+was\s+)?last\s+active\b|\binactive\s+for\b", sl):
        return "event.customer.last_active_days"
    if re.search(r"\b(?:usual|home)\s+(?:city|district|geo|location)\b", sl):
        return "event.customer.home_geo"
    if re.search(r"\bcustomer'?s?\s+id\b|\bthe\s+customer\s+id\b", sl):
        return "event.customer.id"
    if re.search(r"\b(?:transfer\s+)?rail\b", sl):
        return "event.rail"
    if re.search(r"\bmemo\b", sl):
        return "event.memo"
    if re.search(r"\b(?:payee|counterparty)'?s?\s+account\b", sl):
        return "event.counterparty.account_id"
    if re.search(r"\b(?:payee|counterparty)'?s?\s+bank\b", sl):
        return "event.counterparty.bank"
    if re.search(r"\b(?:payee|counterparty)'?s?\s+name\b", sl):
        return "event.counterparty.name"
    if re.search(r"\bfirst\s+paid\s+this\s+payee\b|\bfirst_seen\b", sl):
        return "event.counterparty.first_seen"
    if re.search(r"\bsaved\s+payee'?s?\s+bank\b|\bbeneficiary'?s?\s+bank\b", sl):
        return "event.beneficiary.bank"
    if re.search(r"\bsaved\s+payee'?s?\s+name\b|\bbeneficiary'?s?\s+name\b", sl):
        return "event.beneficiary.name"
    if re.search(r"\baccount\s+saved\s+as\s+a\s+payee\b|\bbeneficiary'?s?\s+account\b", sl):
        return "event.beneficiary.account_id"
    if re.search(r"\bmfs\s+agent\b|\bagent\s+id\b|\bagent\s+who\s+paid\b", sl):
        return "event.agent_id"
    if re.search(r"\bcard\s+(?:used|id)\b", sl):
        return "event.card_id"
    if re.search(r"\bmerchant'?s?\s+category\b|\bwhat\s+(?:the\s+)?merchant\s+sells\b", sl):
        return "event.merchant.category"
    if re.search(r"\bmerchant'?s?\s+country\b", sl):
        return "event.merchant.country"
    if re.search(r"\bthe\s+merchant\b|\bmerchant\s+id\b", sl):
        return "event.merchant.id"
    if re.search(r"\bentry\s+mode\b|\bhow\s+(?:the\s+)?card\s+was\s+used\b", sl):
        return "event.entry_mode"
    if re.search(r"\bbiller\s+category\b|\bkind\s+of\s+bill\b", sl):
        return "event.biller_category"
    if re.search(r"\bremittance\b.*?\bcountry\b|\bsource\s+country\b|\bwhere\s+(?:the\s+)?remittance\s+came\s+from\b", sl):
        return "event.source_country"
    if re.search(r"\bsalary\s+source\b|\bwho\s+paid\s+(?:the\s+)?salary\b", sl):
        return "event.source"
    if re.search(r"\bwhether\s+(?:the\s+)?login\s+(?:worked|succeeded)\b|\blogin\s+success\b", sl):
        return "event.success"
    if re.search(r"\b(?:old|previous)\s+device\b|\bdevice\s+before\s+(?:the\s+)?change\b", sl):
        return "event.old_device_id"
    if re.search(r"\bnew\s+device\b|\bdevice\s+after\s+(?:the\s+)?change\b", sl):
        return "event.new_device_id"
    if re.search(r"\breset\s+method\b|\bhow\s+(?:the\s+)?password\s+was\s+reset\b", sl):
        return "event.method"
    if re.search(r"\bdevice\s+(?:used|id)\b", sl):
        return "event.device_id"
    if re.search(r"\bcity\s+or\s+district\b|\bwhere\s+(?:this|the)\s+event\s+was\s+made\b|\bgeo\b|\blocation\b", sl):
        return "event.geo"
    if re.search(r"\baccount\s+id\b|\bcustomer'?s?\s+own\s+account\b", sl):
        return "event.account_id"
    if re.search(r"\bref(?:erenced)?\s+seq\b|\bseq\s+of\s+the\s+earlier\s+event\b", sl):
        return "event.ref_seq"
    if re.search(r"\bverdict\b", sl):
        return "event.verdict"

    return "__unknown__"


def _parse_list_values(raw_list: str, qstrings: list[str], fact_hint: str) -> list[Any]:
    s = raw_list.strip().rstrip(".")
    if re.search(r"\ban\s+empty\s+list\s+of\s+values\b", s, re.I):
        return []
    # Split by commas and trailing 'and'/'or'
    parts = re.split(r"\s*,\s*(?:and\s+|or\s+)?|\s+(?:and|or)\s+", s)
    return [_unmask_value(p, qstrings, fact_hint) for p in parts if p.strip()]


def _parse_leaf(text: str, qstrings: list[str]) -> dict[str, Any]:
    s = re.sub(r"\s+", " ", text).strip().rstrip(".")
    sl = s.lower()

    # 1. Special natural-English boolean/event leaves
    if re.search(r"\bpayee\s+(?:they|the\s+customer|this\s+customer)\s+(?:have|has)\s+never\s+paid\s+before\b", sl):
        return {"fact": "counterparty.is_new", "op": "eq", "value": True}

    if re.search(r"\b(?:analysts\s+have\s+confirmed\s+this\s+payee\s+as\s+a\s+fraudster|payee\s+is\s+(?:a\s+)?confirmed\s+fraudster)\b", sl):
        return {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True}

    m_evt = re.match(r"^(?:it(?:'s|\s+is)\s+an?\s+|this\s+(?:event\s+)?is\s+an?\s+)(.+)$", sl)
    if m_evt:
        cand = m_evt.group(1).strip()
        if cand in _EVENT_TYPE_WORDS:
            return {"fact": "event.type", "op": "eq", "value": _EVENT_TYPE_WORDS[cand]}

    if re.match(r"^(?:the\s+)?(?:transfer\s+)?(?:was\s+)?sent\s+(?:by|via|over)\s+([a-z0-9_]+)$", sl):
        rail_raw = re.match(r"^(?:the\s+)?(?:transfer\s+)?(?:was\s+)?sent\s+(?:by|via|over)\s+([a-z0-9_]+)$", sl).group(1)
        if rail_raw in _RAIL_WORDS:
            return {"fact": "event.rail", "op": "eq", "value": _RAIL_WORDS[rail_raw]}

    if re.search(r"\b(?:elderly\s+customers?|customer\s+is\s+(?:an?\s+)?elderly)\b", sl) and "segment" not in sl and "is " not in sl:
        return {"fact": "event.customer.segment", "op": "eq", "value": "ELDERLY"}

    m_seg = re.match(r"^(?:the\s+)?customer\s+is\s+(?:an?\s+)?(student|salaried|business|elderly|expat\s+family|general)(?:\s+customer)?$", sl)
    if m_seg:
        return {"fact": "event.customer.segment", "op": "eq", "value": _SEGMENT_WORDS[m_seg.group(1)]}

    m_age = re.match(r"^(?:the\s+)?customer\s+is\s+aged\s+(18-25|26-35|36-45|46-59|60\+|60\s+or\s+more|60\s+and\s+above)$", sl)
    if m_age:
        return {"fact": "event.customer.age_band", "op": "eq", "value": _AGE_BAND_WORDS[m_age.group(1)]}

    if re.match(r"^(?:the\s+)?login\s+(?:worked|succeeded)$", sl):
        return {"fact": "event.success", "op": "eq", "value": True}
    if re.match(r"^(?:the\s+)?login\s+failed$", sl):
        return {"fact": "event.success", "op": "eq", "value": False}

    if re.match(r"^(?:the\s+)?(?:geo|location)\s+(?:is|equals)\s+(?:the\s+)?(?:customer'?s?\s+)?(?:home\s+geo|home\s+city|usual\s+city(?:\s+or\s+district)?)$", sl):
        return {"fact": "txn.geo_is_home", "op": "eq", "value": True}

    # 2. is_missing
    m_miss = re.match(r"^(.+?)\s+is\s+(?:missing\s+or\s+null|null\s+or\s+missing|missing)$", s, re.I)
    if m_miss:
        fact = _resolve_subject_to_fact(m_miss.group(1))
        return {"fact": fact, "op": "is_missing", "value": None}

    # 3. contains_any
    m_ca = re.match(r"^(.+?)\s+contains\s+any\s+of(?:\s+these)?(?:\s*,\s*ignoring\s+case)?\s*:?\s*(.+)$", s, re.I)
    if m_ca:
        fact = _resolve_subject_to_fact(m_ca.group(1))
        vals = _parse_list_values(m_ca.group(2), qstrings, fact)
        return {"fact": fact, "op": "contains_any", "value": [str(v) for v in vals]}

    # 4. in / not_in
    m_in = re.match(r"^(.+?)\s+is\s+(one|none)\s+of(?:\s+these)?\s*:?\s*(.+)$", s, re.I)
    if m_in:
        fact = _resolve_subject_to_fact(m_in.group(1))
        op = "in" if m_in.group(2).lower() == "one" else "not_in"
        vals = _parse_list_values(m_in.group(3), qstrings, fact)
        return {"fact": fact, "op": op, "value": vals}

    # 5. neq
    m_neq = re.match(r"^(.+?)\s+(?:is\s+not\s+equal\s+to|is\s+something\s+other\s+than|does\s+not\s+equal)\s+(.+)$", s, re.I)
    if m_neq:
        fact = _resolve_subject_to_fact(m_neq.group(1))
        val = _unmask_value(m_neq.group(2), qstrings, fact)
        return {"fact": fact, "op": "neq", "value": val}

    # 6. Numeric boundary operators:
    # Form A: "<subject> <verb> <N> [<unit>] or more / or less"
    m_post = re.match(
        r"^(.+?)\s+(-?\d+)\s*(?:taka|minutes?|mins?|days?|times?|hours?|%|percent)?\s*(?:ago\s+)?or\s+(more|less|fewer)(?:\s*(?:times?|taka|minutes?|days?))?(?:\s+(.*))?$",
        s,
        re.I,
    )
    if m_post:
        subj_left = m_post.group(1).strip()
        num = int(m_post.group(2))
        op = "gte" if m_post.group(3).lower() == "more" else "lte"
        subj_right = (m_post.group(4) or "").strip()
        subj = f"{subj_left} {subj_right}".strip()
        subj = re.sub(r"\s+(?:is|was|equals|has\s+been|had)\s*$", "", subj, flags=re.I)
        fact = _resolve_subject_to_fact(subj)
        return {"fact": fact, "op": op, "value": num}

    # Form B: "<subject> <verb> (at least|no more than|at most|more than|greater than|less than|fewer than) <N> [<unit>] [<tail>]"
    m_pre = re.match(
        r"^(.+?)\s+(at\s+least|no\s+more\s+than|at\s+most|more\s+than|greater\s+than|less\s+than|fewer\s+than)\s+(-?\d+)\s*(?:taka|minutes?|mins?|days?|times?|hours?|%|percent)?(?:\s+(.*))?$",
        s,
        re.I,
    )
    if m_pre:
        subj_left = m_pre.group(1).strip()
        phrase = re.sub(r"\s+", " ", m_pre.group(2).lower())
        num = int(m_pre.group(3))
        subj_right = (m_pre.group(4) or "").strip()
        op_map = {
            "at least": "gte",
            "no more than": "lte",
            "at most": "lte",
            "more than": "gt",
            "greater than": "gt",
            "less than": "lt",
            "fewer than": "lt",
        }
        subj = f"{subj_left} {subj_right}".strip()
        subj = re.sub(r"\s+(?:is|was|equals|has\s+been|had)\s*$", "", subj, flags=re.I)
        fact = _resolve_subject_to_fact(subj)
        return {"fact": fact, "op": op_map[phrase], "value": num}

    # 7. Equality: "<subject> (is equal to|equals|is|was) <val>"
    m_eq = re.match(r"^(.+?)\s+(?:is\s+equal\s+to|equals|is|was)\s+(.+)$", s, re.I)
    if m_eq:
        rhs_raw = m_eq.group(2).strip()
        if re.match(
            r"^(?:over|under|above|below|between|around|about|approximately|roughly|within|up\s+to)\b",
            rhs_raw,
            re.I,
        ):
            raise CompilationError(f"Unsupported vague comparison operator in leaf: {text}")
        fact = _resolve_subject_to_fact(m_eq.group(1))
        val = _unmask_value(rhs_raw, qstrings, fact)
        return {"fact": fact, "op": "eq", "value": val}

    raise CompilationError(f"Unable to parse leaf condition: {text}")


def _compile_single_rule_deterministic(rule_obj: dict[str, Any]) -> CompiledRule:
    rule_id = rule_obj["id"]
    priority = rule_obj["priority"]
    enabled = rule_obj["enabled"]
    text = rule_obj["text"]

    masked, qstrings = _mask_quotes(text)
    cond_text, decision, reason, freeze, stop = _extract_stop_and_outcome(masked)
    cond_masked_parens, parens = _mask_parens(cond_text)
    when = _parse_condition(cond_masked_parens, qstrings, parens)

    refs = [
        f
        for f in collect_referenced_facts(when)
        if f in BUILTIN_FACTS or f in KNOWN_FEATURES
    ]
    return CompiledRule(
        id=rule_id,
        priority=priority,
        enabled=enabled,
        when=when,
        decision=decision,
        reason=reason,
        freeze=freeze,
        stop=stop,
        referenced_facts=set(refs),
    )


def _compile_rule_gemini_fallback(rule_obj: dict[str, Any]) -> CompiledRule:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise CompilationError("GEMINI_API_KEY not set")

    text = rule_obj["text"]
    cache_key = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if cache_key in _LLM_CACHE:
        parsed = _LLM_CACHE[cache_key]
    else:
        prompt = (
            "Translate this Night Watch fraud rule text into exact JSON matching: "
            '{"when": <condition>, "then": {"decision": "APPROVE|HOLD|DECLINE", '
            '"reason": "ACCOUNT_TAKEOVER|MULE_ACTIVITY|SOCIAL_ENGINEERING_SCAM|CARD_TESTING|DORMANT_REACTIVATION|NONE", '
            '"freeze": false}, "stop": true}. '
            "Condition nodes: {\"fact\": keyword, \"op\": \"eq|neq|gt|gte|lt|lte|in|not_in|contains_any|is_missing\", \"value\": ...}, "
            "{\"all\": [...]}, {\"any\": [...]}, {\"not\": ...}. "
            f"Rule text: {text}"
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0},
        }
        try:
            with httpx.Client(timeout=3.0) as client:
                resp = client.post(url, json=body)
                resp.raise_for_status()
                data = resp.json()
            raw_json = data["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(raw_json)
            _LLM_CACHE[cache_key] = parsed
        except Exception as exc:
            raise CompilationError(f"Gemini fallback failed: {exc}") from exc

    when = parsed["when"]
    then = parsed["then"]
    refs = [
        f
        for f in collect_referenced_facts(when)
        if f in BUILTIN_FACTS or f in KNOWN_FEATURES
    ]
    return CompiledRule(
        id=rule_obj["id"],
        priority=rule_obj["priority"],
        enabled=rule_obj["enabled"],
        when=when,
        decision=then["decision"],
        reason=then["reason"],
        freeze=bool(then.get("freeze", False)) and then["decision"] == "DECLINE",
        stop=bool(parsed["stop"]),
        referenced_facts=set(refs),
    )


def compile_ruleset(ruleset_dict: dict[str, Any]) -> CompiledRuleset:
    """Compile a JSON ruleset into sorted enabled CompiledRules."""
    compiled_all: list[CompiledRule] = []
    for r in ruleset_dict["rules"]:
        try:
            cr = _compile_single_rule_deterministic(r)
        except CompilationError:
            cr = _compile_rule_gemini_fallback(r)
        compiled_all.append(cr)

    enabled_rules = [r for r in compiled_all if r.enabled]
    enabled_rules.sort(key=lambda r: (r.priority, r.id))

    active_facts: list[str] = []
    seen_facts: set[str] = set()
    for r in enabled_rules:
        for f in collect_referenced_facts(r.when):
            if (f in BUILTIN_FACTS or f in KNOWN_FEATURES) and f not in seen_facts:
                seen_facts.add(f)
                active_facts.append(f)

    default_obj = ruleset_dict["default"]
    return CompiledRuleset(
        version=ruleset_dict["version"],
        default_decision=default_obj["decision"],
        default_reason=default_obj["reason"],
        rules=enabled_rules,
        active_fact_names=active_facts,
    )
