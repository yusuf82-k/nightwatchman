#!/usr/bin/env python3
"""Standalone verification script to test a live Night Watch deployment against Night 0."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx


def _compare_response(seq: int, expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for key in ("decision", "reason_codes", "matched_rules", "actions"):
        if actual.get(key) != expected.get(key):
            errors.append(f"seq={seq} field '{key}': expected {expected.get(key)!r}, got {actual.get(key)!r}")
    if "balance_after" in expected and actual.get("balance_after") != expected["balance_after"]:
        errors.append(
            f"seq={seq} field 'balance_after': expected {expected['balance_after']!r}, got {actual.get('balance_after')!r}"
        )
    if "facts" in expected and actual.get("facts") != expected["facts"]:
        errors.append(f"seq={seq} field 'facts': expected {expected['facts']!r}, got {actual.get('facts')!r}")
    if "explanation" in expected:
        expl = actual.get("explanation")
        if not isinstance(expl, str) or not expl.strip():
            errors.append(f"seq={seq} field 'explanation': expected non-empty string, got {expl!r}")
    return errors


async def verify_live(base_url: str, night_file: Path) -> int:
    base = base_url.rstrip("/")
    data = json.loads(night_file.read_text(encoding="utf-8"))
    deliveries = data["deliveries"]

    async with httpx.AsyncClient(timeout=10.0) as client:
        # 1. Check /health
        print(f"Checking GET {base}/health ...")
        health_resp = await client.get(f"{base}/health")
        if health_resp.status_code != 200 or health_resp.json() != {"status": "ok"}:
            print(f"FAIL /health: status={health_resp.status_code} body={health_resp.text}")
            return 1
        print("PASS /health -> 200 {'status': 'ok'}")

        # 2. Group contiguous OOO waves so they are sent concurrently in wave order
        idx = 0
        all_errors: list[str] = []
        while idx < len(deliveries):
            d = deliveries[idx]
            if d.get("wave") == "ooo":
                block_id = d.get("block", 0)
                wave_items: list[dict[str, Any]] = []
                while idx < len(deliveries) and deliveries[idx].get("wave") == "ooo" and deliveries[idx].get("block", 0) == block_id:
                    wave_items.append(deliveries[idx])
                    idx += 1

                # Find matching wave order from metadata if provided, else reverse
                wave_order = None
                for w in data.get("waves", []):
                    if w.get("kind") == "ooo" and set(w.get("order", [])) == {item["event"]["seq"] for item in wave_items}:
                        wave_order = w["order"]
                        break
                by_seq = {item["event"]["seq"]: item for item in wave_items}
                send_seqs = wave_order if wave_order is not None else [item["event"]["seq"] for item in reversed(wave_items)]

                async def send_with_stagger(pos: int, seq_num: int) -> tuple[dict[str, Any], httpx.Response]:
                    await asyncio.sleep(pos * 0.03)
                    item = by_seq[seq_num]
                    resp = await client.post(f"{base}/decide", json=item["event"])
                    return item, resp

                results = await asyncio.gather(*(send_with_stagger(p, s) for p, s in enumerate(send_seqs)))
                for item, resp in results:
                    seq_num = item["event"]["seq"]
                    if resp.status_code != item["status"]:
                        all_errors.append(f"seq={seq_num} status: expected {item['status']}, got {resp.status_code} ({resp.text})")
                    else:
                        errs = _compare_response(seq_num, item["body"], resp.json())
                        all_errors.extend(errs)
                        if not errs:
                            print(f"PASS seq={seq_num} (ooo wave) -> {resp.status_code} {resp.json().get('decision')}")
            else:
                seq_num = d["event"]["seq"]
                resp = await client.post(f"{base}/decide", json=d["event"])
                if resp.status_code != d["status"]:
                    all_errors.append(f"seq={seq_num} status: expected {d['status']}, got {resp.status_code} ({resp.text})")
                else:
                    errs = _compare_response(seq_num, d["body"], resp.json())
                    all_errors.extend(errs)
                    if not errs:
                        print(f"PASS seq={seq_num} -> {resp.status_code} {resp.json().get('decision')}")
                idx += 1

        if all_errors:
            print("\nFAILED checks:")
            for err in all_errors:
                print(f"  - {err}")
            return 1

        print("\nALL Night 0 checks PASSED!")
        return 0


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python verify_live.py <BASE_URL> [night_json_path]")
        return 2
    base_url = sys.argv[1]
    night_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).with_name("Night_Watch_Night_0.json")
    return asyncio.run(verify_live(base_url, night_path))


if __name__ == "__main__":
    raise SystemExit(main())
