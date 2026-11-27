#!/usr/bin/env python3
"""Read/update .consult_budget.json without hand-editing JSON.

  python3 scripts/consult-budget.py status
  python3 scripts/consult-budget.py check
  python3 scripts/consult-budget.py theos --remaining 240
  python3 scripts/consult-budget.py reuse carbon --topic "login race"
  python3 scripts/consult-budget.py record carbon --topic "login race" [--reuse]

Exit codes:
  record: 3 = daily cap or Theos balance exhausted
  reuse : 1 = cache window closed
  check : 1 = remaining Theos cannot cover the remaining daily consults
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(ROOT, ".consult_budget.json")
COSTS = {"carbon": 10, "fable": 20}

DEFAULT = {
    "date": "", "carbon_used": 0, "carbon_max": 6, "fable_used": 0, "fable_max": 6,
    "consecutive_fails": 0, "last_carbon_at": 0, "last_carbon_topic": "",
    "last_carbon_turns": 0, "last_fable_at": 0, "last_fable_topic": "", "last_fable_turns": 0,
    "theos_remaining": -1, "theos_spent": 0, "theos_daily": -1,
}


def load() -> dict:
    try:
        with open(PATH) as fh:
            data = json.load(fh)
    except Exception:
        data = {}
    for key, value in DEFAULT.items():
        data.setdefault(key, value)
    if _roll_day(data):
        save(data)
    return data


def _roll_day(data: dict) -> bool:
    today = time.strftime("%Y-%m-%d")
    if data.get("date") == today:
        return False
    data["date"] = today
    data["carbon_used"] = 0
    data["fable_used"] = 0
    data["last_carbon_at"] = 0
    data["last_carbon_topic"] = ""
    data["last_carbon_turns"] = 0
    data["last_fable_at"] = 0
    data["last_fable_topic"] = ""
    data["last_fable_turns"] = 0
    daily = int(data.get("theos_daily", -1))
    data["theos_remaining"] = daily if daily >= 0 else -1
    return True


def save(data: dict) -> None:
    with open(PATH, "w") as fh:
        json.dump(data, fh, indent=2)
        fh.write("\n")


def cache_check(data: dict, tool: str, topic: str) -> tuple[bool, str]:
    last_at = int(data.get(f"last_{tool}_at", 0))
    last_topic = str(data.get(f"last_{tool}_topic", ""))
    turns = int(data.get(f"last_{tool}_turns", 0))
    age = int(time.time()) - last_at
    if not last_topic or not topic:
        return False, "no comparable topic"
    if last_topic.strip().lower() != topic.strip().lower():
        return False, "different topic"
    if age >= 300:
        return False, f"last consult {age}s ago (>=300s)"
    if turns >= 5:
        return False, f"{turns} turns already (>=5)"
    return True, f"same topic, {age}s ago, turn {turns + 1}"


def remaining_cost(data: dict) -> int:
    return (int(data["carbon_max"]) - int(data["carbon_used"])) * COSTS["carbon"] + (
        int(data["fable_max"]) - int(data["fable_used"])
    ) * COSTS["fable"]


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("check")
    p_theos = sub.add_parser("theos")
    p_theos.add_argument("--remaining", type=int)
    p_theos.add_argument("--daily", type=int)
    for name in ("reuse", "record"):
        p = sub.add_parser(name)
        p.add_argument("tool", choices=["carbon", "fable"])
        p.add_argument("--topic", default="")
        if name == "record":
            p.add_argument("--reuse", action="store_true")
    args = ap.parse_args()
    data = load()

    if args.cmd == "status":
        remaining = data["theos_remaining"]
        rem = "unknown" if remaining < 0 else str(remaining)
        print(f"{data['date']} carbon {data['carbon_used']}/{data['carbon_max']} "
              f"fable {data['fable_used']}/{data['fable_max']} fails {data['consecutive_fails']} "
              f"theos daily={data['theos_daily']} spent={data['theos_spent']} remaining={rem} "
              f"last_carbon={data['last_carbon_at']}/{data['last_carbon_turns']}t "
              f"last_fable={data['last_fable_at']}/{data['last_fable_turns']}t")
        return 0

    if args.cmd == "theos":
        if args.daily is None and args.remaining is None:
            print("theos: pass --daily <N> (refills every day) or --remaining <N> (today only)")
            return 2
        if args.daily is not None:
            data["theos_daily"] = args.daily
            data["theos_remaining"] = args.daily
        if args.remaining is not None:
            data["theos_remaining"] = args.remaining
        save(data)
        daily = data["theos_daily"]
        print(f"theos daily={daily if daily >= 0 else 'unknown'} "
              f"remaining={data['theos_remaining']} spent={data['theos_spent']}")
        return 0

    if args.cmd == "check":
        need = remaining_cost(data)
        remaining = int(data["theos_remaining"])
        if remaining < 0:
            print(f"theos: unknown remaining; worst-case for the rest of today = {need}. "
                  f"Set it once: python3 scripts/consult-budget.py theos --remaining <N>")
            return 0
        if remaining >= need:
            print(f"theos: OK — remaining {remaining} >= worst-case {need}")
            return 0
        print(f"theos: INSUFFICIENT — remaining {remaining} < worst-case {need} "
              f"(short {need - remaining}); do not consult without cutting scope")
        return 1

    if args.cmd == "reuse":
        ok, why = cache_check(data, args.tool, args.topic)
        print(("REUSE=YES" if ok else "REUSE=NO") + f" — {why}")
        return 0 if ok else 1

    # record
    used_key, max_key = f"{args.tool}_used", f"{args.tool}_max"
    if int(data[used_key]) >= int(data[max_key]):
        print(f"{args.tool} budget spent: {data[used_key]}/{data[max_key]}. Solve locally or ask.")
        return 3
    cost = COSTS[args.tool]
    remaining = int(data["theos_remaining"])
    if remaining >= 0 and cost > remaining:
        print(f"theos insufficient: {args.tool} costs {cost}, remaining {remaining}. Do not consult.")
        return 3

    data[used_key] = int(data[used_key]) + 1
    data[f"last_{args.tool}_at"] = int(time.time())
    data[f"last_{args.tool}_topic"] = args.topic
    data[f"last_{args.tool}_turns"] = (
        int(data.get(f"last_{args.tool}_turns", 0)) + 1 if args.reuse else 1
    )
    data["theos_spent"] = int(data["theos_spent"]) + cost
    if remaining >= 0:
        data["theos_remaining"] = remaining - cost
    save(data)
    rem = "unknown" if data["theos_remaining"] < 0 else data["theos_remaining"]
    print(f"recorded {args.tool} {data[used_key]}/{data[max_key]} cost={cost} "
          f"theos_remaining={rem} turns={data[f'last_{args.tool}_turns']} topic={args.topic!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
