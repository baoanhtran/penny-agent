#!/usr/bin/env python3
"""
Score router.classify() against tests/tasks_dev.json — free, offline, instant.

Misrouting is silently expensive: it picks the wrong system prompt, the wrong
token cap, and the wrong route (local vs Fireworks), so a classifier miss can
cost accuracy *and* tokens without ever showing up as an error. This script is
the cheapest possible check on that, and it needs no model and no API key.

    python tests/check_classifier.py

Exits non-zero if anything is misrouted, so it can gate a build.
"""

import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from router import classify  # noqa: E402

TASKS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tasks_dev.json")


def main() -> int:
    with open(TASKS, encoding="utf-8") as f:
        tasks = json.load(f)

    misses, by_cat = [], Counter()
    for t in tasks:
        got = classify(t["prompt"])
        want = t.get("expected_category")
        by_cat[got] += 1
        if want and got != want:
            misses.append((t["task_id"], want, got, t["prompt"]))

    total = len(tasks)
    ok = total - len(misses)
    print(f"Classifier: {ok}/{total} correct ({ok / total:.1%})\n")

    print("Predicted distribution:")
    for cat, n in sorted(by_cat.items()):
        print(f"  {cat:14s} {n}")

    if misses:
        print(f"\n{len(misses)} misrouted:")
        for task_id, want, got, prompt in misses:
            print(f"  {task_id}: expected {want:14s} got {got:14s} | "
                  f"{prompt[:64].splitlines()[0]}...")

    return 1 if misses else 0


if __name__ == "__main__":
    sys.exit(main())
