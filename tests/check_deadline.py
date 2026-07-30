#!/usr/bin/env python3
"""
Regression test for the run-wide deadline.

The previous implementation wrapped the whole asyncio.gather() in wait_for, so
when OVERALL_TIMEOUT fired it threw away *every* answer — including the ones
already finished and correct — and wrote "" for all of them. One slow task could
therefore turn a passing run into a 0%. That is the single highest-severity
failure mode in the agent, and it is invisible until it happens on eval day.

This test makes half the tasks hang forever, trips the deadline, and asserts
that the finished half survives and that no answer is empty.

    python tests/check_deadline.py
"""

import asyncio
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402

TASKS = [{"task_id": f"t{i}", "prompt": f"What is item {i}?"} for i in range(6)]


def main() -> int:
    tmp = tempfile.mkdtemp()
    config.INPUT_PATH = os.path.join(tmp, "tasks.json")
    config.OUTPUT_PATH = os.path.join(tmp, "results.json")
    config.METRICS_PATH = os.path.join(tmp, "metrics.json")
    config.OVERALL_TIMEOUT = 1
    with open(config.INPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(TASKS, f)

    import agent  # imported after config is patched

    # Odd-numbered tasks never finish; even ones return immediately.
    async def fake_handle_task(task, *a, **kw):
        if int(task["task_id"][1:]) % 2:
            await asyncio.sleep(3600)
        return {"task_id": task["task_id"], "answer": f"done {task['task_id']}"}

    agent.handle_task = fake_handle_task
    code = asyncio.run(agent.run())

    with open(config.OUTPUT_PATH, encoding="utf-8") as f:
        results = json.load(f)

    failures = []
    if code != 0:
        failures.append(f"exit code {code}, expected 0")
    if len(results) != len(TASKS):
        failures.append(f"{len(results)} results, expected {len(TASKS)}")
    if [r["task_id"] for r in results] != [t["task_id"] for t in TASKS]:
        failures.append("task_id order does not match input")

    for r in results:
        n = int(r["task_id"][1:])
        if not (r["answer"] or "").strip():
            failures.append(f"{r['task_id']}: empty answer")
        # The whole point: completed work must not be discarded by the deadline.
        elif n % 2 == 0 and r["answer"] != f"done {r['task_id']}":
            failures.append(
                f"{r['task_id']}: completed answer was overwritten "
                f"({r['answer'][:40]!r})")

    if failures:
        print("FAIL")
        for f_ in failures:
            print(f"  - {f_}")
        return 1

    print(f"OK: deadline fired, {sum(1 for r in results if r['answer'].startswith('done'))}"
          f"/{len(TASKS)} completed answers preserved, "
          f"{sum(1 for r in results if not r['answer'].startswith('done'))} "
          f"unfinished got a non-empty fallback")
    return 0


if __name__ == "__main__":
    sys.exit(main())
