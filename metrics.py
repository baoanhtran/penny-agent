"""
Per-run instrumentation — the missing piece that made 57.9% impossible to debug.

The agent has two failure modes that look identical from the outside (an answer
that scores badly), but need opposite fixes:

  * the Fireworks call spent its whole budget on minimax-m3's invisible
    "reasoning" pass and returned EMPTY content — we paid tokens for nothing,
    and the answer silently came from the truncated local fallback instead;
  * the call returned content but hit max_tokens mid-sentence (truncated).

Both are recorded explicitly here (`empty_content_with_usage`, `truncated`) so a
run report answers "where did the accuracy go?" instead of leaving us guessing.

Writes /output/metrics.json next to results.json. Recording must never break a
run: every public method is safe to call with partial/missing data, and the
writer swallows its own errors.
"""

import json
import os
import sys
import time
from collections import defaultdict


class MetricsCollector:
    def __init__(self) -> None:
        self.start = time.time()
        self.records: list = []

    # -- recording ---------------------------------------------------------
    def log_task(self, task_id, category, route, attempts, answer,
                 is_fallback=False, elapsed_s=0.0) -> None:
        """Record one finished task. `attempts` is the list of per-route dicts
        built by agent.answer_local / answer_remote (plus any failures)."""
        fw = sum((a.get("total_tokens") or 0)
                 for a in attempts if a.get("mode") == "remote")
        self.records.append({
            "task_id": task_id,
            "category": category,
            "route": route,                 # which route produced the answer
            "elapsed_s": round(elapsed_s, 3),
            "answer_length": len(answer or ""),
            "is_fallback": is_fallback,     # answer came from last_resort_answer()
            "fireworks_tokens": fw,
            "attempts": attempts,
        })

    # -- reporting ---------------------------------------------------------
    def summary(self) -> dict:
        elapsed = time.time() - self.start
        recs = self.records

        def _count(pred) -> int:
            return sum(1 for r in recs for a in r["attempts"] if pred(a))

        by_cat: dict = defaultdict(
            lambda: {"count": 0, "fireworks_tokens": 0, "fallbacks": 0,
                     "avg_elapsed_s": 0.0})
        for r in recs:
            d = by_cat[r["category"]]
            d["count"] += 1
            d["fireworks_tokens"] += r["fireworks_tokens"]
            d["fallbacks"] += 1 if r["is_fallback"] else 0
            d["avg_elapsed_s"] += r["elapsed_s"]
        for d in by_cat.values():
            if d["count"]:
                d["avg_elapsed_s"] = round(d["avg_elapsed_s"] / d["count"], 2)

        prompt_tok = sum((a.get("prompt_tokens") or 0)
                         for r in recs for a in r["attempts"])
        completion_tok = sum((a.get("completion_tokens") or 0)
                             for r in recs for a in r["attempts"])

        return {
            "total_tasks": len(recs),
            "answered": sum(1 for r in recs if r["answer_length"] > 0),
            "empty_answers": sum(1 for r in recs if r["answer_length"] == 0),
            "fallbacks": sum(1 for r in recs if r["is_fallback"]),
            "answered_locally": sum(1 for r in recs if r["route"] == "local"),
            "answered_remotely": sum(1 for r in recs if r["route"] == "remote"),
            "fireworks_tokens": sum(r["fireworks_tokens"] for r in recs),
            "fireworks_prompt_tokens": prompt_tok,
            "fireworks_completion_tokens": completion_tok,
            # The two diagnostics that explain a bad accuracy score:
            "wasted_reasoning_calls": _count(
                lambda a: a.get("empty_content_with_usage")),
            "truncated_calls": _count(lambda a: a.get("truncated")),
            "failed_calls": _count(lambda a: a.get("error")),
            "total_elapsed_s": round(elapsed, 2),
            "by_category": dict(by_cat),
        }

    def write(self, path: str) -> None:
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"run_summary": self.summary(),
                           "per_task": self.records}, f, indent=2)
        except Exception as e:  # metrics must never break a run
            print(f"[metrics] could not write {path}: {e}", file=sys.stderr)

    def print_report(self) -> None:
        s = self.summary()
        print("=" * 60, file=sys.stderr)
        print("RUN SUMMARY", file=sys.stderr)
        print("=" * 60, file=sys.stderr)
        for k, v in s.items():
            if k != "by_category":
                print(f"  {k:28s}: {v}", file=sys.stderr)
        print("  -- by category --", file=sys.stderr)
        for cat, d in sorted(s["by_category"].items()):
            print(f"    {cat:14s} n={d['count']:<3d} "
                  f"fw_tokens={d['fireworks_tokens']:<6d} "
                  f"fallbacks={d['fallbacks']:<3d} "
                  f"avg={d['avg_elapsed_s']}s", file=sys.stderr)
        if s["wasted_reasoning_calls"]:
            print(f"  [!] {s['wasted_reasoning_calls']} call(s) burned tokens on "
                  f"reasoning and returned NO content — raise MAX_TOKENS",
                  file=sys.stderr)
        if s["truncated_calls"]:
            print(f"  [!] {s['truncated_calls']} call(s) hit max_tokens "
                  f"mid-answer — raise the cap for those categories",
                  file=sys.stderr)
        print("=" * 60, file=sys.stderr)
