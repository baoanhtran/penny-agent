#!/usr/bin/env python3
"""
Track 1 — Hybrid General-Purpose AI Agent.

Pipeline per task:
    read prompt -> classify() locally (free) -> pick a route:
        * "easy" categories        -> local GGUF model  (0 Fireworks tokens)
        * correctness-critical ones -> Fireworks API      (counts toward tokens)
    Each route falls back to the other if it fails, and a category-shaped
    last-resort answer backstops both, so a task never returns "" — an empty
    answer is a guaranteed judge failure.

Scoring priorities, in order:
    1. Clear the 80% accuracy gate.
    2. Minimise Fireworks tokens (answer as much locally as reliably possible).

Every run writes /output/metrics.json alongside the results: per-task route,
latency, token spend, and the two diagnostics that explain a bad accuracy score
(calls that burned tokens on reasoning and returned nothing, and calls truncated
at max_tokens). Tune config.py from that file, not from guesswork.

Config (routing map, token caps, model choices) lives in config.py and is fully
env-overridable so you can retune without touching this file.
"""

import asyncio
import json
import os
import sys
import time

from openai import AsyncOpenAI

import config
from router import classify
from prompts import system_prompt_for
from local_llm import local_llm
from fallbacks import ensure_nonempty, last_resort_answer
from metrics import MetricsCollector


# --------------------------------------------------------------------------- #
#  I/O helpers                                                                 #
# --------------------------------------------------------------------------- #
def read_tasks() -> list:
    with open(config.INPUT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("tasks.json must be a JSON array")
    return data


def write_results(results: list) -> None:
    os.makedirs(os.path.dirname(config.OUTPUT_PATH) or ".", exist_ok=True)
    with open(config.OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False)


# --------------------------------------------------------------------------- #
#  The two answer paths                                                        #
# --------------------------------------------------------------------------- #
async def answer_local(prompt: str, category: str,
                       lock: asyncio.Lock) -> tuple:
    """Returns (answer, attempt_info)."""
    max_tokens = config.LOCAL_MAX_TOKENS.get(
        category, config.DEFAULT_LOCAL_MAX_TOKENS)
    system = system_prompt_for(category)
    info = {"mode": "local", "model": "local_gguf", "max_tokens": max_tokens}
    t0 = time.time()
    # The local model is CPU-bound and single-instance, so generations must run
    # one at a time. We serialize with an *async* lock and only start the
    # per-task timeout AFTER acquiring it — otherwise tasks still queuing would
    # burn their budget while waiting and time out before they ever run.
    async with lock:
        try:
            answer = await asyncio.wait_for(
                asyncio.to_thread(local_llm.generate, system, prompt, max_tokens),
                timeout=config.LOCAL_TASK_TIMEOUT,
            )
        finally:
            info["latency_ms"] = round((time.time() - t0) * 1000, 1)
    return answer, info


async def answer_remote(client: AsyncOpenAI, models: list, prompt: str,
                        category: str, sem: asyncio.Semaphore) -> tuple:
    """Returns (answer, attempt_info)."""
    model = config.FIREWORKS_MODEL_MAP.get(category, models[0])
    if model not in models:          # mapped model not allowed at runtime
        model = models[0]
    max_tokens = config.MAX_TOKENS.get(category, config.DEFAULT_MAX_TOKENS)
    system = system_prompt_for(category)
    info = {"mode": "remote", "model": model, "max_tokens": max_tokens}
    t0 = time.time()
    async with sem:
        try:
            resp = await asyncio.wait_for(
                client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0,
                    max_tokens=max_tokens,
                ),
                timeout=config.PER_TASK_TIMEOUT,
            )
        finally:
            info["latency_ms"] = round((time.time() - t0) * 1000, 1)

    choice = resp.choices[0]
    answer = (choice.message.content or "").strip()
    info["finish_reason"] = getattr(choice, "finish_reason", None)

    usage = getattr(resp, "usage", None)
    if usage:
        info["prompt_tokens"] = getattr(usage, "prompt_tokens", None)
        info["completion_tokens"] = getattr(usage, "completion_tokens", None)
        info["total_tokens"] = getattr(usage, "total_tokens", None)

    # The failure mode that tight token caps cause on reasoning models: we were
    # billed for completion tokens but every one of them went to the invisible
    # "thinking" pass, leaving no visible content. Flagged separately from a
    # plain empty response because the fix is different (raise MAX_TOKENS for
    # this category, not retry).
    info["empty_content_with_usage"] = bool(
        not answer and (info.get("completion_tokens") or 0) > 0)
    info["truncated"] = info["finish_reason"] == "length"
    if info["empty_content_with_usage"]:
        print(f"[warn] {category}/{model}: {info['completion_tokens']} completion "
              f"tokens spent, 0 content returned — MAX_TOKENS too low",
              file=sys.stderr)
    return answer, info


# --------------------------------------------------------------------------- #
#  Per-task orchestration                                                      #
# --------------------------------------------------------------------------- #
async def handle_task(task: dict, client, models: list, sem: asyncio.Semaphore,
                      local_lock: asyncio.Lock, metrics: MetricsCollector) -> dict:
    task_id = task.get("task_id")
    prompt = task.get("prompt", "")
    category = classify(prompt)
    t0 = time.time()

    prefer_local = (
        config.LOCAL_ENABLED
        and category in config.LOCAL_CATEGORIES
        and local_llm.available()
    )
    remote_possible = bool(client and models)

    # Attempt order: preferred route first, other route as fallback.
    order = ["local", "remote"] if prefer_local else ["remote", "local"]

    answer, route, attempts = "", "none", []
    for mode in order:
        try:
            if mode == "local":
                if not (config.LOCAL_ENABLED and local_llm.available()):
                    continue
                answer, info = await answer_local(prompt, category, local_lock)
            else:
                if not remote_possible:
                    continue
                answer, info = await answer_remote(
                    client, models, prompt, category, sem)
            attempts.append(info)
            if answer:
                route = mode
                break
        except Exception as e:  # never let one task/route kill the run
            attempts.append({"mode": mode, "error": str(e)})
            print(f"[warn] task {task_id} [{category}] {mode} failed: {e}",
                  file=sys.stderr)
            continue

    answer, is_fallback = ensure_nonempty(answer, category, prompt)
    if is_fallback:
        route = "fallback"
    metrics.log_task(task_id, category, route, attempts, answer,
                     is_fallback=is_fallback, elapsed_s=time.time() - t0)
    return {"task_id": task_id, "answer": answer}


# --------------------------------------------------------------------------- #
#  Entrypoint                                                                  #
# --------------------------------------------------------------------------- #
async def run() -> int:
    # Load tasks first so we can always emit a valid (if empty) output file.
    try:
        tasks = read_tasks()
    except Exception as e:
        print(f"[error] could not read {config.INPUT_PATH}: {e}", file=sys.stderr)
        write_results([])
        return 1

    # Harness-injected Fireworks config (do NOT hardcode). May legitimately be
    # absent for a local-only run — in that case remote calls are simply skipped.
    api_key = os.environ.get("FIREWORKS_API_KEY")
    base_url = os.environ.get("FIREWORKS_BASE_URL")
    models = [m.strip() for m in os.environ.get("ALLOWED_MODELS", "").split(",")
              if m.strip()]

    client = None
    if api_key and base_url and models:
        client = AsyncOpenAI(api_key=api_key, base_url=base_url)
    else:
        print("[warn] Fireworks env incomplete; running local-only where possible",
              file=sys.stderr)

    sem = asyncio.Semaphore(config.FIREWORKS_CONCURRENCY)
    local_lock = asyncio.Lock()  # serializes the single CPU-bound local model
    metrics = MetricsCollector()

    results = [None] * len(tasks)
    pending = {
        asyncio.ensure_future(
            handle_task(t, client, models, sem, local_lock, metrics)): i
        for i, t in enumerate(tasks)
    }

    # A run-wide deadline that DISCARDS finished work is worse than no deadline
    # at all: the previous version wrapped the whole gather() in wait_for, so a
    # single slow task blew the budget and every already-correct answer was
    # overwritten with "". Now the deadline only claims the tasks that are still
    # running, and each of those gets a category-shaped last-resort answer.
    done, still_running = await asyncio.wait(
        pending.keys(), timeout=config.OVERALL_TIMEOUT)

    for fut in done:
        i = pending[fut]
        try:
            results[i] = fut.result()
        except Exception as e:
            print(f"[warn] task {tasks[i].get('task_id')} raised: {e}",
                  file=sys.stderr)
            results[i] = None

    if still_running:
        print(f"[error] overall timeout hit with {len(still_running)} task(s) "
              f"unfinished; keeping the {len(done)} completed answer(s)",
              file=sys.stderr)
    for fut in still_running:
        fut.cancel()
        results[pending[fut]] = None

    # Anything still None (timed out, cancelled, or raised) gets the same
    # non-empty guarantee the normal path gets.
    for i, task in enumerate(tasks):
        if results[i] is None:
            prompt = task.get("prompt", "")
            category = classify(prompt)
            results[i] = {"task_id": task.get("task_id"),
                          "answer": last_resort_answer(category, prompt)}

    write_results(results)
    metrics.write(config.METRICS_PATH)
    metrics.print_report()
    return 0


def main() -> None:
    try:
        code = asyncio.run(run())
    except Exception as e:  # last-resort guard: still leave a valid file behind
        print(f"[fatal] {e}", file=sys.stderr)
        try:
            write_results([])
        except Exception:
            pass
        code = 1
    sys.exit(code)


if __name__ == "__main__":
    main()
