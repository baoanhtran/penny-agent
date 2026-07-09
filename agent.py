#!/usr/bin/env python3
"""
Track 1 — Hybrid General-Purpose AI Agent.

Pipeline per task:
    read prompt -> classify() locally (free) -> pick a route:
        * "easy" categories        -> local GGUF model  (0 Fireworks tokens)
        * correctness-critical ones -> Fireworks API      (counts toward tokens)
    Each route falls back to the other if it fails, so a single failure never
    drops an answer and never fails the whole run.

Scoring priorities, in order:
    1. Clear the 80% accuracy gate.
    2. Minimise Fireworks tokens (answer as much locally as reliably possible).

Config (routing map, token caps, model choices) lives in config.py and is fully
env-overridable so you can retune without touching this file.
"""

import asyncio
import json
import os
import sys

from openai import AsyncOpenAI

import config
from router import classify
from prompts import system_prompt_for
from local_llm import local_llm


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
                       lock: asyncio.Lock) -> str:
    max_tokens = config.LOCAL_MAX_TOKENS.get(category, 170)
    system = system_prompt_for(category)
    # The local model is CPU-bound and single-instance, so generations must run
    # one at a time. We serialize with an *async* lock and only start the
    # per-task timeout AFTER acquiring it — otherwise tasks still queuing would
    # burn their 27s budget while waiting and time out before they ever run.
    async with lock:
        return await asyncio.wait_for(
            asyncio.to_thread(local_llm.generate, system, prompt, max_tokens),
            timeout=config.LOCAL_TASK_TIMEOUT,
        )


async def answer_remote(client: AsyncOpenAI, models: list, prompt: str,
                        category: str, sem: asyncio.Semaphore) -> str:
    model = config.FIREWORKS_MODEL_MAP.get(category, models[0])
    if model not in models:          # mapped model not allowed at runtime
        model = models[0]
    max_tokens = config.MAX_TOKENS.get(category, 300)
    system = system_prompt_for(category)
    async with sem:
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
    return (resp.choices[0].message.content or "").strip()


# --------------------------------------------------------------------------- #
#  Per-task orchestration                                                      #
# --------------------------------------------------------------------------- #
async def handle_task(task: dict, client, models: list,
                      sem: asyncio.Semaphore, local_lock: asyncio.Lock) -> dict:
    task_id = task.get("task_id")
    prompt = task.get("prompt", "")
    category = classify(prompt)

    prefer_local = (
        config.LOCAL_ENABLED
        and category in config.LOCAL_CATEGORIES
        and local_llm.available()
    )
    remote_possible = bool(client and models)

    # Attempt order: preferred route first, other route as fallback.
    if prefer_local:
        order = ["local", "remote"]
    else:
        order = ["remote", "local"]

    answer = ""
    for mode in order:
        try:
            if mode == "local":
                if not (config.LOCAL_ENABLED and local_llm.available()):
                    continue
                answer = await answer_local(prompt, category, local_lock)
            else:
                if not remote_possible:
                    continue
                answer = await answer_remote(client, models, prompt, category, sem)
            if answer:
                break
        except Exception as e:  # never let one task/route kill the run
            print(f"[warn] task {task_id} [{category}] {mode} failed: {e}",
                  file=sys.stderr)
            continue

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

    try:
        results = await asyncio.wait_for(
            asyncio.gather(
                *(handle_task(t, client, models, sem, local_lock) for t in tasks)
            ),
            timeout=config.OVERALL_TIMEOUT,
        )
    except asyncio.TimeoutError:
        print("[error] overall timeout hit; writing empty answers", file=sys.stderr)
        results = [{"task_id": t.get("task_id"), "answer": ""} for t in tasks]

    write_results(results)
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
