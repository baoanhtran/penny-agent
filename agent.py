#!/usr/bin/env python3
"""
Track 1 — General-Purpose AI Agent
Reads tasks from /input/tasks.json, answers each via Fireworks AI (through the
harness-provided base URL), writes /output/results.json, exits 0 on success.

Design goals (in priority order, matching the scoring):
  1. Correctness — must pass the accuracy gate first.
  2. Token efficiency — minimal system prompt + tight per-category max_tokens.

All model inference goes through FIREWORKS_BASE_URL so the judging proxy records
tokens. Local, non-model work (classifying prompts by keyword) is free.
"""

import asyncio
import json
import os
import re
import sys

from openai import AsyncOpenAI

# --- Paths (overridable via env for local testing) ------------------------
INPUT_PATH = os.environ.get("INPUT_PATH", "/input/tasks.json")
OUTPUT_PATH = os.environ.get("OUTPUT_PATH", "/output/results.json")

# --- Concurrency / timeouts ----------------------------------------------
CONCURRENCY = int(os.environ.get("CONCURRENCY", "16"))  # parallel API calls
PER_TASK_TIMEOUT = 28          # seconds — safely under the 30s/request limit
OVERALL_TIMEOUT = 570          # seconds — safely under the 10-minute total cap

# --- Minimal global system prompt (every char here is an input token) -----
SYSTEM_PROMPT = (
    "You are a precise assistant. Answer in English. Be correct and concise. "
    "Give only the answer: no preamble, no restating the question, no extra commentary."
)

# --- Per-category output budgets. Classification is a free local heuristic; -
# --- it only picks a max_tokens cap, so a wrong guess falls back safely. ----
CATEGORY_MAX_TOKENS = {
    "sentiment":     80,    # label + one-line justification
    "summarization": 160,
    "ner":           160,
    "factual":       200,
    "math":          300,   # room for brief working
    "logic":         350,   # constraint puzzles need some reasoning
    "debug":         450,   # corrected code can be long
    "codegen":       450,
    "general":       300,   # fallback
}


def classify(prompt: str) -> str:
    """Cheap keyword router. Only affects the token budget, never the answer."""
    p = prompt.lower()

    def has(*words):
        return any(w in p for w in words)

    if has("summarise", "summarize", "summary", "tl;dr", "in one sentence",
           "in a sentence", "condense", "shorten"):
        return "summarization"
    if has("sentiment", "positive or negative", "positive, negative",
           "positive/negative"):
        return "sentiment"
    if has("debug", "fix the bug", "fix this code", "what's wrong with",
           "whats wrong with", "corrected code", "find the bug",
           "identify the bug", "why does this code"):
        return "debug"
    if has("named entit", "extract entit", "extract the entit", "entities",
           " ner "):
        return "ner"
    if has("write a function", "implement a function", "write code",
           "generate code", "write a python", "write a program",
           "implement the following"):
        return "codegen"
    if has("calculate", "percent", "%", "how much", "how many", "sum of",
           "average of", "product of", "projection", "compound",
           "interest rate", "what is the total"):
        return "math"
    if has("puzzle", "if and only if", "no two", "exactly one", "each person",
           "deduce", "logical", "constraint", "must be true"):
        return "logic"
    if has("what is", "what are", "explain", "define", "how does", "how do",
           "describe", "why does", "who was", "who is"):
        return "factual"
    return "general"


def read_tasks() -> list:
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("tasks.json must be a JSON array")
    return data


def write_results(results: list) -> None:
    os.makedirs(os.path.dirname(OUTPUT_PATH) or ".", exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False)


async def answer_task(client: AsyncOpenAI, model: str, task: dict,
                      sem: asyncio.Semaphore) -> dict:
    task_id = task.get("task_id")
    prompt = task.get("prompt", "")
    category = classify(prompt)
    max_tokens = CATEGORY_MAX_TOKENS.get(category, 300)

    async with sem:
        try:
            resp = await asyncio.wait_for(
                client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0,          # deterministic → better for the gate
                    max_tokens=max_tokens,
                ),
                timeout=PER_TASK_TIMEOUT,
            )
            answer = (resp.choices[0].message.content or "").strip()
        except Exception as e:  # never let one task kill the whole run
            print(f"[warn] task {task_id} ({category}) failed: {e}",
                  file=sys.stderr)
            answer = ""

    return {"task_id": task_id, "answer": answer}


async def run() -> int:
    # Read the harness-injected config from the environment. Do NOT hardcode.
    api_key = os.environ.get("FIREWORKS_API_KEY")
    base_url = os.environ.get("FIREWORKS_BASE_URL")
    models = [m.strip() for m in os.environ.get("ALLOWED_MODELS", "").split(",")
              if m.strip()]

    # Load tasks first so we can always emit a valid (if empty) output file.
    try:
        tasks = read_tasks()
    except Exception as e:
        print(f"[error] could not read {INPUT_PATH}: {e}", file=sys.stderr)
        write_results([])
        return 1

    if not (api_key and base_url and models):
        print("[error] FIREWORKS_API_KEY / FIREWORKS_BASE_URL / ALLOWED_MODELS "
              "missing from environment", file=sys.stderr)
        write_results([{"task_id": t.get("task_id"), "answer": ""}
                       for t in tasks])
        return 1

    # TODO on launch day: once you see ALLOWED_MODELS, consider routing
    # different categories to different models. For now use the first one.
    model = models[0]

    client = AsyncOpenAI(api_key=api_key, base_url=base_url)
    sem = asyncio.Semaphore(CONCURRENCY)

    try:
        results = await asyncio.wait_for(
            asyncio.gather(*(answer_task(client, model, t, sem) for t in tasks)),
            timeout=OVERALL_TIMEOUT,
        )
    except asyncio.TimeoutError:
        print("[error] overall timeout hit; writing empty answers",
              file=sys.stderr)
        results = [{"task_id": t.get("task_id"), "answer": ""} for t in tasks]

    write_results(results)
    return 0


def main() -> None:
    try:
        code = asyncio.run(run())
    except Exception as e:
        # Last-resort guard: still try to leave a valid output file behind.
        print(f"[fatal] {e}", file=sys.stderr)
        try:
            write_results([])
        except Exception:
            pass
        code = 1
    sys.exit(code)


if __name__ == "__main__":
    main()
