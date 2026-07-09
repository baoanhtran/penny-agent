"""
Central configuration for the hybrid Track 1 agent.

Everything here is overridable via environment variables so you can retune the
router without rebuilding the image logic. The scoring levers are:

  * LOCAL_CATEGORIES  — which task categories are answered by the free local
                        model (0 Fireworks tokens). Move more categories here as
                        you gain confidence the local model clears them.
  * FIREWORKS_MODEL_MAP — which allowed model handles each remote category.
  * MAX_TOKENS / LOCAL_MAX_TOKENS — output caps (fewer tokens = higher rank).
"""

import os


# --- I/O paths (overridable for local testing) ---------------------------
INPUT_PATH = os.environ.get("INPUT_PATH", "/input/tasks.json")
OUTPUT_PATH = os.environ.get("OUTPUT_PATH", "/output/results.json")

# --- Concurrency / timeouts ----------------------------------------------
FIREWORKS_CONCURRENCY = int(os.environ.get("FIREWORKS_CONCURRENCY", "16"))
PER_TASK_TIMEOUT = int(os.environ.get("PER_TASK_TIMEOUT", "28"))   # < 30s/request
LOCAL_TASK_TIMEOUT = int(os.environ.get("LOCAL_TASK_TIMEOUT", "27"))
OVERALL_TIMEOUT = int(os.environ.get("OVERALL_TIMEOUT", "560"))    # < 10 min total

# --- Local model ----------------------------------------------------------
LOCAL_ENABLED = os.environ.get("LOCAL_ENABLED", "1") == "1"
LOCAL_MODEL_PATH = os.environ.get("LOCAL_MODEL_PATH", "/models/model.gguf")
LOCAL_CTX = int(os.environ.get("LOCAL_CTX", "4096"))
LOCAL_THREADS = int(os.environ.get("LOCAL_THREADS", "2"))          # grading VM = 2 vCPU

# --- Routing: categories answered locally (everything else -> Fireworks) --
# Hybrid default: the "easy" categories a 3B model handles reliably. Correctness
# -critical categories (math/logic/debug/codegen) go to Fireworks by default.
_DEFAULT_LOCAL_CATS = "factual,sentiment,summarization,ner"
LOCAL_CATEGORIES = {
    c.strip()
    for c in os.environ.get("LOCAL_CATEGORIES", _DEFAULT_LOCAL_CATS).split(",")
    if c.strip()
}


def _parse_model_map(s: str) -> dict:
    m = {}
    for pair in s.split(","):
        if "=" in pair:
            k, v = pair.split("=", 1)
            if k.strip() and v.strip():
                m[k.strip()] = v.strip()
    return m


# Which allowed model handles each remote category. If a mapped model isn't in
# ALLOWED_MODELS at runtime, the agent falls back to models[0]. We deliberately
# avoid gemma-* here: those are on-demand deployments (404 unless you deploy them
# and ~$7/hr idle), so they make poor defaults. Override once you've deployed one.
_DEFAULT_MODEL_MAP = (
    "math=minimax-m3,"
    "logic=minimax-m3,"
    "debug=kimi-k2p7-code,"
    "codegen=kimi-k2p7-code,"
    "factual=minimax-m3,"
    "general=minimax-m3"
)
FIREWORKS_MODEL_MAP = _parse_model_map(
    os.environ.get("FIREWORKS_MODEL_MAP", _DEFAULT_MODEL_MAP)
)

# --- Output token caps per category (Fireworks path — these cost tokens) --
MAX_TOKENS = {
    "sentiment": 80,
    "summarization": 120,
    "ner": 160,
    "factual": 200,
    "math": 320,       # room for brief working
    "logic": 360,      # constraint puzzles need some reasoning
    "debug": 480,      # corrected code can be long
    "codegen": 480,
    "general": 300,
}

# --- Output token caps for the LOCAL path (free tokens, but CPU is slow so ---
# --- keep these tight to stay under the 30s/request budget) ----------------
LOCAL_MAX_TOKENS = {
    "sentiment": 70,
    "summarization": 90,
    "ner": 140,
    "factual": 170,
    "general": 170,
}
