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
METRICS_PATH = os.environ.get("METRICS_PATH", "/output/metrics.json")

# --- Concurrency / timeouts ----------------------------------------------
FIREWORKS_CONCURRENCY = int(os.environ.get("FIREWORKS_CONCURRENCY", "16"))
PER_TASK_TIMEOUT = int(os.environ.get("PER_TASK_TIMEOUT", "28"))   # < 30s/request
# Local CPU generation is slow (~10 tok/s on the 2 vCPU grading VM). At the old
# 27s a math or logic answer was cut off mid-generation and thrown away *after*
# paying its full latency — the worst of both worlds. 45s lets those finish;
# OVERALL_TIMEOUT is what actually protects the 10-minute run budget, and it no
# longer discards completed work when it fires (see agent.run()).
LOCAL_TASK_TIMEOUT = int(os.environ.get("LOCAL_TASK_TIMEOUT", "45"))
OVERALL_TIMEOUT = int(os.environ.get("OVERALL_TIMEOUT", "540"))    # < 10 min total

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
# These are caps, not targets: the model stops at EOS, so a generous cap costs
# nothing extra on a well-behaved answer.
#
# They used to be far tighter (80-480), which was actively counter-productive.
# minimax-m3 is a *reasoning* model: it spends an invisible "thinking" pass
# before emitting any visible content, and that pass is billed. Under a tight
# cap the budget is consumed entirely by reasoning and `message.content` comes
# back EMPTY — we paid full price for nothing, then silently fell back to the
# (also truncated) local route. That is the single largest known contributor to
# the 57.9% accuracy score, and it is why raising these caps is expected to
# *reduce* wasted spend rather than increase it: tokens that produce an answer
# replace tokens that produced an empty string.
#
# metrics.json's `wasted_reasoning_calls` counter exists to verify this: it must
# be 0 on a healthy run.
MAX_TOKENS = {
    "sentiment": 220,       # label + one clause, but reasoning burns ~100 first
    "summarization": 1800,  # reasoning over a full source passage is expensive
    "ner": 600,             # JSON/line list, ~15 entities
    "factual": 400,         # multi-part "compare X and Y" without truncating
    "math": 700,            # step-by-step working + final answer
    "logic": 4096,          # constraint puzzles need the full reasoning trace
    "debug": 1024,          # bug explanation + full corrected function
    "codegen": 4096,        # ~1000-1500 of CoT before the function even starts
    "general": 600,
}

# --- Output token caps for the LOCAL path ---------------------------------
# Local tokens are FREE and do not count toward the score, so the only real
# constraint here is wall-clock: at ~10 tok/s on 2 vCPU, LOCAL_TASK_TIMEOUT
# bounds what is actually reachable long before these caps do.
#
# Every category must appear here. The old table listed only the four
# local-by-default ones, so when a Fireworks call failed and a math/logic/debug/
# codegen task fell back to local, it silently used the 170-token default and
# produced a truncated answer — a second, independent cause of lost accuracy.
LOCAL_MAX_TOKENS = {
    "sentiment": 200,
    "summarization": 512,
    "ner": 512,
    "factual": 512,
    "math": 768,
    "logic": 768,
    "debug": 1024,
    "codegen": 1024,
    "general": 512,
}
DEFAULT_LOCAL_MAX_TOKENS = 512
DEFAULT_MAX_TOKENS = 600
