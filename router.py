"""
Local, zero-cost task router.

`classify()` maps a prompt to one of the eight capability categories (plus a
"general" fallback) using cheap keyword heuristics. It runs entirely locally, so
it costs no Fireworks tokens. The category drives two decisions downstream:

  1. local vs. Fireworks (config.LOCAL_CATEGORIES), and
  2. the output token budget (config.MAX_TOKENS / LOCAL_MAX_TOKENS).

A misclassification is never fatal: the worst case is a slightly loose token cap
or an easy task sent to Fireworks instead of the local model.
"""


def classify(prompt: str) -> str:
    p = (prompt or "").lower()

    def has(*words) -> bool:
        return any(w in p for w in words)

    # Order matters: more specific / higher-signal categories first.
    if has("summarise", "summarize", "summary", "tl;dr", "in one sentence",
           "in a sentence", "in exactly one", "condense", "shorten",
           "one-sentence"):
        return "summarization"

    if has("sentiment", "positive or negative", "positive, negative",
           "positive/negative", "classify the tone", "is this review"):
        return "sentiment"

    if has("named entit", "extract entit", "extract all entit",
           "extract the entit", "entities and their", " ner ",
           "person, org", "person, organization"):
        return "ner"

    if has("bug", "debug", "fix the code", "fix this code", "what's wrong with",
           "whats wrong with", "corrected version", "corrected implementation",
           "find and fix", "why does this code", "this function should"):
        return "debug"

    if has("write a function", "implement a function", "write a python",
           "write a program", "write code", "generate code", "implement the",
           "returns the", "function that returns", "def "):
        return "codegen"

    if has("puzzle", "each own", "each owns", "exactly one", "no two",
           "deduce", "who owns", "who is the", "constraint", "must be true",
           "sits next to", "taller than", "if and only if"):
        return "logic"

    if has("calculate", "percent", "%", "how much", "how many", "sum of",
           "average of", "product of", "projection", "compound", "discount",
           "interest rate", "final price", "what is the total", "remain",
           "per hour", "per day"):
        return "math"

    if has("what is", "what are", "explain", "define", "how does", "how do",
           "describe", "why is", "why do", "who was", "who is", "capital of",
           "difference between"):
        return "factual"

    return "general"
