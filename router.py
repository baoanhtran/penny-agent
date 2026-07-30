"""
Local, zero-cost task router.

`classify()` maps a prompt to one of the eight capability categories using
scored keyword/regex matching. It runs entirely locally, so it costs no
Fireworks tokens. The category drives three decisions downstream:

  1. local vs. Fireworks (config.LOCAL_CATEGORIES),
  2. the system prompt (prompts.system_prompt_for), and
  3. the output token budget (config.MAX_TOKENS / LOCAL_MAX_TOKENS).

Scoring, not first-match
------------------------
The original version returned the first category whose keyword list matched,
which made the *order of the if-blocks* the real decision-maker. Two failure
modes followed, both measured at 56.2% correct on tests/tasks_dev.json:

  * a single incidental word hijacked the route — "Write a function that returns
    a summary of a list" matched "summary" and was routed to summarization
    before the codegen block was ever reached;
  * anything phrased outside the exact keyword list fell through every block to
    "general" (11 of 32 dev tasks), which meant the generic system prompt and
    the wrong token budget for what were really logic puzzles and NER tasks.

Now every category is scored against all of its patterns and the highest score
wins, with PRIORITY breaking ties in specific -> generic order. Misclassification
is still never fatal — the worst case is a looser token cap or a task answered
remotely that could have been answered locally — but it is no longer decided by
which keyword happened to be checked first.

Verify any change here with `python tests/check_classifier.py` (free, offline).
"""

import re

# Patterns are scored, so overlapping entries are a feature: a prompt that hits
# several patterns for one category beats a prompt that incidentally hits one.
CATEGORY_PATTERNS = {
    "debug": [
        r"\bbug\b", r"\bdebug\b", r"fix (the|this) (code|bug|function)",
        r"corrected (version|implementation)", r"what'?s wrong with",
        r"why does this (code|function)", r"this (function|code) should",
        r"identify the (mistake|error|bug|issue)", r"never (reaches|returns|terminates)",
        r"keeps? returning", r"how do i fix", r"raise[sd]? an? \w*(error|exception)",
        r"find and fix",
    ],
    "codegen": [
        r"write a (python )?(function|program|script|class)",
        r"implement a (python )?(function|class|method)",
        r"implement (this|the following)", r"\bwrite code\b",
        r"\bpython code\b", r"produce (python )?code", r"generate code",
        r"function (that|which) (returns|takes|accepts|computes|merges|counts)",
        r"`\w+\([^)]*\)`", r"->\s*(bool|int|str|float|list|dict)",
    ],
    "ner": [
        r"named entit", r"extract .*entit", r"label .*entit", r"identify .*entit",
        r"every entity", r"grouped by type", r"identify and label",
        r"\b(PERSON|ORG|ORGANIZATION|LOCATION)\b",
        r"person,? (and )?(organi[sz]ation|company)",
        r"(people|persons?),? (and )?(places?|cities|locations?)",
        r"list every (person|name|entity)", r"pull out the (people|names|entities)",
        r"(mentioned|appearing) in (the|this)",
        r"(people|places|persons?),? .*\band dates\b",
    ],
    "logic": [
        r"\beach owns?\b", r"\bexactly one\b", r"\bno two\b", r"\bdeduce\b",
        r"who owns", r"sits? (next to|immediately|in a row)",
        r"sit in a row", r"at (either|both) ends?", r"\bimmediately (left|right|after|before|above|below)\b",
        r"finish(ed|ing)? (before|after|order|last|first)",
        r"every label is wrong", r"all labels? are wrong",
        r"you may inspect", r"inspect one",
        r"where does each", r"what was the (finishing )?order",
        r"\bconstraint\b", r"must be true", r"taller than",
        r"if and only if", r"(three|four|five|six) (people|friends|boxes|runners|houses)",
    ],
    "sentiment": [
        r"\bsentiment\b", r"positive or negative", r"positive[,/] negative",
        r"classify the tone", r"label the tone", r"\btone of\b",
        r"how does .* feel", r"feel about", r"is this review",
        r"customer feedback", r"\breview\b.*\bjustify\b",
    ],
    "summarization": [
        r"summari[sz]e", r"\bsummary\b", r"\btl;?dr\b", r"\bcondense\b",
        r"\bshorten\b", r"in one sentence", r"in a sentence", r"one-sentence",
        r"no more than \d+ words", r"in exactly \d+ words",
        r"exactly \d+ (bullet|sentence)", r"\d+ bullet points?",
        r"main point", r"key points?", r"capture the",
    ],
    "math": [
        r"\bcalculate\b", r"\d+\s*%", r"\bpercent(age)?\b", r"\$\s?\d",
        r"how (much|many)\b", r"sum of", r"average of", r"product of",
        r"\bprojection\b", r"compounded? (annually|monthly|quarterly)",
        r"\bdiscount(ed)?\b", r"interest rate", r"final price", r"\binvestment\b",
        r"what is (its |the )?(speed|total|average|final price|difference|product)",
        r"\bkm/h\b", r"\bspeed\b", r"\d+/\d+\s+full",
        r"\d+\s*(km|miles?|litres?|liters?|kg|grams?|minutes?|hours?|years?)\b",
        r"how (fast|far|long)\b", r"needed to fill",
    ],
    "factual": [
        r"^what (is|are|causes|does|do|was|were)", r"^explain\b", r"^describe\b",
        r"^why (is|does|do|are|can|did)", r"^how (does|do|is|are|did)",
        r"^who (is|was|were)", r"\bdefine\b", r"difference between",
        r"distinguish between", r"capital of", r"quick question",
        r"explain (why|how|what)", r"concise explanation",
    ],
}

# Tie-break order: specific -> generic. This decides only genuine score ties,
# e.g. "write a function that returns a summary" scores 1 for codegen and 1 for
# summarization, and codegen is the right read.
PRIORITY = ["debug", "codegen", "ner", "logic", "sentiment",
            "summarization", "math", "factual"]

# A prompt that merely *contains* proper nouns is not an NER task. Without this
# guard, entity-shaped patterns fire on logic puzzles full of people's names.
_NER_REQUIRED = re.compile(
    r"named entit|entit(y|ies)|extract|identify and label|list every|pull out|"
    r"grouped by type|\b(PERSON|ORG|ORGANIZATION|LOCATION)\b",
    re.IGNORECASE,
)


def _score(prompt: str) -> dict:
    scores = {cat: 0 for cat in CATEGORY_PATTERNS}
    for cat, patterns in CATEGORY_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, prompt, flags=re.IGNORECASE):
                scores[cat] += 1
    return scores


def classify(prompt: str) -> str:
    p = prompt or ""
    scores = _score(p)

    best, best_score = "factual", 0
    for cat in PRIORITY:
        if scores[cat] > best_score:
            best, best_score = cat, scores[cat]

    if best == "ner" and not _NER_REQUIRED.search(p):
        # Reject the NER read and fall through to the next-best scoring
        # category, so a name-heavy logic puzzle stays a logic puzzle.
        for cat in PRIORITY:
            if cat != "ner" and scores[cat] > 0:
                return cat
        return "factual"

    # Nothing matched at all: "factual" is the safest default — it is answered
    # locally (0 tokens) and its prompt is the least constraining of the eight.
    return best if best_score > 0 else "factual"
