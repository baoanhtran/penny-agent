"""
Per-category system prompts.

Kept deliberately terse: on the Fireworks path every character here is an input
token counted against your score on *every* call. The base rule enforces English
and answer-only output (no preamble, no restating the question) which both keeps
tokens down and helps the LLM-judge see a clean answer.
"""

_BASE = (
    "Answer in English. Be correct and concise. "
    "Give only the answer: no preamble, no restating the question."
)

# Small, category-specific nudges that improve judge scores without much cost.
_EXTRA = {
    "sentiment": "Label the sentiment as positive, negative, mixed, or neutral, "
                 "then give one short clause of justification.",
    "summarization": "Obey any length or format constraint exactly.",
    "ner": "For each named entity write one line: the entity text, then ' - ', "
           "then its type (PERSON, ORG, LOCATION, or DATE). "
           "Use the real entity words, e.g. 'Barack Obama - PERSON'.",
    "math": "Show minimal working, then put the final answer on the last line.",
    "logic": "Reason briefly, then state the conclusion on the last line.",
    "debug": "Name the bug in one line, then give the corrected code in one code block.",
    "codegen": "Return only the function in a single code block, no explanation.",
}


def system_prompt_for(category: str) -> str:
    extra = _EXTRA.get(category, "")
    return f"{_BASE} {extra}".strip() if extra else _BASE
