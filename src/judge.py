"""Scores one answer: correct (0, 0.5 or 1) and grounded (True/False).

Refusals and unanswerable questions are scored by simple rules.
Everything else is scored by an LLM judge that sees the reference answer and the source essays."""
import json
from typing import Literal
from pydantic import BaseModel
from . import config as C
from .llm import call_json


class Judgement(BaseModel):
    reason: str
    correct: Literal[0, 0.5, 1]
    grounded: bool


PROMPT = """You are grading an answer to a question about some essays. Be strict and fair.

correct:
  1   = same meaning as the reference answer, covering all its key points (wording may differ)
  0.5 = partly right: a key point is missing, or one detail is wrong
  0   = wrong, or does not answer the question
  Extra true detail is fine. Reasonable rounding of a number is fine.
grounded:
  true  = every factual claim in the answer is supported by the source text (simple arithmetic on it is fine)
  false = at least one claim is not in the source text, or contradicts it

<source_text>
{source}
</source_text>

Question: {question}
Reference answer: {reference}
Answer to grade: {answer}

Give a one-sentence reason, then the scores."""

_DOCS = None

def judge(q: dict, answer) -> dict:
    """q = one entry of questions.json, answer = an Answer object or None."""
    global _DOCS
    if answer is None:
        return {"correct": 0.0, "grounded": False, "reason": "no valid answer produced", "failure": "no answer"}
    if not q["answerable"]:
        ok = not answer.found
        return {"correct": float(ok), "grounded": ok, "failure": "" if ok else "false answer",
                "reason": "correctly refused" if ok else "answered a question the essays do not cover"}
    if not answer.found:
        return {"correct": 0.0, "grounded": True, "reason": "refused, but the essays contain the answer",
                "failure": "wrong refusal"}

    if _DOCS is None:
        _DOCS = json.loads(C.DOCS_JSON.read_text(encoding="utf-8"))
    source = "\n\n".join(f"[{s}]\n{_DOCS[s]}" for s in q["source"])
    j, _ = call_json(PROMPT.format(source=source, question=q["question"],
                     reference=q["reference_answer"], answer=answer.answer), Judgement, tag="judge")
    if j is None:
        return {"correct": None, "grounded": None, "reason": "judge reply unreadable", "failure": "judge error"}
    failure = {0: "wrong answer", 0.5: "partial answer", 1: ""}[j.correct]
    if not failure and not j.grounded:
        failure = "unsupported detail"
    return {"correct": float(j.correct), "grounded": j.grounded, "reason": j.reason, "failure": failure}
