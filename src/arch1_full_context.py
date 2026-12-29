"""Architecture 1: no retrieval - all four essays go into the prompt."""
import json
from . import config as C
from .llm import call_json, Answer

PROMPT = """You are answering questions about four essays. Use ONLY the essays below.
If the answer is not in them, set found=false and answer exactly "Not stated in the documents."
For calculations, show the numbers you used in the answer. Put the essay key in `section`.

<essays>
{essays}
</essays>

Question: {question}"""

_DOCS = None

def run(question: str) -> dict:
    global _DOCS
    if _DOCS is None:
        _DOCS = json.loads(C.DOCS_JSON.read_text(encoding="utf-8"))
    essays = "\n\n".join(f'<essay key="{k}">\n{v}\n</essay>' for k, v in _DOCS.items())
    ans, call = call_json(PROMPT.format(essays=essays, question=question), Answer, tag="arch1")
    return {"answer": ans, "llm_calls": [call], "retrieved": []}