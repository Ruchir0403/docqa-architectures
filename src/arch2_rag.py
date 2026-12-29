"""Architecture 2: standard RAG - retrieve top-k chunks once, answer once."""
from .llm import call_json, Answer
from .retriever import Retriever, format_hits

PROMPT = """Answer the question using ONLY the passages below.
If the answer is not in them, set found=false and answer exactly "Not stated in the documents."
For calculations, show the numbers you used in the answer. Put the passage id(s) in `section`.

<passages>
{context}
</passages>

Question: {question}"""

_R = None

def run(question: str) -> dict:
    global _R
    if _R is None:
        _R = Retriever()
    hits = _R.search(question)
    ans, call = call_json(PROMPT.format(context=format_hits(hits), question=question), Answer, tag="arch2")
    return {"answer": ans, "llm_calls": [call], "retrieved": [h["id"] for h in hits]}