"""Try Arch 1 and 2 on 3 questions (6 API calls). Run: python smoke_test.py"""
import json
from src import config as C, arch1_full_context as a1, arch2_rag as a2

qs = json.loads(C.QUESTIONS.read_text(encoding="utf-8"))["questions"]
for q in [qs[0], qs[18], qs[24]]:          # one simple, one calculation, one unanswerable
    print(f"\n=== {q['id']} [{q['type']}] {q['question']}\nREF: {q['reference_answer']}")
    for name, arch in (("arch1", a1), ("arch2", a2)):
        out = arch.run(q["question"])
        c = out["llm_calls"][0]
        print(f"  {name}: {out['answer']}\n         tokens in/out={c['in_tokens']}/{c['out_tokens']} "
              f"latency={c['latency_s']}s cached={c['cached']} retrieved={out['retrieved']}")