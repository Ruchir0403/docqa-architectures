"""Runs all 4 architectures on all 30 questions, scores them and builds the tables and charts.

    python run_eval.py            everything
    python run_eval.py --limit 2  only the first 2 questions (quick check)

Safe to stop (Ctrl+C) and start again: finished Gemini calls are read from results/cache."""
import argparse, json
from src import config as C
from src import arch1_full_context, arch2_rag, arch3_agent, arch4_verified
from src.judge import judge

ARCHS = {"1 Full context": arch1_full_context, "2 RAG": arch2_rag,
         "3 Agent": arch3_agent, "4 Agent + verifier": arch4_verified}
OUT = C.RESULTS / "answers.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    questions = json.loads(C.QUESTIONS.read_text(encoding="utf-8"))["questions"][:args.limit]

    rows = []
    for n, q in enumerate(questions, 1):
        print(f"\n[{n}/{len(questions)}] {q['id']} ({q['type']}) {q['question'][:80]}")
        for name, arch in ARCHS.items():
            out = arch.run(q["question"])
            ans, calls = out["answer"], out["llm_calls"]
            score = judge(q, ans)
            rows.append({
                "qid": q["id"], "type": q["type"], "arch": name, "question": q["question"],
                "reference": q["reference_answer"],
                "answer": ans.answer if ans else None, "found": ans.found if ans else None,
                "section": ans.section if ans else None, **score,
                "latency_s": round(sum(c["latency_s"] for c in calls), 2),
                "in_tokens": sum(c["in_tokens"] for c in calls),
                "out_tokens": sum(c["out_tokens"] for c in calls),
                "llm_calls": len(calls), "retrieved": out["retrieved"], "trace": out.get("trace", [])})
            print(f"   {name:20s} correct={score['correct']}  grounded={score['grounded']}  {score['failure']}")
        # saved after every question, so nothing is lost if the run stops
        OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    print(f"\nSaved {len(rows)} answers to {OUT}")
    import analyze
    analyze.main()


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        print(f"\nSTOPPED: {e}\nNothing is lost. Run the same command again later and it continues from the cache.")
