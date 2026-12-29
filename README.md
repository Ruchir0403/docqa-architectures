# docqa-architectures

Comparing four ways to build a document question-answering system with an LLM.

| # | Architecture | How it works |
|---|---|---|
| 1 | Full context | All documents go into the prompt, one LLM call |
| 2 | RAG | Top 5 passages are retrieved once, one LLM call |
| 3 | Agent | LangGraph agent that chooses its own searches and can use a calculator |
| 4 | Agent + verifier | The same agent, plus a checker that can send a draft back once |

All four use the same model (Gemini Flash-Lite, temperature 0), the same output format and, for 2 to 4,
the same retriever (MiniLM embeddings + FAISS, k = 5).

**Documents:** four essays published by Aeon in December 2026.
**Test set:** 30 questions (10 simple, 8 multi-step, 6 calculation, 6 unanswerable) in `eval/questions.json`.
**Metrics:** correctness, factual grounding, latency, tokens, failure types.

## Results

| Architecture | Correct | Grounded | Median latency | Tokens / question | LLM calls / question |
|---|---|---|---|---|---|
| 1 Full context | **95.0%** | 100% | 3.8 s | 19,586 | 1.0 |
| 2 RAG | 73.3% | 96.7% | 5.2 s | **1,143** | 1.0 |
| 3 Agent | 91.7% | 100% | 13.1 s | 4,424 | 2.9 |
| 4 Agent + verifier | 91.7% | 100% | 22.2 s | 7,058 | 4.1 |

![Correctness by question type](results/chart_by_type.png)

- Full context was the most accurate but used about 17 times as many tokens as RAG.
- Most RAG failures were refusals caused by a passage that was not retrieved. The agent fixed five of seven by searching again.
- The verifier changed no answers and added 60% more tokens.

See [report/Project_Report.pdf](report/Project_Report.pdf) for the analysis and limitations.

## Setup (Windows PowerShell, Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create a file `.env` with a free key from [Google AI Studio](https://aistudio.google.com): `GEMINI_API_KEY=your-key`

The essays are copyrighted, so they are not in this repository. Open each link, print it to PDF and save it in `data/raw/`:

| File name | Essay |
|---|---|
| `brain_models.pdf` | https://aeon.co/essays/how-whole-brain-models-map-our-turbulent-consciousness |
| `neanderthals.pdf` | https://aeon.co/essays/what-the-science-and-fiction-of-neanderthals-says-about-us |
| `ai_science_tool.pdf` | https://aeon.co/essays/ai-is-a-good-scientific-tool-no-more-but-also-no-less |
| `louis_hartz.pdf` | https://aeon.co/essays/louis-hartzs-critique-of-the-liberal-tradition-in-america |

## Run

```powershell
python -m src.ingest            # PDFs -> clean text and chunks
python run_eval.py --limit 2    # quick check
python run_eval.py              # full experiment (about 240 calls, free tier)
```

Results are written to `results/`. Replies are cached, so an interrupted run continues where it stopped.

## Files

| Path | Purpose |
|---|---|
| `src/config.py` | Settings and paths |
| `src/llm.py` | All Gemini calls: cache, rate limit, retries, token counts |
| `src/ingest.py` | PDF text extraction, cleaning, chunking |
| `src/retriever.py` | Semantic search |
| `src/tools.py` | Search and calculator tools for the agents |
| `src/arch1_full_context.py` ... `src/arch4_verified.py` | The four architectures |
| `src/judge.py` | Scoring by rules and an LLM judge |
| `run_eval.py`, `analyze.py`, `analyze.ipynb` | Experiment, tables and charts |
| `report/` | Project report |
