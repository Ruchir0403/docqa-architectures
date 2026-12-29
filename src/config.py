"""All settings in one place. Every other file imports from here."""
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DATA_RAW  = ROOT / "data" / "raw"
DOCS_JSON = ROOT / "data" / "docs.json"      # full text per essay (Arch 1)
CHUNKS    = ROOT / "data" / "chunks.json"    # chunks (Arch 2-4)
QUESTIONS = ROOT / "eval" / "questions.json"
RESULTS   = ROOT / "results"
CACHE     = RESULTS / "cache"
CALL_LOG  = RESULTS / "llm_calls.jsonl"

MODEL       = "gemini-3.5-flash-lite"
TEMPERATURE = 0.0
EMBED_MODEL = "multi-qa-MiniLM-L6-cos-v1"
CHUNK_SIZE, CHUNK_OVERLAP = 1000, 200
TOP_K = 5

SLEEP_S     = 5.0    # gap between real API calls (free-tier rate limit)
MAX_RETRIES = 5

for p in (RESULTS, CACHE):
    p.mkdir(parents=True, exist_ok=True)