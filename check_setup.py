"""Run once after installing: python check_setup.py
Checks every import, the .env key, a local embedding, FAISS, and ONE Gemini call."""
import os, sys
print("Python", sys.version.split()[0])
assert sys.version_info[:2] == (3, 12), "Use Python 3.12 (the .venv one)"

import google.genai, langgraph, langchain_core, langchain_google_genai, faiss, pypdf, pandas, torch
import sentence_transformers, langchain_text_splitters, matplotlib, pydantic
print("imports OK | torch", torch.__version__, "| CUDA:", torch.cuda.is_available(), "(False is fine)")

from dotenv import load_dotenv
load_dotenv()
key = os.getenv("GEMINI_API_KEY")
assert key and key != "paste-your-key-here", "GEMINI_API_KEY missing in .env"
print("API key loaded (ends ...%s)" % key[-4:])

from sentence_transformers import SentenceTransformer
import numpy as np
m = SentenceTransformer("multi-qa-MiniLM-L6-cos-v1")   # first run downloads ~90 MB, no token needed
d = m.encode_document(["AlphaFold predicts protein structures.", "Hartz wrote about liberalism."],
                      normalize_embeddings=True)
q = m.encode_query(["Who wrote about American liberalism?"], normalize_embeddings=True)
idx = faiss.IndexFlatIP(d.shape[1]); idx.add(np.asarray(d, dtype="float32"))
print("FAISS top hit:", idx.search(np.asarray(q, dtype="float32"), 1)[1][0][0], "(expect 1)")

from google import genai
client = genai.Client()   # reads GEMINI_API_KEY from the environment
r = client.interactions.create(model="gemini-3.5-flash-lite", input="Reply with just: OK", store=False)
print("Gemini says:", r.output_text)
print("\nALL CHECKS PASSED")
