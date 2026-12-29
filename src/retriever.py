"""Shared retriever for Arch 2-4: same model, same index, same k."""
import json
import faiss, numpy as np
from sentence_transformers import SentenceTransformer
from . import config as C


class Retriever:
    def __init__(self):
        self.chunks = json.loads(C.CHUNKS.read_text(encoding="utf-8"))
        self.model = SentenceTransformer(C.EMBED_MODEL, device="cpu")
        emb = self.model.encode_document([c["text"] for c in self.chunks],
                                         normalize_embeddings=True, batch_size=32)
        self.index = faiss.IndexFlatIP(emb.shape[1])     # exact cosine (vectors normalised)
        self.index.add(np.asarray(emb, dtype="float32"))

    def search(self, query: str, k: int = C.TOP_K) -> list[dict]:
        q = self.model.encode_query([query], normalize_embeddings=True)
        scores, ids = self.index.search(np.asarray(q, dtype="float32"), k)
        return [{**self.chunks[i], "score": round(float(s), 4)} for s, i in zip(scores[0], ids[0]) if i != -1]


def format_hits(hits: list[dict]) -> str:
    return "\n\n".join(f"[{h['id']}] (essay: {h['doc']})\n{h['text']}" for h in hits)