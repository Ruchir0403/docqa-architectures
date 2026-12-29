"""PDFs in data/raw  ->  data/docs.json (full texts) + data/chunks.json.
Run from the project root:  python -m src.ingest"""
import json, re, unicodedata
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from . import config as C

JUNK = re.compile(r"(newsletter subscribers|100 per cent free|unsubscribe anytime|^Daily:|^Weekly:|"
                  r"^Sign up$|already subscribed|^Privacy Policy$|SYNDICATE THIS ESSAY|^Save$|^Share$|"
                  r"Listen to this essay|minute listen|PREFER AEON ON GOOGLE|aeon\.co/|^\d+/\d+$)", re.I)
HEADER = re.compile(r"\d+/\d+/\d+, \d+:\d+ [AP]M .*?\| Aeon Essays")   # printed on top of every page
END = re.compile(r"We publish hard-won knowledge", re.I)   # start of Aeon's donation/related footer


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)       # one-character ligatures ("fi", "fl") -> letters
    text = HEADER.sub("", text)
    m = END.search(text)
    if m:
        text = text[:m.start()]
    lines = [l.strip() for l in text.splitlines()]
    lines = [l for l in lines if l and not JUNK.search(l)]
    text = "\n".join(lines)
    text = re.sub(r"-\n(\w)", r"\1", text)           # re-join hyphenated line breaks
    text = re.sub(r"(?<![.!?:’”'\"])\n(?=[a-z])", " ", text)   # join broken sentences
    text = re.sub(r"(?m)^([B-HJ-Z]) ([a-z])", r"\1\2", text)  # drop capitals: "T here" -> "There"
    return text


def doc_key_map() -> dict:
    q = json.loads(C.QUESTIONS.read_text(encoding="utf-8"))
    return {v["file"]: k for k, v in q["documents"].items()}


def build():
    keys = doc_key_map()
    pdfs = sorted(C.DATA_RAW.glob("*.pdf"))
    missing = set(keys) - {p.name for p in pdfs}
    if missing:
        raise SystemExit(f"Missing PDFs in data/raw: {sorted(missing)}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=C.CHUNK_SIZE, chunk_overlap=C.CHUNK_OVERLAP)
    docs, chunks = {}, []
    for pdf in pdfs:
        if pdf.name not in keys:
            print(f"skip {pdf.name} (not in questions.json documents)")
            continue
        key = keys[pdf.name]
        text = clean("\n".join(p.extract_text() or "" for p in PdfReader(pdf).pages))
        docs[key] = text
        for i, ch in enumerate(splitter.split_text(text)):
            chunks.append({"id": f"{key}-{i:03d}", "doc": key, "chunk_idx": i, "text": ch})
        print(f"{key:12s} {len(text):>7,} chars  ~{len(text)//4:>6,} tokens")

    C.DOCS_JSON.write_text(json.dumps(docs, ensure_ascii=False, indent=1), encoding="utf-8")
    C.CHUNKS.write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    total = sum(map(len, docs.values()))
    print(f"\n{len(chunks)} chunks | full corpus ~{total//4:,} tokens -> {C.CHUNKS.name}, {C.DOCS_JSON.name}")


if __name__ == "__main__":
    build()
