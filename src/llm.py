"""One door to Gemini: caching, rate limiting, retries, token logging.
Every architecture calls call_llm / call_json, so the comparison stays fair."""
import hashlib, json, re, time
from typing import Optional
from google import genai
from pydantic import BaseModel, ValidationError
from . import config as C


class Answer(BaseModel):
    """Shared output schema for all four architectures."""
    answer: str
    section: Optional[str] = None   # which essay / passage it came from
    found: bool                     # False => "Not stated in the documents."


_client = None
_last_call = 0.0
_temp_ok = True          # flips to False if the SDK rejects generation_config


def _get_client():
    global _client
    if _client is None:
        _client = genai.Client()          # reads GEMINI_API_KEY from env
    return _client


def _key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:24]


def _usage(r) -> tuple[int, int]:
    """Token counts, tolerant of field-name differences between SDK versions."""
    d = r.model_dump() if hasattr(r, "model_dump") else {}
    u = d.get("usage") or d.get("usage_metadata") or {}
    def pick(*names):
        for n in names:
            if u.get(n) is not None:
                return int(u[n])
        return 0
    return (pick("total_input_tokens", "input_tokens", "prompt_token_count"),
            pick("total_output_tokens", "output_tokens", "candidates_token_count")
            + pick("total_thought_tokens"))        # hidden reasoning tokens count as output


def _create(prompt):
    global _temp_ok
    kw = dict(model=C.MODEL, input=prompt, store=False)
    if _temp_ok:
        try:
            return _get_client().interactions.create(**kw, generation_config={"temperature": C.TEMPERATURE})
        except (TypeError, ValidationError) as e:
            _temp_ok = False
            print(f"[llm] temperature not accepted by SDK ({type(e).__name__}); using default")
    return _get_client().interactions.create(**kw)


def call_llm(prompt: str, system: Optional[str] = None, tag: str = "", use_cache: bool = True) -> dict:
    """Returns {text, in_tokens, out_tokens, latency_s, cached}."""
    global _last_call
    full = f"{system}\n\n{prompt}" if system else prompt
    k = _key(C.MODEL, C.TEMPERATURE, full)
    f = C.CACHE / f"{k}.json"
    if use_cache and f.exists():
        d = json.loads(f.read_text(encoding="utf-8"))
        d["cached"] = True
        return d

    for attempt in range(C.MAX_RETRIES):
        wait = C.SLEEP_S - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
        t0 = time.time()
        try:
            r = _create(full)
            _last_call = time.time()
            break
        except Exception as e:
            _last_call = time.time()
            msg = str(e)
            if any(x in msg for x in ("429", "RESOURCE_EXHAUSTED", "500", "502", "503", "504", "timed out", "onnection")):
                back = 30 * (attempt + 1)
                print(f"[llm] busy or rate-limited (attempt {attempt+1}), sleeping {back}s")
                time.sleep(back)
                continue
            raise
    else:
        raise RuntimeError("Gemini still rate-limited after retries (daily quota? resets 1:30 pm IST)")

    tin, tout = _usage(r)
    d = {"text": r.output_text or "", "in_tokens": tin, "out_tokens": tout,
         "latency_s": round(_last_call - t0, 3), "cached": False}
    f.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    with open(C.CALL_LOG, "a", encoding="utf-8") as log:
        log.write(json.dumps({"ts": time.time(), "tag": tag, "key": k, **{x: d[x] for x in
                              ("in_tokens", "out_tokens", "latency_s")}}) + "\n")
    return d


def call_json(prompt: str, schema: type[BaseModel] = Answer, system: Optional[str] = None, tag: str = ""):
    """Ask for JSON matching `schema`. Returns (parsed_obj_or_None, raw_call_dict)."""
    instr = ("\n\nRespond with ONLY one JSON object (no markdown fences) matching this JSON schema:\n"
             + json.dumps(schema.model_json_schema()))
    d = call_llm(prompt + instr, system=system, tag=tag)
    m = re.search(r"\{.*\}", d["text"], re.S)
    try:
        obj = schema.model_validate_json(m.group(0)) if m else None
    except ValidationError:
        obj = None
    return obj, d
