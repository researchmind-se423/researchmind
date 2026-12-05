"""Single LLM interface: Gemini / Groq, disk cache, retries and automatic fallback provider."""
import hashlib
import json
import re

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

import config

_CACHE = config.CACHE_DIR / "llm"
_CACHE.mkdir(exist_ok=True)

# Models whose daily quota ran out in this process: skipped until restart, so every call does not
# waste time retrying a model that will fail anyway.
_EXHAUSTED: set[str] = set()
_RETRY_DELAY = re.compile(r"retryDelay'?\"?:\s*'?\"?(\d+(?:\.\d+)?)s")


def is_daily_quota(err: BaseException) -> bool:
    """A free-tier daily limit (e.g. Gemini's GenerateRequestsPerDay...): retrying today is pointless."""
    return "PerDay" in str(err)


def _wait(state) -> float:
    """Waits as long as the API asks on a rate-limit error (capped), otherwise backs off exponentially."""
    err = state.outcome.exception() if state.outcome else None
    m = _RETRY_DELAY.search(str(err)) if err else None
    if m:
        return min(float(m.group(1)) + 1, 65)
    return wait_exponential(min=2, max=30)(state)


_retry = retry(stop=stop_after_attempt(4), wait=_wait, reraise=True,
               retry=retry_if_exception(lambda e: not is_daily_quota(e)))


def _key(provider: str, model: str, system: str, prompt: str, json_mode: bool) -> str:
    raw = json.dumps([provider, model, system, prompt, json_mode], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@_retry
def _call_gemini(system: str, prompt: str, json_mode: bool, model: str | None = None) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=config.GEMINI_API_KEY)
    cfg = types.GenerateContentConfig(
        system_instruction=system or None,
        response_mime_type="application/json" if json_mode else None,
        temperature=0.2,
    )
    resp = client.models.generate_content(model=model or config.GEMINI_MODEL, contents=prompt, config=cfg)
    return resp.text or ""


@_retry
def _call_groq(system: str, prompt: str, json_mode: bool) -> str:
    from groq import Groq

    client = Groq(api_key=config.GROQ_API_KEY)
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
    resp = client.chat.completions.create(
        model=config.GROQ_MODEL, messages=messages, temperature=0.2, **kwargs
    )
    return resp.choices[0].message.content or ""


_PROVIDERS = {
    "gemini": (_call_gemini, lambda: config.GEMINI_API_KEY, lambda: config.GEMINI_MODEL),
    "groq": (_call_groq, lambda: config.GROQ_API_KEY, lambda: config.GROQ_MODEL),
    # A fallback even without a Groq key: the same Gemini key, a lighter model with its own quota.
    "gemini_lite": (
        lambda s, p, j: _call_gemini(s, p, j, model=config.GEMINI_FALLBACK_MODEL),
        lambda: config.GEMINI_API_KEY,
        lambda: config.GEMINI_FALLBACK_MODEL,
    ),
}


def generate(prompt: str, system: str = "", json_mode: bool = False) -> str:
    """Generates text. Checks the cache first, then the main provider, then the fallbacks on error."""
    order = [config.LLM_PROVIDER] + [p for p in _PROVIDERS if p != config.LLM_PROVIDER]
    last_err: Exception | None = None
    for name in order:
        call, get_key, get_model = _PROVIDERS[name]
        if not get_key():
            continue
        if f"{name}:{get_model()}" in _EXHAUSTED:
            last_err = RuntimeError(f"{name} ({get_model()}) daily quota exhausted")
            continue
        path = _CACHE / f"{_key(name, get_model(), system, prompt, json_mode)}.txt"
        if path.exists():
            return path.read_text(encoding="utf-8")
        try:
            out = call(system, prompt, json_mode)
        except Exception as e:  # rate limit, network error etc. -> try the next provider
            last_err = e
            if is_daily_quota(e):
                _EXHAUSTED.add(f"{name}:{get_model()}")
            continue
        if not out.strip():  # do not cache an empty answer, try the next provider
            last_err = RuntimeError(f"{name} returned an empty answer")
            continue
        path.write_text(out, encoding="utf-8")
        return out
    raise RuntimeError(f"No LLM provider worked (are the keys in .env?): {last_err}")


def generate_json(prompt: str, system: str = "") -> dict | list:
    """Returns JSON; extracts it even if the model adds a code fence or commentary. Otherwise ValueError."""
    text = generate(prompt, system, json_mode=True).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"[\[{].*[\]}]", text, re.S)  # the first JSON block in the text
        if m:
            return json.loads(m.group(0))
        raise
