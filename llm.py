"""Single LLM interface: Gemini / Groq, disk cache, retries and automatic fallback provider."""
import hashlib
import json
import re
import threading
from datetime import date

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

import config

_CACHE = config.CACHE_DIR / "llm"
_CACHE.mkdir(exist_ok=True)

# Models whose daily quota ran out in this process: skipped until restart, so every call does not
# waste time retrying a model that will fail anyway.
_EXHAUSTED: set[str] = set()
_USAGE = config.CACHE_DIR / "usage.json"
_USAGE_LOCK = threading.Lock()
# Providers that answered since the last reset_served(): shows the UI when a fallback took over.
SERVED: set[str] = set()
# Requests no provider could answer since the last reset_served(): the agents carry on without them,
# so the report may be incomplete and the interface says so.
FAILED: list[str] = []
# A "fresh" run asks the models again instead of reusing cached answers (the new answers are cached).
FRESH = False
# Which model takes over when the chosen one fails: Gemini stays in the Gemini family first.
FALLBACKS = {"gemini": ["gemini_lite", "groq"], "gemini_lite": ["groq", "gemini"], "groq": ["gemini", "gemini_lite"]}
_RETRY_DELAY = re.compile(r"retryDelay'?\"?:\s*'?\"?(\d+(?:\.\d+)?)s")


def is_daily_quota(err: BaseException) -> bool:
    """A free-tier daily limit (e.g. Gemini's GenerateRequestsPerDay...): retrying today is pointless."""
    return "PerDay" in str(err)


def _wait(state) -> float:
    """Waits as long as the API asks on a rate-limit error (capped), otherwise backs off exponentially."""
    err = state.outcome.exception() if state.outcome else None
    m = _RETRY_DELAY.search(str(err)) if err else None
    if m:
        return min(float(m.group(1)) + 1, 20)
    return wait_exponential(min=2, max=10)(state)


# One retry, then the next provider takes over: waiting minutes on one model's rate limit is
# slower than letting a fallback answer.
_retry = retry(stop=stop_after_attempt(2), wait=_wait, reraise=True,
               retry=retry_if_exception(lambda e: not is_daily_quota(e)))


def _key(provider: str, model: str, system: str, prompt: str, json_mode: bool) -> str:
    raw = json.dumps([provider, model, system, prompt, json_mode], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@_retry
def _call_gemini(system: str, prompt: str, json_mode: bool, model: str | None = None) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=config.GEMINI_API_KEY,
                          http_options=types.HttpOptions(timeout=int(config.LLM_TIMEOUT * 1000)))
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

    client = Groq(api_key=config.GROQ_API_KEY, timeout=config.LLM_TIMEOUT)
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
    chosen = config.LLM_PROVIDER
    order = [chosen] + [p for p in FALLBACKS.get(chosen, _PROVIDERS) if p != chosen]
    last_err: Exception | None = None
    for name in order:
        call, get_key, get_model = _PROVIDERS[name]
        if not get_key():
            continue
        path = _CACHE / f"{_key(name, get_model(), system, prompt, json_mode)}.txt"
        if path.exists() and not FRESH:  # cached answers cost no quota, so they serve even exhausted models
            cached = path.read_text(encoding="utf-8")
            if not json_mode or _parses(cached):
                SERVED.add(name)
                return cached
            path.unlink(missing_ok=True)  # a broken answer cached by an older version: ask again
        if f"{name}:{get_model()}" in exhausted():
            last_err = RuntimeError(f"{name} ({get_model()}) daily quota exhausted")
            continue
        try:
            out = call(system, prompt, json_mode)
        except Exception as e:  # rate limit, network error etc. -> try the next provider
            last_err = e
            if is_daily_quota(e):
                mark_exhausted(f"{name}:{get_model()}")
            continue
        _count(name)
        if not out.strip():  # do not cache an empty answer, try the next provider
            last_err = RuntimeError(f"{name} returned an empty answer")
            continue
        if json_mode and not _parses(out):  # never cache broken JSON, or the step stays broken for good
            last_err = ValueError(f"{name} returned an answer that is not valid JSON")
            continue
        path.write_text(out, encoding="utf-8")
        SERVED.add(name)
        return out
    FAILED.append(f"{type(last_err).__name__}: {last_err}" if last_err else "no key")
    raise RuntimeError(f"No LLM provider worked (are the keys in .env?): {last_err}")


def _parse_json(text: str) -> dict | list:
    """Reads JSON even if the model added a code fence or commentary around it. Otherwise ValueError."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"[\[{].*[\]}]", text, re.S)  # the first JSON block in the text
        if m:
            return json.loads(m.group(0))
        raise


def _parses(text: str) -> bool:
    try:
        _parse_json(text)
        return True
    except ValueError:
        return False


def generate_json(prompt: str, system: str = "") -> dict | list:
    """Returns JSON. A provider whose answer is not valid JSON counts as failed, so the next one is tried."""
    return _parse_json(generate(prompt, system, json_mode=True))


# ---------------------------------------------------------------- model choice and usage counter

def _read_usage() -> dict:
    try:
        data = json.loads(_USAGE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) and data.get("date") == date.today().isoformat() else {}


def _count(provider: str) -> None:
    """Counts one real API call (cache hits are free) for today's usage."""
    with _USAGE_LOCK:
        data = _read_usage() or {"date": date.today().isoformat()}
        data[provider] = int(data.get(provider, 0)) + 1
        _USAGE.write_text(json.dumps(data), encoding="utf-8")


def used_today(provider: str) -> int:
    return int(_read_usage().get(provider, 0))


def remaining(model_id: str) -> int:
    """Estimated requests left today for a model of config.MODELS (0 if its daily quota ran out)."""
    m = config.MODELS[model_id]
    name = m["provider"]
    if f"{name}:{_PROVIDERS[name][2]()}" in exhausted():
        return 0
    return max(0, m["limit"] - used_today(name))


def has_key(model_id: str) -> bool:
    return bool(_PROVIDERS[config.MODELS[model_id]["provider"]][1]())


def set_model(model_id: str) -> None:
    """Makes the model the first choice; the others stay as automatic fallbacks."""
    if model_id in config.MODELS:
        config.LLM_PROVIDER = config.MODELS[model_id]["provider"]


def current_model() -> str:
    return config.PROVIDER_TO_MODEL.get(config.LLM_PROVIDER, "gemini-flash")


def reset_served() -> None:
    SERVED.clear()
    FAILED.clear()


def fallback_note() -> str:
    """'Gemini 3.5 Flash was unavailable; Flash-Lite answered instead.' or '' if the choice was used."""
    chosen = config.LLM_PROVIDER
    others = [p for p in SERVED if p != chosen]
    missing = (f"{len(FAILED)} model request{'s' if len(FAILED) != 1 else ''} got no answer from any model "
               "(daily quota used up or network trouble), so parts of this report may be incomplete."
               if FAILED else "")
    if not others:
        return missing
    names = ", ".join(config.MODELS[config.PROVIDER_TO_MODEL[p]]["short"] for p in others
                      if p in config.PROVIDER_TO_MODEL)
    head = config.MODELS[current_model()]["name"]
    return (f"{head} was not available for every request; {names} answered "
            f"{'some' if chosen in SERVED else 'all'} of them automatically. {missing}").strip()


def mark_exhausted(key: str) -> None:
    """Remembers a model whose daily quota ran out, in this process and in today's usage file
    (so a restart of the app does not try it again today)."""
    _EXHAUSTED.add(key)
    with _USAGE_LOCK:
        data = _read_usage() or {"date": date.today().isoformat()}
        data["exhausted"] = sorted(set(data.get("exhausted", [])) | {key})
        _USAGE.write_text(json.dumps(data), encoding="utf-8")


def exhausted() -> set[str]:
    return _EXHAUSTED | set(_read_usage().get("exhausted", []))
