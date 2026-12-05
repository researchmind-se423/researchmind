"""Tek LLM arayüzü: Gemini / Groq, disk cache, retry ve otomatik yedek sağlayıcı."""
import hashlib
import json
import re

from tenacity import retry, stop_after_attempt, wait_exponential

import config

_CACHE = config.CACHE_DIR / "llm"
_CACHE.mkdir(exist_ok=True)


def _key(provider: str, model: str, system: str, prompt: str, json_mode: bool) -> str:
    raw = json.dumps([provider, model, system, prompt, json_mode], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=30), reraise=True)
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


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=30), reraise=True)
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
    # Groq anahtarı yoksa da bir yedek olsun: aynı Gemini anahtarı, ayrı kotalı hafif model.
    "gemini_lite": (
        lambda s, p, j: _call_gemini(s, p, j, model=config.GEMINI_FALLBACK_MODEL),
        lambda: config.GEMINI_API_KEY,
        lambda: config.GEMINI_FALLBACK_MODEL,
    ),
}


def generate(prompt: str, system: str = "", json_mode: bool = False) -> str:
    """Metin üretir. Önce cache'e, sonra ana sağlayıcıya, hata olursa yedeğe bakar."""
    order = [config.LLM_PROVIDER] + [p for p in _PROVIDERS if p != config.LLM_PROVIDER]
    last_err: Exception | None = None
    for name in order:
        call, get_key, get_model = _PROVIDERS[name]
        if not get_key():
            continue
        path = _CACHE / f"{_key(name, get_model(), system, prompt, json_mode)}.txt"
        if path.exists():
            return path.read_text(encoding="utf-8")
        try:
            out = call(system, prompt, json_mode)
        except Exception as e:  # limit, ağ hatası vb. -> yedeğe geç
            last_err = e
            continue
        if not out.strip():  # boş cevabı cache'leme, yedeği dene
            last_err = RuntimeError(f"{name} boş cevap döndürdü")
            continue
        path.write_text(out, encoding="utf-8")
        return out
    raise RuntimeError(f"Hiçbir LLM sağlayıcısı çalışmadı (anahtarlar .env'de mi?): {last_err}")


def generate_json(prompt: str, system: str = "") -> dict | list:
    """JSON döndürür; model kod bloğu ya da açıklama eklese bile ayıklar. Olmazsa ValueError."""
    text = generate(prompt, system, json_mode=True).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"[\[{].*[\]}]", text, re.S)  # metnin içindeki ilk JSON bloğu
        if m:
            return json.loads(m.group(0))
        raise
