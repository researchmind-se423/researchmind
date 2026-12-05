"""Anahtar gerektirmeyen testler: şema ve LLM cache/yedek mantığı."""
import config
import llm
from state import ResearchState


def test_state_defaults():
    s = ResearchState(question="test")
    assert s.papers == [] and s.revision_count == 0


def test_cache_hit_skips_provider(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "_CACHE", tmp_path)
    monkeypatch.setattr(config, "GEMINI_API_KEY", "fake")
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    calls = []

    def fake(system, prompt, json_mode):
        calls.append(1)
        return "cevap"

    monkeypatch.setitem(llm._PROVIDERS, "gemini", (fake, lambda: "fake", lambda: "m"))
    assert llm.generate("merhaba") == "cevap"
    assert llm.generate("merhaba") == "cevap"
    assert len(calls) == 1  # ikinci çağrı cache'ten geldi


def test_fallback_to_second_provider(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "_CACHE", tmp_path)
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")

    def broken(system, prompt, json_mode):
        raise RuntimeError("limit doldu")

    monkeypatch.setitem(llm._PROVIDERS, "gemini", (broken, lambda: "k", lambda: "m"))
    monkeypatch.setitem(llm._PROVIDERS, "groq", (lambda s, p, j: "yedek", lambda: "k", lambda: "m"))
    assert llm.generate("x") == "yedek"


def test_fallback_to_gemini_lite_without_groq(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "_CACHE", tmp_path)
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")

    def limited(system, prompt, json_mode):
        raise RuntimeError("429 quota")

    monkeypatch.setitem(llm._PROVIDERS, "gemini", (limited, lambda: "k", lambda: "flash"))
    monkeypatch.setitem(llm._PROVIDERS, "groq", (limited, lambda: "", lambda: "m"))  # anahtar yok
    monkeypatch.setitem(llm._PROVIDERS, "gemini_lite", (lambda s, p, j: "lite", lambda: "k", lambda: "lite"))
    assert llm.generate("x") == "lite"
