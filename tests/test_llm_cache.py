"""Tests that need no key: schema and LLM cache/fallback logic."""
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
    assert len(calls) == 1  # the second call came from the cache


def test_fallback_to_second_provider(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "_CACHE", tmp_path)
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")

    def broken(system, prompt, json_mode):
        raise RuntimeError("limit reached")

    monkeypatch.setitem(llm._PROVIDERS, "gemini", (broken, lambda: "k", lambda: "m"))
    monkeypatch.setitem(llm._PROVIDERS, "groq", (lambda s, p, j: "fallback", lambda: "k", lambda: "m"))
    assert llm.generate("x") == "fallback"


def test_fallback_to_gemini_lite_without_groq(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "_CACHE", tmp_path)
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")

    def limited(system, prompt, json_mode):
        raise RuntimeError("429 quota")

    monkeypatch.setitem(llm._PROVIDERS, "gemini", (limited, lambda: "k", lambda: "flash"))
    monkeypatch.setitem(llm._PROVIDERS, "groq", (limited, lambda: "", lambda: "m"))  # no key
    monkeypatch.setitem(llm._PROVIDERS, "gemini_lite", (lambda s, p, j: "lite", lambda: "k", lambda: "lite"))
    assert llm.generate("x") == "lite"


def test_daily_quota_model_is_skipped_afterwards(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "_CACHE", tmp_path)
    monkeypatch.setattr(llm, "_EXHAUSTED", set())
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    calls = []

    def daily(system, prompt, json_mode):
        calls.append(prompt)
        raise RuntimeError("429 RESOURCE_EXHAUSTED quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier")

    monkeypatch.setitem(llm._PROVIDERS, "gemini", (daily, lambda: "k", lambda: "flash"))
    monkeypatch.setitem(llm._PROVIDERS, "groq", (daily, lambda: "", lambda: "m"))
    monkeypatch.setitem(llm._PROVIDERS, "gemini_lite", (lambda s, p, j: "lite", lambda: "k", lambda: "lite"))
    assert llm.generate("a") == "lite" and llm.generate("b") == "lite"
    assert calls == ["a"]  # the exhausted model is not called again


def test_retry_waits_for_the_requested_delay():
    class Outcome:
        def exception(self):
            return RuntimeError("429 ... 'retryDelay': '38s' ... PerMinute")

    class State:
        outcome = Outcome()
        attempt_number = 1

    assert llm._wait(State()) == 39
    assert llm.is_daily_quota(RuntimeError("GenerateRequestsPerDayPerProjectPerModel"))
    assert not llm.is_daily_quota(RuntimeError("GenerateRequestsPerMinutePerProjectPerModel"))
