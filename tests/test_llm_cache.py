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


def test_retry_waits_for_the_requested_delay_but_not_long():
    """A short requested delay is honoured; a long one is capped so a fallback can take over sooner."""
    class Outcome:
        def exception(self):
            return RuntimeError("429 ... 'retryDelay': '38s' ... PerMinute")

    class State:
        outcome = Outcome()
        attempt_number = 1

    assert llm._wait(State()) == 20

    class Short(State):
        class outcome:
            @staticmethod
            def exception():
                return RuntimeError("429 'retryDelay': '5s'")

    assert llm._wait(Short()) == 6
    assert llm.is_daily_quota(RuntimeError("GenerateRequestsPerDayPerProjectPerModel"))
    assert not llm.is_daily_quota(RuntimeError("GenerateRequestsPerMinutePerProjectPerModel"))


def test_usage_counter_and_model_choice(monkeypatch):
    import config
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(llm, "_EXHAUSTED", set())
    assert llm.remaining("gemini-flash") == config.MODELS["gemini-flash"]["limit"]
    llm._count("gemini")
    llm._count("gemini")
    assert llm.used_today("gemini") == 2
    assert llm.remaining("gemini-flash") == config.MODELS["gemini-flash"]["limit"] - 2
    llm._EXHAUSTED.add(f"gemini_lite:{config.GEMINI_FALLBACK_MODEL}")
    assert llm.remaining("gemini-lite") == 0
    llm.set_model("gemini-lite")
    assert config.LLM_PROVIDER == "gemini_lite" and llm.current_model() == "gemini-lite"
    llm.reset_served()
    llm.SERVED.update({"gemini_lite", "gemini"})
    assert "Flash" in llm.fallback_note()
    llm.reset_served()
    llm.SERVED.add("gemini_lite")
    assert llm.fallback_note() == ""


def test_exhausted_models_survive_a_restart(monkeypatch):
    import config
    monkeypatch.setattr(llm, "_EXHAUSTED", set())
    llm.mark_exhausted(f"gemini:{config.GEMINI_MODEL}")
    monkeypatch.setattr(llm, "_EXHAUSTED", set())  # a new process: only the usage file remembers
    assert f"gemini:{config.GEMINI_MODEL}" in llm.exhausted()
    assert llm.remaining("gemini-flash") == 0


def test_gemini_request_has_a_timeout(monkeypatch):
    """A hung connection must not block the pipeline: the client gets a timeout in milliseconds."""
    from google import genai
    seen = {}

    class FakeClient:
        def __init__(self, api_key=None, http_options=None):
            seen["timeout"] = http_options.timeout

            class Models:
                @staticmethod
                def generate_content(**kw):
                    return type("R", (), {"text": "ok"})()
            self.models = Models()

    monkeypatch.setattr(genai, "Client", FakeClient)
    monkeypatch.setattr(llm.config, "LLM_TIMEOUT", 90.0)
    assert llm._call_gemini("", "hi", False) == "ok"
    assert seen["timeout"] == 90000


def test_broken_json_is_not_cached_and_the_next_provider_answers(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "_CACHE", tmp_path)
    monkeypatch.setattr(llm, "_EXHAUSTED", set())
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    answers = iter(['{"queries": ["a", "b"', '{"queries": ["a", "b"]}'])
    monkeypatch.setitem(llm._PROVIDERS, "gemini", (lambda s, p, j: next(answers), lambda: "k", lambda: "flash"))
    monkeypatch.setitem(llm._PROVIDERS, "groq", (lambda s, p, j: '```json\n{"queries": ["c"]}\n```', lambda: "k", lambda: "m"))
    assert llm.generate_json("plan") == {"queries": ["c"]}  # gemini's broken answer -> groq
    assert len(list(tmp_path.glob("*.txt"))) == 1  # only groq's answer was cached
    monkeypatch.setitem(llm._PROVIDERS, "groq", (lambda s, p, j: "", lambda: "", lambda: "m"))  # groq gone
    assert llm.generate_json("plan") == {"queries": ["a", "b"]}  # gemini asked again, not a cached break


def test_broken_json_already_in_the_cache_is_asked_again(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "_CACHE", tmp_path)
    monkeypatch.setattr(llm, "_EXHAUSTED", set())
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setitem(llm._PROVIDERS, "groq", (lambda s, p, j: "", lambda: "", lambda: "m"))
    monkeypatch.setitem(llm._PROVIDERS, "gemini_lite", (lambda s, p, j: "", lambda: "", lambda: "m"))
    monkeypatch.setitem(llm._PROVIDERS, "gemini", (lambda s, p, j: '{"ok": true}', lambda: "k", lambda: "flash"))
    (tmp_path / f"{llm._key('gemini', 'flash', '', 'q', True)}.txt").write_text('{"ok": tru', encoding="utf-8")
    assert llm.generate_json("q") == {"ok": True}
    assert llm.generate("q", json_mode=True) == '{"ok": true}'  # the cache now holds the good answer


def test_text_answers_are_cached_as_they_are(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "_CACHE", tmp_path)
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setitem(llm._PROVIDERS, "gemini", (lambda s, p, j: "not json {", lambda: "k", lambda: "flash"))
    assert llm.generate("q") == "not json {" and len(list(tmp_path.glob("*.txt"))) == 1


def test_fallback_order_stays_in_the_gemini_family_first(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "_CACHE", tmp_path)
    monkeypatch.setattr(llm, "_EXHAUSTED", set())
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    tried = []

    def make(name, ok):
        def call(s, p, j):
            tried.append(name)
            if not ok:
                raise RuntimeError("down")
            return name
        return call

    monkeypatch.setitem(llm._PROVIDERS, "gemini", (make("gemini", False), lambda: "k", lambda: "flash"))
    monkeypatch.setitem(llm._PROVIDERS, "gemini_lite", (make("gemini_lite", True), lambda: "k", lambda: "lite"))
    monkeypatch.setitem(llm._PROVIDERS, "groq", (make("groq", True), lambda: "k", lambda: "oss"))
    assert llm.generate("x") == "gemini_lite" and tried == ["gemini", "gemini_lite"]


def test_unanswered_requests_are_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "_CACHE", tmp_path)
    monkeypatch.setattr(llm, "_EXHAUSTED", set())
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    for name in ("gemini", "gemini_lite", "groq"):
        monkeypatch.setitem(llm._PROVIDERS, name, (lambda s, p, j: (_ for _ in ()).throw(RuntimeError("down")),
                                                   lambda: "k", lambda: name))
    llm.reset_served()
    assert llm.fallback_note() == ""
    for prompt in ("a", "b"):
        try:
            llm.generate(prompt)
        except RuntimeError:
            pass
    assert "2 model requests got no answer" in llm.fallback_note()
    llm.reset_served()
    assert llm.fallback_note() == ""


def test_fresh_run_asks_again_and_refreshes_the_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "_CACHE", tmp_path)
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    answers = iter(["first", "second"])
    monkeypatch.setitem(llm._PROVIDERS, "gemini", (lambda s, p, j: next(answers), lambda: "k", lambda: "flash"))
    assert llm.generate("q") == "first" and llm.generate("q") == "first"  # cached
    monkeypatch.setattr(llm, "FRESH", True)
    assert llm.generate("q") == "second"
    monkeypatch.setattr(llm, "FRESH", False)
    assert llm.generate("q") == "second"  # the fresh answer replaced the cached one
