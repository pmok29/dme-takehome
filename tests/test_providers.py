"""The provider adapter, against fake OpenAI-compatible clients: no network."""
from types import SimpleNamespace as NS

from dme.providers import ModelClient

HELLO = ("sim", "You are Dana.", [{"role": "user", "content": "Hello?"}])


def _resp(content, finish="stop"):
    return NS(choices=[NS(message=NS(content=content), finish_reason=finish)])


class FakeClient:
    """Answers with reply(max_tokens) and records each budget it was given."""

    def __init__(self, reply):
        self.reply, self.budgets = reply, []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        self.budgets.append(kw["max_tokens"])
        return self.reply(kw["max_tokens"])


def _client(tmp_path, monkeypatch, sim="nvidia:some/model", **fakes):
    monkeypatch.setenv("LLM_SIM", sim)
    monkeypatch.setenv("NVIDIA_RPM", "6000")
    monkeypatch.setenv("GROQ_RPM", "6000")
    llm = ModelClient(tmp_path / "cache.json")
    llm._clients.update(fakes)
    return llm


def thinking(budget):  # spends a small budget entirely on reasoning
    return _resp(None, "length") if budget < 1000 else _resp("Sunrise Family Medicine, how can I help?")


def test_reasoning_model_gets_room_and_keeps_it(tmp_path, monkeypatch):
    fake = FakeClient(thinking)
    llm = _client(tmp_path, monkeypatch, nvidia=fake)
    assert llm.text(*HELLO).startswith("Sunrise")
    llm.text("sim", "You are Dana.", [{"role": "user", "content": "Hi again"}])
    assert fake.budgets == [300, 1800, 1800]  # the learned budget is reused: no second wasted request
    assert llm.stats.cutoff_retries == 1


def test_cut_off_reply_is_retried_not_used(tmp_path, monkeypatch):
    fake = FakeClient(lambda b: _resp("Her line is extension 2", "length") if b < 1000 else _resp("Her line is extension 214."))
    llm = _client(tmp_path, monkeypatch, nvidia=fake)
    assert llm.text(*HELLO).endswith("214.")


def test_endpoint_that_fails_for_good_is_skipped_for_the_rest_of_the_run(tmp_path, monkeypatch):
    class QuotaSpent(Exception):
        status_code = 429

    def spent(budget):
        raise QuotaSpent("Rate limit reached: requests per day (RPD): Limit 100")

    groq, nvidia = FakeClient(spent), FakeClient(lambda b: _resp("Hello, Halsted."))
    llm = _client(tmp_path, monkeypatch, sim="groq:some/model,nvidia:some/model", groq=groq, nvidia=nvidia)
    llm.text(*HELLO)
    llm.text("sim", "You are Tasha.", [{"role": "user", "content": "Hi"}])
    assert len(groq.budgets) == 1 and len(nvidia.budgets) == 2


def test_replay_serves_recorded_answers_without_a_client(tmp_path, monkeypatch):
    rec = _client(tmp_path, monkeypatch, nvidia=FakeClient(thinking))
    first = rec.text(*HELLO)
    rec.save()
    replay = ModelClient(tmp_path / "cache.json", replay=True)  # no clients at all
    assert replay.text(*HELLO) == first
    assert replay.stats.replayed == 1 and replay.stats.requests == 0


def test_boost_is_a_capped_multiplier_kept_only_when_it_worked(tmp_path, monkeypatch):
    always_cut = FakeClient(lambda b: _resp("partial", "length"))
    llm = _client(tmp_path, monkeypatch, nvidia=always_cut)
    try:
        llm.text("sim", "s", [{"role": "user", "content": "p"}], max_tokens=5000)  # never finishes
    except Exception:
        pass
    assert always_cut.budgets == [5000, 8000]                      # boosted, but capped
    assert "nvidia:some/model" not in llm._boost                   # a boost that didn't help isn't kept
    fake = FakeClient(thinking)
    llm = _client(tmp_path, monkeypatch, nvidia=fake)
    llm.text(*HELLO)                                               # 300 cut off -> 1800 works: boost 6 kept
    llm.text("sim", "x", [{"role": "user", "content": "y"}], max_tokens=200)
    assert fake.budgets[-1] == 1200                                # a multiplier of what this caller asked for
