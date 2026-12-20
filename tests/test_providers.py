"""The provider adapter, against a fake OpenAI-compatible client: no network."""
from types import SimpleNamespace as NS

from dme.providers import ModelClient


class ThinkingModel:
    """Spends a small budget entirely on reasoning, then answers when given room."""

    def __init__(self):
        self.budgets = []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        self.budgets.append(kw["max_tokens"])
        content = None if kw["max_tokens"] < 1000 else "Sunrise Family Medicine, how can I help?"
        finish = "length" if content is None else "stop"
        return NS(choices=[NS(message=NS(content=content), finish_reason=finish)])


def test_reasoning_model_gets_room_instead_of_failing(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_SIM", "nvidia:some/reasoning-model")
    monkeypatch.setenv("NVIDIA_RPM", "6000")
    llm = ModelClient(tmp_path / "cache.json")
    fake = ThinkingModel()
    llm._clients["nvidia"] = fake
    out = llm.text("sim", "You are Dana.", [{"role": "user", "content": "Hello?"}])
    assert out.startswith("Sunrise") and fake.budgets == [300, 1800]


def test_cut_off_reply_is_retried_not_used(tmp_path, monkeypatch):
    class CutOff(ThinkingModel):
        def create(self, **kw):
            self.budgets.append(kw["max_tokens"])
            if kw["max_tokens"] < 1000:
                return NS(choices=[NS(message=NS(content="Her line is extension 2"), finish_reason="length")])
            return NS(choices=[NS(message=NS(content="Her line is extension 214."), finish_reason="stop")])

    monkeypatch.setenv("LLM_SIM", "nvidia:some/model")
    monkeypatch.setenv("NVIDIA_RPM", "6000")
    llm = ModelClient(tmp_path / "cache.json")
    llm._clients["nvidia"] = fake = CutOff()
    assert llm.text("sim", "You are Dana.", [{"role": "user", "content": "Hello?"}]).endswith("214.")
    assert fake.budgets == [300, 1800]


def test_replay_serves_recorded_answers_without_a_client(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_SIM", "nvidia:some/reasoning-model")
    monkeypatch.setenv("NVIDIA_RPM", "6000")
    rec = ModelClient(tmp_path / "cache.json")
    rec._clients["nvidia"] = ThinkingModel()
    first = rec.text("sim", "You are Dana.", [{"role": "user", "content": "Hello?"}])
    rec.save()
    replay = ModelClient(tmp_path / "cache.json", replay=True)  # no clients at all
    assert replay.text("sim", "You are Dana.", [{"role": "user", "content": "Hello?"}]) == first
    assert replay.stats.replayed == 1 and replay.stats.requests == 0
