"""The only module that talks to a model provider.

Two operations, both used by the rest of the system:
  text(role, system, messages)        -> str            (the simulated people on the phone)
  json(role, system, prompt, Schema)  -> Schema instance (understanding replies, reading documents)

Providers are configured per role in .env as an ordered fallback list:
  LLM_SIM=nvidia:nvidia/nemotron-3.5-lightning-30b-a3b,nvidia:qwen/qwen4-35b-a3b,groq:qwen/qwen3.8-27b
"anthropic" uses the Anthropic SDK. Every other provider is OpenAI-compatible
(NVIDIA build, Groq, OpenRouter, Ollama, vLLM), so open-weight models need no extra code.

Every response is written to a cache file. Running again with --replay serves the
cached responses in the same order and makes no network calls: a recorded run can be
replayed by anyone, with no key and no cost.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Type, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

PROVIDERS = {
    # name: (base_url, api key env var, default requests per minute)
    "nvidia": ("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY", 35),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", 25),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", 18),
    "ollama": ("http://localhost:11434/v1", None, 600),
    "anthropic": (None, "ANTHROPIC_API_KEY", 50),
}

DEFAULT_ROLES = {
    # Chosen by probing what each free tier actually serves (Dec 2026). NVIDIA carries the volume:
    # Groq's free tier allows 100 requests/day per model, so it reads the fax (1 request/run) and
    # backs up the rest. The interpreter is a different model family from the simulated people,
    # so it can't share their blind spots.
    "sim": "nvidia:nvidia/nemotron-3.5-lightning-30b-a3b,nvidia:qwen/qwen4-35b-a3b,groq:qwen/qwen3.8-27b",
    "interpret": "nvidia:qwen/qwen4-35b-a3b,groq:openai/gpt-oss-120b",
    "extract": "groq:openai/gpt-oss-120b,nvidia:qwen/qwen4-35b-a3b",
}


CUTOFF_BOOST = 6      # a reasoning model cut off at 300 tokens usually finishes within 1800
MAX_BUDGET = 8000     # never ask for more than most free-tier models accept


class ModelError(RuntimeError):
    pass


@dataclass
class Endpoint:
    provider: str
    model: str

    @classmethod
    def parse(cls, spec: str) -> "Endpoint":
        provider, _, model = spec.strip().partition(":")
        if provider not in PROVIDERS or not model:
            raise ValueError(f"bad model spec {spec!r}; expected provider:model with provider in {list(PROVIDERS)}")
        return cls(provider, model)

    def __str__(self) -> str:
        return f"{self.provider}:{self.model}"


@dataclass
class Stats:
    requests: int = 0
    replayed: int = 0
    failovers: int = 0
    cutoff_retries: int = 0     # replies cut off by the token limit and asked again with more room
    by_endpoint: dict = field(default_factory=dict)


class _Throttle:
    """Keeps each provider under its requests-per-minute limit (free tiers are tight)."""

    def __init__(self) -> None:
        self._next: dict[str, float] = {}
        self._lock = threading.Lock()

    def wait(self, provider: str) -> None:
        rpm = int(os.getenv(f"{provider.upper()}_RPM", PROVIDERS[provider][2]))
        gap = 60.0 / max(rpm, 1)
        with self._lock:
            now = time.monotonic()
            at = max(now, self._next.get(provider, 0.0))
            self._next[provider] = at + gap
        if at > now:
            time.sleep(at - now)


def _extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(text[start : end + 1])


class ModelClient:
    def __init__(self, cache_path: Path, replay: bool = False) -> None:
        self.cache_path = cache_path
        self.replay = replay
        self.stats = Stats()
        self._throttle = _Throttle()
        self._clients: dict[str, object] = {}
        self._no_response_format: set[str] = set()
        self._seen: dict[str, int] = {}
        self._boost: dict[str, int] = {}    # endpoint -> budget multiplier that stopped its replies being cut off
        self._dead: set[str] = set()        # endpoints that can't recover this run (bad key, unknown model, daily quota)
        self._dirty = False
        self._cache: dict[str, str] = {}
        if cache_path.exists():
            self._cache = json.loads(cache_path.read_text())
        elif replay:
            raise ModelError(f"--replay needs a recorded run at {cache_path}")

    # ---------- public API ----------

    def text(self, role: str, system: str, messages: list[dict], max_tokens: int = 300) -> str:
        return self._call(role, system, messages, schema=None, max_tokens=max_tokens)

    def json(self, role: str, system: str, prompt: str, schema: Type[T], max_tokens: int = 1200) -> T:
        messages = [{"role": "user", "content": prompt}]
        last_err: Exception | None = None
        for attempt in range(2):
            raw = self._call(role, system, messages, schema=schema, max_tokens=max_tokens, attempt=attempt)
            try:
                return schema.model_validate(_extract_json(raw))
            except (ValidationError, json.JSONDecodeError, ValueError) as e:
                last_err = e
                messages = messages + [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": f"That was not valid against the schema ({str(e)[:300]}). Reply with only the corrected JSON object."},
                ]
        raise ModelError(f"{role}: model output failed schema validation twice: {last_err}")

    def save(self) -> None:
        if self._dirty and not self.replay:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._cache, indent=1))
            self._dirty = False

    # ---------- internals ----------

    def _key(self, role: str, system: str, messages: list[dict], schema, attempt: int) -> str:
        blob = json.dumps([role, system, messages, schema.__name__ if schema else None, attempt], sort_keys=True)
        h = hashlib.sha256(blob.encode()).hexdigest()[:24]
        n = self._seen.get(h, 0)
        self._seen[h] = n + 1
        return f"{h}:{n}"  # same prompt twice in one run gets two entries

    def _call(self, role, system, messages, schema, max_tokens, attempt: int = 0) -> str:
        key = self._key(role, system, messages, schema, attempt)
        if self.replay:
            if key not in self._cache:
                raise ModelError(f"no recorded response for {role} request {key}; the code or data changed since recording")
            self.stats.replayed += 1
            return self._cache[key]

        specs = os.getenv(f"LLM_{role.upper()}", DEFAULT_ROLES[role]).split(",")
        errors = []
        for i, spec in enumerate(specs):
            ep = Endpoint.parse(spec)
            if str(ep) in self._dead:
                errors.append(f"{ep}: skipped, failed permanently earlier this run")
                continue
            try:
                out = self._call_endpoint(ep, system, messages, schema, max_tokens)
            except Exception as e:  # provider down, quota spent, bad model id: try the next one
                if _permanent(e):
                    self._dead.add(str(ep))
                errors.append(f"{ep}: {type(e).__name__}: {str(e)[:200]}")
                if i + 1 < len(specs):
                    self.stats.failovers += 1
                continue
            self.stats.requests += 1
            self.stats.by_endpoint[str(ep)] = self.stats.by_endpoint.get(str(ep), 0) + 1
            self._cache[key] = out
            self._dirty = True
            return out
        raise ModelError(f"all providers failed for role {role}:\n  " + "\n  ".join(errors))

    def _client(self, ep: Endpoint):
        if ep.provider in self._clients:
            return self._clients[ep.provider]
        base_url, key_env, _ = PROVIDERS[ep.provider]
        api_key = os.getenv(key_env) if key_env else "ollama"
        if key_env and not api_key:
            raise ModelError(f"{key_env} is not set")
        if ep.provider == "anthropic":
            import anthropic

            client = anthropic.Anthropic(api_key=api_key, max_retries=4)
        else:
            import openai

            client = openai.OpenAI(base_url=base_url, api_key=api_key, max_retries=4, timeout=90)
        self._clients[ep.provider] = client
        return client

    def _call_endpoint(self, ep: Endpoint, system, messages, schema, max_tokens) -> str:
        """One request to one endpoint. A reply cut off by the token limit (a reasoning model that spent the
        budget thinking, or one that stopped mid-sentence: "extension 2" for 214) is never used: ask once more
        with room, and remember that budget for this endpoint so later requests don't pay twice."""
        client = self._client(ep)
        call = self._call_anthropic if ep.provider == "anthropic" else self._call_openai
        boost = self._boost.get(str(ep), 1)
        for attempt in range(2):
            self._throttle.wait(ep.provider)
            content, cut_off = call(client, ep, system, messages, schema, min(max_tokens * boost, MAX_BUDGET))
            if not cut_off:
                if boost > 1:
                    self._boost[str(ep)] = boost  # remember only a boost that worked
                break
            if attempt == 0:
                self.stats.cutoff_retries += 1
                boost *= CUTOFF_BOOST
        if cut_off or not content:
            raise ModelError(f"{ep} returned {'a cut-off' if cut_off else 'an empty'} reply")
        return content

    def _call_openai(self, client, ep: Endpoint, system, messages, schema, max_tokens) -> tuple[str, bool]:
        sys = system
        if schema is not None:
            sys += (
                "\n\nRespond with only a JSON object matching this JSON schema, no prose:\n"
                + json.dumps(schema.model_json_schema())
            )
        kwargs = dict(
            model=ep.model,
            messages=[{"role": "system", "content": sys}] + messages,
            max_tokens=max_tokens,
            temperature=0.2 if schema else 0.7,
        )
        if schema is not None and str(ep) not in self._no_response_format:
            kwargs["response_format"] = {"type": "json_object"}
        import openai

        try:
            resp = client.chat.completions.create(**kwargs)
        except openai.BadRequestError as e:
            if "response_format" in kwargs and "response_format" in str(e).lower():
                self._no_response_format.add(str(ep))
                kwargs.pop("response_format")
                resp = client.chat.completions.create(**kwargs)
            else:
                raise
        choice = resp.choices[0]
        return (choice.message.content or "").strip(), choice.finish_reason == "length"

    def _call_anthropic(self, client, ep: Endpoint, system, messages, schema, max_tokens) -> tuple[str, bool]:
        common = dict(model=ep.model, system=system, messages=messages, output_config={"effort": "low"})
        if schema is not None:
            resp = client.messages.parse(max_tokens=max(max_tokens, 2000), output_format=schema, **common)
            if resp.stop_reason == "max_tokens":
                return "", True
            if resp.stop_reason == "refusal" or resp.parsed_output is None:
                raise ModelError(f"anthropic returned no parsed output (stop_reason={resp.stop_reason})")
            return resp.parsed_output.model_dump_json(), False
        resp = client.messages.create(max_tokens=max(max_tokens, 1000), **common)
        if resp.stop_reason == "refusal":
            raise ModelError("anthropic refused")
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        return text, resp.stop_reason == "max_tokens"


def _permanent(e: Exception) -> bool:
    """Errors that won't fix themselves within a run: retrying them only wastes time and rate limit."""
    status, msg = getattr(e, "status_code", None), str(e)
    if status == 401 or "is not set" in msg:
        return True
    if status == 404 and re.search(r"model.*(not found|does not exist)", msg, re.I):  # not a host warming up
        return True
    return status == 429 and bool(re.search(r"per day|requests per day|RPD|daily", msg, re.I))
