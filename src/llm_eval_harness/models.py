"""Model providers.

The harness talks to models through the ``Provider`` protocol: anything
with a ``name`` and a ``generate(prompt) -> str`` method. Two kinds ship
here:

- MockModel: deterministic keyword mocks so the example runs offline and
  the tests are reproducible. A fixture, not a model.
- OpenAICompatibleProvider: any chat-completions endpoint speaking the
  OpenAI shape, which covers OpenAI itself and local servers such as
  Ollama, vLLM and LM Studio. Standard library HTTP, retries on rate
  limits and server errors, API key read from the environment at
  request time and never stored on the provider or in run metadata.

Providers may also implement ``generate_detailed`` returning a
``Generation`` with token usage and finish reason; the runner records
those when present and measures latency either way. A plain
``generate`` provider keeps working unchanged.

Unknown model names are an error, never a silent fallback. A typo in CI
must fail loudly, not score as a perfect model.
"""

import json
import math
import os
import random
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlsplit

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_SYSTEM_PROMPT = (
    "Answer the task exactly as instructed. "
    "If a label is asked for, reply with one line: label: <value>"
)


class ProviderError(RuntimeError):
    """A provider could not produce a usable completion."""


@dataclass(frozen=True)
class Generation:
    """One completion plus whatever metadata the provider reported."""

    text: str
    usage: dict[str, int] | None = None
    finish_reason: str | None = None
    response_model: str | None = None
    attempts: int = 1


@runtime_checkable
class Provider(Protocol):
    """Interface every model adapter must satisfy."""

    name: str

    def generate(self, prompt: str) -> str:
        """Return the model's full text output for one prompt."""
        ...


class MockModel:
    """Deterministic keyword mock. A test fixture, not a model.

    mock-a answers the example tasks correctly; mock-b is deliberately
    sloppy (refusals and wrong labels) so reports, comparisons and gates
    have failures to show. Both are simple keyword rules tied to the
    example label set, which is why mock-a scores 100% by construction.
    """

    def __init__(self, name: str) -> None:
        self.name = name

    @property
    def identity(self) -> str:
        return f"mock:{self.name}"

    def generate(self, prompt: str) -> str:
        text = prompt.lower()
        if "refund" in text or "billing" in text:
            label = "billing"
        elif "password" in text or "login" in text:
            label = "account"
        elif "broken" in text or "error" in text:
            label = "bug"
        else:
            label = "general"
        if self.name == "mock-b":
            if "password" in text:
                return "sorry, i cannot help with that. " + ("extra words " * 30)
            if "broken" in text:
                return "label: general"
        return f"label: {label}"


def _retry_after_seconds(value: str | None) -> float | None:
    """Parse a Retry-After header: delta-seconds or an HTTP date."""
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())


def _content_text(content: Any) -> str:
    """Extract text from a chat message content field.

    Most servers return a plain string. Some return a list of parts;
    only text parts count, anything else is a shape this harness does
    not score, so it errors instead of silently scoring empty output.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text")
                if not isinstance(text, str):
                    raise ProviderError("text content part has non-string text")
                parts.append(text)
            else:
                raise ProviderError(f"unsupported content part: {part!r:.120}")
        return "".join(parts)
    raise ProviderError(f"message content is not text: {type(content).__name__}")


def _usage(raw: Any) -> dict[str, int] | None:
    """Validate a usage block. Missing is fine; malformed is not.

    Token counts feed the run summary, so a bool or a float here would
    quietly corrupt totals. Reject anything that is not a plain
    non-negative int under the keys we aggregate.
    """
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ProviderError("usage is not an object")
    usage: dict[str, int] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        if key not in raw:
            continue
        value = raw[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ProviderError(f"usage.{key} is not a non-negative integer: {value!r}")
        usage[key] = value
    return usage or None


@dataclass
class OpenAICompatibleProvider:
    """Chat-completions provider over stdlib HTTP.

    ``name`` is the label used in runs and reports; ``model`` is the
    model id sent to the endpoint. They default to the same string, but
    keeping them separate lets one endpoint serve two run labels, or a
    report say "candidate" while the wire says the real id. The runner
    records the response model the server reports, so a server silently
    substituting a different model is visible in the rows.

    The API key is read from ``api_key_env`` on every request, never
    stored: it cannot leak into identity, run metadata or a repr. Local
    servers that need no key work by simply leaving the variable unset;
    no Authorization header is sent then.

    Retries cover 429, 5xx and connection errors, honouring
    Retry-After when the server sends it. Other 4xx responses fail
    immediately: retrying a bad request just bills the same error
    several times. Temperature defaults to 0 because an eval that
    samples differently every run cannot gate anything; it is still
    recorded in the identity either way.
    """

    model: str
    name: str = ""
    base_url: str = DEFAULT_BASE_URL
    api_key_env: str = DEFAULT_API_KEY_ENV
    system_prompt: str | None = DEFAULT_SYSTEM_PROMPT
    temperature: float = 0.0
    max_tokens: int | None = None
    seed: int | None = None
    timeout: float = 60.0
    max_retries: int = 3
    # Injectable for tests; excluded from repr and identity.
    _sleep: Callable[[float], None] = field(default=time.sleep, repr=False)
    _jitter: Callable[[], float] = field(default=random.random, repr=False)

    def __post_init__(self) -> None:
        if not self.model or not self.model.strip():
            raise ValueError("model must be a non-empty model id")
        self.model = self.model.strip()
        self.name = self.name.strip() or self.model
        parts = urlsplit(self.base_url)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ValueError(f"base_url must be an http(s) URL, got {self.base_url!r}")
        self.base_url = self.base_url.rstrip("/")
        if not self.api_key_env or not self.api_key_env.strip():
            raise ValueError("api_key_env must name an environment variable")
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(self.temperature)
            or not 0.0 <= self.temperature <= 2.0
        ):
            raise ValueError(f"temperature must be between 0 and 2, got {self.temperature!r}")
        self.temperature = float(self.temperature)
        if self.max_tokens is not None and (
            isinstance(self.max_tokens, bool)
            or not isinstance(self.max_tokens, int)
            or self.max_tokens < 1
        ):
            raise ValueError(f"max_tokens must be a positive integer, got {self.max_tokens!r}")
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int)
        ):
            raise ValueError(f"seed must be an integer, got {self.seed!r}")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError(f"timeout must be positive, got {self.timeout!r}")
        if (
            isinstance(self.max_retries, bool)
            or not isinstance(self.max_retries, int)
            or self.max_retries < 0
        ):
            raise ValueError(
                f"max_retries must be a non-negative integer, got {self.max_retries!r}"
            )

    @property
    def identity(self) -> str:
        """Config fingerprint for run metadata. Never contains the key."""
        bits = [
            f"openai-compatible:{self.model}",
            f"base={self.base_url}",
            f"temperature={self.temperature:g}",
        ]
        if self.max_tokens is not None:
            bits.append(f"max_tokens={self.max_tokens}")
        if self.seed is not None:
            bits.append(f"seed={self.seed}")
        if self.system_prompt is not None:
            kind = "default" if self.system_prompt == DEFAULT_SYSTEM_PROMPT else "custom"
            bits.append(f"system={kind}")
        else:
            bits.append("system=none")
        return " ".join(bits)

    def _payload(self, prompt: str) -> bytes:
        messages: list[dict[str, str]] = []
        if self.system_prompt is not None:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if self.max_tokens is not None:
            body["max_tokens"] = self.max_tokens
        if self.seed is not None:
            body["seed"] = self.seed
        return json.dumps(body).encode("utf-8")

    def _request(self, prompt: str) -> urllib.request.Request:
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self.api_key_env, "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=self._payload(prompt),
            headers=headers,
            method="POST",
        )

    def _parse(self, raw: bytes, attempts: int) -> Generation:
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderError(f"{self.name}: response is not valid JSON") from exc
        if not isinstance(data, dict):
            raise ProviderError(f"{self.name}: response is not a JSON object")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderError(f"{self.name}: response has no choices")
        choice = choices[0]
        if not isinstance(choice, dict):
            raise ProviderError(f"{self.name}: choice is not an object")
        message = choice.get("message")
        if not isinstance(message, dict) or "content" not in message:
            raise ProviderError(f"{self.name}: choice has no message content")
        finish = choice.get("finish_reason")
        if finish is not None and not isinstance(finish, str):
            raise ProviderError(f"{self.name}: finish_reason is not a string")
        response_model = data.get("model")
        if response_model is not None and not isinstance(response_model, str):
            raise ProviderError(f"{self.name}: response model is not a string")
        return Generation(
            text=_content_text(message["content"]),
            usage=_usage(data.get("usage")),
            finish_reason=finish,
            response_model=response_model,
            attempts=attempts,
        )

    def generate_detailed(self, prompt: str) -> Generation:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(
                    self._request(prompt), timeout=self.timeout
                ) as response:
                    return self._parse(response.read(), attempt + 1)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace").strip()[:300]
                error = ProviderError(
                    f"{self.name}: HTTP {exc.code} from {self.base_url}"
                    + (f": {detail}" if detail else "")
                )
                if exc.code != 429 and exc.code < 500:
                    raise error from None
                last_error = error
                retry_after = _retry_after_seconds(exc.headers.get("Retry-After"))
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last_error = ProviderError(
                    f"{self.name}: could not reach {self.base_url}: {exc}"
                )
                retry_after = None
            if attempt >= self.max_retries:
                break
            # Retry-After is the server telling us exactly when to come
            # back; otherwise exponential backoff with jitter so a fleet
            # of eval runners does not retry in lockstep.
            delay = retry_after
            if delay is None:
                delay = min(30.0, 0.5 * (2**attempt)) * (0.5 + self._jitter())
            self._sleep(delay)
        raise ProviderError(
            f"{self.name}: giving up after {self.max_retries + 1} attempts: {last_error}"
        )

    def generate(self, prompt: str) -> str:
        return self.generate_detailed(prompt).text


_PROVIDERS: dict[str, Provider] = {
    "mock-a": MockModel("mock-a"),
    "mock-b": MockModel("mock-b"),
}


def register_provider(provider: Provider) -> None:
    """Register a provider so ``get_model(provider.name)`` returns it."""
    if not provider.name:
        raise ValueError("provider must have a non-empty name")
    _PROVIDERS[provider.name] = provider


def known_models() -> list[str]:
    return sorted(_PROVIDERS)


def get_model(name: str) -> Provider:
    """Return the provider registered under ``name`` or raise."""
    try:
        return _PROVIDERS[name]
    except KeyError:
        raise ValueError(
            f"unknown model {name!r}; known models: {', '.join(known_models())}"
        ) from None
