"""Model providers.

The harness talks to models through the ``Provider`` protocol: anything
with a ``name`` and a ``generate(prompt) -> str`` method. This repo ships
only two deterministic mock providers so the example runs offline and the
tests are reproducible. There is no live-model adapter in this repo; to
evaluate a real model, implement ``Provider`` around that model's API and
register it with ``register_provider``.

Unknown model names are an error, never a silent fallback. A typo in CI
must fail loudly, not score as a perfect model.
"""

from typing import Protocol, runtime_checkable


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
