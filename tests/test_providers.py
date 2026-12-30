import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

sys.path.insert(0, "src")
from llm_eval_harness.cli import main
from llm_eval_harness.models import (
    Generation,
    OpenAICompatibleProvider,
    Provider,
    ProviderError,
    register_provider,
)
from llm_eval_harness.runner import gate, load_tasks, run


class _Handler(BaseHTTPRequestHandler):
    """Scripted chat-completions endpoint.

    Each test sets ``responses`` to a list of (status, headers, body)
    tuples consumed in order; the last one repeats. Requests are
    recorded so tests can assert on what was actually sent.
    """

    responses: list = []
    requests: list = []

    def do_POST(self):  # noqa: N802 - http.server naming
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        type(self).requests.append(
            {"path": self.path, "headers": dict(self.headers), "body": json.loads(body)}
        )
        index = min(len(type(self).requests) - 1, len(type(self).responses) - 1)
        status, headers, payload = type(self).responses[index]
        raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        for key, value in headers.items():
            self.send_header(key, value)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


@pytest.fixture()
def server():
    _Handler.responses = []
    _Handler.requests = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()


def _ok(text="label: billing", **extra):
    payload = {
        "model": "served-model-1",
        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
    }
    payload.update(extra)
    return (200, {}, payload)


def _provider(base_url, **kwargs):
    kwargs.setdefault("_sleep", lambda seconds: None)
    kwargs.setdefault("_jitter", lambda: 0.5)
    return OpenAICompatibleProvider(model="test-model", base_url=base_url, **kwargs)


def test_provider_satisfies_protocol_and_sends_expected_payload(server, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    _Handler.responses = [_ok()]
    provider = _provider(server, temperature=0.2, max_tokens=50, seed=7)
    assert isinstance(provider, Provider)
    generation = provider.generate_detailed("classify: refund please")
    assert generation.text == "label: billing"
    assert generation.usage == {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14}
    assert generation.finish_reason == "stop"
    assert generation.response_model == "served-model-1"
    assert generation.attempts == 1

    request = _Handler.requests[0]
    assert request["path"] == "/v1/chat/completions"
    assert request["headers"]["Authorization"] == "Bearer sk-test-not-real"
    assert request["body"]["model"] == "test-model"
    assert request["body"]["temperature"] == 0.2
    assert request["body"]["max_tokens"] == 50
    assert request["body"]["seed"] == 7
    assert request["body"]["messages"][0]["role"] == "system"
    assert request["body"]["messages"][1] == {
        "role": "user",
        "content": "classify: refund please",
    }
    # The key is read at request time and stored nowhere on the provider.
    assert "sk-test-not-real" not in provider.identity
    assert "sk-test-not-real" not in repr(provider)


def test_no_key_sends_no_authorization_header(server, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    _Handler.responses = [_ok()]
    assert _provider(server).generate("hi") == "label: billing"
    assert "Authorization" not in _Handler.requests[0]["headers"]


def test_key_is_read_late_not_at_construction(server, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    provider = _provider(server)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-set-after-construction")
    _Handler.responses = [_ok()]
    provider.generate("hi")
    assert _Handler.requests[0]["headers"]["Authorization"] == (
        "Bearer sk-set-after-construction"
    )


def test_retries_on_429_honouring_retry_after(server):
    sleeps = []
    _Handler.responses = [
        (429, {"Retry-After": "2"}, {"error": "slow down"}),
        _ok(),
    ]
    provider = _provider(server, _sleep=sleeps.append)
    generation = provider.generate_detailed("hi")
    assert generation.attempts == 2
    assert sleeps == [2.0]
    assert len(_Handler.requests) == 2


def test_retries_on_500_then_gives_up(server):
    _Handler.responses = [(500, {}, {"error": "boom"})]
    provider = _provider(server, max_retries=2)
    with pytest.raises(ProviderError, match="giving up after 3 attempts"):
        provider.generate("hi")
    assert len(_Handler.requests) == 3


def test_bad_request_is_not_retried(server):
    _Handler.responses = [(400, {}, {"error": "unknown model"})]
    with pytest.raises(ProviderError, match="HTTP 400"):
        _provider(server).generate("hi")
    assert len(_Handler.requests) == 1


@pytest.mark.parametrize(
    "payload",
    [
        b"not json",
        {"choices": []},
        {"choices": [{"message": {}}]},
        {"choices": [{"message": {"content": 42}}]},
        {"choices": [{"message": {"content": [{"type": "image"}]}}]},
        {
            "choices": [{"message": {"content": "label: billing"}}],
            "usage": {"total_tokens": True},
        },
        {
            "choices": [{"message": {"content": "label: billing"}}],
            "usage": {"total_tokens": -1},
        },
    ],
)
def test_malformed_responses_are_errors_not_empty_output(server, payload):
    _Handler.responses = [(200, {}, payload)]
    with pytest.raises(ProviderError):
        _provider(server).generate("hi")


def test_content_parts_are_joined(server):
    _Handler.responses = [
        (
            200,
            {},
            {
                "choices": [
                    {
                        "message": {
                            "content": [
                                {"type": "text", "text": "label: "},
                                {"type": "text", "text": "billing"},
                            ]
                        },
                        "finish_reason": "stop",
                    }
                ]
            },
        )
    ]
    assert _provider(server).generate("hi") == "label: billing"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": "  "},
        {"model": "m", "base_url": "ftp://example.com"},
        {"model": "m", "temperature": 2.5},
        {"model": "m", "temperature": True},
        {"model": "m", "max_tokens": 0},
        {"model": "m", "seed": "7"},
        {"model": "m", "timeout": 0},
        {"model": "m", "max_retries": -1},
    ],
)
def test_invalid_provider_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        OpenAICompatibleProvider(**kwargs)


def test_runner_records_latency_usage_and_run_metadata():
    class Detailed:
        name = "detailed-fake"
        identity = "fake:detailed"

        def generate(self, prompt):
            return self.generate_detailed(prompt).text

        def generate_detailed(self, prompt):
            return Generation(
                text="label: billing",
                usage={"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                finish_reason="stop",
                response_model="fake-1",
            )

    register_provider(Detailed())
    tasks = load_tasks("examples/tasks.jsonl")[:2]
    result = run(tasks, ["detailed-fake"])
    assert result["run"]["task_count"] == 2
    assert result["run"]["providers"] == {"detailed-fake": "fake:detailed"}
    assert len(result["run"]["tasks_sha256"]) == 64
    row = result["rows"][0]
    assert row["latency_ms"] >= 0
    assert row["usage"]["total_tokens"] == 7
    assert row["response_model"] == "fake-1"
    summary = result["summary"]["detailed-fake"]
    assert summary["usage"] == {
        "prompt_tokens": 10,
        "completion_tokens": 4,
        "total_tokens": 14,
        "rows_with_usage": 2,
    }
    assert set(summary["latency_ms"]) == {"mean", "p95", "max"}
    # Same tasks, same fingerprint; different tasks, different one.
    assert run(tasks, ["mock-a"])["run"]["tasks_sha256"] == result["run"]["tasks_sha256"]
    other = run(tasks[:1], ["mock-a"])
    assert other["run"]["tasks_sha256"] != result["run"]["tasks_sha256"]


def test_gate_flags_task_set_change():
    tasks = load_tasks("examples/tasks.jsonl")
    baseline = run(tasks, ["mock-a"])
    current = run(tasks[:8], ["mock-a"])
    problems = gate(current, baseline, 0.05)
    assert any("task set differs" in p for p in problems)
    assert not gate(baseline, baseline, 0.05)


def test_cli_run_against_local_endpoint(server, tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    _Handler.responses = [_ok()]
    out = tmp_path / "run.json"
    code = main(
        [
            "run",
            "examples/tasks.jsonl",
            "--provider",
            "openai-compatible",
            "--models",
            "test-model",
            "--base-url",
            server,
            "--out",
            str(out),
            "--blind-out",
            str(tmp_path / "blind.json"),
            "--blind-key-out",
            str(tmp_path / "blind-key.json"),
        ]
    )
    assert code == 0
    result = json.loads(out.read_text())
    assert result["summary"]["test-model"]["usage"]["total_tokens"] == 14 * 16
    assert result["run"]["providers"]["test-model"].startswith(
        "openai-compatible:test-model"
    )
    assert len(_Handler.requests) == 16


def test_cli_provider_error_is_exit_2_not_traceback(server, tmp_path, capsys):
    _Handler.responses = [(401, {}, {"error": "bad key"})]
    code = main(
        [
            "run",
            "examples/tasks.jsonl",
            "--provider",
            "openai-compatible",
            "--models",
            "test-model",
            "--base-url",
            server,
            "--out",
            str(tmp_path / "run.json"),
        ]
    )
    assert code == 2
    assert "HTTP 401" in capsys.readouterr().err
