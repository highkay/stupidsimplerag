from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ValidationError

from app import openai_utils


class _FakeDelegate:
    def __init__(self, result):
        self._result = result
        self.complete_calls = 0

    def complete(self, *args, **kwargs):
        self.complete_calls += 1
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


class _FakeAsyncDelegate:
    def __init__(self, result):
        self._result = result
        self.complete_calls = 0

    async def acomplete(self, *args, **kwargs):
        self.complete_calls += 1
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


class _StrictPayload(BaseModel):
    answer: int


def _invalid_strict_payload(_result):
    # A well-formed JSON body with the wrong schema: pydantic raises
    # ValidationError, which no other deployment can fix.
    return _StrictPayload.model_validate({"answer": "not-an-int"})


def _record_sync_router_calls(runtime):
    calls = []
    acquire_sync = runtime.acquire_sync
    release_failure_sync = runtime.release_failure_sync
    release_success_sync = runtime.release_success_sync

    def _acquire(purpose, exclude=None):
        lease = acquire_sync(purpose, exclude=exclude)
        calls.append(("acquire", lease.deployment_name))
        return lease

    def _release_failure(lease, latency_s, exc):
        calls.append(("release_failure", lease.deployment_name))
        return release_failure_sync(lease, latency_s, exc)

    def _release_success(lease, latency_s):
        calls.append(("release_success", lease.deployment_name))
        return release_success_sync(lease, latency_s)

    runtime.acquire_sync = _acquire
    runtime.release_failure_sync = _release_failure
    runtime.release_success_sync = _release_success
    return calls


def _record_async_router_calls(runtime):
    calls = []
    acquire = runtime.acquire
    release_failure = runtime.release_failure
    release_success = runtime.release_success

    async def _acquire(purpose, exclude=None):
        lease = await acquire(purpose, exclude=exclude)
        calls.append(("acquire", lease.deployment_name))
        return lease

    async def _release_failure(lease, latency_s, exc):
        calls.append(("release_failure", lease.deployment_name))
        return await release_failure(lease, latency_s, exc)

    async def _release_success(lease, latency_s):
        calls.append(("release_success", lease.deployment_name))
        return await release_success(lease, latency_s)

    runtime.acquire = _acquire
    runtime.release_failure = _release_failure
    runtime.release_success = _release_success
    return calls


def _build_routed_llm(monkeypatch, deployments, purpose="chat", content_validator=None):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    config = openai_utils.LLMRouterConfig.model_validate({"deployments": deployments})
    runtime = openai_utils.LLMRouterRuntime(config)
    llm = openai_utils.GatewayRoutedLLM(
        router=runtime,
        purpose=purpose,
        content_validator=content_validator,
    )
    return llm, runtime


def _reset_env_router(monkeypatch):
    monkeypatch.setattr(openai_utils, "_ROUTER_RUNTIME", None)
    for key in (
        "LLM_ROUTER_CONFIG",
        "LLM_ROUTER_CONFIG_FILE",
        "LLM_API_KEY",
        "LLM_API_BASE",
        "OPENAI_API_BASE",
        "CHAT_LLM_MODEL",
        "INGEST_LLM_MODEL",
        "CHAT_LLM_API_KEY",
        "INGEST_LLM_API_KEY",
        "CHAT_LLM_API_BASE",
        "INGEST_LLM_API_BASE",
    ):
        monkeypatch.delenv(key, raising=False)


def _delegate_models(llm):
    return [delegate.model for delegate in llm._delegates_by_name.values()]


def test_build_llm_uses_llm_model_as_single_available_source(monkeypatch):
    _reset_env_router(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_MODEL", "model-a,model-b")
    monkeypatch.setenv("LLM_API_BASE", "http://gateway.example.com/v1")

    chat_llm = openai_utils.build_llm(purpose="chat", temperature=0.1, context_window=4096)
    ingest_llm = openai_utils.build_llm(purpose="ingest", temperature=0.1, context_window=4096)

    assert isinstance(chat_llm, openai_utils.GatewayRoutedLLM)
    assert isinstance(ingest_llm, openai_utils.GatewayRoutedLLM)
    assert _delegate_models(chat_llm) == ["model-a", "model-b"]
    assert _delegate_models(ingest_llm) == ["model-a", "model-b"]
    assert all(
        delegate.api_base == "http://gateway.example.com/v1"
        for delegate in ingest_llm._delegates_by_name.values()
    )


def test_build_llm_accepts_purpose_subset_from_llm_model(monkeypatch):
    _reset_env_router(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_MODEL", "model-a,model-b,model-c")
    monkeypatch.setenv("CHAT_LLM_MODEL", "model-a,model-b")
    monkeypatch.setenv("INGEST_LLM_MODEL", "model-c,model-a")
    monkeypatch.setenv("CHAT_LLM_API_BASE", "http://chat.example.com/v1")
    monkeypatch.setenv("INGEST_LLM_API_BASE", "http://ingest.example.com/v1")

    chat_llm = openai_utils.build_llm(purpose="chat", temperature=0.1, context_window=4096)
    ingest_llm = openai_utils.build_llm(purpose="ingest", temperature=0.1, context_window=4096)

    assert _delegate_models(chat_llm) == ["model-a", "model-b"]
    assert _delegate_models(ingest_llm) == ["model-c", "model-a"]
    assert all(
        delegate.api_base == "http://chat.example.com/v1"
        for delegate in chat_llm._delegates_by_name.values()
    )
    assert all(
        delegate.api_base == "http://ingest.example.com/v1"
        for delegate in ingest_llm._delegates_by_name.values()
    )


def test_build_llm_rejects_purpose_model_outside_llm_model(monkeypatch):
    _reset_env_router(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_MODEL", "model-a")
    monkeypatch.setenv("INGEST_LLM_MODEL", "model-b")

    with pytest.raises(ValueError, match="INGEST_LLM_MODEL.*LLM_MODEL"):
        openai_utils.build_llm(purpose="ingest", temperature=0.1, context_window=4096)


def test_build_llm_rejects_removed_json_router_env(monkeypatch):
    _reset_env_router(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_MODEL", "model-a")
    monkeypatch.setenv("LLM_ROUTER_CONFIG_FILE", "./llm_router.json")

    with pytest.raises(RuntimeError, match="LLM_ROUTER_CONFIG_FILE.*no longer supported"):
        openai_utils.build_llm(purpose="chat", temperature=0.1, context_window=4096)


def test_router_runtime_opens_circuit_and_skips_failed_deployment():
    config = openai_utils.LLMRouterConfig.model_validate(
        {
            "deployments": [
                {
                    "name": "chat-primary",
                    "model": "grok-4.20-fast",
                    "weight": 1,
                    "max_inflight": 1,
                    "failure_threshold": 1,
                    "cooldown_s": 30,
                    "purposes": ["chat"],
                },
                {
                    "name": "chat-secondary",
                    "model": "qwen-3-235b-a22b-instruct-2507",
                    "weight": 1,
                    "max_inflight": 1,
                    "failure_threshold": 1,
                    "cooldown_s": 30,
                    "purposes": ["chat"],
                },
            ]
        }
    )
    runtime = openai_utils.LLMRouterRuntime(config)

    first = runtime.acquire_sync("chat")
    runtime.release_failure_sync(first, 0.1, RuntimeError("429 Too Many Requests"))

    second = runtime.acquire_sync("chat")
    assert second.deployment_name != first.deployment_name


def test_router_runtime_logs_periodic_stats(monkeypatch):
    monkeypatch.setenv("LLM_ROUTER_STATS_INTERVAL", "2")
    logged_messages = []

    def fake_info(message, *args, **kwargs):
        if args:
            message = message % args
        logged_messages.append(str(message))

    monkeypatch.setattr(openai_utils.logger, "info", fake_info)
    config = openai_utils.LLMRouterConfig.model_validate(
        {
            "deployments": [
                {
                    "name": "chat-primary",
                    "model": "grok-4.20-fast",
                    "weight": 1,
                    "max_inflight": 1,
                    "failure_threshold": 2,
                    "cooldown_s": 30,
                    "purposes": ["chat"],
                }
            ]
        }
    )
    runtime = openai_utils.LLMRouterRuntime(config)

    first = runtime.acquire_sync("chat")
    runtime.release_success_sync(first, 0.25)
    second = runtime.acquire_sync("chat")
    runtime.release_success_sync(second, 0.50)

    output = "\n".join(logged_messages)
    assert "LLM router stats pool=chat" in output
    assert "chat-primary{req=2 ok=2 fail=0" in output


def test_router_runtime_reserves_chat_capacity_from_ingest():
    config = openai_utils.LLMRouterConfig.model_validate(
        {
            "deployments": [
                {
                    "name": "chat-primary",
                    "model": "grok-4.20-fast",
                    "weight": 1,
                    "max_inflight": 2,
                    "purposes": ["chat"],
                },
                {
                    "name": "ingest-primary",
                    "model": "LongCat-Flash-Chat",
                    "weight": 1,
                    "max_inflight": 3,
                    "purposes": ["ingest"],
                },
            ],
            "pools": {
                "chat": {
                    "deployments": ["chat-primary"],
                    "max_inflight": 2,
                    "retry_budget": 1,
                    "acquire_timeout_s": 0.05,
                },
                "ingest": {
                    "deployments": ["ingest-primary"],
                    "max_inflight": 3,
                    "retry_budget": 1,
                    "acquire_timeout_s": 0.05,
                },
            },
            "scheduler": {
                "global_max_inflight": 3,
                "reserved_by_purpose": {"chat": 2},
            },
        }
    )
    runtime = openai_utils.LLMRouterRuntime(config)

    first_ingest = runtime.acquire_sync("ingest")
    assert first_ingest.deployment_name == "ingest-primary"

    with pytest.raises(RuntimeError, match="no healthy capacity"):
        runtime.acquire_sync("ingest")

    first_chat = runtime.acquire_sync("chat")
    second_chat = runtime.acquire_sync("chat")
    assert first_chat.deployment_name == "chat-primary"
    assert second_chat.deployment_name == "chat-primary"


def test_router_runtime_adaptive_ingest_limit_grows_after_clean_successes():
    config = openai_utils.LLMRouterConfig.model_validate(
        {
            "deployments": [
                {
                    "name": "ingest-primary",
                    "model": "LongCat-Flash-Chat",
                    "weight": 1,
                    "max_inflight": 4,
                    "purposes": ["ingest"],
                },
            ],
            "pools": {
                "ingest": {
                    "deployments": ["ingest-primary"],
                    "max_inflight": 4,
                    "retry_budget": 1,
                    "acquire_timeout_s": 0.05,
                },
            },
            "scheduler": {
                "adaptive_by_purpose": {
                    "ingest": {
                        "enabled": True,
                        "min_inflight": 1,
                        "max_inflight": 3,
                        "increase_every": 2,
                        "latency_threshold_ms": 5000,
                    }
                }
            },
        }
    )
    runtime = openai_utils.LLMRouterRuntime(config)

    first = runtime.acquire_sync("ingest")
    runtime.release_success_sync(first, 0.2)
    second = runtime.acquire_sync("ingest")
    runtime.release_success_sync(second, 0.2)

    assert runtime._pool_states["ingest"].adaptive_limit == 2

    lease_a = runtime.acquire_sync("ingest")
    lease_b = runtime.acquire_sync("ingest")
    assert lease_a.deployment_name == "ingest-primary"
    assert lease_b.deployment_name == "ingest-primary"


def test_router_runtime_adaptive_ingest_limit_shrinks_after_retryable_failure():
    config = openai_utils.LLMRouterConfig.model_validate(
        {
            "deployments": [
                {
                    "name": "ingest-primary",
                    "model": "LongCat-Flash-Chat",
                    "weight": 1,
                    "max_inflight": 4,
                    "failure_threshold": 1,
                    "cooldown_s": 10,
                    "purposes": ["ingest"],
                },
            ],
            "pools": {
                "ingest": {
                    "deployments": ["ingest-primary"],
                    "max_inflight": 4,
                    "retry_budget": 1,
                    "acquire_timeout_s": 0.05,
                },
            },
            "scheduler": {
                "adaptive_by_purpose": {
                    "ingest": {
                        "enabled": True,
                        "min_inflight": 1,
                        "max_inflight": 3,
                        "increase_every": 1,
                        "latency_threshold_ms": 5000,
                    }
                }
            },
        }
    )
    runtime = openai_utils.LLMRouterRuntime(config)

    first = runtime.acquire_sync("ingest")
    runtime.release_success_sync(first, 0.1)
    assert runtime._pool_states["ingest"].adaptive_limit == 2

    second = runtime.acquire_sync("ingest")
    runtime.release_failure_sync(second, 0.1, RuntimeError("429 Too Many Requests"))

    assert runtime._pool_states["ingest"].adaptive_limit == 1


def test_empty_response_content_detection():
    empty_cases = [
        SimpleNamespace(text=""),
        SimpleNamespace(text="   "),
        SimpleNamespace(message=SimpleNamespace(content=None)),
        SimpleNamespace(message=SimpleNamespace(content="  ")),
        {"text": ""},
        {"choices": [{"message": {"content": ""}}]},
    ]
    for result in empty_cases:
        assert openai_utils._response_content_is_empty(result) is True, repr(result)

    non_empty_cases = [
        SimpleNamespace(text="ok"),
        SimpleNamespace(message=SimpleNamespace(content="ok")),
        {"text": "ok"},
        {"choices": [{"message": {"content": "ok"}}]},
        (item for item in []),
        SimpleNamespace(foo="bar"),
        object(),
    ]
    for result in non_empty_cases:
        assert openai_utils._response_content_is_empty(result) is False, repr(result)


def test_empty_content_error_is_retryable():
    assert openai_utils._is_retryable_exception(openai_utils.EmptyLLMResponseError("x")) is True


def test_route_sync_fails_over_on_empty_content(monkeypatch):
    deployments = [
        {
            "name": "chat-primary",
            "model": "grok-4.20-fast",
            "weight": 1,
            "max_inflight": 1,
            "purposes": ["chat"],
        },
        {
            "name": "chat-secondary",
            "model": "qwen-3-235b-a22b-instruct-2507",
            "weight": 1,
            "max_inflight": 1,
            "purposes": ["chat"],
        },
    ]
    llm, runtime = _build_routed_llm(monkeypatch, deployments)
    for name in llm._delegates_by_name:
        llm._delegates_by_name[name] = _FakeDelegate(SimpleNamespace(text=""))

    with pytest.raises(openai_utils.EmptyLLMResponseError):
        llm.complete("prompt")

    assert all(delegate.complete_calls == 1 for delegate in llm._delegates_by_name.values())
    states = runtime._deployment_states
    for name in llm._delegates_by_name:
        assert states[name].total_failures == 1
        assert states[name].retryable_failures == 1
        assert states[name].total_successes == 0


def test_route_sync_uses_validator_result(monkeypatch):
    deployments = [
        {
            "name": "chat-primary",
            "model": "grok-4.20-fast",
            "weight": 1,
            "max_inflight": 1,
            "purposes": ["chat"],
        }
    ]
    llm, runtime = _build_routed_llm(
        monkeypatch,
        deployments,
        content_validator=lambda result: "TRANSFORMED",
    )
    name = next(iter(llm._delegates_by_name))
    llm._delegates_by_name[name] = _FakeDelegate(SimpleNamespace(text="ok"))

    assert llm.complete("prompt") == "TRANSFORMED"

    state = runtime._deployment_states[name]
    assert state.total_successes == 1
    assert state.total_failures == 0

def _two_chat_deployments():
    return [
        {
            "name": "chat-primary",
            "model": "grok-4.20-fast",
            "weight": 1,
            "max_inflight": 1,
            "purposes": ["chat"],
        },
        {
            "name": "chat-secondary",
            "model": "qwen-3-235b-a22b-instruct-2507",
            "weight": 1,
            "max_inflight": 1,
            "purposes": ["chat"],
        },
    ]


def _status_error(status: int, message: str = "boom") -> openai_utils.APIStatusError:
    import httpx as _httpx

    request = _httpx.Request("POST", "http://gateway.example.com/v1/chat/completions")
    return openai_utils.APIStatusError(
        message=message, response=_httpx.Response(status, request=request), body=None
    )


def test_route_sync_fails_over_on_retryable_transport_error(monkeypatch):
    import httpx as _httpx

    llm, runtime = _build_routed_llm(monkeypatch, _two_chat_deployments())
    llm._delegates_by_name["chat-primary"] = _FakeDelegate(_httpx.ReadTimeout("slow"))
    llm._delegates_by_name["chat-secondary"] = _FakeDelegate(SimpleNamespace(text="ok"))

    result = llm.complete("prompt")

    assert result.text == "ok"
    states = runtime._deployment_states
    assert states["chat-primary"].total_failures == 1
    assert states["chat-primary"].retryable_failures == 1
    assert states["chat-secondary"].total_successes == 1


def test_route_sync_fails_over_on_malformed_sdk_error(monkeypatch):
    # choices:[] style IndexError from llama-index is treated as empty content.
    llm, runtime = _build_routed_llm(monkeypatch, _two_chat_deployments())
    llm._delegates_by_name["chat-primary"] = _FakeDelegate(IndexError("list index out of range"))
    llm._delegates_by_name["chat-secondary"] = _FakeDelegate(SimpleNamespace(text="ok"))

    result = llm.complete("prompt")

    assert result.text == "ok"
    assert runtime._deployment_states["chat-primary"].retryable_failures == 1


def test_route_sync_fails_over_on_permanent_error_after_quarantine(monkeypatch):
    monkeypatch.setattr(openai_utils.random, "random", lambda: 0.0)
    llm, runtime = _build_routed_llm(monkeypatch, _two_chat_deployments())
    err = _status_error(403, "Authorization failed")
    primary = _FakeDelegate(err)
    secondary = _FakeDelegate(SimpleNamespace(text="ok"))
    llm._delegates_by_name["chat-primary"] = primary
    llm._delegates_by_name["chat-secondary"] = secondary
    calls = _record_sync_router_calls(runtime)

    result = llm.complete("prompt")

    assert result.text == "ok"
    assert primary.complete_calls == 1
    assert secondary.complete_calls == 1
    assert calls == [
        ("acquire", "chat-primary"),
        ("release_failure", "chat-primary"),
        ("acquire", "chat-secondary"),
        ("release_success", "chat-secondary"),
    ]
    state = runtime._deployment_states["chat-primary"]
    assert state.circuit_state == "open"
    assert state.total_failures == 1
    # Quarantine floor: with jitter pinned to 0 the cooldown is exactly 300s.
    import time as _time
    assert state.opened_until - _time.monotonic() >= 299.0


def test_route_sync_non_retryable_validation_error_does_not_fail_over(monkeypatch):
    llm, runtime = _build_routed_llm(
        monkeypatch,
        _two_chat_deployments(),
        content_validator=_invalid_strict_payload,
    )
    primary = _FakeDelegate(SimpleNamespace(text='{"answer": 1}'))
    secondary = _FakeDelegate(SimpleNamespace(text='{"answer": 2}'))
    llm._delegates_by_name["chat-primary"] = primary
    llm._delegates_by_name["chat-secondary"] = secondary
    calls = _record_sync_router_calls(runtime)

    with pytest.raises(ValidationError):
        llm.complete("prompt")

    assert primary.complete_calls == 1
    assert secondary.complete_calls == 0
    assert calls == [
        ("acquire", "chat-primary"),
        ("release_failure", "chat-primary"),
    ]
    assert runtime._deployment_states["chat-primary"].total_failures == 1
    assert runtime._deployment_states["chat-secondary"].total_failures == 0


def test_route_sync_retryable_validation_error_fails_over(monkeypatch):
    def _retryable_validator(_result):
        raise openai_utils.EmptyLLMResponseError("analysis has no usable content")

    llm, runtime = _build_routed_llm(
        monkeypatch,
        _two_chat_deployments(),
        content_validator=_retryable_validator,
    )
    primary = _FakeDelegate(SimpleNamespace(text='{"answer": 1}'))
    secondary = _FakeDelegate(SimpleNamespace(text='{"answer": 2}'))
    llm._delegates_by_name["chat-primary"] = primary
    llm._delegates_by_name["chat-secondary"] = secondary
    calls = _record_sync_router_calls(runtime)

    with pytest.raises(openai_utils.EmptyLLMResponseError):
        llm.complete("prompt")

    assert primary.complete_calls == 1
    assert secondary.complete_calls == 1
    assert calls == [
        ("acquire", "chat-primary"),
        ("release_failure", "chat-primary"),
        ("acquire", "chat-secondary"),
        ("release_failure", "chat-secondary"),
    ]
    for name in ("chat-primary", "chat-secondary"):
        assert runtime._deployment_states[name].retryable_failures == 1


def test_permanent_failure_quarantines_and_preserves_ewma(monkeypatch):
    monkeypatch.setattr(openai_utils.random, "random", lambda: 0.0)
    llm, runtime = _build_routed_llm(monkeypatch, _two_chat_deployments())

    lease_ok = runtime.acquire_sync("chat")
    assert lease_ok.deployment_name == "chat-primary"
    runtime.release_success_sync(lease_ok, 20.0)
    ewma_before = runtime._deployment_states["chat-primary"].ewma_latency_ms
    assert ewma_before == pytest.approx(20000.0)

    # Fail chat-primary specifically (exclude the healthy secondary).
    lease_bad = runtime.acquire_sync("chat", exclude={"chat-secondary"})
    assert lease_bad.deployment_name == "chat-primary"
    runtime.release_failure_sync(lease_bad, 0.2, _status_error(403, "Authorization failed"))

    state = runtime._deployment_states["chat-primary"]
    assert state.circuit_state == "open"
    # Quarantine floor is 300s (jitter pinned to 0), not the 30s default.
    import time as _time
    assert state.opened_until - _time.monotonic() >= 299.0
    assert state.ewma_latency_ms == pytest.approx(ewma_before)

    # Quarantined deployment is skipped by subsequent acquires.
    lease_next = runtime.acquire_sync("chat")
    assert lease_next.deployment_name == "chat-secondary"
    runtime.release_success_sync(lease_next, 0.1)


def test_error_score_opens_circuit_without_consecutive_failures():
    config = openai_utils.LLMRouterConfig.model_validate(
        {
            "deployments": [
                {
                    "name": "chat-primary",
                    "model": "grok-4.20-fast",
                    "weight": 1,
                    "max_inflight": 1,
                    "failure_threshold": 99,
                    "cooldown_s": 30,
                    "purposes": ["chat"],
                }
            ],
            "pools": {
                "chat": {
                    "deployments": ["chat-primary"],
                    "max_inflight": 1,
                    "retry_budget": 0,
                    "acquire_timeout_s": 0.05,
                }
            },
        }
    )
    runtime = openai_utils.LLMRouterRuntime(config)
    import httpx as _httpx

    # Pattern f,f,s,f,f: never 3 consecutive, but the failure-rate score trips.
    for i, outcome in enumerate(["fail", "fail", "ok", "fail", "fail"]):
        lease = runtime.acquire_sync("chat")
        if outcome == "ok":
            runtime.release_success_sync(lease, 0.1)
        else:
            runtime.release_failure_sync(lease, 0.1, _httpx.ReadTimeout("slow"))

    assert runtime._deployment_states["chat-primary"].circuit_state == "open"


def test_half_open_non_retryable_failure_reopens_circuit():
    config = openai_utils.LLMRouterConfig.model_validate(
        {
            "deployments": [
                {
                    "name": "chat-primary",
                    "model": "grok-4.20-fast",
                    "weight": 1,
                    "max_inflight": 1,
                    "failure_threshold": 1,
                    "cooldown_s": 30,
                    "purposes": ["chat"],
                }
            ],
            "pools": {
                "chat": {
                    "deployments": ["chat-primary"],
                    "max_inflight": 1,
                    "retry_budget": 0,
                    "acquire_timeout_s": 0.05,
                }
            },
        }
    )
    runtime = openai_utils.LLMRouterRuntime(config)
    import httpx as _httpx

    lease = runtime.acquire_sync("chat")
    runtime.release_failure_sync(lease, 0.1, _httpx.ReadTimeout("slow"))
    state = runtime._deployment_states["chat-primary"]
    assert state.circuit_state == "open"

    # Cooldown elapsed -> next acquire probes in half_open.
    state.opened_until = 0.0
    probe = runtime.acquire_sync("chat")
    assert state.circuit_state == "half_open"

    # A non-retryable, non-permanent failure must re-open the circuit, not
    # leave the deployment stuck half-open forever.
    runtime.release_failure_sync(probe, 0.1, ValueError("bad payload"))
    assert state.circuit_state == "open"
    assert state.opened_until > 0




@pytest.mark.asyncio
async def test_route_async_fails_over_on_permanent_error_after_quarantine(monkeypatch):
    monkeypatch.setattr(openai_utils.random, "random", lambda: 0.0)
    llm, runtime = _build_routed_llm(monkeypatch, _two_chat_deployments())
    err = _status_error(403, "Authorization failed")
    primary = _FakeAsyncDelegate(err)
    secondary = _FakeAsyncDelegate(SimpleNamespace(text="ok"))
    llm._delegates_by_name["chat-primary"] = primary
    llm._delegates_by_name["chat-secondary"] = secondary
    calls = _record_async_router_calls(runtime)

    result = await llm.acomplete("prompt")

    assert result.text == "ok"
    assert primary.complete_calls == 1
    assert secondary.complete_calls == 1
    assert calls == [
        ("acquire", "chat-primary"),
        ("release_failure", "chat-primary"),
        ("acquire", "chat-secondary"),
        ("release_success", "chat-secondary"),
    ]
    assert runtime._deployment_states["chat-primary"].circuit_state == "open"


@pytest.mark.asyncio
async def test_route_async_non_retryable_validation_error_does_not_fail_over(monkeypatch):
    llm, runtime = _build_routed_llm(
        monkeypatch,
        _two_chat_deployments(),
        content_validator=_invalid_strict_payload,
    )
    primary = _FakeAsyncDelegate(SimpleNamespace(text='{"answer": 1}'))
    secondary = _FakeAsyncDelegate(SimpleNamespace(text='{"answer": 2}'))
    llm._delegates_by_name["chat-primary"] = primary
    llm._delegates_by_name["chat-secondary"] = secondary
    calls = _record_async_router_calls(runtime)

    with pytest.raises(ValidationError):
        await llm.acomplete("prompt")

    assert primary.complete_calls == 1
    assert secondary.complete_calls == 0
    assert calls == [
        ("acquire", "chat-primary"),
        ("release_failure", "chat-primary"),
    ]
    assert runtime._deployment_states["chat-secondary"].total_failures == 0


def test_single_model_pool_warns_failover_disabled(monkeypatch):
    _reset_env_router(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_MODEL", "model-alone")
    warnings = []

    def _fake_warning(message, *args, **kwargs):
        warnings.append(message % args if args else str(message))

    monkeypatch.setattr(openai_utils.logger, "warning", _fake_warning)

    config = openai_utils._build_env_router_config()

    assert config.pools["chat"].retry_budget == 0
    assert config.pools["ingest"].retry_budget == 0
    assert "failover disabled (retry_budget=0) pool=chat" in warnings
    assert "failover disabled (retry_budget=0) pool=ingest" in warnings


def test_multi_model_pool_does_not_warn_failover_disabled(monkeypatch):
    _reset_env_router(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_MODEL", "model-a,model-b")
    warnings = []
    monkeypatch.setattr(
        openai_utils.logger,
        "warning",
        lambda message, *args, **kwargs: warnings.append(
            message % args if args else str(message)
        ),
    )

    config = openai_utils._build_env_router_config()

    assert config.pools["chat"].retry_budget == 1
    assert config.pools["ingest"].retry_budget == 1
    assert not any("failover disabled" in message for message in warnings)


def test_route_sync_failover_acquire_failure_surfaces_original_error(monkeypatch):
    import httpx as _httpx

    llm, runtime = _build_routed_llm(monkeypatch, _two_chat_deployments())
    runtime.config.pools["chat"].acquire_timeout_s = 0.05
    # Hold the secondary busy so the failover acquire exhausts the pool.
    held = runtime.acquire_sync("chat", exclude={"chat-primary"})
    assert held.deployment_name == "chat-secondary"
    llm._delegates_by_name["chat-primary"] = _FakeDelegate(_httpx.ReadTimeout("slow"))

    with pytest.raises(_httpx.ReadTimeout):
        llm.complete("prompt")

    runtime.release_success_sync(held, 0.1)


def test_half_open_recovery_resets_error_score():
    config = openai_utils.LLMRouterConfig.model_validate(
        {
            "deployments": [
                {
                    "name": "chat-primary",
                    "model": "grok-4.20-fast",
                    "weight": 1,
                    "max_inflight": 1,
                    "failure_threshold": 99,
                    "cooldown_s": 30,
                    "purposes": ["chat"],
                }
            ],
            "pools": {
                "chat": {
                    "deployments": ["chat-primary"],
                    "max_inflight": 1,
                    "retry_budget": 0,
                    "acquire_timeout_s": 0.05,
                }
            },
        }
    )
    runtime = openai_utils.LLMRouterRuntime(config)
    import httpx as _httpx

    for _ in range(4):
        lease = runtime.acquire_sync("chat")
        runtime.release_failure_sync(lease, 0.1, _httpx.ReadTimeout("slow"))
    state = runtime._deployment_states["chat-primary"]
    assert state.circuit_state == "open"

    state.opened_until = 0.0
    probe = runtime.acquire_sync("chat")
    runtime.release_success_sync(probe, 0.1)
    assert state.circuit_state == "closed"
    assert state.error_score == 0.0

    # A single post-recovery failure must NOT immediately re-open the circuit.
    lease = runtime.acquire_sync("chat")
    runtime.release_failure_sync(lease, 0.1, _httpx.ReadTimeout("slow"))
    assert state.circuit_state == "closed"
