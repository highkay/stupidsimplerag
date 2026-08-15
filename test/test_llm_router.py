from types import SimpleNamespace

import pytest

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
