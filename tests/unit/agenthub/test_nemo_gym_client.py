from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from openhands.agenthub import nemo_gym_client
from openhands.agenthub.nemo_gym_client import NemoGymClient
from openhands.llm.metrics import Metrics


@pytest.mark.asyncio
async def test_post_completion_records_timestamp_and_token_usage(monkeypatch):
    response_json = {
        "id": "response-123",
        "object": "chat.completion",
        "created": 1,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "done",
                    "prompt_token_ids": [1, 2, 3],
                    "generation_token_ids": [4, 5],
                    "generation_log_probs": [-0.1, -0.2],
                },
            }
        ],
        "usage": {
            "prompt_tokens": 3,
            "completion_tokens": 2,
            "total_tokens": 5,
            "prompt_tokens_details": {"cached_tokens": 1},
        },
    }
    response = SimpleNamespace(cookies={"session": "cookie"})
    server_client = SimpleNamespace(post=AsyncMock(return_value=response))
    llm = SimpleNamespace(
        _nemo_gym_llm_kwargs={},
        metrics=Metrics(model_name="test-model"),
        config=SimpleNamespace(model="test-model", log_completions_folder="unused"),
    )
    client = object.__new__(NemoGymClient)
    client.ng_server_client = server_client
    client.model_server_cookies = None
    client.llm = llm
    client._log_completion = MagicMock()

    monkeypatch.setattr(nemo_gym_client, "raise_for_status", AsyncMock())
    monkeypatch.setattr(
        nemo_gym_client, "get_response_json", AsyncMock(return_value=response_json)
    )

    message = MagicMock()
    message.model_dump.return_value = {"role": "user", "content": "fix it"}
    await client._post_completion([message])

    metrics = llm.metrics.get()
    assert len(metrics["response_latencies"]) == 1
    assert metrics["response_latencies"][0]["response_id"] == "response-123"
    assert metrics["response_latencies"][0]["timestamp"]
    assert len(metrics["token_usages"]) == 1
    assert metrics["token_usages"][0] == {
        "model": "test-model",
        "prompt_tokens": 3,
        "completion_tokens": 2,
        "cache_read_tokens": 1,
        "cache_write_tokens": 0,
        "context_window": 0,
        "per_turn_token": 5,
        "response_id": "response-123",
    }
    assert metrics["accumulated_token_usage"]["prompt_tokens"] == 3
    assert metrics["accumulated_token_usage"]["completion_tokens"] == 2


@pytest.mark.asyncio
async def test_post_completion_falls_back_to_provider_token_ids(monkeypatch):
    response_json = {
        "id": "response-ids-only",
        "object": "chat.completion",
        "created": 1,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "done",
                    "prompt_token_ids": [1, 2],
                    "generation_token_ids": [3],
                    "generation_log_probs": [-0.1],
                },
            }
        ],
    }
    response = SimpleNamespace(cookies={})
    llm = SimpleNamespace(
        _nemo_gym_llm_kwargs={},
        metrics=Metrics(model_name="test-model"),
        config=SimpleNamespace(model="test-model", log_completions_folder="unused"),
    )
    client = object.__new__(NemoGymClient)
    client.ng_server_client = SimpleNamespace(post=AsyncMock(return_value=response))
    client.model_server_cookies = None
    client.llm = llm
    client._log_completion = MagicMock()

    monkeypatch.setattr(nemo_gym_client, "raise_for_status", AsyncMock())
    monkeypatch.setattr(
        nemo_gym_client, "get_response_json", AsyncMock(return_value=response_json)
    )

    message = MagicMock()
    message.model_dump.return_value = {"role": "user", "content": "fix it"}
    await client._post_completion([message])

    usage = llm.metrics.get()["token_usages"][0]
    assert usage["prompt_tokens"] == 2
    assert usage["completion_tokens"] == 1
