import json
from unittest.mock import Mock, patch

import pytest
import requests

from local_llm.client import (
    GenerationSettings,
    OllamaClient,
    OllamaConnectionError,
    OllamaTimeoutError,
)
from local_llm.benchmark import nanoseconds_to_seconds


def test_nanoseconds_are_converted_to_seconds():
    assert nanoseconds_to_seconds(1_500_000_000) == 1.5
    assert nanoseconds_to_seconds(None) is None


def test_generation_settings_include_sampling_options():
    settings = GenerationSettings(top_k=30, top_p=0.9)

    assert settings.to_options() == {
        "temperature": 0.7,
        "num_ctx": 2048,
        "num_predict": 128,
        "top_k": 30,
        "top_p": 0.9,
    }


@patch("local_llm.client.requests.request")
def test_generate_posts_non_streaming_request(mock_request):
    response = Mock()
    response.json.return_value = {"response": "Hello"}
    mock_request.return_value = response
    client = OllamaClient()

    result = client.generate("Hi")

    assert result == {"response": "Hello"}
    mock_request.assert_called_once()
    args, kwargs = mock_request.call_args
    assert args[:2] == ("POST", "http://127.0.0.1:11434/api/generate")
    assert kwargs["json"]["stream"] is False
    assert kwargs["json"]["model"] == "llama3:latest"


@patch("local_llm.client.requests.request", side_effect=requests.ConnectionError("offline"))
def test_connection_error_explains_how_to_start_ollama(_mock_request):
    with pytest.raises(OllamaConnectionError, match="ollama serve"):
        OllamaClient().list_models()


@patch("local_llm.client.requests.request", side_effect=requests.Timeout())
def test_timeout_has_clear_message(_mock_request):
    with pytest.raises(OllamaTimeoutError, match="180 seconds"):
        OllamaClient().list_models()


@patch("local_llm.client.requests.request")
def test_chat_stream_decodes_json_lines_and_closes_response(mock_request):
    response = Mock()
    response.iter_lines.return_value = [
        json.dumps({"message": {"content": "Hi"}}),
        json.dumps({"done": True}),
    ]
    mock_request.return_value = response
    messages = [{"role": "user", "content": "Hello"}]

    chunks = list(OllamaClient().chat_stream(messages))

    assert chunks == [
        {"message": {"content": "Hi"}},
        {"done": True},
    ]
    response.close.assert_called_once()
