from __future__ import annotations

from types import SimpleNamespace

from gene_prompt_autoresearch.llm_clients import OpenAICompatibleChatClient


class FakeCompletions:
    def __init__(self) -> None:
        self.request = None

    def create(self, **request):
        self.request = request
        message = SimpleNamespace(content="TP53 description")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_local_request_forwards_token_limit_and_extra_body() -> None:
    completions = FakeCompletions()
    client = OpenAICompatibleChatClient.__new__(OpenAICompatibleChatClient)
    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    client.max_tokens = 256
    client.extra_body = {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    client.max_retries = 0
    client.retry_base_seconds = 0.0
    client.retry_max_seconds = 0.0

    result = client.complete(
        messages=[{"role": "user", "content": "Gene: TP53"}],
        model="Qwen/Qwen3.5-27B",
        temperature=0.1,
    )

    assert result == "TP53 description"
    assert completions.request["max_tokens"] == 256
    assert completions.request["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }


class FakeModels:
    def retrieve(self, model: str):
        del model
        raise RuntimeError("model-specific endpoint is unavailable")

    def list(self):
        returned = SimpleNamespace(
            id="gene-describer",
            root="Qwen/Qwen3.5-27B",
            revision="fc05daec",
        )
        return SimpleNamespace(data=[returned])


def test_model_identity_falls_back_to_model_list() -> None:
    client = OpenAICompatibleChatClient.__new__(OpenAICompatibleChatClient)
    client._client = SimpleNamespace(models=FakeModels())

    identity = client.model_identity("gene-describer")

    assert identity == {
        "requested_model": "gene-describer",
        "identity_endpoint": "list",
        "returned": {
            "id": "gene-describer",
            "root": "Qwen/Qwen3.5-27B",
            "revision": "fc05daec",
        },
    }
