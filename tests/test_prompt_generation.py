from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Sequence

from gene_prompt_autoresearch.embedding_io import load_descriptions
from gene_prompt_autoresearch.metadata_sources import SOURCE_GUIDANCE_VERSION
from gene_prompt_autoresearch.prompt_generation import (
    build_generation_messages,
    generate_policy_descriptions,
)


class TrackingChatClient:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active = 0
        self.max_active = 0

    def complete(
        self,
        *,
        messages: Sequence[dict[str, str]],
        model: str,
        temperature: float,
    ) -> str:
        del model, temperature
        with self._lock:
            self._active += 1
            self.max_active = max(self.max_active, self._active)
        try:
            time.sleep(0.02)
            match = re.search(
                r"^Gene: (.+)$",
                messages[-1]["content"],
                re.MULTILINE,
            )
            assert match is not None
            return f"{match.group(1)} description"
        finally:
            with self._lock:
                self._active -= 1


def test_concurrent_generation_preserves_gene_order(tmp_path):
    genes = ["A", "B", "C", "D", "E", "F"]
    client = TrackingChatClient()
    output = tmp_path / "descriptions.jsonl"

    generated, resumed = generate_policy_descriptions(
        genes=genes,
        metadata={},
        policy="Write a compact description.",
        client=client,
        output_path=output,
        model="test",
        save_every=4,
        concurrency=3,
    )

    assert generated == len(genes)
    assert resumed == 0
    assert client.max_active == 3
    assert [gene for gene, _ in load_descriptions(output)] == genes


def test_generation_prompt_uses_structured_source_json():
    messages = build_generation_messages(
        policy="Write compactly.",
        gene="TP53",
        source_texts={
            "ncbi": "NCBI fact",
            "wikicrow": "WikiCrow fact",
        },
        source_provenance={
            "wikicrow": {"match": "exact"},
        },
    )

    assert SOURCE_GUIDANCE_VERSION in messages[0]["content"]
    assert "Do not let a longer source displace" in messages[0]["content"]
    user = messages[1]["content"]
    payload_text = user.split("<source_data_json>\n", 1)[1].split(
        "\n</source_data_json>", 1
    )[0]
    payload = json.loads(payload_text)
    assert payload == {
        "gene": "TP53",
        "sources": [
            {"id": "ncbi", "text": "NCBI fact"},
            {
                "id": "wikicrow",
                "text": "WikiCrow fact",
                "provenance": {"match": "exact"},
            },
        ],
    }


def test_generation_prompt_includes_matched_gene_for_resolved_metadata():
    messages = build_generation_messages(
        policy="Write compactly.",
        gene="OLD1",
        source_texts={"ncbi": "approved symbol text"},
        source_provenance={
            "ncbi": {
                "requested_gene": "OLD1",
                "source_id": "ncbi",
                "matched_gene": "NEW1",
                "match_type": "previous",
            }
        },
    )

    payload_text = messages[1]["content"].split("<source_data_json>\n", 1)[1].split(
        "\n</source_data_json>", 1
    )[0]
    payload = json.loads(payload_text)
    assert payload["sources"] == [
        {
            "id": "ncbi",
            "text": "approved symbol text",
            "matched_gene": "NEW1",
            "match_type": "previous",
        }
    ]
