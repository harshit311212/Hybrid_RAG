"""Unit tests for the grounded generation prompt builder."""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock

from src.generation.prompt_builder import (
    PromptPayload,
    _SYSTEM_PROMPT,
    build_prompt,
    render_idk_prompt,
)
from src.retrieval.fusion import FusedResult


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_chunk(
    chunk_id: str,
    text: str,
    source: str = "/docs/test.md",
    heading: str = "",
    rerank_score: float = 0.9,
) -> FusedResult:
    return FusedResult(
        id=chunk_id,
        text=text,
        metadata={"source_file": source, "section_heading": heading},
        rrf_score=0.05,
        rerank_score=rerank_score,
    )


SAMPLE_CHUNKS = [
    _make_chunk("c1", "Docker is a containerisation platform.", "/docs/docker.md", "Overview"),
    _make_chunk("c2", "PostgreSQL stores relational data.", "/docs/db.md", ""),
    _make_chunk("c3", "Redis is used for caching.", "/docs/cache.md", "Caching"),
]


# ── System prompt content ─────────────────────────────────────────────────────

class TestSystemPrompt:
    def test_contains_citation_instruction(self):
        payload = build_prompt("test?", SAMPLE_CHUNKS)
        assert "[1]" in payload.system or "bracketed" in payload.system.lower()

    def test_contains_no_hallucination_instruction(self):
        payload = build_prompt("test?", SAMPLE_CHUNKS)
        assert "outside" in payload.system.lower() or "fabricate" in payload.system.lower() \
               or "speculate" in payload.system.lower()

    def test_contains_idk_instruction(self):
        payload = build_prompt("test?", SAMPLE_CHUNKS)
        assert "don't have enough information" in payload.system or "not enough" in payload.system.lower()

    def test_system_is_non_empty(self):
        payload = build_prompt("any question?", SAMPLE_CHUNKS)
        assert len(payload.system) > 100


# ── Context block rendering ───────────────────────────────────────────────────

class TestContextBlocks:
    def test_chunk_numbers_in_user_message(self):
        payload = build_prompt("question?", SAMPLE_CHUNKS)
        assert "[1]" in payload.user
        assert "[2]" in payload.user
        assert "[3]" in payload.user

    def test_chunk_text_in_user_message(self):
        payload = build_prompt("question?", SAMPLE_CHUNKS)
        assert "Docker is a containerisation platform." in payload.user
        assert "PostgreSQL stores relational data." in payload.user

    def test_source_provenance_with_heading(self):
        payload = build_prompt("question?", SAMPLE_CHUNKS)
        # chunk c1 has heading "Overview"
        assert "docker.md § Overview" in payload.user

    def test_source_provenance_without_heading(self):
        payload = build_prompt("question?", SAMPLE_CHUNKS)
        # chunk c2 has no heading — only source file
        assert "db.md" in payload.user

    def test_query_in_user_message(self):
        query = "What is the purpose of Redis?"
        payload = build_prompt(query, SAMPLE_CHUNKS)
        assert query in payload.user

    def test_chunks_stored_in_payload(self):
        payload = build_prompt("q?", SAMPLE_CHUNKS)
        assert payload.chunks is SAMPLE_CHUNKS

    def test_empty_chunks_produces_valid_payload(self):
        payload = build_prompt("q?", [])
        assert isinstance(payload, PromptPayload)
        assert "[1]" not in payload.user

    def test_numbering_sequential(self):
        chunks = [_make_chunk(f"c{i}", f"Text {i}.") for i in range(5)]
        payload = build_prompt("q?", chunks)
        for i in range(1, 6):
            assert f"[{i}]" in payload.user

    def test_single_chunk(self):
        chunk = _make_chunk("c1", "Only one chunk here.")
        payload = build_prompt("q?", [chunk])
        assert "[1]" in payload.user
        assert "[2]" not in payload.user

    def test_to_messages_format(self):
        payload = build_prompt("q?", SAMPLE_CHUNKS)
        messages = payload.to_messages()
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"


# ── IDK prompt ────────────────────────────────────────────────────────────────

class TestIDKPrompt:
    def test_idk_system_contains_extra_instruction(self):
        payload = render_idk_prompt("q?", SAMPLE_CHUNKS)
        assert "incomplete" in payload.system.lower() or "missing" in payload.system.lower()

    def test_idk_with_no_chunks(self):
        payload = render_idk_prompt("q?", [])
        assert "No relevant context" in payload.user

    def test_idk_with_chunks_includes_context(self):
        payload = render_idk_prompt("q?", SAMPLE_CHUNKS[:1])
        assert "Docker" in payload.user
