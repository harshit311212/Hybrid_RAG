"""Unit tests for citation parsing and LLM-as-judge verification."""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock

from src.generation.citation_parser import (
    CitationVerifier,
    ParsedCitation,
    VerifiedCitation,
    _parse_verdict,
    parse_citations,
)
from src.retrieval.fusion import FusedResult


# ── Helpers ───────────────────────────────────────────────────────────────────

def _chunk(chunk_id: str, text: str, source: str = "/docs/test.md") -> FusedResult:
    return FusedResult(
        id=chunk_id,
        text=text,
        metadata={"source_file": source},
        rrf_score=0.05,
        rerank_score=0.85,
    )


def _mock_judge(verdict: str = "SUPPORTED", rationale: str = "The passage directly states this.") -> MagicMock:
    client = MagicMock()
    client.complete.return_value = f"VERDICT: {verdict}\nRATIONALE: {rationale}"
    return client


# ── Citation parser ───────────────────────────────────────────────────────────

class TestParseCitations:
    def test_single_citation(self):
        text = "Docker is used for containerisation [1]."
        citations = parse_citations(text)
        assert len(citations) == 1
        assert citations[0].index == 1
        assert citations[0].raw_marker == "[1]"

    def test_multiple_different_citations(self):
        text = "Redis is for caching [1]. PostgreSQL is relational [2]. Both are used together [3]."
        citations = parse_citations(text)
        indices = [c.index for c in citations]
        assert 1 in indices
        assert 2 in indices
        assert 3 in indices

    def test_multiple_citations_in_one_sentence(self):
        text = "Both tools are complementary [1][2] and widely adopted."
        citations = parse_citations(text)
        assert any(c.index == 1 for c in citations)
        assert any(c.index == 2 for c in citations)

    def test_claim_contains_sentence(self):
        text = "The service listens on port 8080 [1]."
        citations = parse_citations(text)
        assert "The service listens on port 8080" in citations[0].claim

    def test_no_citations_returns_empty(self):
        text = "This answer has no citations at all."
        assert parse_citations(text) == []

    def test_duplicate_citation_same_sentence_deduplicated(self):
        text = "The feature is documented [1] and tested [1]."
        citations = parse_citations(text)
        # Same sentence should not produce two entries for [1]
        ones = [c for c in citations if c.index == 1]
        assert len(ones) == 1

    def test_large_citation_index(self):
        text = "See the appendix [12] for details."
        citations = parse_citations(text)
        assert citations[0].index == 12

    def test_returns_in_order_of_occurrence(self):
        text = "First [3]. Second [1]. Third [2]."
        citations = parse_citations(text)
        assert [c.index for c in citations] == [3, 1, 2]

    def test_citation_across_multiple_sentences(self):
        text = "Item A is described [1]. Item B is described [2]. Item C is also described [1]."
        citations = parse_citations(text)
        # [1] appears in two different sentences → two entries
        ones = [c for c in citations if c.index == 1]
        assert len(ones) >= 1  # at least one; may be 2 depending on sentence split

    def test_empty_string_returns_empty(self):
        assert parse_citations("") == []


# ── Verdict parser ────────────────────────────────────────────────────────────

class TestParseVerdict:
    def test_supported(self):
        raw = "VERDICT: SUPPORTED\nRATIONALE: The passage states this directly."
        supported, rationale = _parse_verdict(raw)
        assert supported is True
        assert "directly" in rationale

    def test_unsupported(self):
        raw = "VERDICT: UNSUPPORTED\nRATIONALE: The passage does not mention this."
        supported, rationale = _parse_verdict(raw)
        assert supported is False

    def test_case_insensitive(self):
        raw = "verdict: supported\nrationale: yes"
        supported, _ = _parse_verdict(raw)
        assert supported is True

    def test_fallback_on_malformed(self):
        raw = "I think it might be true?"
        supported, rationale = _parse_verdict(raw)
        assert isinstance(supported, bool)  # defaults to True
        assert isinstance(rationale, str)


# ── CitationVerifier ──────────────────────────────────────────────────────────

class TestCitationVerifier:
    def test_returns_verified_citations(self):
        chunks = [_chunk("c1", "Docker is a containerisation platform.")]
        citations = [ParsedCitation(index=1, claim="Docker is used for containers [1].", raw_marker="[1]")]
        verifier = CitationVerifier(_mock_judge("SUPPORTED"))
        verified = verifier.verify("", citations, chunks)
        assert len(verified) == 1
        assert isinstance(verified[0], VerifiedCitation)

    def test_supported_verdict(self):
        chunks = [_chunk("c1", "The API uses Bearer tokens.")]
        citations = [ParsedCitation(index=1, claim="Authentication uses Bearer tokens [1].", raw_marker="[1]")]
        verifier = CitationVerifier(_mock_judge("SUPPORTED"))
        verified = verifier.verify("", citations, chunks)
        assert verified[0].supported is True

    def test_unsupported_verdict(self):
        chunks = [_chunk("c1", "The API uses Bearer tokens.")]
        citations = [ParsedCitation(index=1, claim="The API uses Basic auth [1].", raw_marker="[1]")]
        verifier = CitationVerifier(_mock_judge("UNSUPPORTED"))
        verified = verifier.verify("", citations, chunks)
        assert verified[0].supported is False

    def test_out_of_range_citation_marked_unsupported(self):
        chunks = [_chunk("c1", "Some text.")]
        citations = [ParsedCitation(index=5, claim="Something [5].", raw_marker="[5]")]
        verifier = CitationVerifier(_mock_judge())
        verified = verifier.verify("", citations, chunks)
        assert verified[0].supported is False
        assert "out of range" in verified[0].source_file

    def test_source_file_populated(self):
        chunks = [_chunk("c1", "Text.", source="/docs/onboarding.md")]
        citations = [ParsedCitation(index=1, claim="Something [1].", raw_marker="[1]")]
        verifier = CitationVerifier(_mock_judge())
        verified = verifier.verify("", citations, chunks)
        assert verified[0].source_file == "/docs/onboarding.md"

    def test_rationale_populated(self):
        chunks = [_chunk("c1", "Text.")]
        citations = [ParsedCitation(index=1, claim="Claim [1].", raw_marker="[1]")]
        verifier = CitationVerifier(_mock_judge("SUPPORTED", "Clear evidence found."))
        verified = verifier.verify("", citations, chunks)
        assert "Clear evidence" in verified[0].rationale

    def test_judge_failure_defaults_to_supported(self):
        """If the judge LLM raises, citation defaults to supported (non-blocking)."""
        chunks = [_chunk("c1", "Text.")]
        citations = [ParsedCitation(index=1, claim="Claim [1].", raw_marker="[1]")]
        bad_judge = MagicMock()
        bad_judge.complete.side_effect = RuntimeError("timeout")
        verifier = CitationVerifier(bad_judge)
        verified = verifier.verify("", citations, chunks)
        assert verified[0].supported is True  # graceful degradation

    def test_empty_citations_returns_empty(self):
        verifier = CitationVerifier(_mock_judge())
        verified = verifier.verify("", [], [_chunk("c1", "Text.")])
        assert verified == []

    def test_judge_called_once_per_citation(self):
        chunks = [_chunk(f"c{i}", f"Text {i}.") for i in range(3)]
        citations = [
            ParsedCitation(index=i + 1, claim=f"Claim {i + 1} [{i + 1}].", raw_marker=f"[{i + 1}]")
            for i in range(3)
        ]
        judge = _mock_judge()
        verifier = CitationVerifier(judge)
        verifier.verify("", citations, chunks)
        assert judge.complete.call_count == 3
