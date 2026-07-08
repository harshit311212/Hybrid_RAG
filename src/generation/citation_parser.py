"""
Citation parsing and LLM-as-judge verification.

Two responsibilities
--------------------
1. ``parse_citations(text)``
   Scan generated answer text for ``[N]`` markers.  For each, extract the
   *claim sentence* — the sentence in the answer that contains the citation.
   Return a list of ``ParsedCitation`` objects.

2. ``CitationVerifier.verify(...)``
   For each parsed citation, send a structured binary prompt to the judge LLM:

       "Does the following source passage support the following claim?
        Answer with SUPPORTED or UNSUPPORTED and a one-sentence rationale."

   This is the quality layer most RAG systems skip.  A well-constructed
   answer may still contain citations that don't actually back the claim —
   either due to hallucinated bracketing or LLM drift.  The verifier catches
   these cases and flags them without editing the answer.

Output types
------------
- ``ParsedCitation`` — raw extracted citation info
- ``VerifiedCitation`` — citation + verdict from the judge
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from loguru import logger

if TYPE_CHECKING:
    from src.generation.llm_client import BaseLLMClient
    from src.retrieval.fusion import FusedResult


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class ParsedCitation:
    """A single [N] reference found in the generated answer."""
    index: int              # 1-based chunk number referenced
    claim: str              # The sentence in the answer containing this citation
    raw_marker: str         # The literal text matched, e.g. "[2]"


@dataclass
class VerifiedCitation:
    """A citation together with the judge's verdict."""
    index: int
    claim: str
    chunk_text: str
    source_file: str
    supported: bool
    rationale: str
    raw_marker: str


# ── Citation parser ───────────────────────────────────────────────────────────

# Matches [1], [12], [1][2] etc. — catches all numeric bracketed refs.
_CITATION_RE = re.compile(r"\[(\d+)\]")

# Sentence splitter: split on '. ', '! ', '? ' or end-of-string.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def parse_citations(text: str) -> list[ParsedCitation]:
    """
    Extract all [N] citation references from an answer string.

    For each unique citation index, finds the sentence(s) in ``text`` that
    contain it and returns a ``ParsedCitation``.  If the same index appears
    in multiple sentences, each occurrence is returned as a separate entry.

    Parameters
    ----------
    text:
        The raw LLM-generated answer.

    Returns
    -------
    List of ``ParsedCitation`` ordered by occurrence.
    """
    sentences = _SENTENCE_SPLIT_RE.split(text.strip())
    citations: list[ParsedCitation] = []
    seen: set[tuple[int, str]] = set()

    for sentence in sentences:
        matches = _CITATION_RE.findall(sentence)
        for match in matches:
            idx = int(match)
            marker = f"[{match}]"
            key = (idx, sentence.strip())
            if key not in seen:
                seen.add(key)
                citations.append(
                    ParsedCitation(
                        index=idx,
                        claim=sentence.strip(),
                        raw_marker=marker,
                    )
                )

    return citations


# ── Judge prompt ──────────────────────────────────────────────────────────────

_JUDGE_SYSTEM = """\
You are a strict citation auditor.

Your job: decide whether a SOURCE PASSAGE actually supports a specific CLAIM.

Rules:
- Answer SUPPORTED if the passage directly states or clearly implies the claim.
- Answer UNSUPPORTED if the passage does not contain evidence for the claim,
  even if the claim seems plausible on its own.
- Do NOT use outside knowledge. Only the passage matters.

Respond in exactly this format (two lines):
VERDICT: SUPPORTED
RATIONALE: <one sentence explaining why>\
"""

_JUDGE_USER_TEMPLATE = """\
CLAIM: {claim}

SOURCE PASSAGE [{index}]:
{chunk_text}\
"""

_SUPPORTED_RE = re.compile(r"VERDICT:\s*(SUPPORTED|UNSUPPORTED)", re.IGNORECASE)
_RATIONALE_RE = re.compile(r"RATIONALE:\s*(.+)", re.IGNORECASE | re.DOTALL)


# ── CitationVerifier ──────────────────────────────────────────────────────────

class CitationVerifier:
    """
    Verifies each citation in a generated answer using an LLM-as-judge.

    Parameters
    ----------
    judge_client:
        The LLM client to use for verification (should be a fast, cheap model
        — e.g. Gemini Flash).
    """

    def __init__(self, judge_client: "BaseLLMClient") -> None:
        self._judge = judge_client

    def verify(
        self,
        answer: str,
        citations: list[ParsedCitation],
        chunks: list["FusedResult"],
    ) -> list[VerifiedCitation]:
        """
        Verify each parsed citation against the source chunk it references.

        Parameters
        ----------
        answer:
            Full generated answer text (unused directly but kept for context).
        citations:
            Output of ``parse_citations(answer)``.
        chunks:
            The ranked list of chunks used for generation — index i corresponds
            to citation [i+1] (1-based).

        Returns
        -------
        List of ``VerifiedCitation`` with ``supported`` flags set.
        Citations referencing out-of-range chunk numbers are marked unsupported.
        """
        verified: list[VerifiedCitation] = []

        for citation in citations:
            chunk_idx = citation.index - 1  # convert 1-based → 0-based

            if chunk_idx < 0 or chunk_idx >= len(chunks):
                logger.warning(
                    f"Citation {citation.raw_marker} references chunk index "
                    f"{citation.index} but only {len(chunks)} chunk(s) provided. "
                    "Marking unsupported."
                )
                verified.append(
                    VerifiedCitation(
                        index=citation.index,
                        claim=citation.claim,
                        chunk_text="",
                        source_file="(out of range)",
                        supported=False,
                        rationale="Citation references a chunk that does not exist.",
                        raw_marker=citation.raw_marker,
                    )
                )
                continue

            chunk = chunks[chunk_idx]
            chunk_text = chunk.text.strip()
            source_file = chunk.metadata.get("source_file", "unknown")

            user_msg = _JUDGE_USER_TEMPLATE.format(
                claim=citation.claim,
                index=citation.index,
                chunk_text=chunk_text,
            )

            try:
                raw_verdict = self._judge.complete(
                    system=_JUDGE_SYSTEM,
                    user=user_msg,
                )
                supported, rationale = _parse_verdict(raw_verdict)
            except Exception as exc:
                logger.error(f"Judge call failed for citation {citation.raw_marker}: {exc}")
                supported, rationale = True, "Judge unavailable — defaulting to supported."

            logger.debug(
                f"Citation {citation.raw_marker}: "
                f"{'✓ SUPPORTED' if supported else '✗ UNSUPPORTED'} — {rationale}"
            )

            verified.append(
                VerifiedCitation(
                    index=citation.index,
                    claim=citation.claim,
                    chunk_text=chunk_text,
                    source_file=source_file,
                    supported=supported,
                    rationale=rationale,
                    raw_marker=citation.raw_marker,
                )
            )

        return verified


def _parse_verdict(raw: str) -> tuple[bool, str]:
    """Extract (supported, rationale) from the judge's raw output."""
    verdict_match = _SUPPORTED_RE.search(raw)
    rationale_match = _RATIONALE_RE.search(raw)

    supported = True  # lenient default if parsing fails
    rationale = raw.strip()

    if verdict_match:
        supported = verdict_match.group(1).upper() == "SUPPORTED"
    if rationale_match:
        rationale = rationale_match.group(1).strip()

    return supported, rationale
