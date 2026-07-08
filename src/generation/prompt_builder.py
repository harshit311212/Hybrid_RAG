"""
Grounded generation prompt builder.

Constructs the (system, user) message pair that instructs the LLM to
answer *only* from the provided numbered context blocks.

System prompt contract
-----------------------
1. Answer exclusively from the numbered context provided.
2. Cite every factual claim with bracketed references: [1], [2], [3].
3. You MAY cite the same source multiple times.
4. If the context does not contain enough information to answer, say:
   "I don't have enough information in the provided context to answer this."
   Do NOT speculate, extrapolate, or draw on outside knowledge.
5. Structure your answer clearly. If the question has multiple parts,
   address each part.

Context block format
---------------------
Each chunk is rendered as:

    [N] Source: <source_file> § <section_heading>
    ──────────────────────────────────────────────
    <chunk text>

The source provenance makes it easy for the LLM to include meaningful
citation context in its answer, and for the verifier to trace [N] back
to the correct chunk.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.retrieval.fusion import FusedResult


_DIVIDER = "─" * 46

_SYSTEM_PROMPT = """\
You are a precise, evidence-based question-answering assistant.

RULES (follow these exactly):
1. Answer ONLY using the numbered context blocks provided below.
2. Cite EVERY factual claim with bracketed references like [1], [2], or [1][3].
3. You may cite the same source multiple times.
4. If the answer spans multiple context blocks, combine them and cite each.
5. If the context does NOT contain enough information to fully answer the question,
   respond with exactly:
   "I don't have enough information in the provided context to answer this question."
   You MUST NOT speculate, guess, or use knowledge outside the provided context.
6. Be concise and direct. Avoid restating the question.
7. If the question has multiple sub-questions, address each one separately.\
"""


@dataclass
class PromptPayload:
    """System + user messages, plus a reference to the chunks used."""
    system: str
    user: str
    chunks: list["FusedResult"]

    def to_messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user},
        ]


def build_prompt(query: str, chunks: list["FusedResult"]) -> PromptPayload:
    """
    Build the grounded generation prompt.

    Parameters
    ----------
    query:
        The user's question.
    chunks:
        Reranked retrieval results (from Phase 2).  The list order determines
        the citation numbering [1], [2], …

    Returns
    -------
    ``PromptPayload`` with fully rendered system and user messages.
    """
    context_blocks = _render_context_blocks(chunks)
    user_message = f"CONTEXT:\n\n{context_blocks}\n\nQUESTION:\n{query}"
    return PromptPayload(
        system=_SYSTEM_PROMPT,
        user=user_message,
        chunks=chunks,
    )


def _render_context_blocks(chunks: list["FusedResult"]) -> str:
    """Render a numbered list of context blocks from the retrieved chunks."""
    blocks: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        source = chunk.metadata.get("source_file", "unknown")
        heading = chunk.metadata.get("section_heading", "")
        provenance = source if not heading else f"{source} § {heading}"

        block = (
            f"[{i}] Source: {provenance}\n"
            f"{_DIVIDER}\n"
            f"{chunk.text.strip()}"
        )
        blocks.append(block)

    return "\n\n".join(blocks)


def render_idk_prompt(query: str, partial_chunks: list["FusedResult"]) -> PromptPayload:
    """
    Prompt variant used when retrieval confidence is borderline.

    Asks the LLM to report what it DID find and explicitly flag gaps —
    instead of refusing outright or hallucinating.  Used only when
    confidence is above absolute zero but below the IDK threshold.
    """
    idk_system = (
        _SYSTEM_PROMPT
        + "\n\nADDITIONAL INSTRUCTION: "
        "The retrieved context may be incomplete. "
        "Report what you found, clearly state what is missing, "
        "and suggest which document sections the user should check manually."
    )
    context_blocks = _render_context_blocks(partial_chunks) if partial_chunks else "(No relevant context found.)"
    user_message = f"CONTEXT:\n\n{context_blocks}\n\nQUESTION:\n{query}"
    return PromptPayload(system=idk_system, user=user_message, chunks=partial_chunks)
