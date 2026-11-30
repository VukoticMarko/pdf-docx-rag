"""
Answer questions from retrieved chunks and check every quote against its source.
"""

import json

from rapidfuzz import fuzz

from app.ingest import Chunk
from app.providers import Provider

MIN_QUOTE_SCORE = 85

SYSTEM_PROMPT = """You answer questions strictly from the provided document excerpts.
Each excerpt has an id. Respond with JSON:
{"answer": "...", "citations": [{"id": "<excerpt id>", "quote": "<verbatim text copied from that excerpt>"}]}
Rules:
- Answer in the same language as the question.
- Use only information from the excerpts. Never use outside knowledge.
- Every claim in the answer must be supported by at least one citation.
- Quotes must be copied character for character from the excerpt, one or two sentences long.
- If the excerpts do not contain the answer, return {"answer": "", "citations": []}."""

NOT_FOUND = "I could not find the answer in the uploaded documents."


def verify_quote(quote: str, chunk: Chunk) -> str | None:
    """
    Check that a quote really appears in a chunk.

    Small differences are tolerated, but the returned text is always taken
    from the chunk, not from the model.

    Args:
        quote: Quote produced by the model.
        chunk: Chunk the model says the quote comes from.

    Returns:
        The matching text from the chunk, or None if nothing is close enough.
    """
    if not quote.strip():
        return None
    match = fuzz.partial_ratio_alignment(quote, chunk.text, score_cutoff=MIN_QUOTE_SCORE)
    if match is None:
        return None
    return chunk.text[match.dest_start:match.dest_end].strip()


def answer_question(provider: Provider, question: str, chunks: list[Chunk]) -> dict:
    """
    Ask the model to answer a question using only the given chunks.

    Citations that fail verification are dropped. If no valid citation is
    left, the answer is replaced with a "not found" message.

    Args:
        provider: Provider used to call the chat model.
        question: The user's question.
        chunks: Chunks found by the search.

    Returns:
        A dict with "answer" and "citations", where each citation has
        "document", "location" and "quote".
    """
    if not chunks:
        return {"answer": NOT_FOUND, "citations": []}
    context = "\n\n".join(f"[id: {c.id}]\n{c.text}" for c in chunks)
    response = provider.client.chat.completions.create(
        model=provider.chat_model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Excerpts:\n\n{context}\n\nQuestion: {question}"},
        ],
    )
    result = json.loads(response.choices[0].message.content)
    by_id = {c.id: c for c in chunks}
    citations = []
    for citation in result.get("citations", []):
        chunk = by_id.get(citation.get("id"))
        quote = verify_quote(citation.get("quote", ""), chunk) if chunk else None
        if quote and not any(c["quote"] == quote for c in citations):
            citations.append({"document": chunk.doc, "location": chunk.location, "quote": quote})
    if not result.get("answer") or not citations:
        return {"answer": NOT_FOUND, "citations": []}
    return {"answer": result["answer"], "citations": citations}
