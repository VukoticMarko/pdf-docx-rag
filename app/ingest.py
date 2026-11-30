"""
Scritp that is used to parse PDF and DOCX files into small text chunks that keep their source.

Every chunk remembers its document and page (or paragraph range for DOCX),
so answers can cite exactly where the information came from.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from docx import Document

CHUNK_WORDS = 180
OVERLAP_WORDS = 40


@dataclass
class Chunk:
    """
    A piece of document text together with where it was found.

    Attributes:
        id: Unique identifier in the form "doc::location::index".
        doc: Name of the source file.
        location: Human-readable position, e.g. "page 3" or "paragraphs 9-16".
        text: The chunk's text content.
    """

    id: str
    doc: str
    location: str
    text: str


def _clean(text: str) -> str:
    """
    Rejoin words that are split across line breaks and tidy spacing.
    """
    text = re.sub(r"-\n(\w)", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_pdf(path: Path) -> list[tuple[str, str]]:
    """
    Extract the text of each PDF page.

    Args:
        path: Path to the PDF file.

    Returns:
        A list of (location, text) pairs, one per page, e.g. ("page 1", "...").
    """
    with pymupdf.open(path) as pdf:
        return [(f"page {i + 1}", _clean(page.get_text())) for i, page in enumerate(pdf)]


def parse_docx(path: Path, paragraphs_per_block: int = 8) -> list[tuple[str, str]]:
    """
    Extract DOCX text grouped into blocks of paragraphs. DOCX files have no fixed pages, so paragraph numbers 
    are used as the location instead. Empty paragraphs are skipped but still counted, so the
    numbers match the paragraph order in the original document.

    Args:
        path: Path to the DOCX file.
        paragraphs_per_block: How many non-empty paragraphs go into one block.

    Returns:
        A list of (location, text) pairs, e.g. ("paragraphs 1-8", "...").
    """
    paragraphs = [p.text.strip() for p in Document(path).paragraphs]
    numbered = [(i + 1, t) for i, t in enumerate(paragraphs) if t]
    blocks = []
    for start in range(0, len(numbered), paragraphs_per_block):
        group = numbered[start:start + paragraphs_per_block]
        first, last = group[0][0], group[-1][0]
        label = f"paragraph {first}" if first == last else f"paragraphs {first}-{last}"
        blocks.append((label, _clean(" ".join(t for _, t in group))))
    return blocks


def split_words(text: str) -> list[str]:
    """
    Break text into chunks of about CHUNK_WORDS words. Neighboring chunks overlap a bit, so nothing is lost at the edges.

    Args:
        text: Text of a single page or paragraph block.

    Returns:
        A list of chunk strings; empty if the text has no words.
    """
    words = text.split()
    if len(words) <= CHUNK_WORDS:
        return [text] if words else []
    step = CHUNK_WORDS - OVERLAP_WORDS
    return [" ".join(words[i:i + CHUNK_WORDS]) for i in range(0, len(words) - OVERLAP_WORDS, step)]


def load_document(path: Path, doc_name: str) -> list[Chunk]:
    """
    Parsing pipeline of a PDF or DOCX file that splits it into chunks.

    Chunking is done per page or block, so a chunk never spans two locations.

    Args:
        path: Path to the file on disk.
        doc_name: Name shown in citations, usually the original file name.

    Returns:
        All chunks of the document in reading order.

    Raises:
        ValueError: If the file is not a PDF or DOCX.
    """
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        sections = parse_pdf(path)
    elif suffix == ".docx":
        sections = parse_docx(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
    chunks = []
    for location, text in sections:
        for n, piece in enumerate(split_words(text)):
            chunks.append(Chunk(f"{doc_name}::{location}::{n}", doc_name, location, piece))
    return chunks
