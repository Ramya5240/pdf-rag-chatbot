"""
PDF loading and text chunking.

Chunking strategy: sliding window with overlap.
- chunk_size: how many characters per chunk
- overlap: how many characters shared between adjacent chunks

Why overlap? So that answers spanning chunk boundaries aren't missed.
"""

from typing import List, Dict
import pdfplumber


def extract_text_from_pdf(file_path: str) -> List[Dict]:
    """
    Extract text from a PDF, page by page.
    Returns list of {page_num, text} dicts.
    """
    pages = []
    with pdfplumber.open(file_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text and text.strip():
                pages.append({
                    "page_num": i + 1,
                    "text": text.strip()
                })
    return pages


def chunk_text(
    pages: List[Dict],
    chunk_size: int = 800,
    overlap: int = 150
) -> List[Dict]:
    """
    Split pages into overlapping chunks for embedding.

    Each chunk carries metadata: source page, chunk index, character position.
    This lets us cite the exact page in the answer.
    """
    chunks = []
    chunk_index = 0

    for page in pages:
        text = page["text"]
        page_num = page["page_num"]
        start = 0

        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]

            # Don't create tiny orphan chunks at the end
            if len(chunk_text) < 100 and chunks:
                # Append to previous chunk instead
                chunks[-1]["text"] += " " + chunk_text
                break

            chunks.append({
                "chunk_id": f"chunk_{chunk_index}",
                "text": chunk_text,
                "page_num": page_num,
                "char_start": start,
            })
            chunk_index += 1
            start += chunk_size - overlap  # slide with overlap

    return chunks


def load_pdf(file_path: str, chunk_size: int = 800, overlap: int = 150) -> List[Dict]:
    """Full pipeline: PDF → pages → chunks."""
    pages = extract_text_from_pdf(file_path)
    if not pages:
        raise ValueError("Could not extract any text from this PDF. It may be scanned/image-based.")
    chunks = chunk_text(pages, chunk_size=chunk_size, overlap=overlap)
    return chunks
