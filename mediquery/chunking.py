"""Split pages into overlapping chunks with LangChain.

Chunks never cross a page boundary, so every citation maps to exactly one page.
"""
from __future__ import annotations

import hashlib

from langchain_text_splitters import RecursiveCharacterTextSplitter

from mediquery.models import Chunk, PageText


def chunk_pages(pages: list[PageText], chunk_size: int = 800, overlap: int = 150) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        keep_separator="end",
    )
    chunks: list[Chunk] = []
    for page in pages:
        for position, piece in enumerate(splitter.split_text(page.text)):
            piece = piece.strip()
            if not piece:
                continue
            key = f"{page.document}|{page.page}|{position}|{piece}"
            chunk_id = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
            chunks.append(Chunk(chunk_id, page.document, page.page, piece))
    return chunks
