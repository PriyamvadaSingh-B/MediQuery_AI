"""In-memory FAISS index. Inner product on normalised vectors equals cosine similarity."""
from __future__ import annotations

import faiss
import numpy as np

from mediquery.embeddings import Embedder
from mediquery.models import Chunk, RetrievedChunk


class VectorStore:
    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self._index: faiss.Index | None = None

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def documents(self) -> list[str]:
        return sorted({chunk.document for chunk in self.chunks})

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        # Embed first, so a failure leaves the store unchanged.
        vectors = self.embedder.encode([chunk.text for chunk in chunks])
        if self._index is None:
            self._index = faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(vectors)
        self.chunks.extend(chunks)

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        if self._index is None or not query.strip():
            return []
        vector = self.embedder.encode([query])
        scores, ids = self._index.search(np.asarray(vector), min(top_k, len(self.chunks)))
        return [
            RetrievedChunk(self.chunks[int(i)], float(score))
            for score, i in zip(scores[0], ids[0], strict=True)
            if i >= 0
        ]

    def remove_document(self, name: str) -> None:
        """Rebuild the index without one document."""
        remaining = [chunk for chunk in self.chunks if chunk.document != name]
        self.clear()
        self.add(remaining)

    def clear(self) -> None:
        self.chunks = []
        self._index = None
