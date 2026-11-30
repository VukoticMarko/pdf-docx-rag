"""
Keep document chunks and their embeddings, and search them by meaning and keywords.
"""

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from app.ingest import Chunk
from app.providers import Provider

RRF_K = 60


def tokenize(text: str) -> list[str]:
    """
    Split text into lowercase words for keyword search.
    """
    return re.findall(r"\w+", text.lower())


class Store:
    """
    A small vector store that is saved to disk.
    Row i of the vector matrix is the embedding of chunk i.
    """

    def __init__(self, provider: Provider, data_dir: Path):
        """
        Load previously saved chunks and vectors, if there are any.

        Args:
            provider: Provider used to create embeddings.
            data_dir: Existing folder where the index is saved.
        """
        self.provider = provider
        self.chunks_path = data_dir / "chunks.json"
        self.vectors_path = data_dir / "vectors.npy"
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, provider.dimensions), dtype=np.float32)
        self.bm25 = None
        if self.chunks_path.exists():
            self.chunks = [Chunk(**c) for c in json.loads(self.chunks_path.read_text("utf-8"))]
            self.vectors = np.load(self.vectors_path)
            self._rebuild_bm25()

    def _rebuild_bm25(self):
        """
        Rebuild the keyword index from the current chunks.
        """
        self.bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks]) if self.chunks else None

    def _save(self):
        """
        Write chunks and vectors to disk.
        """
        self.chunks_path.write_text(json.dumps([asdict(c) for c in self.chunks]), "utf-8")
        np.save(self.vectors_path, self.vectors)

    def embed(self, texts: list[str]) -> np.ndarray:
        """
        Turn texts into normalized embedding vectors, 100 texts per request.

        Args:
            texts: Texts to embed.

        Returns:
            A matrix with one unit-length row per text.
        """
        vectors = []
        for i in range(0, len(texts), 100):
            response = self.provider.client.embeddings.create(
                model=self.provider.embed_model, input=texts[i:i + 100]
            )
            vectors.extend(d.embedding for d in response.data)
        matrix = np.array(vectors, dtype=np.float32)
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

    def documents(self) -> list[str]:
        """
        List the names of the stored documents.
        """
        return sorted({c.doc for c in self.chunks})

    def add(self, chunks: list[Chunk]):
        """
        Embed and save the chunks of one document.
        An existing document with the same name is replaced.

        Args:
            chunks: All chunks of a single document.
        """
        if not chunks:
            return
        self.remove(chunks[0].doc)
        self.vectors = np.vstack([self.vectors, self.embed([c.text for c in chunks])])
        self.chunks.extend(chunks)
        self._rebuild_bm25()
        self._save()

    def remove(self, doc: str):
        """
        Delete a document and its vectors.

        Args:
            doc: Name of the document.
        """
        keep = [i for i, c in enumerate(self.chunks) if c.doc != doc]
        if len(keep) == len(self.chunks):
            return
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = self.vectors[keep]
        self._rebuild_bm25()
        self._save()

    def search(self, query: str, k: int = 8, candidates: int = 30) -> list[Chunk]:
        """
        Find the most relevant chunks using both meaning and keywords.

        The two rankings are merged with reciprocal rank fusion, so a chunk
        scores higher the closer it is to the top of either list.

        Args:
            query: The user's question.
            k: Maximum number of chunks to return.
            candidates: How many top results to take from each ranking.

        Returns:
            Chunks ordered from most to least relevant.
        """
        if not self.chunks:
            return []
        dense = self.vectors @ self.embed([query])[0]
        sparse = self.bm25.get_scores(tokenize(query))
        scores = np.zeros(len(self.chunks))
        for ranking in (np.argsort(-dense)[:candidates], np.argsort(-sparse)[:candidates]):
            for rank, idx in enumerate(ranking):
                scores[idx] += 1 / (RRF_K + rank + 1)
        return [self.chunks[i] for i in np.argsort(-scores)[:k] if scores[i] > 0]
