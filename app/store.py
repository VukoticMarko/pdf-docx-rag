"""
Keep document chunks and their embeddings, and search them by meaning.
"""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from openai import OpenAI

from app.ingest import Chunk

EMBED_MODEL = "bge-m3"


class Store:
    """
    A small vector store that is saved to disk.

    Row i of the vector matrix is the embedding of chunk i.
    """

    def __init__(self, client: OpenAI, data_dir: Path):
        """
        Load previously saved chunks and vectors, if there are any.

        Args:
            client: API client used to create embeddings.
            data_dir: Existing folder where the index is saved.
        """
        self.client = client
        self.chunks_path = data_dir / "chunks.json"
        self.vectors_path = data_dir / "vectors.npy"
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, 1024), dtype=np.float32)
        if self.chunks_path.exists():
            self.chunks = [Chunk(**c) for c in json.loads(self.chunks_path.read_text("utf-8"))]
            self.vectors = np.load(self.vectors_path)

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
            response = self.client.embeddings.create(model=EMBED_MODEL, input=texts[i:i + 100])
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
        self._save()

    def search(self, query: str, k: int = 8) -> list[Chunk]:
        """
        Find the chunks closest in meaning to the query.

        Args:
            query: The user's question.
            k: Maximum number of chunks to return.

        Returns:
            Chunks ordered from most to least similar.
        """
        if not self.chunks:
            return []
        scores = self.vectors @ self.embed([query])[0]
        return [self.chunks[i] for i in np.argsort(-scores)[:k]]
