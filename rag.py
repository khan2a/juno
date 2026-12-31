"""Small, dependency-free RAG and vector retrieval utilities."""

from __future__ import annotations

import json
import math
import os
import re
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass
class Document:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "metadata": self.metadata,
            "embedding": self.embedding,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Document:
        return cls(
            id=str(data.get("id", str(uuid.uuid4()))),
            text=str(data.get("text", "")),
            metadata=dict(data.get("metadata", {})),
            embedding=data.get("embedding"),
        )


class EmbeddingProvider(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class LiteLLMEmbeddingProvider:
    def __init__(self, model: str = "text-embedding-3-small") -> None:
        self.model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        import litellm

        response = litellm.embedding(model=self.model, input=texts)
        data = response.get("data") if isinstance(response, dict) else response.data
        return [
            item["embedding"] if isinstance(item, dict) else item.embedding
            for item in data
        ]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


class VectorStore:
    def __init__(
        self,
        embedding_provider: EmbeddingProvider | None = None,
        path: str | os.PathLike[str] | None = None,
    ) -> None:
        if path is None and isinstance(embedding_provider, (str, os.PathLike)):
            path = embedding_provider
            embedding_provider = None
        self.embedding_provider = embedding_provider
        self.path = Path(path).expanduser().resolve() if path else None
        self.documents: dict[str, Document] = {}
        if self.path and self.path.exists():
            self._load()

    def add(
        self,
        document: Document | Iterable[Document] | None = None,
        *,
        documents: Iterable[Document] | None = None,
    ) -> None:
        if documents is not None:
            document = documents
        if document is None:
            raise TypeError("A document or documents iterable is required")
        documents = [document] if isinstance(document, Document) else list(document)
        missing = [doc for doc in documents if doc.embedding is None]
        if missing and self.embedding_provider is not None:
            embeddings = self.embedding_provider.embed([doc.text for doc in missing])
            if len(embeddings) != len(missing):
                raise ValueError(
                    "Embedding provider returned an unexpected result count"
                )
            for doc, embedding in zip(missing, embeddings, strict=True):
                doc.embedding = embedding
        for doc in documents:
            self.documents[doc.id] = doc
        self.persist()

    def _keyword_search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        terms = set(re.findall(r"\w+", query.lower()))
        ranked = []
        for doc in self.documents.values():
            words = set(re.findall(r"\w+", doc.text.lower()))
            score = len(terms & words) / max(1, len(terms))
            if terms and terms & words:
                ranked.append(
                    {
                        "document": doc,
                        "id": doc.id,
                        "text": doc.text,
                        "metadata": doc.metadata,
                        "score": score,
                    }
                )
        ranked.sort(key=lambda item: item["score"], reverse=True)
        return ranked[:top_k]

    def search(
        self,
        query: str | list[float] | None = None,
        top_k: int = 5,
        *,
        query_embedding: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        top_k = max(0, int(top_k))
        if top_k == 0:
            return []
        if query_embedding is not None:
            query_embedding_value = query_embedding
        elif isinstance(query, list):
            query_embedding_value = query
        elif isinstance(query, str) and self.embedding_provider is not None:
            embeddings = self.embedding_provider.embed([query])
            query_embedding_value = embeddings[0] if embeddings else None
        else:
            query_embedding_value = None
        if query_embedding_value is None:
            if query is None:
                return []
            return self._keyword_search(str(query), top_k)

        ranked = []
        for doc in self.documents.values():
            if doc.embedding is not None:
                score = cosine_similarity(query_embedding_value, doc.embedding)
                ranked.append(
                    {
                        "document": doc,
                        "id": doc.id,
                        "text": doc.text,
                        "metadata": doc.metadata,
                        "score": score,
                    }
                )
        ranked.sort(key=lambda item: item["score"], reverse=True)
        return ranked[:top_k]

    def persist(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(self.path.suffix + ".tmp")
        with temp.open("w", encoding="utf-8") as handle:
            json.dump(
                [doc.to_dict() for doc in self.documents.values()],
                handle,
                ensure_ascii=False,
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, self.path)

    def _load(self) -> None:
        if self.path is None:
            return
        with self.path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        self.documents = {
            doc.id: doc for doc in (Document.from_dict(item) for item in data)
        }


class RAG:
    def __init__(
        self,
        embedding_provider: EmbeddingProvider | None = None,
        path: str | os.PathLike[str] | None = None,
    ) -> None:
        self.store = VectorStore(embedding_provider=embedding_provider, path=path)

    def add_documents(self, documents: Iterable[Document] | Document) -> None:
        self.store.add(documents)

    def add(self, documents: Iterable[Document] | Document) -> None:
        self.add_documents(documents)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        return self.store.search(query, top_k=top_k)

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        return self.search(query, top_k)

    def citations(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "id": result["id"],
                "text": result["text"],
                "metadata": result["metadata"],
            }
            for result in results
        ]
