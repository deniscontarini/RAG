"""Ondas 2 e 4 - Embeddings (OpenAI) + Chroma em memória + busca semântica."""

from __future__ import annotations

import uuid

from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from rag.config import CHROMA_COLLECTION, OPENAI_EMBEDDING_MODEL, TOP_K


def build_vectorstore(chunks: list[Document]) -> Chroma:
    """Cria um Chroma efêmero (sem persist_directory): vive só enquanto o app roda."""
    embeddings = OpenAIEmbeddings(model=OPENAI_EMBEDDING_MODEL)
    store = Chroma(
        # Nome único por construção evita reaproveitar uma coleção antiga no mesmo processo.
        collection_name=f"{CHROMA_COLLECTION}_{uuid.uuid4().hex[:8]}",
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
        # Cliente embutido (sem servidor HTTP) e sem telemetria enviada para fora.
        client_settings=Settings(anonymized_telemetry=False, is_persistent=False),
    )
    store.add_documents(chunks, ids=[str(c.metadata["chunk_id"]) for c in chunks])
    return store


def search(store: Chroma, question: str, k: int = TOP_K) -> list[tuple[Document, float]]:
    """Retorna os k chunks mais similares com a similaridade de cosseno (0 a 1)."""
    results = store.similarity_search_with_score(question, k=k)
    # Com hnsw:space=cosine o Chroma devolve distância = 1 - similaridade.
    return [(doc, 1.0 - distance) for doc, distance in results]
