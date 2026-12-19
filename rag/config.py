"""Configurações centrais do RAG da Xperiun (valores definidos na SPEC.md)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


def _int_env(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    return int(value) if value else default


# Onda 2 - Chunking (SPEC: 350 caracteres, overlap 40)
DOCS_DIR = ROOT_DIR / os.getenv("DOCS_DIR", "docs")
CHUNK_SIZE = _int_env("CHUNK_SIZE", 350)
CHUNK_OVERLAP = _int_env("CHUNK_OVERLAP", 40)

# Onda 2 - Embeddings (SPEC: OpenAI text-embedding-3-small)
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

# Onda 4 - Retriever (SPEC: 3 chunks mais similares, Chroma em memória)
TOP_K = _int_env("TOP_K", 3)
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "xperiun_docs")

# Segurança - limite de caracteres por pergunta (evita abuso de custo nas APIs)
MAX_QUESTION_CHARS = _int_env("MAX_QUESTION_CHARS", 1000)

# Onda 5 - Generation (SPEC: Claude Opus 5.5)
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
CLAUDE_MAX_TOKENS = _int_env("CLAUDE_MAX_TOKENS", 16000)
CLAUDE_EFFORT = os.getenv("CLAUDE_EFFORT", "medium")


def has_openai_key() -> bool:
    return bool(os.getenv("OPENAI_API_KEY", "").strip())


def has_anthropic_key() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY", "").strip())
